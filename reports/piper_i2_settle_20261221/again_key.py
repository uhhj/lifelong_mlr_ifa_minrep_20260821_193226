"""Learn feature residuals for returning to the same grasp. The inherited classifiers are frozen."""
from latent_retry import *
from sequence_fit import expected,met
def input_stage(head,f,mem):
    hist=torch.stack([mem[:,-1],mem[:,-8:].mean(1),mem[:,-24:].mean(1),mem[:,-48:].mean(1)],1)
    v=f.clone()
    v[:,21:25]+=hist*head.hscale
    for i in range(len(head.stage_model)-1):v=head.stage_model[i](v)
    return v
def phase(head,v):
    return head.stage_model[-1](v)[:,8:17].softmax(-1)
def replay(head,z,h,t,m,w,token):
    x=torch.cat((z[:,:96]+token[:,:96],z[:,96:]),1)
    p=phase(head,h+token[:,96:])
    c=head.context(m,t,w,p)
    return p,head.logits(x,m[:,0],c)
class Again(nn.Module):
    def __init__(self,base,k0,k1,u):
        super().__init__()
        self.base=base
        self.register_buffer('first',k0)
        self.register_buffer('second',k1)
        self.register_buffer('after',u)
    def forward(self,x,f,t,m,a,r):
        z0=ex.compact(self.base.teacher,x)
        w=ex.observations(z0)
        z=self.base.head.encode(z0,w)
        h=input_stage(self.base.head,f,m)
        q=self.first[None]+(m[:,0:1]*.5)*(self.second-self.first)[None]
        add=torch.cat((a[:,None]*q,torch.zeros_like(h)),1)+r@self.after
        p,l=replay(self.base.head,z,h,t,m,w,add)
        return p.argmax(1),l
def collect(sp,base,jaw):
    ck=D/('regrasp_features_'+sp+'.pt')
    if ck.exists():return load(ck)
    with torch.no_grad():
        items=[]
        for ext in ([False,True]if sp=='train'else [False]):
            d,g,s,y,v,_=expected(sp,ext)
            j=torch.where(v&(y>=3))[0]
            for ix in j.split(128):
                x,f,t,m,lab=(to(a[ix])for a in (d['x'],d['f'],d['t'],s,y))
                z0=ex.compact(base.teacher,x)
                w=ex.observations(z0)
                z=base.head.encode(z0,w);h=input_stage(base.head,f,m)
                p,l=replay(base.head,z,h,t,m,w,x.new_zeros(len(x),176))
                _,r,orig=jaw.a(x,f,t,m)
                assert torch.equal(p.argmax(1),r)and float((l-orig).abs().max())<.002
                _,_,o=jaw.r(x,f,t,m,r,l)
                items.append([a.cpu()for a in (z,h,t,m,w,lab-3,o-l)])
        batch=tuple(torch.cat(a)for a in zip(*items))
        pack(ck.name,batch)
        log('prepared',sp,len(batch[0]))
        return batch
def scoring(head,b,token,ids,alpha):
    z,h,t,s,w,y,d=(a[ids]for a in b)
    p,raw=replay(head,z,h,t,s,w,token[y]*alpha[:,None])
    logits=raw+d
    good=logits.gather(1,y[:,None]).flatten()
    bad=logits.masked_fill(F.one_hot(y,3).bool(),-torch.inf).amax(1)
    # Only returning to the drawer is being taught. No threshold on the inferred role.
    logrole=p[:,:3].sum(1).log()
    target=ex.old.apply(logits.argmax(1),s[:,0],p.argmax(1))
    return good-bad,logrole,target
@torch.no_grad()
def evaluate(head,b,k):
    ids=torch.arange(len(b[0]),device='cuda')
    s=[]
    for f in (1.,.7):
        a=[scoring(head,b,k,j,torch.full((len(j),),f,device='cuda')) for j in ids.split(256)]
        gap,logp,target=(torch.cat(y)for y in zip(*a))
        s.append(dict(n=len(ids),miss=int((target!=0).sum()),cube=int((target==1).sum()),
            minimum=met(gap.min()),median=met(gap.median()),low=met(logp.exp().min())))
    return s
def compile_model(m,jaw):
    import io
    d=source('val')
    with torch.jit.optimized_execution(True):
        args=tuple(v[:1]for v in d)+(torch.zeros_like(d[2][:1]),torch.zeros((1,2),device='cuda'))
        frozen=torch.jit.freeze(torch.jit.trace(m,args,check_trace=True).eval())
        tmp=D/'again.tmp';frozen.save(str(tmp));tmp.replace(D/'again.pt')
    tr=torch.jit.load(str(D/'again.pt'),map_location='cuda').eval()
    detail=[]
    with torch.no_grad():
        for n in [1,8,96]:
            x,f,t,s=(a[:n]for a in d)
            u,r,l=jaw(x,f,t,s)
            v,y=tr(x,f,t,s,torch.zeros_like(t),torch.zeros((n,2),device='cuda'))
            z,rr,yy=jaw.r(x,f,t,s,v,y)
            delta=float((yy-l).abs().max())
            assert torch.equal(z,u)and torch.equal(v,r)and delta<.002
            detail.append([n,delta])
    return detail
def train():
    seed(771);audit();base=frozen_base()
    jaw=FrozenJaw().eval().requires_grad_(False)
    x,y=[[to(a)for a in collect(sp,base,jaw)]for sp in ['train','val']]
    k=nn.Parameter(torch.zeros((2,176),device='cuda'))
    opt=torch.optim.AdamW([k],lr=.077,weight_decay=.004)
    N=405;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.003)
    initial=evaluate(base.head,y,k)
    log('initial',initial)
    hist=[];best=None
    samp=torch.multinomial(torch.where(x[5]==0,8.,1.),N*128,replacement=True).view(N,128)
    for step,j in enumerate(samp,1):
        w=.62+torch.rand(len(j),device='cuda')*.38
        opt.zero_grad(set_to_none=True)
        gap,logp,t=scoring(base.head,x,k,j,w)
        loss=F.softplus(2.-gap).mean()-.55*logp.mean()+.14*F.softplus(1.-gap.amin())+.009*k.square().mean()
        loss.backward()
        assert k.grad.norm()>0. and torch.isfinite(k.grad).all()
        opt.step();sch.step()
        if step%27==0:
            s=evaluate(base.head,y,k)
            score=sum(a['miss']+.02*max(0.,1.-a['minimum'])+.1*(1.-a['low'])for a in s)+.001*float(k.detach().norm())
            r=dict(step=step,loss=met(loss.detach()),val=s,score=met(score))
            hist.append(r)
            if best is None or r['score']<best['score']:best=r;pick=k.detach().clone()
    log('chosen',best)
    assert all(q.grad is None for q in base.parameters())
    assert sha(D/'dual_key.pt')==read(D/'dual_fit.json')['sha']
    a=load(D/'dual_key.pt')
    m=Again(base,to(a['k0']),to(a['k1']),pick).eval().requires_grad_(False)
    trace=compile_model(m,jaw)
    h=pack('again_key.pt',dict(k=pick.cpu(),step=best['step']))
    save('again_fit.json',dict(seed=771,updates=N,batch=128,train=len(x[0]),initial=initial,best=best,history=hist,
        trace=trace,traced=sha(D/'again.pt'),sha=h))
    log('PASS',trace)
if __name__=='__main__':
    with torch.jit.optimized_execution(False):train()
