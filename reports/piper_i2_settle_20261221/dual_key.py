"""Learn a continuation embedding with the exact frozen gripper decoder."""
from latent_retry import *
from reopen import expected
import io
def data(sp):
    d,g,s,y,valid,_=expected(sp)
    j=valid&(y>0)&(s[:,0]==2.)
    x,f,t,v=source(sp)
    op=v[:,0]==2.
    return tuple(torch.cat([to(u[j]),w[op]])for u,w in zip((d['x'],d['f'],d['t'],s),(x,f,t,v)))
@torch.no_grad()
def encode(sp,base,jaw):
    d=data(sp);buf=[]
    for i in torch.arange(len(d[0]),device='cuda').split(180):
        a,b,t,s=(v[i]for v in d)
        z,c,r=latent(base,a,b,t,s)
        logits=base.head.logits(z,s[:,0],c)
        _,_,out=jaw.r(a,b,t,s,r,logits)
        buf.append((z,c,s[:,0],out-logits))
    log('prepared',sp,len(d[0]))
    return [torch.cat(z)for z in zip(*buf)],tuple(u[:1].clone()for u in d)
class Dual(nn.Module):
    def __init__(self,base,k0,k1):
        super().__init__()
        self.base=base
        self.register_buffer('close_prior',k0)
        self.register_buffer('open_prior',k1)
    def forward(self,x,f,t,m,w):
        z,c,r=latent(self.base,x,f,t,m)
        key=self.close_prior[None]+(m[:,0:1]*.5)*(self.open_prior-self.close_prior)[None]
        v=torch.cat([z[:,:96]+w[:,None]*key,z[:,96:]],1)
        return r,self.base.head.logits(v,m[:,0],c)
@torch.no_grad()
def evaluate(m,q,k,level):
    ids=torch.arange(len(q[0]),device='cuda')
    y=torch.cat([calc(m,[v[j] for v in q],k,torch.full_like(q[2][j],level))for j in ids.split(256)])
    margin=y[:,1:].amax(1)-y[:,0]
    return dict(n=len(y),errors=int((margin<=0.).sum()),median=round(float(margin.median()),4),
         minimum=round(float(margin.min()),4),norm=round(float(k.norm()),5))
def train():
    seed(221);audit()
    base=frozen_base();jaw=FrozenJaw().requires_grad_(False)
    assert sha(D/'context_key.pt')==read(D/'context_fit.json')['sha']
    k0=to(load(D/'context_key.pt')['key'])
    a,sample=encode('train',base,jaw);b,_=encode('val',base,jaw)
    initial=evaluate(base.head,b,k0,1.)
    log('base',initial)
    key=nn.Parameter(k0.clone())
    opt=torch.optim.AdamW([key],lr=.06,weight_decay=.01)
    n=405;best=None;record=[]
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.002)
    for step in range(1,n+1):
        idx=torch.randint(len(a[0]),(128,),device=key.device)
        data=[v[idx] for v in a]
        w=.60+.4*torch.rand(len(idx),device=key.device)
        pred=calc(base.head,data,key,w)
        gap=pred[:,0]-pred[:,1:].amax(1)
        loss=F.softplus(3.+gap).mean()+.19*F.softplus(1.+gap.amax())+.003*key.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        assert torch.isfinite(key.grad).all()and key.grad.norm()>0
        opt.step();sch.step()
        if step%27==0:
            full=evaluate(base.head,b,key,1.)
            part=evaluate(base.head,b,key,.7)
            score=full['errors']+part['errors']*.25+max(0.,1.5-part['minimum'])*.05+.002*part['norm']
            r=dict(step=step,loss=float(loss.detach()),full=full,part=part,score=round(score,6))
            record.append(r)
            if not best or r['score']<best['score']:best=r;pick=key.detach().clone()
    log('chosen',best)
    assert all(q.grad is None for q in base.parameters())
    a=Dual(base,k0,pick).eval().requires_grad_(False)
    with torch.jit.optimized_execution(True):
        mod=torch.jit.freeze(torch.jit.trace(a,(*sample,torch.zeros_like(sample[2])),check_trace=True).eval())
        tmp=D/'dual.tmp';mod.save(str(tmp));tmp.replace(D/'dual.pt')
    tr=torch.jit.load(str(D/'dual.pt'),map_location='cuda').eval()
    d=source('val');detail=[]
    with torch.no_grad():
        for n0 in (1,8,100):
            x,f,t,s=(u[:n0]for u in d)
            out,r,l=jaw(x,f,t,s)
            v,y=tr(x,f,t,s,torch.zeros_like(t))
            out1,rr,z=jaw.r(x,f,t,s,v,y)
            diff=float(abs(z-l).max())
            assert torch.equal(out,out1)and torch.equal(r,rr)and diff<.002
            detail.append([n0,diff])
    h=pack('dual_key.pt',dict(k0=k0.cpu(),k1=pick.cpu(),step=best['step']))
    result=dict(initial=initial,chosen=best,history=record,traced=sha(D/'dual.pt'),sha=h,trace=detail,seed=221,updates=n,batch=128)
    save('dual_fit.json',result)
    log('PASS',detail)
if __name__=='__main__':
    with torch.jit.optimized_execution(False):train()
