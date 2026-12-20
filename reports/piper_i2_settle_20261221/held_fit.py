"""Learn a seating-context embedding in the frozen decoder from delayed real and synthetic grasps.
Do not alter the original tensors, history, policy weights, or action mapping.
"""
from separate_role import *
from latent_retry import source,latent
from sequence_fit import expected
from bridge_data import examples,SEAT
from parent import advance
def development(sp):
    a=examples(sp);b=frozen(sp)
    k=to(torch.where((a['natural_class']==SEAT)&a['valid'])[0]).cpu()
    # Provide real observed close intervals, plus one-step-earlier command histories.
    state=b['before'][k].clone()
    t=b['t'][k];w=b['x'][k,-1]*1e3
    state=advance(state,torch.zeros_like(t),t-.034,w)
    rows=[(b['x'][k],b['f'][k],t,state)]
    for wide in ([False,True]if sp=='train'else [False]):
        d,g,s,y,v,_=expected(sp,wide)
        # Use re-seating after the demonstrated closure. No failed run used as a positive label.
        j=torch.where(v&(y==4))[0]
        rows.append((d['x'][j],d['f'][j],d['t'][j],s[j]))
    return tuple(to(torch.cat(q))for q in zip(*rows))
@torch.no_grad()
def prepare(sp,base,jaw):
    x,f,t,m=development(sp)
    buf=[]
    for j in torch.arange(len(m),device='cuda').split(256):
        z,c,r=latent(base,x[j],f[j],t[j],m[j])
        raw=base.head.logits(z,m[j,0],c)
        _,_,out=jaw.r(x[j],f[j],t[j],m[j],r,raw)
        buf.append((z,c,m[j,0],out-raw))
    return tuple(torch.cat(q)for q in zip(*buf))
def margin(head,u,j,key,w):
    z,c,prev,dx=(a[j]for a in u)
    row=torch.cat([z[:,:96]+w[:,None]*key[None],z[:,96:]],1)
    scores=head.logits(row,prev,c)+dx
    return scores[:,2]-scores[:,:2].amax(1),scores
@torch.no_grad()
def validate(head,b,key):
    outs=[]
    for level in [1.,.5]:
        gap,y=margin(head,b,torch.arange(len(b[0]),device='cuda'),key,torch.full_like(b[2],level))
        outs.append(dict(n=len(y),reopened=int((gap>0).sum()),hold=int((y.argmax(-1)==1).sum()),worst=met(gap.amax())))
    return outs
class Readout(Role):
    def __init__(self,base,role,key):
        super().__init__(base,role)
        self.register_buffer('hold',key)
    def forward(self,x,f,t,m,a,recent,seating):
        xx=ex.compact(self.base.teacher,x)
        w=ex.observations(xx)
        z=self.base.head.encode(xx,w)
        h=input_stage(self.base.head,f,m)
        p=phase(self.base.head,h+recent[:,None]*self.cue[None])
        original=phase(self.base.head,h)
        prev=m[:,0]
        q=self.first[None]+(prev[:,None]*.5)*(self.second-self.first)[None]
        v=torch.cat([z[:,:96]+a[:,None]*q+seating[:,None]*self.hold[None],z[:,96:]],1)
        return p.argmax(1),self.base.head.logits(v,prev,self.base.head.context(m,t,w,original))
def train_hold():
    seed(2731);audit();m=frozen_base()
    jaw=FrozenJaw().eval().requires_grad_(False)
    a=prepare('train',m,jaw);b=prepare('val',m,jaw)
    q=nn.Parameter(a[0].new_zeros(96))
    initial=validate(m.head,b,q)
    print('initial',len(a[0]),initial,flush=True)
    opt=torch.optim.AdamW([q],lr=.035,weight_decay=.009)
    N=324;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.002)
    best=None
    for i in range(1,N+1):
        idx=torch.randint(len(a[0]),(128,),device='cuda')
        w=.3+torch.rand(len(idx),device='cuda')*.7
        gap,raw=margin(m.head,a,idx,q,w)
        loss=torch.nn.functional.softplus(gap+1.).mean()+.16*torch.nn.functional.softplus(gap.max()+.6)+.006*q.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        assert torch.isfinite(q.grad).all()
        opt.step();sch.step()
        if i%27==0:
            results=validate(m.head,b,q)
            cost=met(sum(r['reopened']+.2*max(0.,r['worst']+1.)for r in results)+.02*float(q.detach().norm()))
            if not best or cost<best['cost']:
                best=dict(step=i,cost=cost,levels=results);best_key=q.detach().clone()
    log('chosen',best)
    assert all(p.grad is None for p in m.parameters())
    assert sha(D/'semantic_key.pt')==read(D/'semantic_fit.json')['sha']
    role=to(load(D/'semantic_key.pt')['value'])
    head=Readout(m,role,best_key).eval().requires_grad_(False)
    d=source('val')
    sample=tuple(u[:1]for u in d)+(torch.zeros_like(d[2][:1]),)*3
    with torch.jit.optimized_execution(True):
        tr=torch.jit.freeze(torch.jit.trace(head,sample,check_trace=True).eval())
        tmp=D/'held.tmp';tr.save(str(tmp));tmp.replace(D/'held.pt')
    raw=torch.jit.load(str(D/'held.pt'),map_location='cuda').eval();trace=[]
    with torch.no_grad():
        for n in [1,8,96]:
            x,f,t,s=(u[:n]for u in d)
            u,r,z=jaw(x,f,t,s)
            v,y=raw(x,f,t,s,*((torch.zeros_like(t),)*3))
            uu,rr,zz=jaw.r(x,f,t,s,v,y)
            err=float((z-zz).abs().max())
            assert torch.equal(u,uu)and torch.equal(v,r)and err<.002
            trace.append([n,err])
    h=pack('held_key.pt',dict(value=best_key.cpu(),parent=sha(D/'semantic_key.pt')))
    save('held_fit.json',dict(choice=best,initial=initial,seed=2731,updates=N,batch=128,train=len(a[0]),
         sha=h,traced=sha(D/'held.pt'),trace=trace))
    log('PASS',trace)
if __name__=='__main__':
    with torch.jit.optimized_execution(False):train_hold()
