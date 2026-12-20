"""Learn stage context on frozen M3 features, emitted by the local recovery memory."""
from again_key import input_stage,phase,frozen_base,seed,audit,nn,torch,ex,D,sha,pack,save,log,read,load,met,source,FrozenJaw,to
from parent import frozen
@torch.no_grad()
def contexts(base,sp):
    b=frozen(sp)
    v=b['valid'].bool()
    h=to(b['f'][v]);mem=to(b['before'][v])
    # Time-shifted and occluded retries can resemble other phases of the task. Fit
    # a drawer context for recovery on a broad range of train-only features.
    return input_stage(base.head,h,mem)
class Role(nn.Module):
    def __init__(self,base,u):
        super().__init__()
        self.base=base
        self.register_buffer('cue',u)
        a=load(D/'dual_key.pt')
        self.register_buffer('first',to(a['k0']))
        self.register_buffer('second',to(a['k1']))
    def forward(self,x,f,t,m,a,recent):
        xx=ex.compact(self.base.teacher,x)
        w=ex.observations(xx)
        z=self.base.head.encode(xx,w)
        h=input_stage(self.base.head,f,m)
        p=phase(self.base.head,h+recent[:,None]*self.cue[None])
        original=phase(self.base.head,h)
        prev=m[:,0]
        q=self.first[None]+(prev[:,None]*.5)*(self.second-self.first)[None]
        v=torch.cat([z[:,:96]+a[:,None]*q,z[:,96:]],1)
        return p.argmax(1),self.base.head.logits(v,prev,self.base.head.context(m,t,w,original))
def train():
    seed(881);audit();base=frozen_base()
    x=contexts(base,'train');train_count=len(x);v=contexts(base,'val')
    key=nn.Parameter(x.new_zeros(x.shape[1]))
    opt=torch.optim.AdamW([key],lr=.12,weight_decay=.004)
    best=None;N=486
    def score(u,w):
        p=base.head.stage_model[-1](u+w[:,None]*key[None])[:,8:17]
        return p[:,3:6].logsumexp(1)-p[:,:3].logsumexp(1)
    for step in range(1,N+1):
        j=torch.randint(len(x),(160,),device=x.device)
        a=score(x[j],torch.rand(len(j),device=x.device)*.2+.8)
        loss=torch.nn.functional.softplus(1.5+a).mean()+.1*torch.nn.functional.softplus(a.max()+.8)+.0008*key.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        assert torch.isfinite(key.grad).all()
        opt.step()
        if step%27==0:
            with torch.no_grad():
                q=score(v,.9*torch.ones(len(v),device=x.device))
                count=int((q>0).sum())
                cost=met(count+max(.0,float(q.max())+.5)+.03*float(key.norm()))
                if not best or cost<best['cost']:
                    best=dict(step=step,errors=count,cost=cost,n=len(q),worst=met(q.max()))
                    value=key.detach().clone()
    assert all(p.grad is None for p in base.parameters())
    log('selected',best)
    jaw=FrozenJaw().eval();data=source('val')
    sample=tuple(v[:1]for v in data)+(torch.zeros_like(data[2][:1]),torch.zeros_like(data[2][:1]))
    assert torch.equal(value.cpu(),load(D/'role_key.pt')['value'])
    m=Role(base,value).eval()
    with torch.jit.optimized_execution(True):
        tr=torch.jit.freeze(torch.jit.trace(m,sample,check_trace=True).eval())
        tmp=D/'semantic.tmp';tr.save(str(tmp));tmp.replace(D/'semantic.pt')
    rt=torch.jit.load(str(D/'semantic.pt'),map_location='cuda').eval();trace=[]
    with torch.no_grad():
        for n in [1,8,96]:
            a,f,t,s=(u[:n]for u in data)
            x,r,z=jaw(a,f,t,s)
            v,y=rt(a,f,t,s,torch.zeros_like(t),torch.zeros_like(t))
            x2,r2,z2=jaw.r(a,f,t,s,v,y)
            err=float((z-z2).abs().max())
            assert torch.equal(x,x2)and torch.equal(r,r2)and err<.002
            trace.append([n,err])
    h=pack('semantic_key.pt',dict(value=value.cpu(),parent=sha(D/'dual_key.pt')))
    save('semantic_fit.json',dict(choice=best,seed=881,updates=N,batch=160,train=train_count,
         parameters=value.numel(),sha=h,traced=sha(D/'semantic.pt'),trace=trace))
    log('PASS',trace)
if __name__=='__main__':
    with torch.jit.optimized_execution(False):train()
