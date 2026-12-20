"""A learned recovery embedding fed to the frozen A23 decoder only in offline inference.
All original logits, class logic and role mapping are computed by the original weights.
"""
from lab import *
sys.path.insert(0,str(J))
import export_step as ex
def frozen_base():
    audit()
    sys.path.insert(0,str(S))
    import i2_cube_m3 as cube
    from i2_m6 import repair
    import cv2
    cv2.setNumThreads(1)
    spec=next(p['cube_m3'] for p in read(S/'profiles.json').values() if p.get('incremental_i2'))
    bundle=WD/spec['path']
    assert all(sha(bundle/k)==v for k,v in spec['sha256'].items())
    ctx=(cube,repair,cube.Candidate(bundle),spec['sha256'])
    return ex.JawStep(ex.a4.reload(ctx),ex.model(ctx,'A23')).eval().requires_grad_(False)

from retry_fit import source
from parent import FrozenJaw,to
def latent(base,x,f,t,m):
    xx=ex.compact(base.teacher,x)
    w=ex.observations(xx)
    z=base.head.encode(xx,w)
    p=base.head.phase(f,m)
    c=base.head.context(m,t,w,p)
    return z,c,p.argmax(-1)
def inject(z,k,p):
    return torch.cat([z[:,:96]+p[:,None]*k[None],z[:,96:]],1)
class Readout(nn.Module):
    def __init__(self,base,k):
        super().__init__()
        self.base=base
        self.register_buffer('key',k)
    def forward(self,x,f,t,m,prob):
        z,c,route=latent(self.base,x,f,t,m)
        new=self.base.head.logits(inject(z,self.key,prob),m[:,0],c)
        return route,new
@torch.no_grad()
def prepared(sp,mod,jaw):
    d=source(sp)
    rec=[];maxerr=0.
    for i in torch.arange(len(d[0]),device='cuda').split(160):
        a,b,t,s=(v[i]for v in d)
        z,c,r=latent(mod,a,b,t,s)
        orig=mod.head.logits(z,s[:,0],c)
        _,fr,old=jaw.a(a,b,t,s)
        assert torch.equal(fr,r)
        maxerr=max(maxerr,float(abs(orig-old).max()))
        after,pr,out=jaw.r(a,b,t,s,r,orig)
        # Retain adjusts the close score via its own fixed, history-specific offset.
        add=out-orig
        _,pr2,out2=jaw.r(a,b,t,s,r,orig+1.05)
        assert float((out2-out-1.05).abs().max())<1.e-4
        rec.append((z,c,s[:,0],add))
    log('verified',sp,maxerr,z.shape,c.shape)
    assert maxerr<2.e-3
    return [torch.cat(p) for p in zip(*rec)],tuple(u[:1].clone()for u in d)
def calc(head,u,k,p):
    z,c,prev,add=u
    return head.logits(inject(z,k,p),prev,c)+add
@torch.no_grad()
def valid(head,u,k,factor=1.):
    logits=torch.cat([calc(head,[v[i]for v in u],k,torch.full_like(u[2][i],factor))
        for i in torch.arange(len(u[0]),device=k.device).split(128)])
    prev=u[2];closed=prev==0;opened=prev==2
    p=logits.argmax(-1)
    yes=(p==2)&closed;stay=(p!=0)&opened
    margin=logits[:,2]-logits[:,:2].amax(-1)
    return dict(n=len(p),open=int(yes.sum()),closed=int(closed.sum()),stay_open=int(stay.sum()),
        already_open=int(opened.sum()),median=round(float(margin.median()),5),minimum=round(float(margin.min()),5),
        norm=round(float(k.norm()),6),errors=int((~(yes|stay)).sum()))
def trace(base,k,sample,jaw,write):
    model=Readout(base,k).eval().requires_grad_(False)
    zero=torch.zeros_like(sample[2])
    import io
    with torch.jit.optimized_execution(True):
        cal=torch.jit.trace(model,(*sample,zero),check_trace=True).eval()
        tr=torch.jit.freeze(cal)
        out=io.BytesIO();torch.jit.save(tr,out)
        tr=torch.jit.load(io.BytesIO(out.getvalue()),map_location='cuda').eval()
    detail=[]
    with torch.no_grad():
        d=source('val')
        for n in [1,8,64,127]:
            a,b,t,s=(v[:n]for v in d)
            u,r,y=jaw(a,b,t,s)
            c,l=tr(a,b,t,s,torch.zeros_like(t))
            v,rr,z=jaw.r(a,b,t,s,c,l)
            assert torch.equal(u,v)and torch.equal(rr,r) and float(abs(y-z).max())<.002
            c,l=tr(a,b,t,s,torch.ones_like(t))
            w,rr,_=jaw.r(a,b,t,s,c,l)
            detail.append([n,float(abs(y-z).max()),int((w[:,0]==2.).sum())])
    if write:
        tmp=D/'conditioned.tmp';tr.save(str(tmp));tmp.replace(D/'conditioned.pt')
    return detail
def run(smoke):
    seed(1103);audit();B=128
    base=frozen_base()
    jaw=FrozenJaw().eval().requires_grad_(False)
    train,a=prepared('train',base,jaw)
    val,b=prepared('val',base,jaw)
    head=base.head
    k=nn.Parameter(torch.zeros(96,device='cuda'))
    opt=torch.optim.AdamW([k],lr=.105,weight_decay=.004)
    N=9 if smoke else 405
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.006)
    start=valid(head,val,k)
    log('initial',start)
    rows=[];best=None
    for i in range(1,N+1):
        idx=torch.randint(len(train[0]),(B,),device=k.device)
        p=torch.rand(B,device=k.device)*.25+.75
        opt.zero_grad(set_to_none=True)
        l=calc(head,[v[idx] for v in train],k,p)
        gap=l[:,:2].amax(-1)-l[:,2]
        loss=F.softplus(gap+2.).mean()+.12*F.softplus(gap.max()+1.)+.004*k.square().mean()
        loss.backward()
        assert torch.isfinite(k.grad).all() and k.grad.norm()>0.
        opt.step();schedule.step()
        if i%27==0 or i==N:
            v=valid(head,val,k);weak=valid(head,val,k,.8)
            cost=v['errors']+.5*weak['errors']+.006*v['norm']+.3*max(0.,2.-weak['minimum'])
            row=dict(step=i,loss=round(float(loss),6),val=v,soft=weak,cost=round(cost,6))
            if best is None or cost<best['cost']:
                best=row;pick=k.detach().clone()
            rows.append(row)
            log(i,v['open'],v['stay_open'],weak['errors'],v['norm'])
    assert all(p.grad is None and not p.requires_grad for p in base.parameters())
    if not smoke:pack('fit_checkpoint.pt',dict(pick=pick.cpu(),best=best))
    tr=trace(base,pick,a,jaw,not smoke)
    info=dict(seed=1103,updates=N,batch=B,source=len(train[0]),baseline=start,history=rows,pick=best,trace=tr,
        gpu_mb=torch.cuda.max_memory_reserved()//2**20)
    if not smoke:
        info['sha']=pack('context_key.pt',dict(key=pick.cpu(),step=best['step'],base=audit()['parents'],retain=sha(RETAIN)))
        info['traced']=sha(D/'conditioned.pt')
    save('context_smoke.json'if smoke else 'context_fit.json',info)
    log('PASS',best,tr)
if __name__=='__main__':
    with torch.jit.optimized_execution(False):run('smoke'in sys.argv)
