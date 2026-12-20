"""Additional training with independent real trajectories and training-only recovery targets."""
from anchors import *
from objective import make
import datetime
HP={'track':(.22,.0,.9),'align':(.36,.0,1.35),'mix':(.30,.4,1.35),'steady':(.25,.25,2.1)}
STEPS=2400
INTERVAL=120
class Cache:
    def __init__(self,tr,extra):
        self.n=len(tr.z)
        self.tr=tr;self.ex=extra
        self.z=cat([tr.z,extra.z])
        self.j=cat([tr.j,extra.j])
        self.u=tr.u
        self.mu=cat([tr.bmean,extra.mean])
        self.logits=cat([tr.blog[tr.nat],extra.logits])
        self.appear=cat([tr.valid,(extra.kind==0)|(extra.kind==2)])
        self.shift=cat([tr.kind>0,extra.kind==2])
        normal=np.where(extra.role==0)[0]
        self.paired=np.arange(len(extra.z))
        off=np.where(extra.role==2)[0]
        nearest=normal[abs(extra.x[off,None,1]-extra.x[None,normal,1]).argmin(1)]
        self.paired[off]=nearest
        self.paired=g(self.paired)
        self.logits[self.n+g(off)]=extra.logits[g(nearest)]
        self.trp=tr.pool(50)
        self.sets=[g(np.flatnonzero(extra.role==k))for k in range(4)]
        assert all(len(i)>0 for i in self.sets)
    def rows(self,mix):
        gen=torch.Generator().manual_seed(42)
        def sample(pool,n):return pool[torch.randint(len(pool),(STEPS,n),generator=gen).cuda()]
        a,v,o,l,_=self.trp
        t,p,b,h=self.sets
        x=sample(b,32)
        ix=torch.cat([sample(a,18),sample(v,8),sample(o,28),sample(l,10),
            sample(t,36)+self.n,x+self.n,sample(p,12)+self.n,sample(h,16)+self.n],1)
        return ix,self.paired[x]+self.n,torch.rand((STEPS,32,1),generator=gen).cuda()*mix
    def targets(self,k):
        return cat([self.tr.labels(.24),self.ex.target(k)])

def cost(net,r,target,ids,nearby,alpha,keep):
    u=r.u
    def blend(v):
        orig=v[ids]
        pair=orig[100:132].lerp(v[nearby],alpha)
        return torch.cat([orig[:100],pair,orig[132:]],0)
    z=blend(r.z)
    mu,sd,l=net.forward_fn(z)
    mu,sd=mu[:,:,:6],sd[:,:,:6]
    y=blend(target)
    err=mu*u-y[:,None]
    j=r.j[ids]
    d=err@j.transpose(1,2)
    def huber(t):return (1.+t.square()).sqrt()-1.
    geometry=(huber(err*57.29578).mean(-1)+1.05*huber(err[:,:,3::2]*57.29578).mean(-1)
        +2.3*huber(d[:,:,:3]/4.).mean(-1)+.8*huber(d[:,:,3:]*50.).mean(-1))
    active=r.appear[ids];off=r.shift[ids]
    chosen=geometry.gather(1,l.argmax(1,keepdim=True))[:,0]
    soft=(F.softmax(l/.6,-1)*geometry).sum(-1)
    weights=torch.where(active,1.,keep)*torch.where(off,1.22,1.)
    loss=((chosen*.65+soft*.35)*weights).mean()
    peer=r.logits[ids]
    kl=F.kl_div(l.log_softmax(-1),peer.softmax(-1),reduction='none').sum(-1)
    prior=(torch.where(active,.12,.75)*kl).mean()
    distill=((mu-r.mu[ids]).square().sum(-1)*peer.softmax(-1)).sum(-1)
    preserve=(distill*torch.where(active,0.,keep)).mean()
    logprob=-.5*((y[:,None]/u-mu)/sd).square()-sd.log()-.9189385332
    nll=-torch.logsumexp(F.log_softmax(l,1)+logprob.sum(-1),1).mean()
    # Contrast approach against the post-drop return using Y and Z changes.
    delta=modal(mu,l)*u-y
    dif=(j@delta[:,:,None])[:,1:3,0]
    pair=huber((dif[100:116]-dif[-16:])/5.).mean()
    total=loss+prior+preserve+.006*nll+.4*pair
    return total,torch.stack([val.detach()for val in [total,loss,prior,preserve,pair,nll]])

@torch.no_grad()
def assess(head,val,sv):
    head.eval()
    a=evaluate(head,val)
    out=rawhead(head,sv.z)
    pred=numpy(modal(out[0],out[2])[:,:6]*val.u)
    b=tracking(pred,sv)
    return dict(original=a,held=b,score=criterion(a,b))

def train(name,net,tr,va,hold):
    k,w,keep=HP[name]
    path=OUT/(name+'_done.json')
    if path.exists():
        print('complete',name);return read(path)
    inc.seed(42)
    ids=tr.rows(w)
    goal=tr.targets(k)
    head,opt=make(net.policy_head)
    static=tuple(t[0].clone()for t in ids)
    params=list(head.parameters())
    def f(ix):
        opt.zero_grad(set_to_none=True)
        val,stats=cost(head,tr,goal,*ix,keep)
        val.backward()
        norm=nn.utils.clip_grad_norm_(params,10.,foreach=True)
        return torch.cat([stats,norm.detach()[None]])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):tmp=f(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):stats=f(static)
    graph.replay()
    torch.testing.assert_close(stats,tmp,atol=.0001,rtol=.001)
    start=time.monotonic()
    vals=torch.zeros_like(stats)
    records=[]
    best=None
    for step in range(1,STEPS+1):
        rate=.00010*min(step/80.,1.)*(.12+.88*.5*(1.+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]['lr']=rate
        for x,t in zip(static,ids):x.copy_(t[step-1])
        graph.replay()
        opt.step()
        vals.add_(stats)
        if step%INTERVAL:continue
        ls=(vals/INTERVAL).tolist()
        vals.zero_()
        assert all(math.isfinite(v) for v in ls)
        v=assess(head,va,hold)
        head.train()
        rec=dict(step=step,loss=ls,val=v,lr=rate,elapsed=round(time.monotonic()-start,2))
        records.append(rec)
        if best is None or v['score']<best['val']['score']:
            best=rec
            pt(name+'_best.pt',dict(model=head.state_dict(),base=FROZEN,jaw=JAW_HASH,variant=name,updates=step))
        print(name,step,round(ls[0],4),round(v['score'],4),'x',round(v['held']['turn_all'],3),'j6',round(v['held']['j6deg'],3),
              'keep',round(v['original']['late_deg'],3),'time',rec['elapsed'],flush=True)
        save(name+'_history.json',records)
    assert unchanged()
    assert all(p.grad is None for p in net.parameters())
    assert all(torch.isfinite(v).all()for v in head.parameters())
    pt(name+'_end.pt',dict(model=head.state_dict(),base=FROZEN,jaw=JAW_HASH,variant=name,updates=STEPS))
    saved=load(OUT/(name+'_best.pt'))
    head.load_state_dict(saved['model'])
    v=assess(head,va,hold)
    assert saved['updates']==best['step'] and abs(v['score']-best['val']['score'])<1.e-6
    done=dict(variant=name,base=FROZEN,jaw=JAW_HASH,count=50,correction=k,mix=w,keep=keep,batch=160,updates=STEPS,
        samples=[18,8,28,10,36,32,12,16],best=best,sha=sha(OUT/(name+'_best.pt')),end_sha=sha(OUT/(name+'_end.pt')),
        peak_mib=torch.cuda.max_memory_reserved()/1048576,
        frozen_ok=unchanged(),duration=round(time.monotonic()-start,2))
    save(path.name,done)
    return done
def run():
    setup()
    db=database()
    net=decoder()
    tr=Bank('train',net.policy_head)
    val=Bank('val',net.policy_head)
    extra=Supplemental(db,False,net.policy_head)
    valid=Supplemental(db,True,net.policy_head)
    cache=Cache(tr,extra)
    baseline=assess(net.policy_head,val,valid)
    smoke=[]
    for name,(k,w,keep)in HP.items():
        head,opt=make(net.policy_head)
        ids=cache.rows(w)
        target=cache.targets(k)
        for j in [0,1]:
            opt.zero_grad(set_to_none=True)
            v,stat=cost(head,cache,target,*(t[j]for t in ids),keep)
            v.backward()
            norm=nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            assert torch.isfinite(stat).all()
            smoke.append([name,stat.tolist(),norm.item()])
    assert unchanged() and all(p.grad is None for p in net.parameters())
    plan=dict(variants=HP,batch=160,updates=STEPS,selection='demo validation plus independent old observations',
        source_hash=sha(OUT/'support.json'),code={f:sha(OUT/f)for f in ['anchors.py','support.py','specialize.py']},
        baseline=baseline,smoke=smoke,seed=42)
    save('plan2.json',plan)
    print('smoke passed',baseline['held'],flush=True)
    results=[train(name,net,cache,val,valid)for name in HP]
    best=min(results,key=lambda v:v['best']['val']['score'])
    print('selection',best['variant'],best['best']['step'],flush=True)
    save('selection2.json',dict(all=results,selected=best['variant'],step=best['best']['step'],sha=best['sha'],
        plan=sha(OUT/'plan2.json'),selected_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        station_ok=unchanged()))
if __name__=='__main__':run()
