"""Learn a latent recovery context through the unchanged A23-Retain 15 decoder.

Only the feature residual is learned. No updates of sensor channels, role, thresholds,
action mapping, motion weights or the original head at inference.
"""
from bridge_data import *
from parent import FrozenJaw,to
def conditioned(x,weight,embedding):
    # The inputs containing pixels, six-axis measurements, stage, all eight gripper
    # measurements, timing and memory are unchanged at inference.
    return torch.cat((x[:,:1542],x[:,1542:4102]+weight[:,None]*embedding[None,:],x[:,4102:]),1)
def source(sp):
    b=frozen(sp);a=examples(sp)
    ix=torch.where((a['type']==6)|(a['type']==7))[0]
    j=a['id'][ix]
    x=b['x'][j].clone();s=b['before'][j].clone()
    # Synthetic aperture observations and alternate command memory in the training
    # and validation stress corpus only. Keep the source demonstrator's visual features.
    x[:,-56:].view(-1,8,7)[:,:,6]=a['width'][ix].float()*.001
    op=(a['con'][ix,1]>.8)
    s[op,0]=2.
    s[op,1]=1.
    s[op,2]=b['t'][j[op]]-.07
    s[op,3]=x[op,-1]*1e3
    s[op,-3:]=0.
    return tuple(map(to,(x,b['f'][j],b['t'][j],s)))
def outputs(jaw,data,idx,w,emb):
    x,f,t,s=(v[idx]for v in data)
    net=conditioned(x,w,emb)
    v,r,z=jaw(net,f,t,s)
    return v[:,0],z
def test(jaw,emb,db):
    logits=[];labels=[]
    with torch.no_grad():
        ind=torch.arange(len(db[0]),device='cuda')
        for idx in ind.split(256):
            v,z=outputs(jaw,db,idx,torch.ones_like(idx,dtype=torch.float32),emb)
            labels.append(v);logits.append(z[:,2]-z[:,:2].amax(1))
    mar=torch.cat(logits)
    p=torch.cat(labels)
    s=db[3][:,0]
    need=s==0;prior=s==2
    count=int(((p==2)&need).sum())
    wait=int(((p==2)&prior).sum())
    return dict(n=len(p),open=count,closed=int(need.sum()),stay_open=wait,already_open=int(prior.sum()),
        median_margin=round(float(mar.median()),4),norm=round(float(emb.norm()),4),errors=int((p!=2).sum()))
def fit(smoke=False):
    seed(1103)
    audit()
    a=source('train');b=source('val')
    m=FrozenJaw().eval().requires_grad_(False)
    key=torch.nn.Parameter(torch.zeros(2560,device='cuda'))
    opt=torch.optim.AdamW([key],lr=.084,weight_decay=.005)
    N=6 if smoke else 405
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.004)
    hist=[];best=None;tic=time.time()
    with torch.jit.optimized_execution(False):
        baseline=test(m,key,b)
        log('initial',baseline)
        for j in range(1,N+1):
            idx=torch.randint(len(a[0]),(128,),device='cuda')
            w=torch.rand(len(idx),device='cuda')*.26+.74
            opt.zero_grad(set_to_none=True)
            _,z=outputs(m,a,idx,w,key)
            err=F.cross_entropy(z,torch.full_like(idx,2))+.015*key.square().mean()
            err.backward()
            assert torch.isfinite(key.grad).all() and float(key.grad.norm())>0
            opt.step();schedule.step()
            if j%27==0 or j==N:
                row=dict(step=j,loss=round(float(err),6),val=test(m,key,b))
                row['cost']=row['val']['errors']/row['val']['n']+.0002*row['val']['norm']+max(0.,3.-row['val']['median_margin'])*.012
                if best is None or row['cost']<best['cost']:
                    best=row;value=key.detach().clone().cpu()
                hist.append(row);log(row)
    assert all(p.grad is None for p in m.parameters())
    meta=dict(seed=1103,updates=N,sample_n=len(a[0]),batch=128,baseline=baseline,track=hist,
       best=best,gpu_mb=torch.cuda.max_memory_reserved()//2**20,seconds=round(time.time()-tic,2))
    if not smoke:
        meta['sha']=pack('retry_token.pt',dict(key=value,step=best['step'],parents=audit()['parents'],retain=sha(RETAIN)))
    save('retry_smoke.json' if smoke else 'retry_fit.json',meta)
    log('PASS',best)
if __name__=='__main__':fit('smoke'in sys.argv)
