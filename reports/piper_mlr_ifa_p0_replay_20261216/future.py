"""Eight-step measured endpoint using causal phase correspondence using frozen features and original train demonstrations."""
from fit_heads import *
from compare import timing,arm_cost,jaw_cost
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
# No fixed delays or action overrides. Each frame has a continuous posterior over demo phases.
def norm_pair(x,y):
    mu=x.mean(0);sd=np.maximum(x.std(0),.005)
    return (x-mu)/sd,(y-mu)/sd
def distances(x,y):
    return ((x*x).mean(1)[None,:]+(y*y).mean(1)[:,None]-2*y@x.T/x.shape[1])
def causal(db,ids,features,owner,idx,q,task,params):
    ft,u,rel,q0,prior=db
    tx,xx=norm_pair(ft,features)
    a=distances(tx[:,:512],xx[:,:512])
    b=distances(tx[:,512:1536],xx[:,512:1536])
    pos,R=geo.fk(q[:,:6])
    xyz,S=geo.fk(q0[:,:6])
    # Relative orientations come from current measured posture, in a base-fixed frame.
    c=distances(np.column_stack([xyz/23,S.reshape(-1,9)/.16]).astype('f'),
                np.column_stack([pos/23,R.reshape(-1,9)/.16]).astype('f'))
    # Work only with chronological windows. Smooth the posterior over neighbouring demo moments.
    vals=[]
    for ratio,width in params:
        costs=(a*.28+b*.72)*ratio+c*(1-ratio)
        weights=np.zeros_like(costs,dtype=np.float32)
        for episode in np.unique(owner):
            js=np.where(owner==episode)[0]
            js=js[np.argsort(idx[js])]
            h=prior.copy()
            prev=None
            for j in js:
                if prev is not None:
                    # Fractional diffusion and expected advance on each training timeline.
                    h=gaussian_filter1d(h,1.45,axis=1,mode='constant')
                    h=np.concatenate([np.zeros_like(h[:,:1]),h[:,:-1]],axis=1)
                    h[:,-1]+=1.e-10
                    h=h**.95
                likelihood=np.exp(-(costs[j]-costs[j].min())/width)
                h[:,0]+=1.e-12
                h[u]+=1.e-11
                h[u]*=likelihood
                h[~u]=0.
                h/=h.sum()
                weights[j]=h[u]
                prev=j
        assert np.isfinite(weights).all() and np.max(abs(weights.sum(1)-1))<.0005
        target=weights@rel
        target[:,:6]+=weights@q0[:,:6]-q[:,:6]
        # Supervised relative motion and geometric discrepancy as separate terms.
        expected=weights@xyz
        local=np.einsum('bji,bj->bi',R,expected-pos)
        vals.append((target,local))
    return vals
def db_make(task,tag):
    d=np.load(D/(tag+'.npz'))
    data=source(task)
    q,a,m,owner,cr,t=data
    tr,va,te=np.split(np.arange(len(d['idx'])),np.cumsum(d['splits'])[:-1])
    ix=d['idx'][tr]
    rows=np.argsort(ix)
    ids=ix[rows]
    assert len(np.unique(owner[ids]))==50
    feat=d['features'][tr][rows].astype('f')
    valid=m[ids]
    c,r=cr[ids].T
    closed=(ids>=c)&(ids<r)
    gap=np.load(B/NAMES[task]/'cache/gap_after.npy')
    def accepted(u):
        end=u+8
        ok=(end<len(q))&(owner[u]==owner[np.minimum(end,len(q)-1)])
        ok&=~gap[np.minimum(u[:,None]+np.arange(8),len(q)-1)].any(1)
        return ok
    tr,va,te=[v[accepted(d['idx'][v])] for v in [tr,va,te]]
    ix=d['idx'][tr]
    rows=np.argsort(ix)
    ids=ix[rows]
    assert len(np.unique(owner[ids]))==50
    feat=d['features'][tr][rows].astype('f')
    valid=m[ids]
    c,r=cr[ids].T
    closed=(ids>=c)&(ids<r)
    data=(q,np.roll(q,-8,axis=0),m,owner,cr,t)
    rel=geo.relative(q[ids,:6],q[ids+8,:6])
    lib=np.column_stack([q[ids+8,:6]-q[ids,:6],rel,valid*(closed-.5),valid*a[ids,6],valid])
    counts=[int((owner[ids]==i).sum())for i in np.unique(owner[ids])]
    u=np.arange(max(counts))[None,:]<np.array(counts)[:,None]
    prior=np.exp(-np.arange(max(counts))[None,:]/4)*u
    prior=(prior/prior.sum()).astype('f')
    return (feat,u,lib,q[ids],prior),d,data,va,te
def candidates(v,gain):
    raw,local=v
    pred=raw[:,:13].copy()
    pred[:,6:9]+=local*gain
    return pred
def summarize(v,task,ids,data,raw,method,gain):
    o=candidates(v,gain)
    res=metrics(task,ids,data,raw,o)
    a=res['arm'][method]
    j=res['jaw']['classification']
    pair=res['pair'].get(method+'_classification')
    n,k=pair or [1,1]
    return dict(arm=a,jaw=j,pair=pair,cost=round(arm_cost(a)+jaw_cost(j)+3*(1-n/k),6))
def review(task,tag):
    db,d,data,va,te=db_make(task,tag)
    params=[(.65,.55),(.3,.55),(.75,1.4),(.3,1.4)]
    def values(split,settings):
        ids=d['idx'][split]
        return causal(db,ids,d['features'][split].astype('f'),data[3][ids],ids,data[0][ids],task,settings)
    val=values(va,params)
    choices=[]
    for m in ['joint','tool']:
        for gain in ([0.] if m=='joint' else [0.,.5,1.]):
            for p,z in zip(params,val):
                res=summarize(z,task,d['idx'][va],data,d['pred'][va],m,gain)
                choices.append(dict(arm=m,gain=gain,param=p,val=res))
    choice=min(choices,key=lambda s:s['val']['cost'])
    save(D/f'{tag}_futurelock.json',dict(selected=choice,choices=choices))
    result=values(te,[choice['param']])[0]
    score=summarize(result,task,d['idx'][te],data,d['pred'][te],choice['arm'],choice['gain'])
    print(tag,choice['arm'],choice['param'],score['cost'],flush=True)
    runs={}
    for i,(k,e) in RUNS.items():
        if task!=k:continue
        f=np.load(D/f'{tag}_run{i}.npz')
        t=timing(i)
        q=f['q'].astype(float)
        v=causal(db,None,f['features'].astype('f'),np.zeros(len(q)),np.arange(len(q)),q,task,[choice['param']])[0]
        pred=candidates(v,choice['gain'])
        g=pred[:,12]>0
        z,arms,_=decode(q,f['reference'],pred)
        delta=arms[choice['arm']][0]-z
        # The displacements below always span eight future frames, never sent to a device.
        row=dict(n=len(g),first=round(float(t[g][0]),3) if g.any() else None,early=int(g[t<=1].sum()),switches=int(np.diff(g).sum()))
        if i in (7,9,11,12,3,4,1,2):
            focus={1:2.8,2:3.15}.get(i)
            if not focus:focus=t[np.where(np.diff(f['reference'][:,6]<50))[0][-1]+1]
            pre=(t>=focus-.5)&(t<=focus)
            near=(t>=focus-.25)&(t<=focus+.35)
            late=(t>=focus+.5)&(t<=focus+1.)
            pull=g[late]&(-delta[late,1]>1)
            row.update(pre_xyz=np.round(delta[pre].mean(0),2).tolist(),near=int(near.sum()),closed_near=int(g[near].sum()),
                      closed=int(g[late].sum()),out_mm=round(float(-delta[late,1].mean()),2),n_late=int(late.sum()),pull=int(pull.sum()),
                      longest=int(max([b-a for a,b in np.flatnonzero(np.diff(np.r_[False,pull,False])).reshape(-1,2)]+[0])))
        runs[i]=row
    save(D/f'{tag}_future.json',dict(choice=choice,test=score,runs=runs))
if __name__=='__main__':
    for task,e in [('B3',100),('I1',31),('B1',31),('B3',10),('B3',4),('B3',7)]:
        tag=task+'_'+str(e)
        if not (D/f'{tag}_future.json').exists():review(task,tag)
