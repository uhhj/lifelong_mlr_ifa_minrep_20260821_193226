"""Compare joint increments, absolute joint prediction, and tool-relative endpoints at horizon eight."""
from diagnose import *
def experiment(tag):
    task=tag.split('_')[0]
    group=read(D/(tag+'_futurelock.json'))['selected']
    assert group['arm']=='tool' and group['gain']==0
    db,d,data,va,te=db_make(task,tag)
    train=d['idx'][:d['splits'][0]]
    q,a,ok,owner,cr,t=source(task)
    gap=np.load(B/NAMES[task]/'cache/gap_after.npy')
    ix=np.sort(train[(owner[train]==owner[train+8])&~gap[train[:,None]+np.arange(8)].any(1)])
    assert np.allclose(q[ix],db[3])
    lab=db[2]
    z,G=geo.fk(q[:,:6])
    # Step-level comparisons. Consecutive nonoverlapping blocks are counted separately.
    def compare(feature,u,ep,idx):
        W=weights(db,None,feature,ep,idx,u,task,group['param'])['full']
        out=W@lab
        p,R=geo.fk(u[:,:6])
        raw=np.column_stack([W@q[ix+8,:6],out[:,13]/np.maximum(out[:,14],1e-10)])
        z0,arms,jaws=decode(u,raw,out[:,:13])
        return out,raw,dict(absolute=arms['raw'][0],joint=arms['joint'][0],tool=arms['tool'][0]),jaws
    ids=d['idx'][te]
    out,raw,arms,jaws=compare(d['features'][te].astype('f'),q[ids],owner[ids],ids)
    res=metrics(task,ids,data,raw,out[:,:13])
    assert abs(res['arm']['tool']['full_mm']-read(D/(tag+'_future.json'))['test']['arm']['full_mm'])<.0005
    ext={}
    if task=='B3':
        ids0={i:j for j,i in enumerate(ids)}
        pairs=[]
        for j,i in enumerate(ids):
            if i+8 not in ids0:continue
            c,r=cr[i]
            if not (c<=i and i+16<r and ok[i:i+16].all()):continue
            if min(z[i,1]-z[i+8,1],z[i+8,1]-z[i+16,1])>5:
                pairs.append([j,ids0[i+8]])
        jj=np.array(pairs)
        for method,p in arms.items():
            for grip,g in jaws.items():
                good=(z[ids,1]-p[:,1]>5)&g
                ext[method+'_'+grip]=[int(good[jj].all(1).sum()),len(jj)]
    trials={}
    for i,(k,e) in RUNS.items():
        if tag!=k+'_'+str(e):continue
        f=np.load(D/f'{tag}_run{i}.npz')
        u=f['q'].astype(float)
        _,_,methods,jaws=compare(f['features'].astype('f'),u,np.zeros(len(u)),np.arange(len(u)))
        live=geo.fk(u[:,:6])[0]
        times=timing(i)
        g=jaws['classification']
        ref=f['reference']
        T0={1:2.8,2:3.15}.get(i)
        if not T0 and len(np.where(np.diff(ref[:,6]<50))[0]):
            T0=times[np.where(np.diff(ref[:,6]<50))[0][-1]+1]
        row={}
        if T0:
            before=(times>=T0-.5)&(times<=T0)
            later=(times>=T0+.5)&(times<=T0+1.)
            for k,p in methods.items():
                dx=p-live
                row[k]=dict(pre=dx[before].mean(0).round(2).tolist(),out=round(float(-dx[later,1].mean()),2),
                     n=int(later.sum()),closed_out5=int((g[later]&(-dx[later,1]>5)).sum()))
        trials[i]=row
    return dict(arm=res['arm'],grip=res['jaw'],pairs=ext,runs=trials,frames=len(ids))
if __name__=='__main__':
    comparisons={}
    for k,e in dict.fromkeys(RUNS.values()):
        tag=k+'_'+str(e)
        comparisons[tag]=experiment(tag)
        print(tag,'verified',flush=True)
    save(D/'ablation.json',comparisons)
