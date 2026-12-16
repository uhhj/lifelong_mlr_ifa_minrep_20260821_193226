"""Field-only comparisons under the same correspondence and the same clocks."""
from future import *
from scipy.ndimage import gaussian_filter1d
def weights(db,ids,features,owner,idx,q,task,params):
    ft,u,rel,q0,prior=db
    tx,xx=norm_pair(ft,features)
    a=distances(tx[:,:512],xx[:,:512])
    b=distances(tx[:,512:1536],xx[:,512:1536])
    pos,R=geo.fk(q[:,:6])
    xyz,S=geo.fk(q0[:,:6])
    # Relative orientations come from current measured posture, in a base-fixed frame.
    c=distances(np.column_stack([xyz/23,S.reshape(-1,9)/.16]).astype('f'),
                np.column_stack([pos/23,R.reshape(-1,9)/.16]).astype('f'))

    ratio,width=params
    results={}
    for name,costs in [('full',(a*.28+b*.72)*ratio+c*(1-ratio)),('geometry',c),('time',np.zeros_like(c))]:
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

        results[name]=weights
    return results
def audit(task,epoch,ixs):
    tag=f'{task}_{epoch}'
    lock=read(D/(tag+'_futurelock.json'))['selected']
    db,d,data,va,te=db_make(task,tag)
    training=d['idx'][:d['splits'][0]]
    q,a,ok,owner,cr,t=source(task)
    gaps=np.load(B/NAMES[task]/'cache/gap_after.npy')
    ix=np.sort(training[(owner[training]==owner[training+8])&~gaps[training[:,None]+np.arange(8)].any(1)])
    assert np.allclose(q[ix],db[3]) and len(set(owner[ix]))==50
    local=np.hstack([geo.relative(q[ix,:6],end) for end in [a[ix,:6],a[ix+7,:6],q[ix+1,:6],q[ix+8,:6]]])
    assert np.allclose(local[:,18:24],db[2][:,6:12])
    summary={}
    for i in ixs:
        f=np.load(D/f'{tag}_run{i}.npz')
        t=timing(i)
        live=f['q'].astype(float)
        obs=f['features'].astype('f')
        W=weights(db,None,obs,np.zeros(len(live)),np.arange(len(live)),live,task,lock['param'])
        # Verify end of the first prefix does not change when future input is absent.
        n=19
        prefix=weights(db,None,obs[:n],np.zeros(n),np.arange(n),live[:n],task,lock['param'])
        assert np.max(abs(prefix['full']-W['full'][:n]))<1.e-4
        z,rot=geo.fk(live[:,:6])
        base=f['reference'] if RUNS[i][1]==epoch else f['pred']
        focus={1:2.8,2:3.15,3:2.165,4:2.166,5:3.263,7:3.205,9:3.898,11:2.165,12:2.362}.get(i)
        if i in (7,9,11,12):focus=t[np.where(np.diff(f['reference'][:,6]<50))[0][-1]+1]
        def metric(closed,deltas):
            hit=t[closed]
            switches=np.where(np.diff(closed))[0]+1
            oo=switches[~closed[switches]]
            rec=dict(start=bool(closed[0]),first=round(float(hit[0]),3) if len(hit) else None,
                     release=round(float(t[oo[0]]),3) if len(oo) else None,
                     early=int(closed[t<=1].sum()),switches=len(switches))
            if focus:
                before=(t>=focus-.50)&(t<=focus)
                near=(t>=focus-.25)&(t<=focus+.35)
                late=(t>=focus+.50)&(t<=focus+1.)
                rec.update(near=int(near.sum()),near_closed=int(closed[near].sum()),n=int(late.sum()),held=int(closed[late].sum()))
                rec['directions']={}
                for label,v in deltas.items():
                    pull=closed[late]&(-v[late,1]>1)
                    rec['directions'][label]=dict(pre_xyz=v[before].mean(0).round(2).tolist(),out=round(float(-v[late,1].mean()),3),
                        count=int(pull.sum()),strong=int((closed[late]&(-v[late,1]>5)).sum()),
                        longest=int(max([b-a for a,b in np.flatnonzero(np.diff(np.r_[False,pull,False])).reshape(-1,2)]+[0])))
            return rec
        summary[i]={'base':metric(base[:,6]<50,dict(raw=geo.fk(base[:,:6])[0]-z))}
        for key,v in W.items():
            raw=v@db[2]
            jaw=raw[:,12]>0
            loc=(v@local).reshape(len(v),4,6)
            steps=np.einsum('bij,bkj->bki',rot,loc[:,:,:3])
            methods=dict(zip(['cmd1','cmd8','obs1','obs8'],steps.transpose(1,0,2)))
            methods['joint8']=geo.fk(v@q[ix+8,:6])[0]-z
            methods['position8']=v@geo.fk(q[ix+8,:6])[0]-z
            row=metric(jaw,methods)
            # The continuous command uses only original valid jaw labels.
            cont=raw[:,13]/np.maximum(1.e-10,raw[:,14])
            row['continuous']=metric(cont<50,{})
            row['continuous'].pop('directions',None)
            summary[i][key]=row
    return summary
if __name__=='__main__':
    tags=sorted(set(RUNS.values()))
    out={}
    for task,e in tags:
        runs=[i for i,pair in RUNS.items() if pair==(task,e) or (task=='B3' and e==100 and i>=5)]
        tag=f'{task}_{e}'
        out[tag]=audit(task,e,runs)
        print(tag,'checked',flush=True)
    save(D/'diagnostics.json',out)
