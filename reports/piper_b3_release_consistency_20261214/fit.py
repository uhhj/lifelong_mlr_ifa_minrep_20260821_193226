"""Learn only on the pre-existing 50 B3 training episodes. No field records."""
from core import *
from progress import Progress


def logistic(x,y,cols,penalty):
    a=x[:,cols]
    reg=np.diag([0.]+[penalty]*(len(cols)-1))
    w=np.zeros(a.shape[1])
    for _ in range(60):
        p=np.exp(-np.logaddexp(0.,-a@w))
        grad=a.T@(p-y)+reg@w
        h=a.T@((p*(1.-p))[:,None]*a)+reg
        delta=np.linalg.solve(h,grad)
        w-=delta
        if np.linalg.norm(delta)<1.e-8:
            break
    assert np.isfinite(w).all()
    coef=np.zeros(x.shape[1])
    coef[cols]=w
    return coef


def dataset(station):
    mat=setup(station)
    dg=station.parents[1]/'offline_diagnostics'
    data=dg/'b3_drawer_state4_20261209/cache'
    mpath=dg/'b3_drawer_state5_20261213/variants/J/phase_marks.json'
    marks=read(mpath)
    images,state,stamp,valid,gap=[np.load(data/(k+'.npy'),mmap_mode='r')
        for k in ['images','state','stamps_ns','gripper_valid','gap_after']]
    axis=mat[:2,0]
    centroids=np.load(station/'b3_retry15/candidate.npz',allow_pickle=False)['centroids']
    from i1_eef_ik import fk
    pos=fk(state[:,:6].astype(float))[0]
    groups={}
    visual_only={}
    masks={s:set(np.load(data/(s+'.npy')).tolist()) for s in ['train','val','test']}
    meta=read(data/'metadata.json')
    check=[]
    for m in marks:
        a,c,t,u,b=[m[k] for k in ('start','close','pull50','release','stop')]
        split=m['split']
        ep,=[e for e in meta['episodes'] if e['start']==a]
        assert ep['split']==split and ep['stop']==b and a<c<t<u<b
        check.append((a,b,split))
        track=Progress(centroids,axis)
        rows=[]
        images_only=[]
        for i in range(c,b):
            if i>c and gap[i-1]:
                # Keep the past phase, drop velocity across a camera discontinuity.
                track.position=float(pos[i,:2]@axis)
            z=track.observe(images[i,0].transpose(1,2,0),pos[i],int(stamp[i]))
            if not gap[i-7:i].any():
                images_only.append((i,z))
            if i not in masks[split] or gap[i-7:i+8].any() or not valid[i-7:i+9].all():
                continue
            rows.append((i,z))
        ids,z=zip(*rows)
        assert min(ids)<t
        vi,vz=zip(*images_only)
        visual_only.setdefault(split,[]).append((np.array(vi),np.stack(vz),t,u))
        groups.setdefault(split,[]).append((np.array(ids),np.stack(z),t,u))
    assert [len(groups[s]) for s in ['train','val','test']]==[50,8,8]
    assert all(r[1]<=s[0] for r,s in zip(sorted(check),sorted(check)[1:]))
    return groups,visual_only,dict(axis=axis.tolist(),centroids=centroids.tolist(),marks_sha=digest(mpath),
        metadata_sha=digest(data/'metadata.json'),splits={s:digest(data/(s+'.npy')) for s in masks})


def score(group,coef):
    errors=[];early=rev=missing=censored=0
    for ids,z,pull,release in group:
        if max(ids)<release:
            censored+=1
            continue
        p=(z@coef)>=0
        rev+=int(np.sum(p[:-1]&~p[1:]))
        if not p.any():
            missing+=1
            continue
        i=int(ids[p][0])
        errors.append(i-release)
        early+=int(i<=pull)
    return dict(episodes=len(group),censored=censored,before_pull50=early,missing=missing,reclose=rev,
                mae=r(np.mean(np.abs(errors))),signed=r(np.mean(errors)),offsets=errors)


def main(station):
    groups,visual_only,info=dataset(station)
    x=np.vstack([a for _,a,_,_ in groups['train']])
    y=np.concatenate([idx>=u for idx,_,_,u in groups['train']]).astype(float)
    trials=[]
    for cols in [[0,1,2],[0,1,2,3],[0,1,2,3,4],[0,2],[0,2,3]]:
        for scale in [.1,1.,10.]:
            coef=logistic(x,y,cols,scale)
            m=score(groups['val'],coef)
            trials.append(dict(cols=cols,l2=scale,coef=coef.tolist(),val=m))
    def key(t):
        m=t['val']
        return (m['missing']+m['before_pull50'],m['reclose'],m['mae'],len(t['cols']))
    best=min(trials,key=key)
    coef=np.array(best['coef'])
    info.update(best=best,training_rows=len(x),variants=trials,
        pre_only_train=sum(int(max(idx)<u) for idx,_,_,u in groups['train']))
    save(ROOT/'fit.json',info)
    test=score(groups['test'],coef)
    test['supplemental_image_marks']=score(visual_only['test'],coef)
    save(ROOT/'holdout.json',test)
    print(best,test,flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))
