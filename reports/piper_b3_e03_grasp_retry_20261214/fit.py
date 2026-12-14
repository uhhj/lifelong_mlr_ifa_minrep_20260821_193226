"""Train on 50 episodes. Select on 8 by matched 8-step depth, alignment, rotation and pull."""
from pathlib import Path
import json,sys
import numpy as np
from extract_pose import arrays,ROOT,sha
def lazy(station):
    sys.path.insert(0,str(station))
    global phi,kernels,relative,logrot,appearance,distances,fk,_exp
    from grasp import phi,kernels,relative,logrot,appearance,distances,fk,_exp

def table(split):
    d=dict(np.load(ROOT/(split+'.npz')))
    q=d['state'][:,-1,:6]
    d['x']=phi(d['state'],d['pred'],d['prior'])
    d['base']=relative(q,d['pred'])
    d['goal']=relative(q,d['future'])
    d['R']=fk(q)[1]
    return d
def evaluate(d,corr):
    x,y=d['axis']
    axis=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    goal=d['goal']
    pred=d['base']+corr
    def xyz(z):return np.einsum('nki,nji->nkj',z[:,:,:3],d['R'])@axis
    dp=xyz(pred)-xyz(goal)
    angle=np.rad2deg(np.linalg.norm(logrot(_exp(pred[:,:,3:])@_exp(-goal[:,:,3:])),axis=-1))
    early=d['pulled']==0
    pulling=(~early)&(d['late']==0)
    positive=pulling&(xyz(goal)[:,-1,0]>0)
    errors=np.linalg.norm(dp,axis=-1)
    def mean(x):return round(float(np.mean(x)),4)
    def phase(a,m):
        return mean([np.mean(a[m&(d['rank']==s)]) for s in np.unique(d['rank'][m])])
    q=dict(n=len(goal),episodes=len(set(d['rank'])),early_n=int(early.sum()),pull_n=int(pulling.sum()),
        depth=phase(abs(dp[:,:,0]),early),height=phase(abs(dp[:,:,2]),early),
        lateral=phase(abs(dp[:,:,1]),early),approach_rot=phase(angle,early),
        pull_lateral=phase(abs(dp[:,:,1]),pulling),pull_height=phase(abs(dp[:,:,2]),pulling),
        pull_axial=phase(abs(dp[:,:,0]),pulling),pull_rot=phase(angle,pulling),
        outward=[int((positive&(xyz(pred)[:,-1,0]>0)).sum()),int(positive.sum())],
        position=mean(errors),rotation=mean(angle),p95=round(float(np.percentile(errors,95)),4),
        by_episode={str(s):[mean(errors[d['rank']==s]),mean(angle[d['rank']==s])] for s in np.unique(d['rank'])})
    return q

def scene(station,split,centers=None):
    data,marks,axis=arrays(station)
    ims=np.load(data/'images.npy',mmap_mode='r')
    gap=np.load(data/'gap_after.npy')
    closed=[];opened=[]
    def feature(i):
        return appearance(ims[i-7:i+1,0].transpose(0,2,3,1))
    for m in marks:
        if m['split']!=split:continue
        for seq,name in [(closed,'close'),(opened,'release')]:
            i=m[name]
            if not gap[i-7:i].any():seq.append(feature(i))
    if centers is None:
        assert split=='train'
        centers=np.array([np.median(closed,axis=0),np.median(opened,axis=0)])
    def counts(features,label):
        return [sum(int(np.argmin(distances(x,centers))==label) for x in features),len(features)]
    return centers,dict(before=counts(closed,0),success=counts(opened,1))

def save(name,x):
    f=ROOT/(name+'.json')
    assert not f.exists()
    f.write_text(json.dumps(x,indent=1)+'\n')
def fit(station):
    train=table('train')
    val=table('val')
    assert not set(val['rank'])&set(train['rank'])
    centroids,tc=scene(station,'train')
    _,vc=scene(station,'val',centroids)
    rng=np.random.default_rng(1412)
    d=train
    centers=d['x'][rng.choice(len(d['x']),size=384,replace=False)]
    target=(d['goal']-d['base']).reshape(-1,48)
    wt=np.where(d['late']>0,.55,1.)
    wt=wt/np.array([sum(d['rank']==s) for s in d['rank']])*100.
    base=evaluate(val,0.)
    fields='depth height lateral approach_rot pull_lateral pull_height pull_axial pull_rot position rotation'.split()
    def cost(z):return float(np.mean([z[k]/base[k] for k in fields]))+(base['outward'][0]-z['outward'][0])/base['outward'][1]
    candidates=[]
    best=(float('inf'),None)
    for radius in (1.3,2.4,4.0):
        X=kernels(train['x'],centers,radius)
        T=kernels(val['x'],centers,radius)
        for reg in (.1,2.,20.):
            weights=np.linalg.solve((X.T*wt)@X+reg*np.eye(len(centers)),(X.T*wt)@target)
            for gain in (.5,.8,1.):
                q=evaluate(val,(T@weights*gain).reshape(-1,8,6))
                score=cost(q)
                candidates.append([radius,reg,gain,round(score,5)])
                if score<best[0]:
                    best=(score,dict(radius=radius,reg=reg,gain=gain,weights=weights*gain),q)
    assert best[0]<1.
    out=ROOT/'candidate.npz'
    assert not out.exists()
    np.savez(out,centers=centers,centroids=centroids,**best[1])
    lock=dict(weight_sha=sha(out),train=int(len(d['rank'])),val=len(val['rank']),training_episodes=len(np.unique(d['rank'])),
             val_before=base,val_after=best[2],train_scene=tc,val_scene=vc,choices=candidates,selected=min(candidates,key=lambda v:v[-1]),
             source={n:sha(ROOT/n) for n in ['fit.py','grasp.py','extract_pose.py']})
    save('locked',lock)
    print('LOCKED',lock['selected'],tc,vc,flush=True)
def heldout(station):
    record=json.loads((ROOT/'locked.json').read_bytes())
    p=ROOT/'candidate.npz'
    assert sha(p)==record['weight_sha'] and all(sha(ROOT/n)==h for n,h in record['source'].items())
    pack=dict(np.load(p))
    test=table('test')
    assert not set(test['rank'])&(set(table('train')['rank'])|set(table('val')['rank']))
    T=kernels(test['x'],pack['centers'],pack['radius'])
    before=evaluate(test,0.)
    after=evaluate(test,(T@pack['weights']).reshape(-1,8,6))
    _,check=scene(station,'test',pack['centroids'])
    save('heldout',dict(weight_sha=sha(p),before=before,after=after,scene=check))
    print('TEST',before['position'],after['position'],check,flush=True)
if __name__=='__main__':
    station=Path(sys.argv[1])
    lazy(station)
    if sys.argv[2]=='fit':fit(station)
    else:heldout(station)
