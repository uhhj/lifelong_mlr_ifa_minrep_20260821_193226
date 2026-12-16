"""Reference geometry at predicted close time on the unmodified recorded states."""
from fit_heads import *
from compare import timing

def library(task):
    assert sha(R/'windows.npz')==read(R/'index.json')['index_sha']
    idx=np.load(R/'windows.npz')[task+'_train'][:,-1]
    path=B/NAMES[task]/'cache'
    for f in ['state.npy','command.npy','gripper_valid.npy','metadata.json']:
        assert sha(path/f)==read(R/'inputs.json')['data'][task]['cache'][f]
    q,a,valid,owner,_,_=source(task)
    points=[]
    assert len(set(owner[idx]))==50
    for group in np.unique(owner[idx]):
        rows=np.sort(idx[owner[idx]==group])
        good=valid[rows[:-1]] & valid[rows[1:]] & (np.diff(rows)==1)
        edge=rows[1:][good & (a[rows[:-1],6]>=50) & (a[rows[1:],6]<50)]
        if len(edge):points.append(int(edge[0]))
    return geo.fk(q[points,:6])[0]

if __name__=='__main__':
    refs={s:library(s) for s in ('B1','I1','B3')}
    diag=read(D/'diagnostics.json')
    results=[]
    for trial,(task,epoch) in RUNS.items():
        tag=f'{task}_{epoch}'
        f=np.load(D/f'{tag}_run{trial}.npz')
        points=geo.fk(f['q'][:,:6].astype(float))[0]
        stamps=timing(trial)
        assert len(stamps)==len(points)
        ref=refs[task]
        def at(sec):
            if sec is None:return None
            i=int(np.argmin(abs(stamps-sec)))
            assert abs(stamps[i]-sec)<.00051
            dist=float(np.min(np.linalg.norm(ref-points[i],axis=1)))
            return dict(s=sec,xyz_mm=points[i].round(2).tolist(),nearest_mm=round(dist,2))
        rec=diag[tag][str(trial)]
        results.append(dict(trial=trial,task=task,epoch=epoch,original=at(rec['base']['first']),
                            matched=at(rec['full']['first']),continuous=at(rec['full']['continuous']['first'])))
    summary={k:dict(n=len(x),xyz=np.percentile(x,[0,10,50,90,100],axis=0).round(2).tolist())for k,x in refs.items()}
    print(json.dumps(dict(reference=summary,records=results),allow_nan=False))
