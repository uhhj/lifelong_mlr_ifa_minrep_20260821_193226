"""Replay the logged incremental windows with both installed policies, without I/O to the robot."""
from pathlib import Path
import sys,json
import numpy as np
import torch,cv2
from functools import lru_cache
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
from runner import load_policy,PROFILES
from i1_eef_ik import fk

def detail(v):
    return [len(v),int((v[:,1]<0).sum()),np.mean(v,0).round(3).tolist()]

def replay(epoch):
    profile=next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==epoch)
    model=load_policy(profile)
    result=[]
    for path in map(Path,sys.argv[2:]):
        a=[json.loads(l)for l in path.read_text().splitlines()]
        a=[r for r in a if r.get('sent')]
        root=path.with_suffix('')
        hist={x['stamp']:x for x in (json.loads(l)for l in (root/'inputs.jsonl').read_text().splitlines())}
        @lru_cache(maxsize=32)
        def rgb(name):
            im=cv2.imread(str(root/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        model.reset_history()
        y=[];m=[]
        for r in a:
            h=hist[r['stamp']]
            stamps=h['history']
            data=np.stack([rgb(f['images']['model'])for f in h['window']])
            seq=[tuple(f['cameras'][k]['sequence'] for k in ('external','wrist')) for f in h['window']]
            query=dict(execution=1,q=h['q'],state_rows=h['plan']['state_rows'],mode_at_query='preview')
            y.append(model.predict_window(data,query,stamps,seq))
            m.append(model.trace['component'])
        y=np.array(y)
        q=np.array([r['q']for r in a])
        v=fk(y[:,:6])[0]-fk(q[:,:6])[0]
        i=next(j for j,r in enumerate(a) if r['sent'][6]==5)
        b=np.where(y[:,6]<50)[0]
        same=hist[a[0]['stamp']]['plan']['incremental_epoch']==epoch
        result.append(dict(epoch=epoch,n=len(y),same=same,first_close=int(b[0]) if len(b) else None,
            approach=detail(v[60:i]),modes=np.bincount(m[60:i],minlength=5).tolist(),
            contact=detail(v[i+18:i+48])if len(y)>i+18 else None,
            max_replay_error=float(abs(y-np.array([r['p'] for r in a])).max()) if same else None))
    return result
torch.cuda.set_per_process_memory_fraction(.50)
print(json.dumps([replay(e) for e in (1,100)]))
