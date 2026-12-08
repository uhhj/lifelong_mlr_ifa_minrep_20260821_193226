"""Post-selection probes. Re-solve each logged query, do not replay a controller."""
from pathlib import Path
import sys,json
import numpy as np
root,subset,out,station,f1,f2=map(Path,sys.argv[1:])
sys.path.insert(0,str(out/'code'))
import eef4train as t
t.boot(root,subset)
import cv2
from eef4geo import fk
from evaluate_v3 import wrist_left
from eef4eval import _wood
def lines(p):return [json.loads(z) for z in p.read_bytes().splitlines() if z.strip()]
camera=t.read(station/'wrist_camera.json')
pre=t.read(out/'preflight.json')
ds=t.S.load(root,subset)
def case(p):
    rows=[a for a in lines(p) if a.get('sent_ids')]
    d=p.with_suffix('')
    inp={a['stamp']:a for a in lines(d/'inputs.jsonl')}
    data=[inp[a['stamp']] for a in rows]
    views={}
    def frame(h):
        k=h['images']['model']
        if k not in views:
            im=cv2.imread(str(d/k))
            assert im.shape==(144,384,3)
            views[k]=np.stack(np.split(im[:,:,::-1],2,axis=1)).transpose(0,3,1,2).copy()
        return views[k]
    histories=[]
    for x in data:
        w=x['window']
        assert len(w)==8 and w[-1]['stamp']==x['stamp']
        assert all(0<b['stamp']-a['stamp']<=50000000 and all(b['cameras'][c]['sequence']==a['cameras'][c]['sequence']+1 for c in ('external','wrist')) for a,b in zip(w,w[1:]))
        histories.append(np.stack([frame(h) for h in w]))
    times=np.array([x['stamp']-data[0]['stamp'] for x in data])/1e9
    q=np.stack([x['q'] for x in data])
    a=np.stack([x['plan']['anchor'] for x in data])
    xyz,_=fk(q[:,:6])
    axes=np.stack([wrist_left(x[:6],camera) for x in q])
    return np.stack(histories),times,q,a,xyz,axes,np.array([bool(x['plan']['recomputed']) for x in data])
cases=[case(f) for f in (f1,f2)]
def probe(m,g,c):
    h,times,q,a,xyz,axes,solved=c
    pred=[t.predict(m,g,h[j:j+8],q[j:j+8],a[j:j+8]) for j in range(0,len(h),8)]
    p=np.concatenate([x[0] for x in pred]);w=np.concatenate([x[2] for x in pred])
    dx=((p[:,-1,:2]-xyz[:,:2])*axes).sum(1)
    assert np.isfinite(dx).all() and np.isfinite(w).all()
    off=[_wood(x[-1,1]) for x in h]
    valid=[i for i,x in enumerate(off) if times[i]<=.85 and x is not None and x< -5]
    early=[int(abs(times-k/30).argmin()) for k in [0,8,16,24]]
    closest=int(abs(xyz[:,2]-5).argmin())
    return dict(windows=len(h),intents=int(np.sum(w.min(1)<50)),min_width_mm=round(float(w.min()),4),
                recomputed=int(solved.sum()),min_width_at_solves=round(float(w[solved].min()),4),
                earliest_closed_query_s=round(float(times[np.flatnonzero(w.min(1)<50)[0]]),4) if (w<50).any() else None,
                near_width=round(float(w[closest].min()),4),early_left_mm=np.round(dx[early],3).tolist(),
                early_offset_px=[off[i] for i in early],early_left_subset=len(valid),
                toward=int(np.sum(dx[valid]>1)),away=int(np.sum(dx[valid]<-1)),median_left_mm=round(float(np.median(dx[valid])),4))
result={}
for g in 'ABCD':
    picked=t.read(out/g/'selection.json')
    m=t.load_ema(ds,g,pre,out/g/('ema_%03d.pt'%picked['chosen']))
    result[g]=[probe(m,g,c) for c in cases]
    del m
print(json.dumps(result,allow_nan=False))
