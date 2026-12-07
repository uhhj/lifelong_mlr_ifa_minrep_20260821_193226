"""Offline I1 startup audit. Args: training run directory and archived station directory."""
from pathlib import Path
import sys, json, hashlib
from decimal import Decimal
import numpy as np
import cv2

root,station = map(Path,sys.argv[1:3])
sys.path.insert(0,str(root/'code'))
import evaluate as ev
data=station.parent/'expert_sets/I1_20261206_77_v2'
raw=station.parent/'recordings'
cache=root/'cache'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(key):return np.load(cache/(key+'.npy'),mmap_mode='r',allow_pickle=False)
def checked(p,s):
    b=p.read_bytes()
    assert sha(b)==s
    return b
def vec(r,k):
    v=r[k]
    return np.array([*v['joints_rad'],v['gripper_mm']]) if v else None
def r(x):return np.round(np.asarray(x,dtype=float),4).tolist()
def stats(x):
    return r(np.percentile(x,[0,10,50,90,100])) if len(x) else None
def load_rgb(folder,stem):
    pair=[]
    for view in ('overhead','wrist'):
        x=cv2.imread(str(folder/'camera/color'/view/(stem+'.jpg')))
        assert x is not None and x.shape==(480,640,3)
        pair.append(cv2.resize(x,(192,144),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1))
    return np.stack(pair)
def stems_at(folder):
    return sorted(x.stem for x in (folder/'camera/color/overhead').glob('*.jpg'))
meta=json.loads((cache/'metadata.json').read_bytes())
assert meta['dataset_manifest_sha256']==ev.SOURCE_SHA
manifest=json.loads(checked(data/'manifest.json',ev.SOURCE_SHA))
eps=meta['episodes']
episodes=sorted(manifest['episodes'],key=lambda e:e['episode_id'])
assert len(episodes)==len(eps)==77
q,a,im,gap=map(read,['state','command','images','gap_after'])
cv2.setNumThreads(1)

out=[]
for ep,n in zip(eps,episodes):
    key=ep['episode_id']
    assert key==n['episode_id']
    d=raw/key
    checked(d/'episode_summary.json',n['source_summary_sha256'])
    lines=checked(d/'alignment.jsonl',n['source_alignment_sha256']).splitlines(keepends=True)
    c,last=n['source_rows_inclusive']
    assert len(lines)==n['recorded_pairs'] and sha(b''.join(lines[c:last+1]))==n['alignment_sha256']
    rows=[json.loads(x) for x in lines[:c+8]]
    lo=ep['start']
    assert np.allclose([vec(x,'target') for x in rows[c:]],a[lo:lo+8],atol=1e-5)
    assert np.allclose([vec(x,'feedback') for x in rows[c:]],q[lo:lo+8],atol=1e-5)
    f=d/'episode0'
    stems=stems_at(f)
    assert len(stems)==len(lines)
    # Decode both cameras and compare every available pre-crop feedback NPY with alignment.
    imgs=[]
    for i,row in enumerate(rows[:c+1]):
        stem=stems[i]
        assert abs(int(Decimal(stem)*10**9)-row['sample_monotonic_ns'])<=500
        imgs.append(load_rgb(f,stem))
        fb=vec(row,'feedback')
        if fb is not None:
            z=np.load(f/'array/float32/follower_feedback'/(stem+'.npy'),allow_pickle=False)
            if z.dtype.names:z=z['data']
            assert np.allclose(z.ravel(),fb,rtol=1e-7,atol=1e-9)
    assert np.array_equal(imgs[-1],im[lo])
    def continuous(block):
        stamp=np.array([x['sample_monotonic_ns'] for x in block])
        cams=[[x['cameras'][v] for x in block] for v in ('overhead','wrist')]
        dt=np.diff(stamp)
        sk=np.abs(np.diff([[v['monotonic_ns'] for v in cc] for cc in cams],axis=0))
        return bool((dt>0).all() and (dt<=50000000).all() and (sk<=20000000).all() and all((np.diff([v['sequence'] for v in cc])==1).all() for cc in cams))
    w=rows[max(0,c-7):c+1]
    ready=c>=7
    synced=ready and continuous(w)
    feedback=all(x['feedback'] is not None for x in w)
    span=jaw=None
    if feedback:
        v=np.array([vec(x,'feedback') for x in w])
        span=float(np.rad2deg(np.ptp(v[:,:6],axis=0)).max())
        jaw=float(np.ptp(v[:,6]))
    quiet=bool(feedback and span<=.15 and jaw<=.75)
    trainable=synced and quiet and continuous(rows[c-7:c+8])
    no_prev=all(x['target'] is None for x in rows[max(0,c-7):c])
    valid_start=trainable and no_prev
    skews=[abs(x['cameras']['overhead']['monotonic_ns']-x['cameras']['wrist']['monotonic_ns'])/1e6 for x in w]
    out.append(dict(episode=key,split=ep['split'],prefix=c,missing_targets=sum(x['target'] is None for x in rows[:c]),missing_feedback=sum(x['feedback'] is None for x in rows[:c]),enough=ready,synced=synced,quiet=quiet,no_prev=no_prev,history_ok=synced and quiet,first_ok=valid_start,span_deg=r(span) if span is not None else None,span_mm=r(jaw) if jaw is not None else None,skew_ms=r(max(skews)),width=r(q[lo,6]),initial_anchor_gap_deg=r(np.abs(np.rad2deg(a[lo,:6]-q[lo,:6])).max()),first_j4_delta=r(np.rad2deg(a[lo+7,3]-q[lo,3])),continuous_40=bool(not gap[lo:lo+39].any()),hold_error=bool(not continuous(rows[c:c+8]))))
print(json.dumps(out,allow_nan=False))
