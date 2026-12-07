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

info=[]
for ep,n in zip(eps,episodes):
    c=n['source_rows_inclusive'][0]
    lines=checked(raw/ep['episode_id']/'alignment.jsonl',n['source_alignment_sha256']).splitlines()
    rr=[json.loads(x) for x in lines[:c+48]]
    cams=('overhead','wrist')
    s=np.array([x['sample_monotonic_ns'] for x in rr])
    seq=np.array([[x['cameras'][k]['sequence'] for k in cams] for x in rr])
    skew=np.array([abs(x['cameras']['overhead']['monotonic_ns']-x['cameras']['wrist']['monotonic_ns'])/1e6 for x in rr])
    ok=np.r_[True,(np.diff(s)>0)&(np.diff(s)<=50000000)&(np.diff(seq,axis=0)==1).all(axis=1)]
    assert all(x['target'] is None for x in rr[:c]) and all(x['feedback'] is not None for x in rr)
    def eligible(start,length):
        return bool(start>=0 and all(ok[start+1:start+length]) and skew[start:start+length].max()<=20)
    record=dict(id=ep['episode_id'],split=ep['split'],length=c,hist=eligible(c-7,8),entire=eligible(c-7,15),pre_alt=eligible(c-8,8),gaps=[int(i-c) for i in np.flatnonzero(~ok) if c-6<=i<c+40],skew=[int(i-c) for i in np.flatnonzero(skew>20) if c-7<=i<c+40],speed_anchor=None)
    if c>=7:
        quiet=np.array([vec(v,'feedback') for v in rr[c-7:c+1]])
        record['peak_motion_deg']=r(np.rad2deg(np.ptp(quiet[:,:6],axis=0)).max())
        record['width_motion']=r(np.ptp(quiet[:,6]))
        record['speed_anchor']=r(abs(np.degrees(quiet[-1,:6]-quiet[-2,:6])).max())
    record['chain']=[eligible(c-7,7+8*k) for k in range(1,6)]
    record['pre_only']=bool(c>=8 and eligible(c-8,8) and eligible(c,8) and ok[c])
    record['nominal_gap_free']=bool(ok[c+1:c+40].all())
    info.append(record)
print(json.dumps(info,allow_nan=False))
