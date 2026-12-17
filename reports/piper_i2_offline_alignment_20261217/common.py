from pathlib import Path
import json,sys
s=Path(sys.argv[1]).resolve()
logs=s.parent/'policy_runs'
i2=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216'
def rd(f):return json.loads(f.read_bytes())
import numpy as np,collections,math
files=[logs/x for x in ["20261217_130225_3119052_I2-Drawer-J35-Wrist-E03-5-20261217.jsonl","20261217_130717_3120173_I2-Drawer-J35-Wrist-E03-5-20261217.jsonl"]]
def rows(f):return list(map(json.loads,f.read_bytes().splitlines()))
def get(f):
 r=rows(f); start=next(e for e in r if e['event']=='start')
 a=[e for e in r if e.get('mode')=='execute' and e['event']=='prediction']
 rec={x['stamp']:x for x in rows(f.with_suffix('')/'inputs.jsonl')if x['mode_at_query']=='execute'}
 return r,start,a,[rec[x['stamp']]for x in a]
sys.path.insert(0,str(s))
from i1_eef_ik import fk
def calc(f):
 r,start,a,h=get(f)
 st=start['mono_ns']
 t=(np.array([e['send_started_ns'] for e in a])-st)*1e-9
 q,p,sent=[np.array([e[k] for e in a]) for k in ['q','p','sent']]
 x=fk(q[:,:6])[0]
 curr=np.array([e['gripper_at_image']['current_ma']for e in a])
 changes=np.flatnonzero([e['pika_write_sent']for e in a])
 return t,q,p,x,curr,changes,a,h

import cv2
cv2.setNumThreads(1)
from i1_eef_ik import solve
root=Path(__file__).resolve().parent
def cache(name):
    return np.load(i2/'cache'/(name+'.npy'),mmap_mode='r')
marks=rd(i2/'variants/J/phase_marks.json')
state=cache('state')
images=cache('images')
gap=cache('gap_after').astype(bool)
valid=cache('gripper_valid').astype(bool)
profile='I2-Drawer-J35-Wrist-E03-5-20261217'
def rgb(f,record):
    path=f.with_suffix('')
    return np.stack([np.stack(np.split(cv2.imread(str(path/w['images']['model']))[:,:,::-1],2,axis=1)).transpose(0,3,1,2) for w in record['window']])
def vec(frame):
    top,wrist=frame
    def gray(x):
        return cv2.cvtColor(x.transpose(1,2,0),cv2.COLOR_RGB2GRAY).astype(np.float32)
    def grid(x,cols,rows):
        return cv2.resize(x,(cols,rows),interpolation=cv2.INTER_AREA).ravel()
    w=gray(wrist)
    # Preserve the handle silhouette relative to the two pads.
    crop=w[54:144,36:168]
    heat=1/(1+np.exp((crop-78)/16))
    raw=grid(heat,22,15)
    strip=heat.reshape(6,15,132).mean(1)
    axis=np.linspace(-1,1,132)
    norm=strip/(strip.sum(1,keepdims=True)+1.)
    moments=np.r_[norm@axis,norm@(axis**2),strip.mean(1)]
    return np.r_[raw,2*moments,grid(w,12,9)/130,grid(gray(top),16,12)/145].astype('f')
def windows(m):
    a,b=m['start'],m['stop']
    ix=np.asarray(cache(m['split']))
    ix=np.sort(ix[(ix>=a+7)&(ix+8<b)])
    return ix[~gap[ix[:,None]+np.arange(-7,8)].any(1)&valid[ix[:,None]+np.arange(-7,9)].all(1)]
def phase(m,ix):
    c,h,r=m['close'],m['hold'],m['release']
    d,e,_,_,v=m['second']
    # Align, close, pull, approach cube, grip cube, transport, release, push.
    return np.searchsorted([c,h,r,d,e,v,m['push']],ix,side='right')
def fields(f):
    t,q,p,x,c,g,a,h=calc(f)
    ids=np.array([j for j,r in enumerate(h) if r['plan']['recomputed']])
    assert all(np.all(np.diff([u['plan']['offset'] for u in h[j:b]])>0) for j,b in zip(ids,np.r_[ids[1:],len(h)]))
    return ids,t,q,p,a,h
def feature(v0,v1):
    return np.r_[v0,(v0[:348]-v1[:348])*.42]
def observed(m,ix):
    v=np.load(root/'raw.npy',mmap_mode='r')
    return np.array([feature(v[i],v[i-3])for i in ix])
def save(name,obj):
    (root/name).write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
