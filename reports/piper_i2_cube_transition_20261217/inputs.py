from pathlib import Path
import json,sys
s=Path(sys.argv[1]).resolve()
logs=s.parent/'policy_runs'
i2=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216'
def rd(f):return json.loads(f.read_bytes())
import numpy as np,collections,math
files=[logs/n for n in ["20261217_140655_3145952_I2-Drawer-J35-E03-Aligned-A0-5-20261217.jsonl","20261217_140729_3146150_I2-Drawer-J35-E03-Aligned-A0-5-20261217.jsonl","20261217_140850_3146641_I2-Drawer-J35-E03-Aligned-A0-5-20261217.jsonl","20261217_141005_3147028_I2-Drawer-J35-E03-Aligned-A0-5-20261217.jsonl"]]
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
profile='I2-Drawer-J35-E03-Aligned-A0-5-20261217'
def rgb(f,record):
    path=f.with_suffix('')
    return np.stack([np.stack(np.split(cv2.imread(str(path/w['images']['model']))[:,:,::-1],2,axis=1)).transpose(0,3,1,2) for w in record['window']])
train=[m for m in marks if m['split']=='train']
def positions(ids):return fk(state[ids,:6].astype(float))[0]
def field(z):return np.asarray(z).round(2).tolist()
def stat(z):return field(np.percentile(z,[0,10,50,90,100],axis=0))
cl=[y['close']for y in train]
starts=[y['start'] for y in train]
cp=positions(cl)
sp=positions(starts)
pick=next(y for y in train if y['rank']==4)

base=i2/'offline_p01_20261217'
def save(name,obj):
    (root/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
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

def top(v):
    # Locate the wooden object in the established tabletop region.
    r,g,b=v[:,49:97,36:91].astype(float)
    mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
    _,_,comp,pts=cv2.connectedComponentsWithStats(mask,8)
    choices=[(n,x+36,y+49) for (_,_,wi,he,n),(x,y) in zip(comp[1:],pts[1:]) if 22<n<=300 and wi<20 and he<21]
    return max(choices)[1:] if choices else (np.nan,np.nan)
def wrist(v):
    r,g,b=v[:,52:144,20:172].astype('float32')
    wood=(np.clip((r-b-9)/24,0,1)*np.clip((r-g-2)/9,0,1)*
          np.clip((g-b-3)/11,0,1)*np.clip((r-52)/45,0,1))
    y,x=np.indices(wood.shape)
    mass=wood.sum()
    moments=[mass/600,((x-76)*wood).sum()/(mass+10)/40,((y-60)*wood).sum()/(mass+10)/40]
    pad=(r+g+b)/765
    def grid(mat):
        return cv2.resize(mat,(10,6),interpolation=cv2.INTER_AREA).ravel()
    return np.r_[moments,grid(wood),grid(pad)]
def demo(m):
    a=m['start']
    return np.nanmedian([top(images[i,0])for i in range(a,a+8)],axis=0)
def field_obs(k):
    t,q,p,x,c,g,a,h=calc(files[k])
    ids=[j for j,row in enumerate(h)if row['plan']['recomputed']]
    assert ids==list(range(0,len(t),8))
    return t,q,p,a,h,np.array(ids)
def dataset():
    return dict(np.load(root/'prepared.npz'))
