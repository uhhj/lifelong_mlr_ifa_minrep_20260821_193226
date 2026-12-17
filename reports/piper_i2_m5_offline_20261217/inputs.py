from pathlib import Path
import json,sys
s=Path(sys.argv[1]).resolve()
logs=s.parent/'policy_runs'
i2=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216'
def rd(f):return json.loads(f.read_bytes())
import numpy as np,collections,math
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
def rgb(f,record):
    path=f.with_suffix('')
    return np.stack([np.stack(np.split(cv2.imread(str(path/w['images']['model']))[:,:,::-1],2,axis=1)).transpose(0,3,1,2) for w in record['window']])
train=[m for m in marks if m['split']=='train']
def field(z):return np.asarray(z).round(2).tolist()
def stat(z):return field(np.percentile(z,[0,10,50,90,100],axis=0))
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
def dump(path,data):
    (root/path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
