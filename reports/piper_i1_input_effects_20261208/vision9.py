"""Single-block input interventions on frozen I1 v3 checkpoints. No controller import or device I/O."""
from pathlib import Path
from itertools import permutations
import sys,json,hashlib
import numpy as np
import cv2,torch
run,station,f1,f2=map(Path,sys.argv[1:])
sys.path.insert(0,str(run/'code'))
import evaluate as ev
from evaluate_v3 import Cache,wrist_left
from train import load_model
from model import predict_raw
torch.set_num_threads(2)
cv2.setNumThreads(1)
c=Cache(run/'cache')
plans=c.plan('test')
camera=json.loads((station/'wrist_camera.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
def rgb(p):
 im=cv2.imread(str(p))
 return np.stack(np.split(im[:,:,::-1],2,axis=1)).transpose(0,3,1,2).copy()
def wood(im):
 mask=cv2.inRange(cv2.cvtColor(im.transpose(1,2,0).copy(),cv2.COLOR_RGB2HSV),(7,36,42),(32,244,235))
 mask[:44]=0;mask[:,:20]=0;mask[:,172:]=0
 _,_,s,ctr=cv2.connectedComponentsWithStats(mask)
 if len(s)<2:return None
 i=1+s[1:,4].argmax()
 if not (s[i,4]>=500 and 20<=s[i,2]<=50 and 20<=s[i,3]<=50):return None
 gray=cv2.cvtColor(im.transpose(1,2,0).copy(),cv2.COLOR_RGB2GRAY)
 l=np.flatnonzero(gray[115,:100]<38);r=np.flatnonzero(gray[115,110:]<38)
 if not (len(l) and len(r)):return None
 return float(ctr[i,0]-(l[-1]+r[0]+110)/2)
def field(p):
 inp={x['stamp']:x for x in lines(p.with_suffix('')/'inputs.jsonl')}
 a=[x for x in lines(p) if x.get('sent_ids')]
 times=np.array([x['stamp']-a[0]['stamp'] for x in a])/1e9
 out=[]
 for t in (0,8,16,24):
  i=int(np.argmin(abs(times-t/30)))
  x=inp[a[i]['stamp']];w=x['window']
  assert len(w)==8 and w[-1]['stamp']==x['stamp']
  assert all(0<b['stamp']-u['stamp']<=50000000 and all(b['cameras'][cam]['sequence']==u['cameras'][cam]['sequence']+1 for cam in ['external','wrist']) for u,b in zip(w,w[1:]))
  h=np.stack([rgb(p.with_suffix('')/y['images']['model']) for y in w])
  out.append((h,np.array(x['q']),np.array(x['plan']['anchor']),None,times[i],a[0]['p']))
 return out
def demo(p,t):
 i=p['lo']+t
 assert p['n']==5 and not c.gap_after[p['lo']:i+7].any()
 return c.history(p,t),c.state[i],c.command[i-1] if t else c.state[i],c.command[i+7],t/30,None
def pose(q):return ev.pose_mm(np.asarray(q,dtype=float)[...,:6])
def forward(m,im,q,a):
 return predict_raw(m,np.ascontiguousarray(im),np.stack(q).copy(),np.stack(a).copy()).astype(float)
def rms(z):return np.sqrt(np.mean(z*z,axis=-1))
def round4(x):return np.round(np.asarray(x,dtype=float),4).tolist()
@torch.inference_mode()
def probe(m,items,g,real):
 h,q,a=[np.stack(x) for x in list(zip(*items))[:3]]
 n=len(h);pairs=list(permutations(range(n),2))
 u,v=np.asarray(pairs).T
 axes=np.stack([wrist_left(x[:6].astype(float),camera) for x in q])
 centers=[wood(x[-1,1]) for x in h]
 base=forward(m,h,q,a)
 if real and items[0][4]==0 and g=='C':
  assert np.max(abs(base[:,0]-np.stack([x[5] for x in items])))<.003
 ref=pose(base[:,-1])
 target=None if real else pose(np.stack([x[3] for x in items]))
 result={'offset_px':[None if x is None else round(x,3) for x in centers],
         'times':round4([x[4] for x in items]),'probes':{}}
 if not real:result['baseline_mm']=round4(np.linalg.norm(ref-target,axis=1))
 idx=np.arange(n)
 for key in ('repeat','overhead','wrist','images','arm','jaw','anchor','arm_anchor'):
  ys=[]
  for start in range(0,len(pairs),8):
   i,j=u[start:start+8],v[start:start+8]
   im=h[i].copy();obs=q[i].copy();anc=a[i].copy()
   if key in ('overhead','images'):im[:,:,0]=h[j, :,0]
   if key in ('wrist','images'):im[:,:,1]=h[j, :,1]
   if key in ('arm','arm_anchor'):obs[:,:6]=q[j,:6]
   if key=='jaw':obs[:,6]=q[j,6]
   if key in ('anchor','arm_anchor'):anc[:,:6]=a[j,:6]
   ys.append(forward(m,im,obs,anc))
  y=np.concatenate(ys)
  move=pose(y[:,-1])-ref[u]
  left=(move[:,:2]*axes[u]).sum(1)
  shift=np.linalg.norm(move,axis=1)
  dd=pose(y[:,-1])-pose(a[v] if key in ('anchor','arm_anchor') else a[u])-(ref[u]-pose(a[u]))
  if key=='repeat':assert np.max(shift)<.01
  per={'change_mm':round4(shift),'left_mm':round4(left),'relative_change_mm':round4(np.linalg.norm(dd,axis=1)),
       'grip_change_mm':round4(abs(y[:,:,6]-base[u,:,6]).mean(1))}
  if not real:per['error_mm']=round4(np.linalg.norm(pose(y[:,-1])-target[u],axis=1))
  result['probes'][key]=per
 return result
live=[field(f1),field(f2)]
result={'hashes':[sha(p) for p in [f1,f2]],'models':{}}
for g in 'BC':
 ck=run/g/'ema_015.pt'
 assert sha(ck)==json.loads((run/g/'selection.json').read_bytes())['selected_sha256']
 m=load_model(ck,c.meta)
 result['models'][g]=dict(weight=sha(ck),test=[probe(m,[demo(p,t) for p in plans],g,False) for t in (0,8,16,24,32)],field=[probe(m,x,g,True) for x in zip(*live)])
 del m
print(json.dumps(result,allow_nan=False))
