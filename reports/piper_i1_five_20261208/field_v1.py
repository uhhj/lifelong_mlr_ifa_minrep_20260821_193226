"""I1 v3 matched offline validation. Read only the local archived sessions and v3 experiment."""
import sys, json
import numpy as np, cv2
from pathlib import Path
from collections import Counter
run,station=map(Path,sys.argv[1:3])
files=list(map(Path,sys.argv[3:5]))
sys.path.insert(0,str(run/'code'))
import evaluate as ev
from evaluate_v3 import wrist_left
cache=run/'cache'
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
def arr(k):return np.load(cache/(k+'.npy'),mmap_mode='r')
Q,T,I,TS,P=map(arr,['state','command','images','stamps_ns','prefix'])
meta=read(cache/'metadata.json')
camera=read(station/'wrist_camera.json')
def rgb(p):
 b=cv2.imread(str(p))
 return np.stack(np.split(b[:,:,::-1],2,axis=1)).transpose(0,3,1,2).copy()
import torch, hashlib, time
from train import load_model
from model import predict_raw
from evaluate_v3 import Cache
torch.set_num_threads(3)
cv2.setNumThreads(1)
device='cuda'
def num(x):
 return np.round(np.asarray(x,dtype=float),6).tolist()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(o):
 p=Path(sys.argv[0]).with_suffix('.json')
 t=p.with_suffix('.part')
 t.write_text(json.dumps(o,allow_nan=False,default=lambda v:v.item()))
 t.replace(p)
def load(g):
 path=run/g/'ema_015.pt'
 assert sha(path)==read(run/g/'selection.json')['selected_sha256']==read(run/g/'acceptance.json')['selected_sha256']
 return load_model(path,meta)
def amp():return torch.autocast(device_type=device,dtype=torch.bfloat16)
@torch.inference_mode()
def enc(m,x):
 x=torch.as_tensor(np.asarray(x),device=device)
 with amp():
  return m.encode(x.flatten(0,1),torch.arange(len(x)*8,device=device).reshape(-1,8))
@torch.inference_mode()
def step(m,z,q,a):
 q=torch.as_tensor(q,device=device,dtype=torch.float32)
 a=torch.as_tensor(a,device=device,dtype=torch.float32)
 obs=m.state_normalized(q)
 with amp():
  arm=m.integrate((a[:,:6]-m.command_center[:6])/m.command_scale[:6],obs,z)
  jaw=m.gripper(torch.cat([z,obs],dim=-1)).float()
  return m.denormalize(torch.cat([arm,jaw[:,:,None]],dim=-1)).cpu().numpy()
import math
sys.path.insert(0,str(station))
from i1_native_can import bounded_i1_target
def getcase(p):
 log=lines(p)
 a=[x for x in log if x.get('sent_ids')]
 s=next(x for x in log if x['event']=='start')
 inp={x['stamp']:x for x in lines(p.with_suffix('')/'inputs.jsonl')}
 streams=[]
 for i,x in enumerate(a):
  rec=inp[x['stamp']]
  plan=rec['plan']
  w=rec['window']
  assert len(w)==8 and w[-1]['stamp']==x['stamp'] and plan['offset']==x['i1_plan']['offset']
  assert all(0<v['stamp']-u['stamp']<=50000000 and all(v['cameras'][c]['sequence']==u['cameras'][c]['sequence']+1 for c in ['external','wrist']) for u,v in zip(w,w[1:]))
  if plan['recomputed']:
   streams.append((i,np.stack([rgb(p.with_suffix('')/y['images']['model']) for y in w])))
 return a,s,streams
def bound(a,s,i,pred,prev):
 x=a[i]
 dt=(x['mono_ns']-(a[i-1] if i else s)['mono_ns'])/1e9
 return np.array(bounded_i1_target(pred.tolist(),x['measured_at_send'],prev.tolist(),dt,b3_tracking=True,arm_only=True)+[30. if pred[6]<50 else 70.])
def runfield(m,p,modes):
 a,s,streams=getcase(p)
 q=np.array([x['q'] for x in a])
 times=np.array([(x['stamp']-a[0]['stamp'])/1e9 for x in a])
 ref=meta['episodes'][51];lo=ref['start']
 rows=np.rint(times*30).astype(int)
 assert rows.max()<ref['stop']-lo
 goals=T[lo+rows].astype(float)
 hist={i:enc(m,x[None]) for i,x in streams}
 results={}
 for mode in modes:
  raw=[];sent=[];exact=[];fault=None;prev=np.array(s['initial'])
  for i,x in enumerate(a):
   if i in hist:
    oq=q[i].copy()
    if mode=='open70':oq[6]=70.
    if mode=='demo_open':oq[6]=float(Q[lo,6])
    if mode=='demo_trace':oq[6]=float(Q[lo+rows[i],6])
    actual=np.array(a[i-1]['sent'] if i else s['initial'])
    anchored=step(m,hist[i],oq[None],actual[None])[0]
    free=step(m,hist[i],oq[None],(raw[-1] if i else prev)[None])[0]
    if fault is None:live=step(m,hist[i],oq[None],prev[None])[0]
   k=x['i1_plan']['offset']
   exact.append(anchored[k]);raw.append(free[k])
   if fault is None:
    try:prev=bound(a,s,i,live[k],prev)
    except ValueError as ex:
     fault=[i,str(ex)[:130]];continue
    sent.append(prev.copy())
  exact,raw,sent=map(np.stack,(exact,raw,sent))
  def stats(seq):
   n=len(seq);arm=seq[:,:6]
   err=np.linalg.norm(ev.pose_mm(arm)-ev.pose_mm(goals[:n,:6]),axis=1)
   return dict(n=n,mae_joint_deg=num(abs(np.degrees(arm-goals[:n,:6])).mean(0)),pick40_mean_mm=num(err[:40].mean()),j6_deg=num(np.degrees(arm[[min(n-1,i) for i in (14,30,39,n-1)],5])),min_jaw=num(seq[:,6].min()),close_idx=np.flatnonzero(seq[:,6]<50).tolist()[:1],trajectory=num(seq))
  results[mode]=dict(archived=stats(exact),recursive=stats(raw),bounded=stats(sent),stop=fault)
  if mode=='field':
   results[mode]['difference_to_actual']=num(abs(exact-np.array([x['p'] for x in a])).max(axis=0))
   results[mode]['sent_difference']=num(abs(sent-np.array([x['sent'] for x in a[:len(sent)]])).max(axis=0))
 return dict(rows=len(a),time_s=num(times),source_sha=sha(p),modes=results)

if __name__=='__main__':
 o={}
 for g in ('C','B'):
  m=load(g);print('loaded',g)
  o[g]=[]
  for p in files:
   out=runfield(m,p,['field','open70','demo_open','demo_trace'])
   if g=='C':assert max(out['modes']['field']['difference_to_actual'])<1e-5 and max(out['modes']['field']['sent_difference'])<1e-5 and out['modes']['field']['stop'] is None
   o[g].append(out);print(g,p.name,'done')
  del m
 save(o)
