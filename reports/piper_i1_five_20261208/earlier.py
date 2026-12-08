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
def resized(frame):
 assert frame.shape==(480,640,3)
 return cv2.resize(frame,(192,144),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)
def marker(frame):
 b,g,r=frame.transpose(2,0,1).astype(float);mask=((r-g)>28)&(r>b)
 xs=np.arange(134,267)
 ys=np.array([np.where(mask[:180,x])[0].max(initial=-1) for x in xs])
 edge=int(np.where(mask[20])[0].max(initial=-1))
 return [edge,round(float(np.degrees(np.arctan(np.polyfit(xs,ys,1)[0]))),2)]
e=meta['episodes'][51];d=station.parent/'recordings'/e['episode_id']/'episode0/camera/color'
i=read(cache/'startup.json')[51]['start_source_row']; marks=[]; ok=0
for v,key in enumerate(['overhead','wrist']):
 for t,path in enumerate(sorted((d/key).glob('*.jpg'))[i-7:i+1]):
  frame=cv2.imread(str(path));target=P[51,t,v] if t<7 else I[e['start'],v]
  assert np.array_equal(resized(frame),target);ok+=1
  if v:marks.append(marker(frame))
out=[]
for p in [*sorted(files[0].parent.glob('20261207_*I1*.jsonl')),*files]:
 r=lines(p);r=[x for x in r if x.get('sent_ids')]
 if not r:continue
 errs=[];m=[]
 for x in r[:3]:
  if not x['images'].get('scene'):continue
  views=np.split(cv2.imread(str(p.with_suffix('')/x['images']['scene'])),2,axis=1)
  err=abs(np.stack(list(map(resized,views))).astype(float)-rgb(p.with_suffix('')/x['images']['model']))
  errs.append(err.mean(axis=(1,2,3)))
  if len(m)<3:m.append(marker(views[1]))
 out.append(dict(time=p.name[:15],q0=np.round(np.degrees(r[0]["q"][:6]),2).tolist(),frames=len(errs),mean_rgb_abs=np.mean(errs,axis=0).round(3).tolist(),first_marker=m))
print(json.dumps(dict(exact_training_views=ok,reference=marks,field=out)))
