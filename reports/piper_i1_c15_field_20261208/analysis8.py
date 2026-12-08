"""I1 C15 field audit. Read only the local archived sessions and v3 experiment."""
import sys, json
import numpy as np, cv2
from pathlib import Path
from collections import Counter
run,station=map(Path,sys.argv[1:3])
files=list(map(Path,sys.argv[3:]))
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
def wood(im):
 rgb=im.transpose(1,2,0).copy()
 mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(7,36,42),(32,244,235))
 mask[:44,:]=0;mask[:,:20]=0;mask[:,172:]=0
 _,_,s,c=cv2.connectedComponentsWithStats(mask)
 if len(s)<2:return None
 i=1+s[1:,4].argmax()
 if s[i,4]<55:return None
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
 l=np.flatnonzero(gray[115,:100]<38);r=np.flatnonzero(gray[115,110:]<38)
 return [*c[i],*s[i,:4],l[-1] if len(l) else 0,r[0]+110 if len(r) else 191]
def overhead(ims):
 vals=[ev.wood_center(x) for x in ims[:12,0]]
 vals=[x for x in vals if x is not None]
 return np.median(vals,axis=0) if len(vals)>=4 else None
def pose(a):return ev.pose_mm(np.asarray(a,dtype=float)[...,:6])
def fmt(x):
 if x is None:return None
 return np.round(np.asarray(x,dtype=float),3).tolist()
def deg(q):return np.degrees(q[...,:6])
def trials(p):
 r=lines(p);s=next(x for x in r if x['event']=='start');a=[x for x in r if x.get('sent_ids')]
 logs={x['stamp']:x for x in lines(p.with_suffix('')/'inputs.jsonl')}
 inp=[logs[x['stamp']] for x in a]
 ims=np.stack([rgb(p.with_suffix('')/x['images']['model']) for x in a])
 return r,s,a,inp,ims
def track(q,t,w,ims):
 xyz=pose(q);ax=wrist_left(q[0,:6],camera)
 first=np.flatnonzero(xyz[:,2]<=45)
 z=int(first[0]) if first.size else None
 k=(min(len(q)-1,int(np.argmin(abs(t-(t[z]+2/3))))) if z is not None else None)
 moves=None
 if z is not None:
  axis=wrist_left(q[z,:6],camera)
  moves=fmt([z,t[z],t[k]-t[z],-(xyz[k,:2]-xyz[z,:2])@axis,xyz[z,2]-xyz[k,2]])
 return dict(z45=moves,start=fmt(deg(q[0])),width=fmt(q[0,6]),overhead=fmt(overhead(ims)),steps=[
 [i,*fmt([t[i],xyz[i,2],-(xyz[i,:2]-xyz[0,:2])@ax,w[i],q[i,6]]),fmt(deg(q[i])),fmt(wood(ims[i,1]))] for i in sorted(set([*range(0,len(q),5),len(q)-1]))])
out={'field':[],'demo':[]}
refs=[]
for j,e in enumerate(meta['episodes']):
 if e['split']!='train':continue
 lo=e['start']; sl=slice(lo,lo+66)
 q=Q[sl].astype(float);t=(TS[sl]-TS[lo])/1e9;im=I[sl];cmd=T[sl].astype(float)
 b=overhead(im);w=wood(im[0,1])
 refs.append((j,e['episode_id'],q,cmd,t,im,b,w))
used=set()
for p in files:
 r,s,a,inp,im=trials(p)
 q,raw,sent,m=[np.array([x[k] for x in a]) for k in ('q','p','sent','measured_at_send')]
 t=np.array([(x['stamp']-s['mono_ns'])/1e9 for x in a])
 f=track(q,t,raw[:,6],im)
 close=np.where(raw[:,6]<50)[0]
 f.update(id=p.stem,sha256=r[0]['policy']['sha256'],n=len(a),end=r[-1]['detail'],endtime=round((r[-1]['mono_ns']-s['mono_ns'])/1e9,4),
  sends=fmt([(x['send_finished_ns']-s['mono_ns'])/1e9 for x in a][::len(a)-1]),min_raw=fmt(raw[:,6].min()),closed=len(close),
  usb=[(i,x['pika_17_dispatch']['sent_mm']) for i,x in enumerate(a) if x['pika_write_sent']],
  track_max=fmt(abs(deg(sent-m)).max(axis=0)),limit_max=fmt(abs(deg(sent-raw)).max(axis=0)),
  ages_ms=fmt(np.percentile([(x['send_started_ns']-x['stamp'])/1e6 for x in a],[50,95,100])),
  max_gap_ms=round(1000*max(np.diff(t)),2),advance=dict(Counter(x['i1_plan']['advance'] for x in a)),
  actual_blocks=[(i,round(float(t[i]),3),x['i1_plan']['solve_reason']) for i,x in enumerate(a) if x['i1_plan']['recomputed']],
  max_skew=round(max(abs(x['skew_ns']) for x in inp)/1e6,2),
  valid_windows=sum(len(x['window'])==8 and x['window'][-1]['stamp']==x['stamp'] and all(all(v['cameras'][c]['sequence']==u['cameras'][c]['sequence']+1 for c in ['external','wrist']) and 0<v['stamp']-u['stamp']<=50000000 for u,v in zip(x['window'],x['window'][1:])) for x in inp))
 near=[]
 for j,k,Qd,cmd,td,imd,b,w in refs:
  err=max(abs(deg(q[0]-Qd[0])))
  dist=np.linalg.norm(b-f['overhead']) if b is not None and f['overhead'] is not None else 999
  dx=np.linalg.norm(np.asarray(w[:2])-wood(im[0,1])[:2]) if w else 999
  near.append([j,round(err,3),round(dist,3),round(dx,3)])
 f['closest']=[min(near,key=lambda v:v[i]) for i in (1,2,3)]
 f['pose5']=sorted([v for v in near if v[1]<5],key=lambda v:v[3])[:4]
 used.update([f['closest'][0][0],f['pose5'][0][0]])
 out['field'].append(f)
for j,k,q,cmd,t,im,b,w in refs:
 if j not in used:continue
 f=track(q,t,cmd[:,6],im);cl=np.where(cmd[:,6]<50)[0]
 f.update(j=j,id=k,close=fmt([cl[0],t[cl[0]]]) if len(cl) else None)
 out['demo'].append(f)
print(json.dumps(out,default=lambda x:x.item()))
