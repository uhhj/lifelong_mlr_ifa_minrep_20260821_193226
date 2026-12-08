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
out=[]
for j,e in enumerate(meta['episodes']):
 if e['split']!='train':continue
 i=e['start'];im=I[i]
 if max(abs(deg(Q[i]-Q[meta['episodes'][51]['start']])))>5:continue
 out.append([j,fmt(wood(im[1]))])
print(json.dumps(out))
