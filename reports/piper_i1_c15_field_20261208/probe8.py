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
import torch,hashlib
from model import predict_raw
from train import load_model
torch.set_num_threads(3);cv2.setNumThreads(1)
ck=run/'C/ema_015.pt'
sha=hashlib.sha256(ck.read_bytes()).hexdigest()
m=load_model(ck,meta)
def pred(x,q,a):
 return predict_raw(m,np.ascontiguousarray(x[None]),np.asarray(q,np.float32)[None].copy(),np.asarray(a,np.float32)[None].copy())[0]
ref=meta['episodes'][51];assert '222617' in ref['episode_id']
lo=ref['start']
xx=np.concatenate([P[51],I[lo:lo+65]])
def demo(i):return xx[i:i+8],Q[lo+i],T[lo+i-1] if i else Q[lo]
out=[]
for p in files:
 r,s,a,inp,im=trials(p)
 q=np.array([x['q'] for x in a]);xyz=pose(q)
 z=int(np.flatnonzero(xyz[:,2]<=45)[0])
 blocks=[]
 for i,x in enumerate(inp):
  if not x['plan']['recomputed'] or i>z:continue
  k=int(round((x['stamp']-a[0]['stamp'])/1e9*30))
  f=np.stack([rgb(p.with_suffix('')/h['images']['model']) for h in x['window']])
  q1=np.array(x['q']);an=np.array(x['plan']['anchor']);y,b,c=demo(k)
  g=f.copy();g[:,1]=y[:,1];top=f.copy();top[:,0]=y[:,0]
  paths={}
  for name,(u,v,w) in dict(field=(f,q1,an),jaw=(f,np.r_[q1[:6],b[6]],an),arm=(f,np.r_[b[:6],q1[6]],an),wrist=(g,q1,an),overhead=(top,q1,an),anchor=(f,q1,c),demo=(y,b,c)).items():
   end=pred(u,v,w)[-1]
   paths[name]=fmt([*deg(end)[[1,4,5]],end[6]])
  blocks.append(dict(i=i,k=k,jaw=fmt([q1[6],b[6]]),paths=paths))
 near=[]
 for j,e in enumerate(meta['episodes']):
  if e['split']!='train':continue
  u=e['start'];ss=slice(u,u+65);ref_q=np.array(Q[ss]);err=max(abs(deg(q[0]-ref_q[0])))
  if err>5:continue
  coords=wood(I[u,1])
  if not coords:continue
  idx=np.flatnonzero(pose(ref_q)[:,2]<=45)
  low=np.flatnonzero(T[ss,6]<50)
  near.append([j,fmt(err),fmt(coords),fmt(ref_q[0,6]),None if not len(idx) else fmt(deg(ref_q[idx[0]])),None if not len(low) else fmt(deg(ref_q[low[0]]))])
 out.append(dict(blocks=blocks,near=near,ref45=fmt(deg(Q[lo+28])),at45=fmt(deg(q[z])),t45=z))
print(json.dumps(out))
