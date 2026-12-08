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
def diffs(x,q,a,k):
 y,b,c=demo(k)
 mix=x.copy();mix[:,1]=y[:,1]
 top=x.copy();top[:,0]=y[:,0]
 res={}
 for name,(u,v,w) in dict(field=(x,q,a),wrist=(mix,q,a),overhead=(top,q,a),images=(y,q,a),state=(x,b,a),jaw=(x,np.r_[q[:6],b[6]],a),arm=(x,np.r_[b[:6],q[6]],a),demo=(y,b,c)).items():
  p=pred(u,v,w)
  res[name]=fmt([*deg(p[-1])[[1,3,4,5]],p[0,6],p[:,6].min()])
 return res
out=[]
for p in files:
 r,s,a,inp,ims=trials(p)
 assert r[0]['policy']['sha256']==sha
 def field(i):
  x=inp[i];return np.stack([rgb(p.with_suffix('')/h['images']['model']) for h in x['window']]),np.array(x['q']),np.array(x['plan']['anchor'])
 q=np.array([x['q'] for x in a]);xyz=pose(q)
 t=np.array([(x['stamp']-s['mono_ns'])/1e9 for x in a])
 raw=np.array([x['p'] for x in a])
 calc=[];blocks=[];zmin=int(np.argmin(abs(xyz[:,2]-5)))
 for i,x in enumerate(inp):
  pl=x['plan']
  if pl['recomputed']:
   block=pred(*field(i));blocks.append([i,round(float(t[i]),3),fmt(deg(block[-1])),fmt(min(block[:,6]))])
  calc.append(block[pl['offset']])
 delta=np.abs(raw-np.array(calc))
 near=[]
 for z in [55,45,30,20,10,5]:
  k=int(np.argmin(abs(xyz[:,2]-z)));d=int(np.argmin(abs(pose(Q[lo:lo+46])[:,2]-z)+np.where(np.arange(46)<18,1000,0)))
  near.append([z,k,round(float(t[k]),3),d,fmt(deg(q[k])),fmt(deg(Q[lo+d])),fmt(wood(ims[k,1])),fmt(wood(I[lo+d,1]))])
 out.append(dict(replay_max=fmt(delta.max(axis=0)),blocks=blocks,near=near,start=diffs(*field(0),0),low=diffs(*field(zmin),44),low_idx=zmin,
   time_s_and_z_mm=fmt([t[zmin],xyz[zmin,2]]),sourced=hashlib.sha256(p.read_bytes()).hexdigest()))
own=Q[lo].copy();res=[]
for k in range(0,48,8):
 x,q,a=demo(k)
 teacher=pred(x,q,a);roll=pred(x,q,own);own=roll[-1]
 res.append([k+7,fmt(deg(T[lo+k+7])),fmt(deg(teacher[-1])),fmt(deg(own)),fmt([teacher[0,6],teacher[:,6].min()])])
print(json.dumps({'runs':out,'demo':res}))
