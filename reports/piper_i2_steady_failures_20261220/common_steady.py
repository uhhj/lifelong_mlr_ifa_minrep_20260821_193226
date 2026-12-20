"""Analyze five Steady runs, two E15 failures and one successful M7 using immutable logs."""
from pathlib import Path
import json,math,hashlib,datetime,sys
from collections import Counter
import numpy as np
s=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(s))
from i1_eef_ik import fk
logs=s.parent/'policy_runs'
TAGS=["20261220_150317","20261220_150417","20261220_150631","20261220_150738","20261220_150902","20261220_133503","20261220_134807","20261217_205040"]
SHA=["884f7dd15e6f9e2a789c3af1f4ae85193c853596d6be03cc91e099080fc0a921","91fa7c3f0b7b20f5b2eb8ceac0a0ccce9986b8a78d05d7d055c6e6330aafacfa","12c0698faa8936d82c4e780bc1e8c7053e3cfcca82e8ddadbc36646f7d5c76a1","3efd0e60c8d559e5a667f9f1f6bf9892879b3d336451018678f9ebc040744b6e","7de73f987d4501ab04a925b10ff9b2ef35d69719e26348182746270215252608","1a65f6a99517355d55d98df42670663e5abc9b5ae7c0be6c9e65204726008b00","5d93dd5b1ea32e437e347fdb77d4c8dc1eee74c9d4d778a9664a6b327e70b4f7","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3"]
INPUT=["693377500515b8500dc9246a38649fee86f697c4b336cdabe410899e290b1dd9","112b61053b10cd26238d3a09d1c0a74f403e48affc81d5587f6906aee9cdd216","99d816180133a25b1d5716308590ac5240b1adb06fdd8cc00003054e71079e57","40442ba4fbd108de4b1c177c6c6f37f4e64b2f1d9cb228b18f9b230e09057c71","88cf01608759a882e6d01cbde1e06824fc5a50129c00bf4cc0eb714d2057774d","17daa90d2edc3f7c15e4b213268a254c618be6e09730bc7b61a1205fcfec55a0","d3d53895087687838c1ad31e4a6205dfda98950b1589cadcb3c4ee3d7f4d774a","c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89"]
paths=[next(logs.glob(t+'_*I2-*.jsonl'))for t in TAGS]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v)for v in p.open('rb')if v.strip()]
def rnd(x,d=2):return np.asarray(x,dtype=float).round(d).tolist()
def show(x):print(json.dumps(x,default=lambda z:z.tolist(),ensure_ascii=False,allow_nan=False))
def wall(v):return datetime.datetime.fromtimestamp(v*1e-9,datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S.%f')[:-3]
def ang(a,b):return np.rad2deg(np.arccos(np.clip(((a*b).sum(axis=(-1,-2))-1)*.5,-1.,1.)))
class Trial:
 def __init__(self,i):
    p=self.path=paths[i]
    assert digest(p)==SHA[i]
    rows=lines(p)
    self.start_ns=t=next(x['mono_ns']for x in rows if x['event']=='start')
    self.end=rows[-1]
    self.header=rows[0]
    self.wall_ns=self.header['wall_ns']+t-self.header['mono_ns']
    self.a=a=[x for x in rows if x.get('sent')]
    n=self.n=len(a)
    self.q,self.p,self.u,self.m=[np.array([x[k]for x in a])for k in ('q','p','sent','measured_at_send')]
    self.x,self.r=fk(self.q[:,:6])
    self.pred,self.rp=fk(self.p[:,:6])
    self.sent,self.ru=fk(self.u[:,:6])
    self.mx,self.mr=fk(self.m[:,:6])
    self.c=c=int(np.where(self.u[:,6]==5)[0][0])
    self.usb_ns=a[c]['pika_17_dispatch']['usb_written_ns']
    self.t=np.array([(x['stamp']-self.usb_ns)/1.e9 for x in a])
    self.tm=np.array([(x['send_started_ns']-self.usb_ns)/1.e9 for x in a])
    self.amps=np.array([x['gripper_at_image']['current_ma'] for x in a])
    self.phase=np.array([x['i1_plan']['m6_stage']for x in a])
    self.age=np.array([(x['send_started_ns']-x['stamp'])/1.e6 for x in a])
 def at(self,t):return int(np.argmin(abs(self.t-t)))
 def depth(self,y):return int(np.argmin(abs(self.x[:self.c+1,1]-y)))
 def inputs(self):
    p=self.path.with_suffix('')/'inputs.jsonl'
    assert digest(p)==INPUT[paths.index(self.path)]
    self.video=lines(p)
    by={w['stamp']:w for w in self.video}
    return [by[z['stamp']] for z in self.a]
def load_at(b):
    k=np.flatnonzero((b.u[:,6]==5)&(b.amps<-800)&(b.q[:,6]<16))
    return int(k[0]) if len(k) else None
def opened(b,k):
    return next((j for j in range(k+1,b.n) if b.u[j,6]==55),b.n)
def first_y(b,k,end,mm):
    return next((j for j in range(k,end)if b.x[j,1]<mm),end)
def pathidx(start,stop,y,X):return int(start+np.argmin(abs(X[start:stop+1,1]-y)))
