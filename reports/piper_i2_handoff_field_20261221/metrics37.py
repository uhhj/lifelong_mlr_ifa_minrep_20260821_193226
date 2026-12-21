from pathlib import Path
import numpy as np,json,base64,zlib
def private(k):
    x=json.loads(Path('z37_'+k+'.out').read_bytes())
    try:x=json.loads(x)
    except:pass
    return x
traces=json.loads(zlib.decompress(base64.b64decode(private('trace'))))
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/'piper_i2_jointview_release_20261221'))
from fk25 import fk
import cv2
class Trial:
    def __init__(self,i):
        r=self.r=traces[i];self.i=i;self.y=y=r['rows'];self.n=len(y);self.t0=r['start']['mono_ns']
        h=lambda k:np.array([z[k] for z in y],float)
        self.month=r["wall"][11:19]
        self.a=h('measured_at_send');self.q=h('q');self.p=h('p');self.u=h('sent')
        self.x,self.rot=fk(self.a[:,:6])
        self.fx=fk(self.q[:,:6])[0];self.px=fk(self.p[:,:6])[0];self.ux=fk(self.u[:,:6])[0]
        self.w=self.a[:,6];self.goal=self.u[:,6];self.ch=np.where(np.diff(self.goal)!=0)[0]+1
        self.t=self.sec(h('mono_ns'));self.cam=self.sec(h('stamp'))
        self.g=self.sec(np.array([z['measured_at_send_ns']['gripper_ns'] for z in y],dtype=np.int64))
        self.gt=self.sec(np.array([z['grip']['stamp_ns'] for z in y],dtype=np.int64))
        self.us=self.sec(np.array([z['usb'].get('usb_written_ns')or self.t0 for z in y],dtype=np.int64))
        self.ma=np.array([z['grip']['current_ma'] for z in y])
        self.phase=self.plan('m6_stage');self.jaw=self.plan('jaw_logits');self.arm=self.plan('arm_model')
        self.active=self.plan('pick4_active',False);self.stage=self.plan('settle_phase');self.hw=self.plan('settle_hold')
        self.sw=self.plan('settle_weights')
        self.d=self.t[-1]
        self.mode=self.plan('handoff_mode')
        self.ms=(self.t-self.cam)*1000
        self.pms=(h('predicted_ns')-h('stamp'))*1.e-6
        self.pickscore=np.array([v['plan'].get('pick4_logits',[np.nan,np.nan])for v in y])
        self.in_action=np.flatnonzero(self.active)
        self.c,self.o,self.pu,self.op,self.re=map(int,self.ch[-5:])
        self.ho=int(self.in_action[0])
        self.core=np.array([v['plan'].get('pick4_parent_goal',np.nan)for v in y])
    def plan(self,key,other=None):
        return np.array([u['plan'].get(key,other)for u in self.y])
    def sec(self,t):return (t-self.t0)*1.e-9
    def first(self,q,j=0):return next((int(x)for x in np.flatnonzero(q) if x>=j),None)
    def runs(self,value):
        return [(j,round(self.t[j],3),z) for j,z in enumerate(value)if not j or value[j-1]!=z]
    def summary(self,idx):
        print(self.i+1,'idx t  xyz  target actual current  dy dz  mode   scores')
        for j in idx:
            p=self.x[j];v=self.px[j]-self.fx[j]
            print('%4d %5.2f %4d %4d %4d %2d %5.1f %5d %+4.1f %+4.1f %d %s'%(j,self.t[j],*p.round(),self.goal[j],self.w[j],self.ma[j],v[1],v[2],self.phase[j],self.stage[j]),np.round(self.jaw[j],1).tolist()if self.i!=3 else '')
def images():
    db={}
    db=private('scene')
    return db
def get(db,i,j):
    return cv2.imdecode(np.frombuffer(base64.b64decode(db[f'{i}_{j}']),np.uint8),1)
"""Compare camera-relative extension, inferred goals, serial-write times and measured response."""

gapdb=private('gap')
def getgap(i):
 r=Trial(i)
 data=np.full((r.n,3),np.nan)
 for j,row in gapdb[i]['samples']:
    data[j]=[w[1] if w[1] else np.nan for w in row]
 return data

def smooth(i):
    r=Trial(i)
    cells=getgap(i);z=np.full(r.n,np.nan)
    k=np.flatnonzero((cells>0).sum(1)>=2)
    z[k]=np.nanmedian(cells[k],axis=1)
    def med(y):return np.nanmedian(y) if np.isfinite(y).sum()>=3 else np.nan
    return z,np.array([med(z[max(0,j-5):j+1]) for j in range(len(z))])
