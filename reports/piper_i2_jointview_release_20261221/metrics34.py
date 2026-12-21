from pathlib import Path
import numpy as np,json,base64,zlib
def private(k):
    x=json.loads(Path('t34_'+k+'.out').read_bytes())
    try:x=json.loads(x)
    except:pass
    return x
traces=json.loads(zlib.decompress(base64.b64decode(private('trace'))))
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
    for p in Path.cwd().glob('t34_scene*.out'):
        db.update(private(p.stem[4:]))
    return db
def get(db,i,j):
    return cv2.imdecode(np.frombuffer(base64.b64decode(db[f'{i}_{j}']),np.uint8),1)
if __name__=='__main__':
    db=images()
    for i in range(4):
        r=Trial(i)
        keys=sorted(int(k.split('_')[1])for k in db if k.startswith(str(i)+'_'))
        tiles=[]
        for j in keys:
            im=get(db,i,j)
            if j==0:print(im.shape)
            a=cv2.resize(im,(464,174),interpolation=cv2.INTER_AREA)
            b=np.full((23,464,3),20,np.uint8)
            cv2.putText(b,f'#{i+1}   {j}   {r.cam[j]:.2f}s   {r.w[j]:.1f}mm   -> {r.goal[j]:g}',(6,17),0,.53,(240,245,255),1,cv2.LINE_AA)
            tiles.append(np.vstack([b,a]))
        for u in range(0,len(tiles),12):
            batch=tiles[u:u+12]
            while len(batch)%3:batch.append(tiles[0]*0)
            c=np.vstack([np.hstack(batch[j:j+3])for j in range(0,len(batch),3)])
            cv2.imwrite(f'vis34_{i}_{u//12}.jpg',c,[1,94])
