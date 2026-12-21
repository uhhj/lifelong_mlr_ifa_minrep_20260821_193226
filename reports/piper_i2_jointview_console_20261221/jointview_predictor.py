"""I2 frozen Steady, Settle-Held and Sustain with the validated JointView 900 pickup readout."""
import torch
from i1_eef_ik import fk
from settle_predictor import SettleHeld
from catalog import WORK, digest
import numpy as np
import cv2
def top(rgb):
    r,g,b=rgb[49:97,36:91].astype('f').transpose(2,0,1)
    mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
    _,_,comp,pts=cv2.connectedComponentsWithStats(mask,8)
    choices=[(n,x+36,y+49)for (_,_,wi,he,n),(x,y)in zip(comp[1:],pts[1:])if 22<n<=300 and wi<20 and he<21]
    return max(choices)[1:] if choices else (np.nan,np.nan)
def wrist(rgb):
    r,g,b=rgb[52:,18:175].astype('f').transpose(2,0,1)
    m=((r-b>14)&(r>g-2)&(g>b+5)&(r>34)).astype(np.uint8)
    a=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8)),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,bb,cents=cv2.connectedComponentsWithStats(a,8)
    candidates=[]
    for k in range(1,n):
        x,y,w,h,v=map(int,bb[k]);u,l=cents[k]+[18,52]
        if not (110<v<4200 and 9<=w<=88 and 7<=h<=75):continue
        density=v/(w*h)
        priority=v*density**.5*np.exp(-.5*(((u-106)/70)**2+((l-107)/60)**2))
        candidates.append([priority,u,l,w,h,v,density,x+18,y+52])
    best=max(candidates)[1:]if candidates else [106.,117.,0,0,0,0,106.,117.]
    patch=m[40:,42:132]
    mass=np.array([patch[:,j:j+15].mean()for j in range(0,90,15)]+[patch[k:k+13].mean()for k in range(0,52,13)])
    return np.array([*best,*mass],np.float32)
def goal_uv(seq,norm):
    z=np.array([top(x) for x in seq])
    good=z[np.isfinite(z).all(axis=1)]
    return np.median(good,axis=0)if len(good)else norm['uv']
def xy(uv,norm):
    return np.c_[np.ones(len(uv)),np.asarray(uv)-[75.,72.]]@norm['beta']
def current_target(frame,initial,norm):
    # Frame-local detection plus the causal start estimate, both passed to the model.
    u=np.array(top(frame))
    ok=np.isfinite(u).all()
    return np.r_[initial,u if ok else initial,float(ok)].astype('f')

from scipy.spatial.transform import Rotation
from settle_predictor import jac,solve
R0=np.diag([-1.,1.,-1.])
def pose(q):
    p,r=fk(np.asarray(q,float))
    return np.c_[p,Rotation.from_matrix(r@R0).as_rotvec()*100]
def decode(q,v):
    p,r=fk(np.asarray(q,float))
    a=Rotation.from_matrix(r@R0).as_rotvec()
    change=r.transpose(0,2,1)@(Rotation.from_rotvec(a+v[:,3:]/100).as_matrix()@R0)
    u=np.c_[v[:,:3],Rotation.from_matrix(change).as_rotvec()*100]
    return q+np.einsum('nij,nj->ni',solve(jac(q)),u)
def semantic(x):
    # E15 temporal feature, the last wrist embedding, and its actual eight-frame contrast.
    return torch.cat([x[:,1542:2054],x[:,2566:3078],x[:,3590:4102]],dim=1)

class Cursor:
    def __init__(self):
        self.reset()
    def reset(self):
        self.seen=False;self.done=False;self.used=False;self.last=2;self.post=False;self.pick_time=0.
    def route(self,code,part):
        if self.last==1 and code==2:self.done=True
        if code==0:self.seen=True
        if self.seen and self.last==2 and part in (3,4,5)and not self.done:self.used=True
        if code==0:self.used=False
        self.last=code
        self.active=self.used and not self.done
        if not self.active:self.post=False
        return self.active
class Stream:
    def __init__(self,net,cp,norm):
        self.net=net;self.cp=cp;self.norm=norm
        self.reset()
    def reset(self):
        self.c=Cursor();self.initial=None
    def feature(self,x,axes,prior,part,code,ct,h):
        cp=self.cp;norm=self.norm
        z=x.reshape(1,-1).cpu()
        t=(((semantic(z)-cp['mean'])/cp['scale'])@cp['mat']).numpy()
        q=z[0,-56:].numpy().reshape(8,7).astype(float)
        p=pose(np.vstack([q[0,:6],q[7,:6],axes]))
        vv=np.r_[p[1],p[1]-p[0],xy(ct[:2].reshape(1,2),norm)[0],xy(ct[2:4].reshape(1,2),norm)[0],
            ct[4],h,q[:,6]*1000,p[2]-p[1],prior,t[0],(part-3)/2.,float(code==1)]
        return torch.from_numpy(vv.astype('f')[None]),q[-1,:6]
    @torch.inference_mode()
    def step(self,x,tm,axes,prior,part,code,ct,h):
        c=self.c
        f,q=self.feature(x,axes,prior,part,code,ct,h)
        age=float(tm)-c.pick_time if c.post else 0.
        z=self.net(f,torch.tensor([[age]],dtype=torch.float32))[0]
        if c.post:
            delta=z[6:12].numpy()
            blend=float(z[12].sigmoid())
            nxt=2 if z[14]>0 else 1
        else:
            delta=z[:6].numpy()
            blend=0.
            nxt=1 if z[13]>0 else 2
            if nxt==1:c.pick_time=float(tm)
        c.post=nxt==1
        proposed=decode(q[None],delta[None])[0]
        joint=(1.-blend)*proposed+blend*np.asarray(axes)
        return joint,nxt,4 if nxt==1 else part,z.numpy()

    def from_prefix(self,model,pixels,proposal):
        tr=model.trace
        if self.initial is None:self.initial=goal_uv(pixels[:,0],self.norm)
        code=(5.,30.,55.).index(proposal[6])
        part=int(tr['m6_stage'])
        if not self.c.route(code,part):return None
        x,_,tm,_=model.first._input()
        ct=current_target(pixels[-1,0],self.initial,self.norm)
        h=wrist(pixels[-1,1])
        joints,nxt,phase,z=self.step(x[0],float(tm[0]),proposal[:6],tr['jaw_logits'],part,code,ct,h)
        tr.update(pick4_wrist=h[:6].tolist(),pick4_top=ct.tolist(),pick4_logits=z[13:15].tolist(),
                  pick4_blend=float(torch.sigmoid(torch.tensor(z[12])))if self.was_closed else 0.)
        return joints,nxt,phase

class JointView(SettleHeld):
    @torch.inference_mode()
    def __init__(self,profile):
        super().__init__(profile)
        cfg=profile['pick4']
        def path(key):
            p=WORK/cfg[key]['path']
            if digest(p)!=cfg[key]['sha256']:
                raise ValueError('JointView 模型文件摘要不一致 '+key)
            return p
        norm=dict(np.load(WORK/profile['cube_m3']['path']/'norm.npz'))
        net=torch.jit.load(str(path('stream')),map_location='cpu').eval()
        cp=torch.load(path('projection'),weights_only=True,map_location='cpu')
        self.pick4=Stream(net,cp,norm)
        for _ in range(4):net(torch.zeros(1,90),torch.zeros(1,1))
        self.reset_history()

    @torch.inference_mode()
    def reset_history(self):
        super().reset_history()
        if hasattr(self,'pick4'):self.pick4.reset()

    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        if self.first.session!=query['execution']:self.pick4.reset()
        prior=super().predict_window(pixels,query,stamps,sequences)
        tr=self.trace
        if not tr['ready']:return prior
        self.pick4.was_closed=self.pick4.c.post
        picked=self.pick4.from_prefix(self,pixels,prior)
        tr.update(pick4_model='JointView',pick4_step=900,pick4_active=picked is not None,
                  pick4_parent_stage=int(tr['m6_stage']),pick4_parent_goal=prior[6],
                  pick4_parent_arm=tr['arm_model'])
        if picked is None:return prior
        arm,code,part=picked
        mm=(5.,30.,55.)[code]
        q=np.asarray(tr['state_rows'][-1],np.float32)[:6].astype(float)
        tr.update(arm_model='jointview',arm_step=900,policy_stage='MLR+IFA I2 JointView 900',
                  pick4_parent_target=prior[:6],pick4_was_closed=self.pick4.was_closed,
                  m6_stage=int(part),jaw_goal_mm=mm,
                  point=((arm-q)/self.units).tolist()+tr['point'][6:])
        return arm.tolist()+[mm]
