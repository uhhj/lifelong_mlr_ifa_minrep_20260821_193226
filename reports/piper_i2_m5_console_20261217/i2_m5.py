"""Frozen M4 inference and the field-replayed M5 correction."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from i1_eef_ik import fk,solve
from i2_release_m4 import M4Predictor
from catalog import WORK

def match(a,b,box,dx,dy):
    x,y,r,t=box
    l,h=max(0,x-dx),max(0,y-dy)
    score=cv2.matchTemplate(b[h:t+dy,l:r+dx],a[y:t,x:r],cv2.TM_CCOEFF_NORMED)
    _,val,_,(i,j)=cv2.minMaxLoc(score)
    return [i+l-x,j+h-y,round(val,3)]

def gray(v):
    return cv2.cvtColor(v.transpose(1,2,0),cv2.COLOR_RGB2GRAY)
def observed(views):
    return np.median([[gray(v[0]),gray(v[1])] for v in views],axis=0).astype('uint8')

def estimate(bank,q,views):
    pose,refs=bank
    order=np.argsort(np.linalg.norm(pose-q[:6],axis=1))[:7]
    ref=observed(views)
    obs=[]
    for j in order:
        # Predominantly vertical shifts of arm silhouette, stationary drawer and wrist handle.
        arm=match(refs[j][0],ref[0],(22,31,62,64),18,18)
        scene=match(refs[j][0],ref[0],(76,19,100,43),15,20)
        handle=match(refs[j][1],ref[1],(11,34,51,75),35,46)
        obs.append([arm[1],scene[1],handle[1],arm[2],handle[2]])
    arm,scene,handle,ka,kh=np.median(obs,axis=0)
    return [arm,scene,handle,ka,kh]

def rod(base,im):
    return np.array(match(base,gray(im),(78,45,122,92),42,52))

class Correction:
    def __init__(self,bank,q,views):
        self.bank=bank
        self.initial=estimate((bank['poses'],bank['refs']),q,views)
        arm,scene,handle,sa,sh=self.initial
        # Continuous agreement across the two cameras. A changed object alone
        # is not evidence of a different arm pose.
        drift=max(0.,-(arm-scene)*handle)*sa*sh/55.
        self.bias=drift**4/(1+drift**4)
        diff=np.rad2deg(bank['poses']-q[:6])
        w=np.exp(-.5*((diff/[5,5,5,6,6,7])**2).sum(1))
        self.path=np.einsum('i,ijk->jk',w/w.sum(),bank['paths'])
        self.xyz,_=fk(self.path)
        self.retry=0.
        self.obs=np.zeros(2)
        self.closed=False
        self.urgency=0.
        self.last=None
        self.tail=np.zeros(6)
        self.resid=None

    def acknowledge(self,goal):
        # Feed back only the actual dispatch edge, including a skipped offset.
        if goal==5 and not self.closed:
            self.last=self.resid.copy()
        if goal==55 and self.closed:
            self.retry=self.miss
            self.obs=self.last.copy()
        self.closed=goal==5

    def plan(self,q,p,im,kind,phase,retry=True,view=True):
        # Causal state only: the image and contact evidence of this query.
        x,r=fk(q[:6])
        hit=rod(self.bank['base'],im)
        residual=hit[:2]-self.bank['center']
        self.miss=kind[2]
        self.resid=residual
        # Blend toward the measured training path, with the M4 jaw untouched.
        active=(phase[0]+phase[1])*kind[0]
        a=self.bias*float(view)
        b=self.retry*float(retry)
        strength=(1.-(1.-a)*(1.-b))*active
        self.urgency=strength
        if not strength and not self.tail.any():return p
        frac=np.arange(1,len(p)+1)/8.
        # Use the nominal M4 approach distance, never time-index a demonstration.
        raw,rr=fk(p[:,:6])
        prog=np.interp(raw[:,1],self.xyz[:,1],np.arange(len(self.path)))
        refq=np.column_stack([np.interp(prog,np.arange(len(path)),path) for path in self.path.T])
        ref,rot=fk(refq)
        dx=ref-raw
        dx[:,1]=(self.xyz[-1,1]-raw[:,1])*np.exp(-((raw[:,1]-200)/23)**2)*.36
        dr=R.from_matrix(rr.swapaxes(-1,-2)@rot).as_rotvec()
        # Damped inverse image motion compensates the last missed rod location.
        J=self.bank['J']
        err=.55*b*self.obs+(1.-.55*b)*residual
        # The image Jacobian is local to closing. Reduce its influence far
        # from the rod. Project the motion left after the pose correction.
        local=np.exp(-((x[1]-self.xyz[-1,1])/38.)**2)
        base=np.c_[.22*dx,.055*dr*100.]
        projected=err+base@J
        step=-projected@np.linalg.solve(J.T@J+2*np.eye(2),J.T)
        gain=(.20+.16*b)*hit[2]**2*local
        cmd=strength*(base+gain*step)
        cmd[:,3:]/=100.
        # Interpolate the differential, not the absolute M4 trajectory.
        adj=cmd+(1-frac[:,None])*(self.tail-cmd[:1])
        self.tail=adj[-1].copy()
        move=raw-x+adj[:,:3]
        newrot=rr@R.from_rotvec(adj[:,3:]).as_matrix()
        rel=np.c_[move@r,R.from_matrix(r.T@newrot).as_rotvec()]
        return np.c_[solve(q[:6],rel),p[:,6]]

class M5Predictor(M4Predictor):
    def __init__(self,profile,*,device='cuda'):
        self.bank=None
        self.corrector=None
        super().__init__(profile,device=device)
        with np.load(WORK/profile['field_m5']['bank'],allow_pickle=False) as b:
            self.bank=dict(b)
        self.reset_history()

    def _discard_plan(self):
        super()._discard_plan()
        self.corrector=None

    def _rollout(self,images,feedback,anchor):
        base=super()._rollout(images,feedback,anchor)
        if self.bank is None:
            return base
        q=np.asarray(feedback,dtype=float)
        if self.corrector is None:
            self.corrector=Correction(self.bank,q,images[0])
        ctl=self.corrector
        out=ctl.plan(q,base,images[0,-1,1],self.info['handle_scores'],self.info['phase_weights'])
        self.info.update(policy_stage='M5',m5_weight=float(ctl.urgency),m5_drift=float(ctl.bias),
                         m5_start=list(map(float,ctl.initial)),m5_rod=ctl.resid.tolist(),
                         m5_previous_miss=ctl.obs.tolist(),m5_retry=float(ctl.retry))
        return out

    def predict_window(self,pixels,query,stamps,sequences):
        result=super().predict_window(pixels,query,stamps,sequences)
        if self.trace['ready']:
            self.corrector.acknowledge(result[6])
        return result
