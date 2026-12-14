"""B3 offline pose residual and release-time retry policy. No device imports."""
from pathlib import Path
import json
import numpy as np
from i1_eef_ik import fk,solve,_exp
from b3_state5_policy import DrawerPredictor
ROOT=Path(__file__).resolve().parent

def logrot(R):
    v=np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)*.5
    s=np.linalg.norm(v,axis=-1)
    theta=np.arctan2(s,(np.trace(R,axis1=-2,axis2=-1)-1)*.5)
    return v*(theta/np.maximum(s,1e-12))[...,None]

def relative(q0,Q):
    p,R=fk(q0)
    x,A=fk(Q)
    return np.concatenate([np.einsum('...ki,...ij->...kj',x-p[...,None,:],R),
                           logrot(R.swapaxes(-1,-2)[...,None,:,:]@A)],axis=-1)

def phi(state,pred,prior):
    # World-space features, with common scales for the three translation axes.
    p,R=fk(state[...,:6])
    end,A=fk(pred[...,-1,:6])
    rot=R[...,-1,:,:]
    delta=end-p[...,-1,:]
    base=np.concatenate([prior*2.,state[...,[-1],6]/25.,
        (p[...,-1,:]-p[...,0,:])/15.,logrot(rot@R[...,0,:,:].swapaxes(-1,-2))/.18,
        delta/16.,logrot(A@rot.swapaxes(-1,-2))/.16],-1)
    # Preserve invariance to most placement variation. Depth and height are learned in context.
    return np.concatenate([base,rot[...,:,:2].reshape(*rot.shape[:-2],6)/.38,
         p[...,-1,:]/np.array([80.,80.,32.])],-1)

def kernels(x,centers,radius):
    d=np.sum(x*x,-1)[...,None]+np.sum(centers*centers,-1)-2*x@centers.T
    return np.exp(-np.maximum(0,d)*(.5/radius**2))

def visual(frame):
    # At the original 192x144 camera calibration, exposed drawer interior is warm.
    # Robust signed chroma over horizontal bands away from the gripper LEDs.
    crop=frame[21:31,85:100].astype(np.float32)
    return np.median(crop[:,:,0]-crop[:,:,2],axis=1).reshape(5,2).mean(axis=1)

def appearance(history):
    return np.median(np.stack([visual(frame) for frame in history]),axis=0)

def distances(feat,centroids):
    # Restrict specular/LED influence by the observed range of the two classes.
    low,high=np.min(centroids,axis=0),np.max(centroids,axis=0)
    x=np.clip(feat,low,high)
    return np.linalg.norm(x-centroids,axis=1)

def route(w,targets,last_intent,had_grip,features,centroids):
    # Choose a predictor at the existing chunk boundary. Never block or inject commands.
    close,opened=targets[1],targets[0]
    centers=np.array([close,(close+opened)/2,opened])
    returned=int(np.argmin(abs(centers-w)))==2
    no_progress=int(np.argmin(distances(features,centroids)))==0
    return bool(had_grip and last_intent in ('RELEASE','OPEN') and returned and no_progress)

class GraspPredictor(DrawerPredictor):
    """Frozen heads with an optional residual and a causal, feedback-based return to J35."""
    def __init__(self,profile,*,device='cuda',bundle=None,geometry=True,retry=True):
        self.config=None
        self.resume=None
        self.diagnostics={}
        self.geometry=geometry
        self.retry=retry
        self.last_intent=None
        self.observed_grip=False
        super().__init__(profile,device=device)
        self.config=dict(np.load(bundle or ROOT/'candidate.npz',allow_pickle=False))

    def _discard_plan(self):
        super()._discard_plan()
        self.last_intent=None
        self.observed_grip=False

    def predict_window(self,pixels,query,stamps,sequences):
        self.diagnostics={}
        self.resume=None
        # A disjoint valid window invalidates old goals, not the physical grasp phase.
        # The inherited scheduler still verifies continuity, ordering and acknowledgement.
        if (self.retry and self.post is not None and self.last_stamp and self.history
            and not query.get('reset_history') and not query.get('real_window_recovery')
            and query['execution']==self.execution and len(stamps)==8 and self.last_stamp not in stamps):
            self.resume=(list(self.post.close_history),self.handoff_pending,self.in_post,
                         self.last_intent,self.observed_grip)
        try:
            result=super().predict_window(pixels,query,stamps,sequences)
        finally:
            self.resume=None
        if self.trace['ready']:
            self.last_intent=self.trace['jaw_intent']
            if self.handoff_pending and query['q'][6]<(self.targets[0]+self.targets[1])/2:
                self.observed_grip=True
            self.trace['grasp']=dict(self.diagnostics)
        return result

    def _rollout(self,images,feedback,anchor):
        if self.config is None:return super()._rollout(images,feedback,anchor)
        if self.resume is not None:
            past,self.handoff_pending,self.in_post,self.last_intent,self.observed_grip=self.resume
            self.post.close_history.clear()
            self.post.close_history.extend(past)
            self.diagnostics['phase_preserved']=True
        if self.retry and self.in_post:
            appearance_now=appearance(images[0,:,0].transpose(0,2,3,1))
            cls=self.config['centroids']
            self.diagnostics['scene_distance']=distances(appearance_now,cls).round(2).tolist()
            if route(feedback[6],self.targets,self.last_intent,self.observed_grip,appearance_now,cls):
                self.diagnostics['retry']=True
                self.handoff_pending=self.in_post=self.observed_grip=False
                self.last_intent=None
                self.post.close_history.clear()
        raw=super()._rollout(images,feedback,anchor)
        if not (self.in_post and self.geometry):return raw
        prior=np.asarray(self.post.block_prior)/2.
        x=phi(self.rows.astype(float),raw,prior)
        k=kernels(x,self.config['centers'],float(self.config['radius']))
        correction=(k@self.config['weights']).reshape(8,6)
        q=np.asarray(feedback[:6])
        pose=relative(q,raw[:,:6])
        out=raw.copy()
        out[:,:6]=solve(q,pose+correction)
        self.diagnostics['delta_mm_deg']=[round(float(np.linalg.norm(correction[-1,:3])),3),
                    round(float(np.rad2deg(np.linalg.norm(correction[-1,3:]))),3)]
        return out
