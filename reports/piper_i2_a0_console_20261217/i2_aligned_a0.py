"""I2 A0 streaming inference. No drivers, no action dispatch."""
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit, softmax
import torch

from catalog import WORK
from i1_eef_ik import fk, solve
from i1_policy import I1Predictor
from i2_wrist_policy import I2Predictor, INTENTS, align_states

def vec(frame):
    top,wrist=frame
    def gray(x):
        return cv2.cvtColor(x.transpose(1,2,0),cv2.COLOR_RGB2GRAY).astype(np.float32)
    def grid(x,cols,rows):
        return cv2.resize(x,(cols,rows),interpolation=cv2.INTER_AREA).ravel()
    w=gray(wrist)
    # Preserve the handle silhouette relative to the two pads.
    crop=w[54:144,36:168]
    heat=1/(1+np.exp((crop-78)/16))
    raw=grid(heat,22,15)
    strip=heat.reshape(6,15,132).mean(1)
    axis=np.linspace(-1,1,132)
    norm=strip/(strip.sum(1,keepdims=True)+1.)
    moments=np.r_[norm@axis,norm@(axis**2),strip.mean(1)]
    return np.r_[raw,2*moments,grid(w,12,9)/130,grid(gray(top),16,12)/145].astype('f')

def feature(v0,v1):
    return np.r_[v0,(v0[:348]-v1[:348])*.42]

def contact_design(v,width):
    # RBF width coordinates and a compressed spatial wrist silhouette.
    pad=v[:,:330].reshape(-1,5,3,11,2).mean((2,4)).reshape(len(v),-1)
    enc=np.exp(-.5*((width[:,None]-np.arange(0,81,5))/5.)**2)
    return np.c_[np.ones(len(v)),2*enc,pad,v[:,330:348]*.4]

def geometry(v,width,xyz):
    return np.c_[contact_design(v,width), (xyz-[210,190,30])/[35,40,22]]

def history_update(total,previous,contact,width,last):
    # Expected sustained contact from adjacent observations, without a binary test.
    return total+previous*contact*np.exp(-abs(width-last)/12.)


class Memory:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as source:
            self.__dict__.update({k: source[k] for k in source.files})
        pose=np.c_[self.x/[22,22,14],self.r.reshape(-1,9)/.32]
        self.indicator=np.eye(8)[self.stage]
        self.device=device
        self.tables=[]
        for a in (pose,self.v[:,:348],self.v[:,348:]):
            t=torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=torch.float64)
            self.tables.append((t,(t*t).sum(1)))
        del self.v
        self.closed=self.closed.astype(float)
        self.logweight=np.log(self.weight)
        self.reset()

    def distances(self,pose,v):
        result=[]
        for a,(mat,norm) in zip((pose,v[:348],v[348:]),self.tables):
            row=torch.as_tensor(a,dtype=mat.dtype,device=self.device)
            result.append((norm+row.dot(row)-2*torch.mv(mat,row)).clamp_min_(0))
        return torch.stack(result).cpu().numpy()

    def observe(self, frames, feedback, params):
        v=feature(vec(frames[-1]),vec(frames[-4]))
        q=np.asarray(feedback,dtype=float)
        x,r=fk(q[:6])
        pose=np.r_[x/[22,22,14],r.ravel()/.32]
        design=geometry(v[None],q[None,6],x[None])
        contact=expit(design@self.coef)[0]
        aux=expit(design@self.aux.T)[0]
        dp,dw,dv=self.distances(pose,v)
        z=x,r,contact,aux,q[6],dp,dw/2.8**2,dv/2.4**2,((q[6]-self.width)/14.)**2
        return self.step(z,params)

    def reset(self):
        self.prior=np.eye(8)[0]
        self.total=self.previous=self.last=0.

    def step(self,z,params):
        x,r,contact,aux,width,dpose,dw,dv,da=z
        wrist,correction,blend,vote=params
        self.total=history_update(self.total,self.previous,contact,width,self.last)
        self.previous,self.last=contact,width
        progress=expit(self.progress@[1.,np.log1p(self.total)])
        # Model outlying poses with a heavy-tailed phase likelihood.
        z2=dpose+wrist*dw+dv+da
        nearest=np.full(8,np.inf)
        np.minimum.at(nearest,self.stage,z2)
        score=-.5*(z2-nearest[self.stage])+self.logweight
        grasp=contact+(1-contact)*progress
        context=np.r_[1-progress,1-progress,grasp,np.repeat(progress,5)]
        # A learned transition prior and soft contact evidence. Every phase
        # retains support, including returns to alignment after failed contact.
        prior=.97*(self.prior@self.mat)+.03/8
        logp=np.log(prior)+np.log(context+1e-6)-5*np.log1p(nearest/10.)
        logp[2]+=np.log(.012+grasp)
        logp[0]+=np.log(.08+1-contact)
        logp[1]+=np.log(.2+1-contact)
        match=softmax(score+logp[self.stage])
        stage=np.einsum("i,ij->j",match,self.indicator)
        self.prior=stage
        # Continuous handoff, no minimum dwell, width cutoff or latch.
        post=stage[2]*grasp+stage[3:].sum()
        mean=np.einsum("i,ijk->jk",match,self.move)
        err=np.einsum("i,ij->j",match,self.x)-x
        precision=1/(1+err@err/42**2)
        world=mean+precision*correction*np.arange(1,9)[:,None]/8*err
        return dict(aux=aux,phase=stage,post=post,contact=contact,delta=world@r,
                    closed=np.einsum("i,ij->j",match,self.closed),blend=blend,vote=vote)

def fuse(row,front,back):
    a,p=front
    b,q=back
    alpha=row['post']
    rel=(1-alpha)*a+alpha*b
    rel[:,:3]+=row['blend']*(row['delta']-rel[:,:3])
    prob=(1-alpha)*p+alpha*q
    intent=prob[:,1:3].sum(1)
    aux=row['vote']
    front_vote=aux*row['aux']+(1-aux)*(.68*intent+.32*row['closed'])
    score=(1-alpha)*front_vote+alpha*(.92*intent+.08*row['closed'])
    # Binary argmax, same Pika targets as the source profile.
    binary=np.stack([1-score,score],1).argmax(1)
    labels=np.where(binary,1+prob[:,1:3].argmax(1),3*prob[:,[0,3]].argmax(1))
    return rel,labels


class AlignedPredictor(I2Predictor):
    def __init__(self, profile, *, device="cuda"):
        self.memory=None
        super().__init__(profile,device=device)
        self.params=profile["aligned_a0"]["params"]
        self.memory=Memory(WORK/profile["aligned_a0"]["path"],self.model.state_center.device)
        self.fit=None
        self.reset_history()

    def _discard_plan(self):
        super()._discard_plan()
        if self.memory is not None:
            self.memory.reset()

    @staticmethod
    def branch(o,images,rows):
        tr=o.training
        meta=o.spec.metadata
        obs=tr.normalize(rows[None],o.model.mode,meta["state_center"],meta["state_scale"],
                         o.spec.motion["delta_scale"],tr.geom)
        if o.close_windows:
            prior=list(o.close_history)
            o.block_prior=[2.*sum(prior[-n:])/n for n in o.close_windows]
            obs[0,:len(o.block_prior)]=o.block_prior
        if o.graph is None:
            device=o.model.state_center.device
            arm,logits=o._forward(torch.as_tensor(images,device=device),torch.as_tensor(obs,device=device))
        else:
            o.static_rgb.copy_(torch.from_numpy(images),non_blocking=True)
            o.static_obs.copy_(torch.from_numpy(obs),non_blocking=True)
            o.graph.replay()
            arm,logits=o.static_outputs
        return arm,logits.softmax(-1)

    @torch.inference_mode()
    def _rollout(self,images,feedback,anchor):
        if self.memory is None:
            return super()._rollout(images,feedback,anchor)
        front=self.branch(self,images,self.rows)
        back=self.branch(self.post,images,self.rows)
        row=self.memory.observe(images[0],feedback,self.params)
        def decode(out):
            return out[0].cpu().numpy().astype(float),out[1].cpu().numpy()
        rel,jaw=fuse(row,decode(front),decode(back))
        self.intents=[INTENTS[i] for i in jaw]
        self.info=dict(policy_stage="A0",phase_weights=row["phase"].tolist(),
                       post_weight=float(row["post"]),contact_score=float(row["contact"]),
                       wrist_delta_mm=(rel[-1,:3]-front[0].cpu().numpy()[-1,:3]).tolist())
        return np.column_stack([solve(feedback[:6],rel),self.targets[jaw]])

    def predict_window(self,pixels,query,stamps,sequences):
        self.rows,missing=align_states(stamps,query["state_rows"])
        result=I1Predictor.predict_window(self,pixels,query,stamps,sequences)
        self.trace.update(state_rows=self.rows.tolist(),missing_state_indices=missing,
                          state_feedback_ns=query.get("state_feedback_ns"))
        if self.trace["ready"]:
            intent=self.intents[self.trace["offset"]]
            self.trace.update(self.info,jaw_intent=intent,jaw_plan=self.intents,
                              prior_steps=len(self.post.close_history),
                              prior_close_features=list(self.post.block_prior))
            self.post.close_history.append(intent in ("CLOSE","HOLD"))
        return result
