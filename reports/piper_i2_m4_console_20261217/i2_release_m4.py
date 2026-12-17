"""Streaming I2 M4 inference with a frozen M3 intent history. No device I/O."""
import cv2
import numpy as np
import torch
from torch import nn
from scipy.special import expit
from collections import deque
from catalog import WORK
from i1_eef_ik import solve,fk
from i1_policy import I1Predictor
from i2_wrist_policy import INTENTS,align_states
from i2_cube_m3 import M3Predictor

def screen(v):
    im=v.transpose(1,2,0)
    small=cv2.resize(im,(9,7),interpolation=cv2.INTER_AREA).astype(float)
    grey=small.mean(2)
    return np.r_[((grey-grey.mean())/85).ravel(),((small[:,:,0]-small[:,:,2])/55).ravel()]
def features(x,v,w,low,im):
    a=w[:,-1]
    delta=a-w[:,0]
    return np.c_[(x-[214,135,65])/[42,77,55],(x[:,1]-183)/35,(x[:,2]-72)/23,
        v/[17,19,18],np.abs(v)/18,(low-10)/40,(x[:,1]-low)/120,(a-31)/15,
        delta/21,(a-w[:,-4])/10,(a-w[:,-2])/4,w.min(1)/33,w.max(1)/40,
        np.exp(-.5*((a[:,None]-np.arange(5,65,5))/4)**2),im*.23]
def network(n):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,80),
        nn.SiLU(),nn.Linear(80,8+3+3))
def context(st,x,v,low,prior):
    w=st[:,:,-1]
    a=w[:,-1]
    return np.c_[((x-[213,164,36])/[50,86,46]),v/15,low/35,
        a/17,prior/23,(w[:,0]-a)/16,(w[:,-4]-a)/9,(w[:,-2]-a)/4,
        (w.min(1)-a)/16,(w.max(1)-a)/16,
        np.exp(-.5*((a[:,None]-np.arange(4,31,2))/1.6)**2),
        np.exp(-.5*((prior[:,None]-np.arange(4,18,2))/1.7)**2)]
def contact_net(n):
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,40),nn.SiLU(),nn.Linear(40,4))
def recover(pack,refdata):
    hand,ref=refdata['hand'],refdata['ref']
    x=fk(pack['q'][:,:6].astype(float))[0]
    d=((x[:,None]-hand)/[14,25,22])**2
    score=-.5*d.sum(-1)
    weights=np.exp(score-score.max(1,keepdims=True))
    return weights@ref/weights.sum(1,keepdims=True)-x
def holding(pack,refdata):
    width=pack['st'][:,:,6].astype(float).mean(1)
    def density(data):
        return np.mean(np.exp(-.5*((width[:,None]-data)/4.)**2),1)
    grip=density(refdata['grip'])
    other=density(refdata['other'])
    return grip/(grip+.30*other+1e-12)

class M4Predictor(M3Predictor):
    def __init__(self,profile,*,device='cuda'):
        self.head=None
        super().__init__(profile,device=device)
        spec=profile['release_m4']
        folder=WORK/spec['path']
        self.fusion=spec['params']
        with np.load(folder/'reference.npz') as cache:
            self.refdata=dict(cache)
        with np.load(folder/'normal.npz') as data:
            self.norm=dict(data)
        self.head=network(len(self.norm['center']))
        self.head.load_state_dict(torch.load(folder/'heads.pt',weights_only=True,map_location='cpu'))
        self.head.eval()
        weights=torch.load(folder/'contact.pt',weights_only=True,map_location='cpu')
        self.contact=contact_net(weights['0.weight'].shape[1])
        self.contact.load_state_dict(weights)
        self.contact.eval()
        self.reset_history()

    def _discard_plan(self):
        super()._discard_plan()
        self.low=float('inf')
        self.widths=deque(maxlen=5)
        self.prev=0.
        self.original=None

    @torch.inference_mode()
    def _rollout(self,images,feedback,anchor):
        if self.head is None:
            return super()._rollout(images,feedback,anchor)
        frames,st,q=images[0],self.rows,np.asarray(feedback)
        net=self
        def decode(pair):
            return pair[0].cpu().numpy().astype(float),pair[1].cpu().numpy().copy()
        fr=decode(net.branch(net,frames[None],st))
        ba=decode(net.branch(net.post,frames[None],st))
        row=net.memory.observe(frames,q,net.params)
        net.cube.history=deque(net.post.close_history,maxlen=48)
        tail=net.cube.tail
        rel0,_,z0=net.cube.infer(frames,q,st,dict(row,post=0.),fr,ba,net.mix)
        net.cube.tail=tail
        rel,self.original,z1=net.cube.infer(frames,q,st,row,fr,ba,net.mix)
        x,R=fk(q[None,:6].astype(float))
        track=fk(st[:,:6].astype(float))[0]
        v=x-track[:1]
        self.low=min(self.low,track[:,1].min())
        self.widths.append(st[:,6].min())
        low=np.array([self.low])
        cov=context(st[None].astype(float),x,v,low,np.array([min(self.widths)]))
        h=self.contact(torch.tensor(cov,dtype=torch.float32))
        kind=h[:,:3].softmax(1).numpy().astype(float)[0]
        delivery=float(h[0,3].sigmoid())
        data=features(x,v,st[None,:,6].astype(float),low,screen(frames[-1,1])[None])
        normalized=(data-self.norm['center'])/self.norm['scale']
        prob=expit(self.head(torch.tensor(normalized,dtype=torch.float32)).numpy()[0,:8]).astype(float)*delivery
        weight,power,mem=self.fusion
        value=prob**power
        fused=value+(1-value)*(.32+.4*np.exp(-np.arange(8)/2))*self.prev+mem*(value.mean()-value)*.3
        self.prev=fused[-1]
        pack=dict(st=st[None],q=q[None])
        use=fused*weight*holding(pack,self.refdata)[0]
        free=(kind[1]+kind[2])**4
        empty=kind[2]**3
        score=(z1['score']+free*(z0['score']-z1['score']))*(1-use)*(1-empty)
        raw=solve(q[:6],rel)
        arm=raw+free*(solve(q[:6],rel0)-raw)
        delta=(np.arange(1,9)[:,None]/8*recover(pack,self.refdata)[0]*.42)@R[0]
        retry=solve(q[:6],np.c_[delta,np.zeros_like(delta)])
        arm=raw+.65*(arm+empty*(retry-arm)-raw)
        probs=(1-row['post'])*fr[1]+row['post']*ba[1]
        jaw=np.where(score>.5,1+probs[:,1:3].argmax(1),3*probs[:,[0,3]].argmax(1))
        self.intents=[INTENTS[i] for i in jaw]
        self.info=dict(policy_stage="M4",phase_weights=row["phase"].tolist(),
                       post_weight=float(row["post"]*(1-free)),contact_score=float(row["contact"]),
                       wrist_delta_mm=(rel[-1,:3]-fr[0][-1,:3]).tolist(),
                       cube_phase=z1["stage"].tolist(),initial_uv=self.cube.uv.tolist(),
                       cube_goal_xy=z1["goal"].tolist(),close_score=score.tolist(),
                       m3_closed=self.original.tolist(),release_mix=use.tolist(),
                       handle_scores=kind.tolist(),delivery_score=delivery,
                       m3_post_weight=float(row["post"]))
        return np.column_stack([arm,self.targets[jaw]])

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
            self.post.close_history.append(bool(self.original[self.trace["offset"]]))
        return result
