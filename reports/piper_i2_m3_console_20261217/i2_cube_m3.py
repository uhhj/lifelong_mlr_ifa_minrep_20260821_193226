"""I2 M3 inference only. Prediction history follows the A0 scheduler."""
import collections
import cv2
import numpy as np
import torch
from torch import nn
from scipy.special import expit,softmax
from catalog import WORK
from i1_eef_ik import fk,solve
from i2_wrist_policy import INTENTS
import i2_aligned_a0 as mod

def top(v):
    # Locate the wooden object in the established tabletop region.
    r,g,b=v[:,49:97,36:91].astype(float)
    mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
    _,_,comp,pts=cv2.connectedComponentsWithStats(mask,8)
    choices=[(n,x+36,y+49) for (_,_,wi,he,n),(x,y) in zip(comp[1:],pts[1:]) if 22<n<=300 and wi<20 and he<21]
    return max(choices)[1:] if choices else (np.nan,np.nan)
def wrist(v):
    r,g,b=v[:,52:144,20:172].astype('float32')
    wood=(np.clip((r-b-9)/24,0,1)*np.clip((r-g-2)/9,0,1)*
          np.clip((g-b-3)/11,0,1)*np.clip((r-52)/45,0,1))
    y,x=np.indices(wood.shape)
    mass=wood.sum()
    moments=[mass/600,((x-76)*wood).sum()/(mass+10)/40,((y-60)*wood).sum()/(mass+10)/40]
    pad=(r+g+b)/765
    def grid(mat):
        return cv2.resize(mat,(10,6),interpolation=cv2.INTER_AREA).ravel()
    return np.r_[moments,grid(wood),grid(pad)]
def design(uv):
    return np.c_[np.ones(len(uv)),uv-[75,72]]

def feats(x,v,rows,history,goal):
    # Feedback, velocity, current opening, intent history and wrist appearance.
    a=rows[:,:,6]
    w=a[:,-1]
    return np.c_[(x-[220,40,35])/[50,100,45],v/20,
        (goal-x[:,:2])/45,((goal-x[:,:2])/30)**2,
        (w-35)/20,(w-a[:,0])/18,(w-a[:,-4])/12,
        np.exp(-.5*((w[:,None]-np.arange(5,76,10))/6)**2),history*2,
        np.abs(w-35)/18]

def network(n):
    return nn.Sequential(nn.Linear(n,112),nn.SiLU(),nn.Dropout(.08),
                  nn.Linear(112,80),nn.SiLU(),nn.Linear(80,8+9+2+24))

def features(src,st,uv,hist):
    x=fk(st[-1,:6].astype(float))[0]
    v=x-fk(st[0,:6].astype(float))[0]
    prev=np.asarray(hist,float)
    rolling=np.array([prev[-n:].sum()/n for n in [1,8,24,48]])
    xyz=feats(x[None],v[None],st[None],rolling[None],uv[None])
    return np.r_[xyz[0],wrist(src[-1,1])]

class Candidate:
    def __init__(self,root):
        self.norm=dict(np.load(root/'norm.npz'))
        self.head=network(len(self.norm['center']))
        self.head.load_state_dict(torch.load(root/'heads.pt',weights_only=True,map_location='cpu'))
        self.head.eval()
        self.reset()
    def reset(self):
        self.history=collections.deque(maxlen=48)
        self.uv=None
        self.tail=None

    def infer(self,src,q,st,row,fr,ba,params):
        if self.uv is None:
            uv=np.nanmedian([top(s[0])for s in src],axis=0)
            self.uv=np.where(np.isfinite(uv),uv,self.norm['uv'])
        goal=(design(self.uv[None])@self.norm['beta'])[0]
        v=features(src,st,goal,self.history)
        out=self.head(torch.tensor((v-self.norm['center'])/self.norm['scale'],dtype=torch.float32)).detach().numpy()
        prob=expit(out[:8])
        stage=softmax(out[8:17])
        x,r=fk(q[:6].astype(float))
        goalw=x[:2]+out[17:19]*35
        move=out[19:].reshape(8,3)*20
        rel,classes=mod.fuse(row,fr,ba)
        post=row['post']
        effort,correction,vote=params
        # Continuous mixture: the original J35 branch is unchanged.
        intent=((1-post)*fr[1]+post*ba[1])[:,1:3].sum(1)
        front=row['vote']*row['aux']+(1-row['vote'])*(.68*intent+.32*row['closed'])
        orig=(1-post)*front+post*(.92*intent+.08*row['closed'])
        reach=stage[3]+stage[4]
        miss=stage[8]
        # Release depends on recent intent as well as physical opening.
        releasing=stage[2]+stage[3]*(1-row['phase'][3])
        alpha=post*(.12+.26*reach+.22*releasing+.88*miss)
        corrected=orig+alpha*(prob-orig)
        # Fuse overlapping intent evidence softly at block boundaries.
        if self.tail is not None:
            strength=post*vote*np.exp(-np.arange(8)/1.6)*(stage[2]+stage[3])
            corrected=corrected+strength*(self.tail-corrected)
        self.tail=corrected[-1]
        pred=rel[:,:3]@r.T
        # Controller in the local observed task frame. XY attraction increases on descent;
        # height is still predicted from the demonstrations.
        goalmix=.65*goal+.35*goalw
        auxxy=goalmix-x[:2]
        shape=np.arange(1,9)[:,None]/8
        attraction=shape*.42*auxxy
        drop=1/(1+(x[2]/70)**2)
        approach=reach*(row['phase'][3]+row['phase'][4])/(1+((x[1]-goal[1])/76.)**4)
        part=pred+(move-pred)*(effort*approach+.92*miss)
        part[:,:2]+=correction*drop*approach*(attraction-part[:,:2])
        # Reapproach in the observed goal frame, continuously weighted by
        # estimated empty-grasp probability. Preserve the learned lift.
        retry=.32*shape*auxxy
        part[:,:2]+=miss*(retry-part[:,:2])
        rel[:,:3]=(pred+post*(part-pred))@r
        # Same two intent targets. No delayed output or additional action conditions.
        closed=np.stack([1-corrected,corrected],1).argmax(1).astype(bool)
        return rel,closed,dict(post=post,stage=stage,goal=goal,wrist_goal=goalw,prob=prob,score=corrected)


class M3Predictor(mod.AlignedPredictor):
    def __init__(self,profile,*,device="cuda"):
        self.cube=None
        super().__init__(profile,device=device)
        spec=profile["cube_m3"]
        self.cube=Candidate(WORK/spec["path"])
        self.mix=spec["params"]
        self.reset_history()

    def _discard_plan(self):
        super()._discard_plan()
        if self.cube is not None:
            self.cube.reset()

    @torch.inference_mode()
    def _rollout(self,images,feedback,anchor):
        if self.cube is None:
            return super()._rollout(images,feedback,anchor)
        front=self.branch(self,images,self.rows)
        back=self.branch(self.post,images,self.rows)
        row=self.memory.observe(images[0],feedback,self.params)
        def decode(out):
            return out[0].cpu().numpy().astype(float),out[1].cpu().numpy()
        fr,ba=decode(front),decode(back)
        self.cube.history=collections.deque(self.post.close_history,maxlen=48)
        rel,closed,data=self.cube.infer(images[0],np.asarray(feedback),self.rows,row,fr,ba,self.mix)
        probs=(1-row['post'])*fr[1]+row['post']*ba[1]
        jaw=np.where(closed,1+probs[:,1:3].argmax(1),3*probs[:,[0,3]].argmax(1))
        self.intents=[INTENTS[i] for i in jaw]
        self.info=dict(policy_stage="M3",phase_weights=row["phase"].tolist(),
                       post_weight=float(row["post"]),contact_score=float(row["contact"]),
                       wrist_delta_mm=(rel[-1,:3]-fr[0][-1,:3]).tolist(),
                       cube_phase=data["stage"].tolist(),initial_uv=self.cube.uv.tolist(),
                       cube_goal_xy=data["goal"].tolist(),close_score=data["score"].tolist())
        return np.column_stack([solve(feedback[:6],rel),self.targets[jaw]])
