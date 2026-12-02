"""Frozen dual-camera ODE plus an eight-step task-space approach policy."""
import math
import torch
from torch import nn


def encode(base, obs, anchor):
    from spatial_policy import tcp_mm
    cond, feedback, vision = base.encode_spatial(obs)
    norm = base.normalizer['action']
    plan = norm.unnormalize(base.integrate(norm.normalize(anchor),feedback,cond,8))
    q = obs['agent_pos']
    tcp = tcp_mm(q,base.flange_tip)
    trajectory = tcp_mm(plan,base.flange_tip)
    # Last four frames reduce heatmap jitter without referencing future frames.
    wood = vision['points'].reshape(len(q),8,2,2)[:,-4:,0].mean(1)
    uv = (wood+.5)*5.-.5-wood.new_tensor([0.,80.])
    gap = vision['gap'].reshape(-1,8)[:,-1]
    visible = vision['visible'].reshape(-1,8)[:,-1].sigmoid()
    return dict(plan=plan, origin=tcp[:,-1], baseline=trajectory-tcp[:,-1,None],
                uv=uv, velocity=(tcp[:,-1]-tcp[:,-4])/3.,
                state=q[:,-1], anchor=anchor, gap=gap, visible=visible)


class RelativeApproach(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('table',torch.zeros(3,2))
        self.register_buffer('steps',torch.arange(1,9).float()[None,:,None])
        self.body=nn.Sequential(nn.Linear(17,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.output=nn.Linear(64,25)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,f):
        goal = f['uv']@self.table[:2]+self.table[2]
        relative = goal-f['origin'][:,:2]
        span = relative.norm(dim=-1,keepdim=True)
        unit = relative/span.clamp_min(1.)
        velocity = f['velocity'].clamp(-10.,10.)
        state=f['state']
        inputs=torch.cat([unit,span.clamp_max(180.)/50.,velocity/4.,
            f['origin'][:,2:3]/100.,state[:,:6],state[:,6:7]/70.,f['anchor'][:,6:7]/70.,
            f['gap'][:,None].clamp(-4.,4.),f['visible'][:,None]],dim=-1)
        x=self.output(self.body(inputs))
        gain=x[:,:8,None].sigmoid()*self.steps/8.*1.25
        sideways=x[:,8:16,None].tanh()*self.steps/8.*.45
        motion=x[:,16:24,None].sigmoid()*self.steps*velocity[:,None,:2]
        perp=torch.stack((-relative[:,1],relative[:,0]),dim=1)
        approach=gain*relative[:,None]+sideways*perp[:,None]+motion
        logit=x[:,24]
        base_xy=f['baseline'][:,:,:2]
        delta=(approach-base_xy)*logit.sigmoid()[:,None,None]
        delta=delta*(30./delta.norm(dim=-1,keepdim=True).clamp_min(30.))
        return base_xy+delta,logit,approach


def tcp_pose(q, tip, jacobian=False):
    from spatial_policy import DH
    flat=q.reshape(-1,6)
    rot=torch.eye(3,device=q.device,dtype=q.dtype).expand(len(flat),-1,-1)
    pos=flat.new_zeros(len(flat),3)
    axes, pivots=[],[]
    for i,(offset,twist,length,height) in enumerate(DH):
        a=math.radians(twist)
        ca,sa=math.cos(a),math.sin(a)
        pos=pos+(rot@flat.new_tensor([length,-sa*height,ca*height]))
        if jacobian:
            axes.append(rot@flat.new_tensor([0.,-sa,ca]))
            pivots.append(pos)
        th=flat[:,i]+math.radians(offset)
        c,s=th.cos(),th.sin()
        one=torch.ones_like(c)
        v=torch.stack([c,-s,one*0,ca*s,ca*c,one*(-sa),sa*s,sa*c,one*ca],1)
        rot=rot@v.reshape(-1,3,3)
    pos=pos+rot@tip.to(q)
    if not jacobian:
        return pos,rot
    axis=torch.stack(axes,1)
    jpos=torch.cross(axis,pos[:,None]-torch.stack(pivots,1),dim=-1)
    return pos,rot,torch.cat([jpos,axis*70.],2).transpose(1,2)


def joint_plan(base_plan, xy_delta, tip):
    # Position and orientation are taken at each corresponding original ODE step.
    # Only desired planar translation changes. Score the achieved joint FK.
    q0=base_plan[...,:6].reshape(-1,6).double()
    pos0,rot0=tcp_pose(q0,tip)
    offsets=xy_delta.reshape(-1,2).double()
    solved=q0.clone()
    fraction=q0.new_zeros(len(q0))
    pending=torch.arange(len(q0),device=q0.device)
    eye=torch.eye(6,dtype=q0.dtype,device=q0.device)
    # Damping and a component cap alone cannot guarantee a feasible pose near a joint limit.
    # Try the same direction at smaller amplitudes. Accept only verified pose solutions.
    for scale in (1.,.5,.25,.125,.0625):
        if not len(pending):break
        start=q0[pending]
        q=start.clone()
        target=pos0[pending].clone()
        target[:,:2]+=scale*offsets[pending]
        rotation=rot0[pending]
        for _ in range(7):
            pos,rot,j=tcp_pose(q,tip,True)
            omega=torch.cross(rot,rotation,dim=1).sum(-1)*.5
            err=torch.cat([target-pos,omega*70.],1)
            dq=j.transpose(1,2)@torch.linalg.solve(j@j.transpose(1,2)+16.*eye,err[:,:,None])
            q=start+((q-start)+dq.squeeze(2).clamp(-.05,.05)).clamp(-.18,.18)
        pos,rot=tcp_pose(q,tip)
        cosine=((rot.transpose(1,2)@rotation).diagonal(dim1=1,dim2=2).sum(1)-1)*.5
        ok=((target-pos).norm(dim=1)<=.1)&(cosine>=math.cos(math.radians(.1)))
        solved[pending[ok]]=q[ok]
        fraction[pending[ok]]=scale
        pending=pending[~ok]
    out=base_plan.clone()
    out[...,:6]=solved.reshape_as(out[...,:6]).to(out)
    return out,fraction.reshape(base_plan.shape[:2])


def predict(base,head,obs,anchor):
    feat=encode(base,obs,anchor)
    wanted,_,_=head(feat)
    plan,feat['ik_fraction']=joint_plan(feat['plan'],wanted-feat['baseline'][:,:,:2],base.flange_tip)
    return plan,feat,wanted
