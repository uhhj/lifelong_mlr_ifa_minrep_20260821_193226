"""Four-stage I2 plus the selected cal1 + Move3 readout. Inference only."""
from catalog import WORK, digest
import numpy as np
import torch
from jointview_predictor import JointView, SettleHeld, semantic, goal_uv, wrist, current_target, decode, fk


def array(t):
    return t.detach().cpu().numpy() if isinstance(t,torch.Tensor) else np.asarray(t)


def roi(top):
    # RGB, N x H x W x 3. Two strips of the front edge and the cabinet rim.
    t=top[:,16:52,79:91,:].astype('f').reshape(len(top),36,2,6,3).mean((3,4))
    return t.transpose(0,2,1).reshape(len(t),72)

def history(h):
    h=np.asarray(h,float)
    v=fk(h[:,[0,3,5,6,7],:6])[0]
    p=v[:,-1];a=p[:,None]-v[:,:4];w=h[:,:,6]*1e3
    return np.c_[p,a.reshape(len(p),12),w].astype('f')

WIDTH=(5.,30.,55.)
def causal_input(x,top,cp):
    z=x.detach().reshape(1,-1).cpu()
    state=history(z[:,-56:].view(1,8,7).numpy())
    sem=array(((semantic(z)-cp['mean'])/cp['scale'])@cp['mat'])
    return np.c_[state,roi(top[None]),sem].astype('f')
class Choice:
    def __init__(self,net,natural=False):
        self.net=net;self.natural=natural
        self.reset()
    def reset(self):
        self.active=False;self.done=False;self.last=2;self.seen=False;self.from_pick=False;self.peak=0.;self.origin=0.
    def step(self,x,parent,stage=-1):
        y=float(x[0,1]);w=float(x[0,22])
        start=parent==0 and self.last!=0
        if start and not self.active:self.peak=y
        if self.last==0:self.peak=max(self.peak,y)
        d=self.peak-y
        go='base';scores=None;lift=None
        # The pre-existing JointView cursor also receives an ordinary parent open.
        # Ask the same trained motion readout about these trajectories. Keep the original
        # gripper decision, and leave all retry and grasp events with their original owners.
        if self.from_pick and parent!=2:
            self.active=False;self.from_pick=False;self.done=True
        native=self.natural and self.seen and self.last==2 and stage in (3,4,5) and parent==2
        if self.natural and not self.done and not self.active and native:
            self.active=True;self.from_pick=True
        if not self.active and not self.done and self.last==0:self.origin=w
        if parent==0:self.seen=True
        if not self.done and (self.last==0 or self.active):
            if not self.active:self.origin=w
            t=self.net(torch.from_numpy(x),torch.tensor([d]),torch.tensor([self.origin]))[0].numpy()
            scores=t[:2]
            if not self.active and t[0]>0:
                go='release';self.active=True
            elif self.active:
                if t[1]>0:
                    go='transfer';self.active=False;self.done=True
                else:go='opening'
            if self.active:lift=t[2:].astype(float)
        if parent==1:self.done=True;self.active=False
        self.last=2 if go!='base' else parent
        return go,scores,lift,d


class Handoff(JointView):
    @torch.inference_mode()
    def __init__(self,profile):
        super().__init__(profile)
        spec=profile['handoff']
        path=WORK/spec['path']
        if digest(path)!=spec['sha256']:
            raise ValueError('cal1 + Move3 权重摘要不一致')
        net=torch.jit.load(str(path),map_location='cpu').eval()
        for _ in range(5):
            net(torch.zeros((1,131)),torch.zeros(1),torch.zeros(1))
        self.router=Choice(net,natural=spec['natural'])
        self.reset_history()

    @torch.inference_mode()
    def reset_history(self):
        super().reset_history()
        if hasattr(self,'router'):
            self.router.reset()

    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        if self.first.session!=query['execution']:
            self.reset_history()
        c=self.pick4
        old=self.first.memory[0].clone()
        # Advance the frozen prefix exactly once. JointView runs below when selected.
        prior=SettleHeld.predict_window(self,pixels,query,stamps,sequences)
        tr=self.trace
        if not tr['ready']:
            return prior
        if c.initial is None:
            c.initial=goal_uv(pixels[:,0],c.norm)
        x,_,t,mem=self.first._input()
        code=WIDTH.index(prior[6])
        part=int(tr['m6_stage'])
        obs=causal_input(x,pixels[-1,0],c.cp)
        mode,scores,vec,span=self.router.step(obs,code,part)
        q=x[0,-7:-1].cpu().numpy().astype(float)
        goal=code
        axes=prior[:6]
        tr.update(pick4_model='JointView',pick4_step=900,pick4_active=False,
                  pick4_parent_stage=part,pick4_parent_goal=prior[6],pick4_parent_arm=tr['arm_model'],
                  handoff_model='cal1+Move3',handoff_mode=mode,handoff_span_mm=float(span),
                  handoff_origin_mm=float(self.router.origin),handoff_natural=self.router.from_pick,
                  handoff_feedback_mm=float(obs[0,22]),
                  handoff_logits=None if scores is None else scores.tolist())
        if mode!='base':
            # When the additional readout opens first, use this opening in the Retain history.
            if code!=2:
                mem[0,0]=2.
                if old[0]!=2:
                    mem[0,1]=1.
                    mem[0,2]=t[0]
                    mem[0,3]=x[0,-1]*1.e3
                else:
                    mem[0,1:4]=old[1:4]
                mem[0,-1]=0.
            goal=2
        if mode in ('release','opening'):
            axes=decode(q[None],vec[None])[0]
            tr.update(arm_model='release_bridge',arm_step=1000,policy_stage='MLR+IFA I2 cal1 + Move3',
                      handoff_parent_target=prior[:6],handoff_motion=vec.tolist())
            c.c.last=2
        else:
            if mode=='transfer' and not self.router.from_pick:
                part=3
            top=current_target(pixels[-1,0],c.initial,c.norm)
            h=wrist(pixels[-1,1])
            if c.c.route(goal,part):
                c.was_closed=c.c.post
                axes,goal,part,z=c.step(x[0],float(t[0]),prior[:6],tr['jaw_logits'],part,goal,top,h)
                tr.update(arm_model='jointview',arm_step=900,policy_stage='MLR+IFA I2 JointView 900',
                          pick4_active=True,pick4_parent_target=prior[:6],pick4_was_closed=c.was_closed,
                          pick4_wrist=h[:6].tolist(),pick4_top=top.tolist(),pick4_logits=z[13:15].tolist(),
                          pick4_blend=float(torch.sigmoid(torch.tensor(z[12]))) if c.was_closed else 0.)
                self.router.done=True
        mm=WIDTH[goal]
        tr.update(m6_stage=int(part),jaw_goal_mm=mm)
        if tr['pick4_active'] or mode in ('release','opening'):
            tr['point']=((axes-q)/self.units).tolist()+tr['point'][6:]
        return np.asarray(axes).tolist()+[mm]
