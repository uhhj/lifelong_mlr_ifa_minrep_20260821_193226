"""Offline composition. Accepts only already decoded observations. No runner, device or GUI."""
from assess import locked
from dataset import *
from jointview_predictor import JointView,SettleHeld,semantic,goal_uv,wrist,current_target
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
class Replay:
    """One eight-frame observation at a time. Commit the new jaw history on a changed release."""
    def __init__(self,model,head=None,natural=False):
        self.model=model
        self.router=Choice(locked() if head is None else head,natural)
        self.reset()
    def reset(self):
        self.model.reset_history()
        self.router.reset()
        self.extra=False
    @torch.inference_mode()
    def step(self,pix,query,ts,seq):
        m=self.model; c=m.pick4
        old=m.first.memory[0].clone()
        prior=SettleHeld.predict_window(m,pix,query,ts,seq)
        tr=m.trace
        assert tr['ready']and not tr['missing_state_indices']
        if c.initial is None:c.initial=goal_uv(pix[:,0],c.norm)
        x,f,t,mem=m.first._input()
        code=WIDTH.index(prior[6]);part=int(tr['m6_stage'])
        obs=causal_input(x,pix[-1,0],c.cp)
        mode,scores,vec,span=self.router.step(obs,code,part)
        q=x[0,-7:-1].cpu().numpy().astype(float)
        goal=code;axes=prior[:6];model=tr['arm_model']
        trace=dict(mode=mode,prior=code,part=part,span=span,logits=scores,old_jaw=tr['jaw_logits'])
        if mode!='base':
            # Same 52-D history as A23-Retain, now reflecting the proposed open event.
            if code!=2:
                mem[0,0]=2.
                if old[0]!=2:
                    mem[0,1]=1.;mem[0,2]=t[0];mem[0,3]=x[0,-1]*1.e3
                else:mem[0,1:4]=old[1:4]
                mem[0,-1]=0.
            goal=2;self.extra=True
        if mode in ('release','opening'):
            axes=decode(q[None],vec[None])[0]
            model='release_bridge'
            c.c.last=2
        else:
            if mode=='transfer' and not self.router.from_pick:
                # The learned handoff nominates the existing pre-pick mode.
                part=3
            top=current_target(pix[-1,0],c.initial,c.norm)
            h=wrist(pix[-1,1])
            if c.c.route(goal,part):
                axes,goal,_,z=c.step(x[0],float(t[0]),prior[:6],tr['jaw_logits'],part,goal,top,h)
                model='jointview'
                self.router.done=True
        trace.update(arm=model,local_code=goal,observed_mm=float(obs[0,22]))
        return np.r_[axes,WIDTH[goal]],trace
