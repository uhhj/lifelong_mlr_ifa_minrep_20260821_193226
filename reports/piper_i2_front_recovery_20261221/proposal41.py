"""Offline I2 front readout. All logits come from learned models. No frame counters, dwell times or new motion limits."""
from context41 import *
from eyes41 import points
from track41 import track,extract
import torch
from handoff_predictor import Choice, WIDTH, decode, causal_input
def loadnet(key):
    return torch.jit.load(str(D/(key+'.pt')),map_location='cpu').eval()
def pick(gain=1.5):
    return dict(arm=get('front_select')['best']['key'],recovery=get('paired_select')['best']['key'],
                calibration=get('exit_select')['best']['key'],gain=gain)
def best():
    q=pick()
    q.update(arm=get('motion_select')['best']['key'],tracked=True)
    return q
def heads(conf):
    return {k:loadnet(conf[k])for k in ['arm','recovery','calibration']}
def cal1():
    spec=read(S/'profiles.json')[ID]['handoff']
    assert spec['natural'] and spec['sha256']==sha(W/spec['path'])
    return torch.jit.load(str(W/spec['path']),map_location='cpu').eval()
def strengthen(net,obs,span,opt):
    h=obs.detach().cpu().numpy()
    x=phase(span.numpy(),h[:,1],h[:,4:15:3],h[:,[15,19,22]],opt)
    r=net(torch.from_numpy(x))
    return torch.tanh((r[:,1]-r[:,0])/3.)
class Calibration:
    def __init__(self,prior,net,gain):
        self.prior=prior
        self.net=net
        self.gain=gain
    def __call__(self,obs,span,origin):
        y=self.prior(obs,span,origin).clone()
        y[:,0]+=self.gain*strengthen(self.net,obs,span,self.opt)
        return y
class Front:
    def __init__(self,prior,spec,nets):
        self.geo=data('tracking')if spec.get('tracked')else None
        self.window=None
        self.beta=data('origin')['beta']
        self.arm=nets['arm'];self.ctx=nets['recovery']
        self.intent=Calibration(prior,nets['calibration'],spec['gain'])
        self.cursor=Choice(self.intent,natural=True)
        self.reset()
    def reset(self):
        self.cursor.reset()
        self.start=None
    @torch.inference_mode()
    def propose(self,h,b,axes,code,stage):
        self.intent.opt=b
        if self.start is None:self.start=shift(vector(*describe(h),b),self.beta)
        w=0.
        # Replace the approach expert and the existing ordinary open proposal after a close.
        # The second alternative predicts an open, re-aligning action in the same phase.
        c=self.cursor
        if not c.seen or (code==2 and not c.active and not c.done):
            x=vector(*describe(h),b)
            z=self.ctx(torch.from_numpy(available(x,self.start)))[0]
            alt=int(z.argmax())==1
            if alt:
                if self.geo is not None:
                    im,seq=self.window
                    if seq is None:uv=im
                    else:uv=extract(im,seq)
                    x[:,12:15]=track(h,uv[None],self.start,self.geo)
                u=self.arm(torch.from_numpy(servo(x)))[:,2:].numpy().astype(float)
                goal=decode(h[:,-1,:6],u)[0]
                prob=z.softmax(0)
                w=float(prob[1]-prob[0])
                axes=np.asarray(axes)+w*(goal-axes)
                code=2;stage=0
        return axes,code,stage,w
    @torch.inference_mode()
    def step(self,obs,h,pt,axes,code,part):
        axes,code,part,w=self.propose(h,pt,axes,code,part)
        mode,scores,vec,span=self.cursor.step(obs,code,part)
        goal=2 if mode!='base'else code
        if mode in ('release','opening'):
            axes=decode(h[:,-1,:6],vec[None])[0]
        if mode=='transfer' and not self.cursor.from_pick:part=3
        return axes,goal,part,w,mode,span
def transform(h):
    from handoff_predictor import history
    return np.c_[history(h),np.zeros((len(h),108),'f')].astype('f')
def bench(i,conf,nets,prior,force=None):
    # Development audit from pre-handoff intermediate features. A full pixel replay is performed separately.
    b=data('lite%d'%i);v=data('visual%d'%i)['pt']
    h=b['h'].astype('f').astype(float)
    src='repaired1' if i==1 else 'base%d'%i
    f=data(src)['obs'] if (D/(src+'.npz')).exists() else transform(h)
    front=Front(prior,conf,nets)
    from jointview_predictor import Cursor
    cur=Cursor()
    labels=[];modes=[];out=[];wts=[];stages=[];uses=[]
    if conf.get('tracked'):images=data('tracks%d'%i)['points']
    for j,row in enumerate(f):
        if conf.get('tracked'):front.window=(images[j],None)
        axes=b['pre'][j];code=WIDTH.index(b['pick4_parent_goal'][j]);part=int(b['pick4_parent_stage'][j])
        if force is not None and j<force:
            with torch.no_grad():
                if front.start is None:front.start=shift(vector(*describe(h[:1]),v[:1]),front.beta)
                front.intent.opt=v[j:j+1]
                mode,_,_,_=front.cursor.step(row[None],code,part)
                w=0.
        else:
            axes,code,part,w,mode,d=front.step(row[None],h[j:j+1],v[j:j+1],axes,code,part)
        if mode in ('release','opening'):
            cur.last=2;used=False
        else:used=cur.route(code,part)
        if used:front.cursor.done=True
        labels.append(WIDTH[code]);out.append(axes);wts.append(w);uses.append(used);stages.append(part);modes.append(mode)
    return dict(goal=np.array(labels),arm=np.array(out),mode=np.array(modes),mix=np.array(wts),stage=np.array(stages),used=np.array(uses))
