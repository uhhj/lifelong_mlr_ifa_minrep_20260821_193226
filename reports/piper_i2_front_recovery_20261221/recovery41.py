"""Chronological, device-free inference. Keep the unmodified Handoff memory as a causal parent proposal.
The adapter has its own Choice and JointView cursor. The original geometry estimator for Quiet keeps
using the parent's handle pose even if the release request is advanced by the new head.
"""
from proposal41 import *
from handoff_predictor import Handoff
from jointview_predictor import Stream, goal_uv, wrist, current_target
from i2_m6_motion import split_goal
class Recovery:
    def __init__(self,core,spec):
        self.core=core
        self.mix=Front(core.router.net,spec,heads(spec))
        c=core.pick4
        self.stream=Stream(c.net,c.cp,c.norm)
        self.place=core.place
        self.reset()
    def reset(self):
        self.core.reset_history()
        self.mix.reset()
        self.stream.reset()
        self.last=None
    @torch.inference_mode()
    def forward(self,pixels,query,stamps,sequences):
        if self.core.first.session!=query['execution']:
            self.reset()
        parent=Handoff.predict_window(self.core,pixels,query,stamps,sequences)
        tr=self.core.trace
        if not tr['ready']:return parent,None
        c=self.stream
        if c.initial is None:c.initial=goal_uv(pixels[:,0],c.norm)
        x,_,t,_=self.core.first._input()
        obs=causal_input(x,pixels[-1,0],c.cp)
        full=x[0].reshape(1,-1).detach().cpu().numpy()
        h=full[:,-56:].astype(float).reshape(1,8,7)
        b=points(pixels[-1])[None]
        prev=tr.get('handoff_parent_target')or tr.get('pick4_parent_target')or parent[:6]
        self.mix.window=(pixels,sequences)
        a,code,stage,w,mode,d=self.mix.step(obs,h,b,prev,WIDTH.index(tr['pick4_parent_goal']),int(tr['pick4_parent_stage']))
        active=False;alpha=0.
        motion='align' if w else tr['pick4_parent_arm']
        if mode in ('release','opening'):
            c.c.last=2;motion='release_bridge'
        elif c.c.route(code,stage):
            active=True;c.was_closed=c.c.post
            top=current_target(pixels[-1,0],c.initial,c.norm)
            hnd=wrist(pixels[-1,1])
            a,code,stage,z=c.step(x[0],float(t[0]),prev,tr['jaw_logits'],stage,code,top,hnd)
            alpha=float(torch.sigmoid(torch.tensor(z[12]))) if c.was_closed else 0.
            self.mix.cursor.done=True;motion='jointview'
        cmd=list(np.asarray(a,dtype=float))+[WIDTH[code]]
        # Before pickup, Place only estimates the hand reference. It never controls the prefix.
        if not self.place.active and not active:
            self.place.step(parent,pixels[-1,1],full,prev,tr['jaw_logits'],False,0.,query['q'])
            out=np.asarray(cmd)
        else:
            out=self.place.step(cmd,pixels[-1,1],full,prev if active else cmd[:6],tr['jaw_logits'],active,alpha,query['q'])
        self.ctx=(np.asarray(cmd if self.place.active else parent),full.copy(),np.array(prev if active else cmd[:6]),np.asarray(tr['jaw_logits']),active,alpha,np.array(query['q']))
        if self.place.prob is not None:
            motion='quiet';stage={30:5,55:6,5:7}[int(out[6])]
        g=split_goal(5. if out[6]<50 else 55.,self.last,int(stage),30.)
        self.last=g
        record=dict(obs=obs[0],hand=tr['pick4_parent_goal'],part=tr['pick4_parent_stage'],used=active,prior=prev,
                    motion=motion,mode=mode,mix=w,span=d,m6=stage,mm=g,pt=b[0],
                    prob=self.place.prob.tolist() if self.place.prob is not None else [0.]*4)
        return out,record
