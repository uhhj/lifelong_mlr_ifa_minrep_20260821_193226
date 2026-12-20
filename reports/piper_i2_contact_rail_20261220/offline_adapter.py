"""Inference from recorded data. This file has no actuator or station writes.
Supply the offline checkpoint metadata to reproduce both input and output coordinates.
"""
import numpy as np
import torch
from i1_eef_ik import fk
from ready_predictor import I2Ready

def signal(w,spec,scale):
    gain,r,p,mix=spec
    # The most recent scalar can be used because the policy makes a single
    # prediction at the end of the observed eight-frame window.
    e=torch.exp(-(w/(r*scale)).pow(p))
    return w*.001-gain*(mix*e[:,-1:]+(1.-mix)*e)
def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)
def rot(a,b):
    # Minimal SO(6) rotation taking a unit direction to another one.
    k=b[:,:,None]*a[:,None]-a[:,:,None]*b[:,None]
    return np.eye(6)+k+k@k/(1.+(a*b).sum(1))[:,None,None]
def rotation(J,key,trained_reference):
    ref=np.broadcast_to(trained_reference,J.shape)
    s,blend={'local':(.92,0.),'tangent':(.82,.6),'balance':(.76,1.),
             'aligned':(.94,.38),'levelled':(.92,.53),'diagonal':(.86,.32),'railframe':(.965,.59)}[key]
    z=unit(J[:,2])
    r=unit(s*unit(ref[:,2])+(1.-s)*z)
    m=rot(r,z)
    def perp(x,a):return unit(x-(x*a).sum(1)[:,None]*a)
    old=unit(blend*unit(ref[:,0])+(1.-blend)*unit(J[:,0]))
    src=(m@perp(old,r)[:,:,None])[:,:,0]
    v=perp(J[:,0],z)
    return rot(src,v)@m

def physical(q,v,meta):
    pos=fk(q[None])[0]
    x=fk(q[None,None]+np.eye(6)[None]*1.e-5)[0]
    J=((x-pos[:,None])/1.e-5).transpose(0,2,1)
    R=rotation(J,meta['axis'],np.asarray(meta['reference'],float))[0]
    return R@v

class ReplayAdapter:
    """Keep the original eight-frame pass for A23. Reuse its image tokens for the arm."""
    def __init__(self,profile,metadata,units):
        self.first=I2Ready(profile)
        self.core=core=self.first.core
        self.meta=metadata
        self.units=np.array(units[:6],float)
        net=core.net
        self.z=net.text.output.pooler_output[core.tag]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.gain=1+net.state_scale(self.z)[:,None]
            self.bias=net.state_shift(self.z)[:,None]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self.arm()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.arm_request,self.embedding=self.arm()
        torch.cuda.current_stream().wait_stream(stream)
    def arm(self):
        q=self.core.obs.clone()
        q[:,:,6]=signal(q[:,:,6]*1000.,self.meta['coordinate'],self.meta['scale'])*1000.*.001
        net=self.core.net
        vis=self.core.visual.view(1,8,2,512)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            s=net.state_encoder(q)*self.gain+self.bias
            z=torch.cat([self.z[:,None,None].expand(-1,8,1,-1),vis,s[:,:,None]],2)
            v=net.temporal_transformer(z.flatten(1,2))[:,-4].float()
        return net.policy_head(v),v
    def reset_history(self):
        self.first.reset_history()
    @torch.inference_mode()
    def predict_window(self,*args):
        target=self.first.predict_window(*args)
        self.trace=self.first.trace
        if not self.trace['ready']:return target
        self.graph.replay()
        raw=self.arm_request[0].tolist()
        q=np.asarray(self.trace['state_rows'][-1],np.float32)[:6].astype(float)
        shift=physical(q,np.asarray(raw[:6])*self.units,self.meta)
        self.component=int(raw[-1])
        return (q+shift).tolist()+[target[6]]
