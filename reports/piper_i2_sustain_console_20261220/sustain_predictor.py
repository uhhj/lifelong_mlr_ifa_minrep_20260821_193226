"""I2 Sustain 1560. Reuse A23 exactly, then evaluate the arm on the same eight observations."""
from catalog import WORK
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

def geometry(h,c,params):
    s,scale,v,r=params
    w=h[:,:,6]*1.e3
    p=fk(h[:,[0,2,5,6,7],:6].reshape(-1,6))[0].reshape(-1,5,3)
    x=p[:,-1]
    def kernel(a,b):return np.exp(-.5*(a/b)**2)
    low=kernel(w-c['low'],1.26)
    l=low[:,-1:]
    span=kernel(w[:,-1:]-c['finger'],5.5)
    fingers=np.c_[l,l,l,l,l,low.mean(1),low[:,-2],low[:,-3],kernel(w[:,-1:]-c['low'],.75)]
    motion=np.c_[np.tanh((x-p[:,-2])/[1.4,3.,1.3]),np.tanh((x-p[:,-3])/[3.,5.,1.8]),
         np.tanh((x-p[:,1])/[7.,12.,4.4])]
    geom=np.tanh((x-c['position'])/[36.,48.,26.])
    joint=np.tanh((h[:,-1,3:6]-c['joints'][3:])/[.59,.45,.53])
    D=kernel(x[:,1:2]-np.linspace(85.,230.,15)[None],r)
    H=kernel(x[:,2:3]-np.array([[12.,19.,26.,33.]]),6.5)
    grid=(D[:,None,:]*H[:,:,None]).reshape(len(h),-1)
    return np.c_[s*fingers,v*np.c_[motion,geom,joint]*l,scale*span*grid,v*span*motion,span*geom,
         v*span*D[:,::2]*motion[:,5:6],.6*v*span*joint]

class Sustain:
    needs_window_feedback = True
    prepare_views = staticmethod(I2Ready.prepare_views)

    @torch.inference_mode()
    def __init__(self, profile):
        self.first = I2Ready(profile)
        self.core = core = self.first.core
        self.history = self.first.history
        self.trace = self.first.trace
        # I2Ready verified and loaded the same incremental decoder and A23.
        ck = torch.load(WORK/profile['checkpoint'], weights_only=True, map_location='cpu', mmap=True)
        self.meta = ck['specialization']
        self.units = np.array(ck['action_units'][:6], float)
        self.sensor = self.meta['sensor']
        self.matrix = self.sensor['matrix'].numpy()
        net = core.net
        self.z = net.text.output.pooler_output[core.tag]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            self.gain = 1 + net.state_scale(self.z)[:,None]
            self.bias = net.state_shift(self.z)[:,None]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.arm()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.embedding = self.arm()
        torch.cuda.current_stream().wait_stream(stream)

    def arm(self):
        q = self.core.obs.clone()
        q[:,:,6] = signal(q[:,:,6]*1000., self.meta['coordinate'], self.meta['scale'])*1000.*.001
        net = self.core.net
        vis = self.core.visual.view(1,8,2,512)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            s = net.state_encoder(q)*self.gain + self.bias
            z = torch.cat([self.z[:,None,None].expand(-1,8,1,-1), vis, s[:,:,None]], 2)
            return net.temporal_transformer(z.flatten(1,2))[:,-4].float()

    def reset_history(self):
        self.first.reset_history()
        self.trace = self.first.trace

    @torch.inference_mode()
    def predict_window(self, pixels, query, stamps, sequences):
        jaw = self.first.predict_window(pixels, query, stamps, sequences)
        self.trace = self.first.trace
        if not self.trace['ready']:
            return jaw
        self.graph.replay()
        h = self.core.obs.cpu().numpy().astype(float)
        x = geometry(h, self.sensor['constants'], (12.7, 3.76, 1.02, 10.))
        z = self.embedding.cpu()
        self.conditioned = z + torch.as_tensor(x @ self.matrix[:x.shape[1]], dtype=z.dtype)
        raw = self.core.net.policy_head(self.conditioned.cuda())[0].tolist()
        q = np.asarray(self.trace['state_rows'][-1], np.float32)[:6].astype(float)
        delta = physical(q, np.asarray(raw[:6])*self.units, self.meta)
        # Keep the original jaw source and log the arm coordinates actually used.
        self.trace.update(arm_model='sustain', arm_step=self.meta['updates'],
                          component=int(raw[-1]), arm_aligned_point=raw[:6],
                          point=(delta/self.units).tolist()+self.trace['point'][6:])
        return (q + delta).tolist() + [jaw[6]]
