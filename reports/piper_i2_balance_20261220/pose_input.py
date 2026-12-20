"""Compact encoding of measured depth, height, velocity and finger opening."""
from signals import *
POSE={'spatial':(3.82,2.4,.72,9.),'jointpose':(4.26,3.76,1.02,10.),
    'localpose':(3.76,4.7,.73,7.),'subtle':(3.89,1.8,1.6,9.),
    'steady':(4.14,3.4,.67,12.),'moment':(3.7,2.25,2.05,11.)}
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
def embed(z,q,mode,meta=None):
    if mode not in POSE:return sense(z,q,mode,meta)
    ref=meta or load_reference()
    h=q.detach().cpu().numpy()if isinstance(q,torch.Tensor)else q
    x=geometry(h.astype(float),ref['constants'],POSE[mode])
    matrix=ref['matrix'].numpy()
    assert x.shape[1]<=len(matrix)
    return z+torch.as_tensor(x@matrix[:x.shape[1]],device=z.device,dtype=z.dtype)
