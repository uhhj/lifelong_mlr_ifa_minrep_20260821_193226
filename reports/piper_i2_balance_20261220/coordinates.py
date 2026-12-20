"""Continuous multi-scale representations of measured task depth, aperture and motion.
The original width encoding and frozen 512-dimensional latent are retained.
There is no dependence on a requested action, estimated event or controller state."""
import torch
import numpy as np
from i1_eef_ik import fk
from observation import load_reference,condition
VAR={'range':(3.0,.83,1.45,.5),'detail':(2.67,1.35,2.35,1.15),
     'precise':(3.5,1.03,1.88,.68),'state':(3.44,.44,1.81,.22),
     'coarse':(2.75,.77,.89,.34),'sensor':(3.1,1.5,.88,1.32)}
def basis_values(history,c,par):
    a,m,r,t=par
    n=len(history)
    f=history[:,-1,:6]
    width=history[:,:,6]*1.e3
    z=fk(history[:,[0,3,5,6,7],:6].reshape(-1,6))[0].reshape(n,5,3)
    x=z[:,-1];pos=np.tanh((x-c['position'])/[36.,42.,24.])
    speed=np.concatenate([np.tanh((x-z[:,j])/scale)for j,scale in
            [(-2,[1.5,3.,1.4]),(-3,[3.,6.,2.45]),(1,[6.,12.,4.6]),(0,[8.,18.,7.])]],1)
    def bell(v,d):return np.exp(-.5*(v/d)**2)
    low=bell(width-c['low'],1.32)
    narrow=bell(width-c['low'],.79)
    grasp=bell(width-c['finger'],4.1)
    u=low[:,-1:];v=grasp[:,-1:]
    moving=np.c_[speed[:,2],speed[:,5],speed[:,8],speed[:,11]]
    rot=np.tanh((f-c['joints'])/[.4,.38,.18,.46,.45,.53])
    geom=np.c_[pos,rot[:,3:]]
    # Fine and coarse localization of current and recently observed depth.
    depth=np.asarray(c['depth'])[None,:]
    y=x[:,1:2];dy=y-z[:,2,1:2]
    centers=np.c_[y,y+.78*dy]
    scale=float(c['width'])
    radial=np.c_[bell(y-depth,.63*scale),bell(centers[:,1:2]-depth,.88*scale)]
    past=np.c_[u,narrow[:,-1:],low.mean(1),narrow.mean(1),low[:,-3],low[:,0],u,u,u,low[:,-2]]
    return np.c_[a*past,m*u*speed,m*u*geom,m*u*moving,.52*m*u*radial,
            r*v*radial,.43*r*radial[:,:7],r*v*radial[:,:7]*pos[:,2:3],
            t*v*speed,t*v*geom,t*v*radial[:,:7]*moving[:,1:2],
            .68*m*u*radial[:,:7]*pos[:,2:3]]
def encode(z,q,mode,data=None):
    if mode not in VAR:return condition(z,q,mode)
    data=data or load_reference()
    h=q.cpu().numpy()if isinstance(q,torch.Tensor)else q
    x=basis_values(h.astype(np.float64),data['constants'],VAR[mode])
    M=data['matrix'].numpy()
    assert x.shape[1]<=len(M)
    y=x@M[:x.shape[1]]
    return z+torch.as_tensor(y,device=z.device,dtype=z.dtype)
