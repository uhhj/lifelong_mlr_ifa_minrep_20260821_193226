"""Continuous motion descriptors. Only the original 8 measured frames are used.
No transition event, action threshold or blend is applied by these coordinates.
The training projection is a constant. GMM dimensions and A23 inputs stay unchanged.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from i1_eef_ik import fk

def descriptors(history,constants):
    q=np.asarray(history,dtype=np.float64)
    n=len(q)
    assert q.shape==(n,8,7)
    width=q[:,:,6]*1.e3
    low,capture,center=constants['low'],constants['finger'],np.array(constants['position'])
    coords=fk(q[:,[0,2,5,6,7],:6].reshape(-1,6))[0].reshape(n,5,3)
    xyz=coords[:,-1]
    def diff(i,unit):
        return np.tanh((xyz-coords[:,i])/np.array(unit))
    dv=diff(-2,[2.,4.,1.7]);d2=diff(-3,[3.,7.,2.55])
    d5=diff(1,[6.,16.,5.4]);d7=diff(0,[8.,24.,7.])
    w=width[:,-1]
    def rbf(a,b):return np.exp(-.5*(a/b)**2)
    # Smooth positional features at multiple spatial scales. These values only
    # encode the measured input. The trained model learns their use, if any.
    low0=rbf(w-low,1.08)
    low1=rbf(w-low,1.75)
    low8=rbf(width-low,1.53).mean(1)
    large=rbf(w-capture,5.3)
    grip=rbf(w-capture,3.15)
    hand=np.c_[low0,low1,low8,rbf(width[:,-3]-low,1.6),rbf(width[:,0]-low,1.53),
               grip,large,rbf(width-capture,5.3).mean(1)]
    pos=np.tanh((xyz-center)/np.array([30.,56.,32.]))
    arm=np.tanh((q[:,-1,:6]-constants['joints'])/np.array([.33,.39,.23,.47,.34,.42]))
    motion=np.c_[dv,d2,d5,d7]
    geom=np.c_[pos,arm[:,5],arm[:,3]]
    # The cross terms below are functions of two inputs, independent of model output.
    a=np.c_[hand,low0,low8,low0,low1]
    b=np.c_[geom,geom*low0[:,None],geom*large[:,None],arm]
    c=np.c_[motion,motion*large[:,None],motion*low1[:,None]]
    y=np.array(constants['depth'])
    dx=(xyz[:,None,1]-y[None,:])
    scale=constants['width']
    e=rbf(dx,scale)
    d=np.c_[e,e*large[:,None],e*low0[:,None],e*pos[:,0:1],e*pos[:,2:3],e*d2[:,2:3]]
    return [a,b,c,d]
# Multipliers belong to the observation encoding, never to the actuators.
GAINS={'width':(2.0,.45,.0,.0),'shape':(1.9,.91,.37,.53),'travel':(1.68,.78,.81,.73),
       'depth':(1.68,.64,.42,1.24),'light':(1.36,.31,.23,.48),'aperture':(2.85,.31,0.,0.)}
def compute(z,history,mode,meta):
    if mode=='base':return z
    a=descriptors(history,meta['constants'])
    g=meta.get('gains',GAINS.get(mode))
    x=np.concatenate([s*v for s,v in zip(g,a)],1)
    # Leave all 512 dimensions available to both sources.
    M=meta['projection']
    shift=np.asarray(x,dtype=np.float64)@M
    y=torch.as_tensor(shift,dtype=z.dtype,device=z.device)
    return z+y
@lru_cache(maxsize=1)
def load_reference():
    p=Path(__file__).parent/'statistics_private.pt'
    return torch.load(p,weights_only=True,map_location='cpu')
def condition(z,q,mode):
    if mode=='base':return z
    constants=load_reference()
    ref=dict(constants=constants['constants'],projection=constants['matrix'].numpy())
    h=q.detach().cpu().numpy() if isinstance(q,torch.Tensor) else q
    return compute(z,h,mode,ref)
