"""Alternative, smooth input scales in the same embedding dimensions.
No future values, event flags, decision thresholds, limits or actuator feedback."""
from coordinates import *
SIGNALS={'ridge':(3.85,1.72,.68,9.),'trend':(4.2,2.15,1.05,8.),
         'phasefree':(4.25,2.86,.55,7.),'smooth':(3.9,2.18,.86,12.),
         'locality':(3.82,1.54,1.44,6.),'span':(4.55,2.45,.83,9.)}
def values(h,c,g):
    w,x,v,r=g
    z=h[:,:,6]*1.e3
    pos=fk(h[:,[0,3,5,6,7],:6].reshape(-1,6))[0].reshape(-1,5,3)
    p=pos[:,-1]
    def scale(i):return np.tanh((p-pos[:,i])/[3.2,6.,2.6])
    d1,d2,d4=scale(-2),scale(-3),scale(1)
    def gaussian(a,b):return np.exp(-.5*(a/b)**2)
    narrow=gaussian(z-c['low'],1.01)
    jaw=gaussian(z-c['low'],1.62)
    handle=gaussian(z[:,-1:]-c['finger'],5.15)
    low=jaw[:,-1:]
    motion=np.c_[d1,d2,d4]
    geom=np.tanh((p-c['position'])/[42.,57.,26.])
    rot=np.tanh((h[:,-1,3:6]-c['joints'][3:])/[.55,.33,.57])
    depth=np.linspace(c['depth'][0]-12.,c['depth'][-1]+8.,20)[None]
    e=gaussian(p[:,1:2]-depth,r)
    m=gaussian(p[:,1:2]+(p[:,1:2]-pos[:,2,1:2])*.85-depth,1.25*r)
    return np.c_[w*np.c_[narrow[:,-1],low,low,jaw.mean(1),narrow.mean(1),low,low,jaw[:,-3],narrow[:,-1],low],
         v*np.c_[low*motion,low*geom,low*rot,handle*motion,handle*geom,handle*rot],
         x*e*handle,x*m*handle,.63*x*e,.57*v*low*e[:,::2]]
def sense(z,q,mode,meta=None):
    if mode not in SIGNALS:return encode(z,q,mode,meta)
    ref=meta or load_reference()
    h=q.detach().cpu().numpy()if isinstance(q,torch.Tensor) else q
    f=values(h.astype(float),ref['constants'],SIGNALS[mode])
    M=ref['matrix'].numpy()
    assert f.shape[1]<=len(M)
    return z+torch.as_tensor(f@M[:f.shape[1]],device=z.device,dtype=z.dtype)
