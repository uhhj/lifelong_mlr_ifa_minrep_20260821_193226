"""Interpolate the local and nominal coordinate frames. No blend of policies."""
import local_axes as axes
from local_axes import *
TUNING={'aligned':(.94,.38),'levelled':(.92,.53),'diagonal':(.86,.32),'railframe':(.965,.59)}
EXPERIMENTS={k:('recent',k)for k in TUNING}
native=axes.rotation
def calibrated(J,key):
    if key not in TUNING:return native(J,key)
    ref=np.broadcast_to(reference(),J.shape)
    s,blend=TUNING[key]
    z=unit(J[:,2])
    r=unit(s*unit(ref[:,2])+(1.-s)*z)
    m=rot(r,z)
    def perp(x,a):return unit(x-(x*a).sum(1)[:,None]*a)
    old=unit(blend*unit(ref[:,0])+(1.-blend)*unit(J[:,0]))
    src=(m@perp(old,r)[:,:,None])[:,:,0]
    v=perp(J[:,0],z)
    return rot(src,v)@m
def extend():
    axes.rotation=calibrated
    axes.LOCAL.update(EXPERIMENTS)
def change(q,d,key):
    m=calibrated(jacobian(q)[:,:3],key)
    return (m@d[:,:,None])[:,:,0]
