"""Orthonormal angular coordinates with the transverse axis tied to local geometry."""
from arm_axes import *
LOCAL={'local':('recent','local'),'tangent':('recent','tangent'),
       'balance':('recent','balance'),'parallel':('last','balance')}
def rotation(J,key):
    if key in ['z','zx']:return basis(J,key)
    ref=np.broadcast_to(reference(),J.shape)
    s,blend={'local':(.92,0.),'tangent':(.82,.6),'balance':(.76,1.)}[key]
    z=unit(J[:,2])
    r=unit(s*unit(ref[:,2])+(1.-s)*z)
    m=rot(r,z)
    def perp(x,a):return unit(x-(x*a).sum(1)[:,None]*a)
    old=unit(blend*unit(ref[:,0])+(1.-blend)*unit(J[:,0]))
    src=(m@perp(old,r)[:,:,None])[:,:,0]
    v=perp(J[:,0],z)
    return rot(src,v)@m
def evidence(j,key):
    j=j[:,:3]
    r=rotation(j,key)
    err=float(np.abs(r.transpose(0,2,1)@r-np.eye(6)).max())
    assert err<1.e-7
    return dict(n=len(j),orthogonality=err,reference_sha=hashlib.sha256(reference().tobytes()).hexdigest())
def convert(q,d,key):
    r=rotation(jacobian(q)[:,:3],key)
    return (r@d[:,:,None])[:,:,0]
