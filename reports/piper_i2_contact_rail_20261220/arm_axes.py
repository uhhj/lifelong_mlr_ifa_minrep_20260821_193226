"""A change of basis for six predicted angular deltas; no projection or clipping."""
from lineage import *
AXES={'azimuth':('recent','zx'),'plumb':('recent','z'),
      'upright':('last','z'),'orthogonal':('last','zx')}
from functools import lru_cache
@lru_cache(None)
def reference():
    from contact_bank import REAL,load_bank
    b=load_bank('train')
    n=len(b['q'])
    sel=(b['typ'][:n]==REAL)&(b['stage'][:n]==PULL)&b['ok']&b['valid']
    q=numpy(b['q'][sel,:6]).astype(float)
    return jacobian(q)[:,:3].mean(0)
def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)
def rot(a,b):
    # Minimal SO(6) rotation taking a unit direction to another one.
    k=b[:,:,None]*a[:,None]-a[:,:,None]*b[:,None]
    return np.eye(6)+k+k@k/(1.+(a*b).sum(1))[:,None,None]
def basis(J,method):
    z=unit(J[:,2])
    ref=np.broadcast_to(reference(),J.shape)
    r=unit(ref[:,2])
    m=rot(r,z)
    if method=='zx':
        def perp(x,a):return unit(x-(x*a).sum(1)[:,None]*a)
        src=(m@perp(ref[:,0],r)[:,:,None])[:,:,0]
        v=perp(J[:,0],z)
        m=rot(src,v)@m
    else:assert method=='z'
    return m
def turn(q,d,method):
    r=basis(jacobian(q)[:,:3],method)
    change=(r@d[:,:,None])[:,:,0]
    return change
def audit(j,method):
    j=j[:,:3]
    r=basis(j,method)
    eye=r.transpose(0,2,1)@r
    err=float(abs(eye-np.eye(6)).max())
    inv=unit(j[:,2])[:,None]@r
    align=float(abs(inv[:,0]-unit(reference()[None,2])).max())
    assert err<1.e-7 and align<1.e-7
    return dict(n=len(j),orthogonality=err,axis=align,
           reference_sha=hashlib.sha256(reference().tobytes()).hexdigest())
