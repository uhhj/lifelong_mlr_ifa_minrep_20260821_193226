"""Small-batch CPU evaluation of the trained policy's bounded pose solve."""
import math
import numpy as np


def pose(q,tip,dh,jac=False):
    r=np.broadcast_to(np.eye(3),(len(q),3,3))
    p=np.zeros((len(q),3))
    pivots=[];axes=[]
    for i,(offset,twist,length,h) in enumerate(dh):
        a=math.radians(twist);ca,sa=math.cos(a),math.sin(a)
        p=p+r@np.array([length,-sa*h,ca*h])
        if jac:
            pivots.append(p);axes.append(r@np.array([0.,-sa,ca]))
        th=q[:,i]+math.radians(offset);c=np.cos(th);s=np.sin(th)
        one=np.ones_like(c)
        rot=np.stack([c,-s,one*0,ca*s,ca*c,-sa*one,sa*s,sa*c,ca*one],axis=1).reshape(-1,3,3)
        r=r@rot
    p=p+r@tip
    if not jac:return p,r
    axis=np.stack(axes,axis=1)
    xyz=np.cross(axis,p[:,None]-np.stack(pivots,axis=1))
    return p,r,np.concatenate([xyz,70.*axis],axis=2).transpose(0,2,1)


def solve(base,offset,tip,dh):
    start=base[:,:6].astype(np.float64)
    pos,rot=pose(start,tip,dh)
    out=base.copy();fraction=np.zeros(len(base))
    pending=np.arange(len(base))
    for scale in (1.,.5,.25,.125,.0625):
        if len(pending)==0:break
        q0=start[pending];q=q0.copy();target=pos[pending].copy()
        target[:,:2]+=scale*offset[pending].astype(np.float64)
        goal_rotation=rot[pending]
        for _ in range(7):
            p,r,j=pose(q,tip,dh,True)
            omega=.5*np.cross(r,goal_rotation,axis=1).sum(axis=-1)
            err=np.concatenate([target-p,omega*70.],axis=1)
            jt=j.transpose(0,2,1)
            dq=jt@np.linalg.solve(j@jt+16.*np.eye(6),err[:,:,None])
            q=q0+np.clip(q-q0+np.clip(dq[:,:,0],-.05,.05),-.18,.18)
        p,r=pose(q,tip,dh)
        cosine=((r*goal_rotation).sum(axis=(1,2))-1)*.5
        ok=(np.linalg.norm(target-p,axis=1)<=.1)&(cosine>=math.cos(math.radians(.1)))
        out[pending[ok],:6]=q[ok];fraction[pending[ok]]=scale
        pending=pending[~ok]
    return out,fraction
