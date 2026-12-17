"""I2 M6 command mapping. Pure functions without any hardware I/O."""
import numpy as np
from i1_eef_ik import fk

def split_goal(binary,previous,stage,cube_mm):
    if binary==55:
        return 55
    if previous in (5,cube_mm):
        return previous
    # Approach, pickup and carrying are all wood phases, including a late close.
    return cube_mm if stage in (3,4,5) else 5

def preserve(prev,out,q,request,weight):
    # Project away the reverse part of the limited step. Use the observed
    # pose as the reference of the requested displacement (receding horizon).
    if weight==0:return out
    start=prev[:6]
    end=out-start
    x=fk(np.vstack([start,start+np.diag(end),q[:6],request[:6]]))[0][:,1]
    goal=x[-1]-x[-2]
    contrib=(x[1:7]-x[0])*np.sign(goal)
    losses=np.minimum(contrib,0.)
    bad=max(0.,-sum(contrib))
    # A smooth one-dimensional least-squares redistribution, within
    # each already accepted step, retaining the other axes.
    reduce=np.clip(-losses*(bad+.15*min(abs(goal),bad))/(losses@losses+1e-9),0.,1.)
    return start+end*(1-weight*reduce*np.exp(-.5*(np.rad2deg(start-q[:6])/2.)**2))


def coordinated(previous,partial,q,request,weight):
    return preserve(np.asarray(previous),np.asarray(partial),np.asarray(q),
                    np.asarray(request),weight).tolist()
