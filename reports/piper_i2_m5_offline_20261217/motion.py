"""Offline target adapters. Pure calculations, no actuator or transport imports."""
import numpy as np
from i1_eef_ik import fk
from i1_native_can import bounded_i1_target

class OpenObserver:
    """Return an event to the caller. No write, loop or timer of its own."""
    def __init__(self):
        self.goal=self.watch=None
        self.events=[]

    def update(self,now,goal,stamp,mm,current,status):
        # Always honor transitions immediately. A reverse edge cancels prior history.
        if goal!=self.goal:
            self.goal=goal
            self.watch=None
            if goal==55 and mm<goal:
                self.watch=(now,stamp,mm,mm)
            event='edge'
        elif self.watch is None:
            return None
        else:
            start,last,w0,peak=self.watch
            if stamp<=last or stamp*1e-9>now:
                return None
            peak=max(peak,mm)
            self.watch=(start,stamp,w0,peak)
            # Allow the normal loaded release transient. One diagnostic refresh
            # only for an unresponsive open edge. Never resend a close.
            if peak>=min(w0+1.,55.):
                self.watch=None
                return None
            if now-start<1.40 or stamp*1e-9-start<1.40:
                return None
            self.watch=None
            event='refresh'
        self.events.append((event,goal,now,stamp,mm,current,status))
        return event,goal

def coordinated(request,measured,prev,dt,mode,blend=1.):
    # Original checks, joint range, tracking slowdown and rate remain authoritative.
    u=np.asarray(bounded_i1_target(request,measured,prev,dt,b3_tracking=True,arm_only=True))
    q=np.asarray(prev[:6])
    r=np.asarray(request[:6])
    seg=r-q
    ratio=np.divide(u-q,seg,out=np.ones(6),where=abs(seg)>1.e-12)
    sync=q+np.clip(ratio.min(),0.,1.)*seg
    if mode=='m4':return u
    if mode=='common':return sync
    # Blend toward proportional motion in proportion to lost Cartesian direction.
    x,y,z=fk(np.stack([q,r,u]))[0]
    a,b=y-x,z-x
    wrong=np.linalg.norm(np.minimum(a*b,0.))
    agree=max(0.,a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
    strength=wrong/(wrong+max(0.,a@b)+1e-10)
    weight=1.-agree**2*(1-strength)
    return u+blend*weight*(sync-u)
