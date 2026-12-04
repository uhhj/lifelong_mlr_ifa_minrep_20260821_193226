"""Offline reference for the recorder's first accepted frame. No I/O or motion API."""
from collections import deque
from dataclasses import dataclass
import math

TASKS = {'B1','B2','B3','I1','I2','I3'}


@dataclass(frozen=True)
class Reference:
    revision: str
    degrees: tuple
    approved: bool = False


class RecordingStart:
    """One object per recorder; consume events on its serial sampling loop."""
    def __init__(self, reference, tolerance_deg, stable_range_deg, stable_ns, max_age_ns):
        self.reference=reference
        self.tolerance=tolerance_deg
        self.stable_range=stable_range_deg
        self.duration=stable_ns
        self.age=max_age_ns
        if min(tolerance_deg,stable_range_deg,stable_ns,max_age_ns)<=0:
            raise ValueError('positive monitoring tolerances required')
        self.sequence=0
        self.cancel()

    def cancel(self):
        self.pending=None
        self.requested_reference=None
        self.completed_ns=None
        self.window=deque()

    def request(self,task,now_ns):
        ref=self.reference
        if self.pending or task not in TASKS or ref is None or not ref.approved or not ref.revision:
            return None
        if len(ref.degrees)!=6 or not all(math.isfinite(q) for q in ref.degrees):
            return None
        self.sequence+=1
        self.requested_reference=ref
        self.pending=(task,ref.revision,self.sequence,now_ns)
        return self.pending

    def acknowledge_reset(self,ticket,done_ns,control_handed_back):
        if not self.pending or ticket!=self.pending or done_ns<ticket[-1] or not control_handed_back:
            return False
        if self.completed_ns is not None:return False
        self.completed_ns=done_ns
        return True

    def sample(self,ticket,stamp_ns,now_ns,angles,stream_ok=True,stop=False):
        # STOP invalidates the active attempt even if an old ticket is still in flight.
        if stop or not stream_ok or self.reference!=self.requested_reference:
            self.cancel()
            return False
        if not self.pending or ticket!=self.pending or self.completed_ns is None:
            return False
        if stamp_ns<=self.completed_ns or not 0<=now_ns-stamp_ns<=self.age:
            self.window.clear()
            return False
        if len(angles)!=6 or not all(math.isfinite(q) for q in angles):
            self.window.clear()
            return False
        if any(abs(q-target)>self.tolerance for q,target in zip(angles,self.reference.degrees)):
            self.window.clear()
            return False
        if self.window and not 0<stamp_ns-self.window[-1][0]<=self.age:
            self.window.clear()
            return False
        self.window.append((stamp_ns,tuple(angles)))
        while len(self.window)>1 and stamp_ns-self.window[1][0]>=self.duration:
            self.window.popleft()
        if stamp_ns-self.window[0][0]<self.duration:
            return False
        if any(max(col)-min(col)>self.stable_range for col in zip(*(v for _,v in self.window))):
            return False
        self.cancel()
        return True
