"""Reuse the shipped field decoder. Preserve raw telemetry, status and motor timing separately."""
from common41 import *
sys.path.insert(0,str(S))
from pika17_guard.boundary import impossible_fields
class WidthHistory:
    def __init__(self):
        self.good=None;self.by_time={};self.status=None;self.identified=[]
    def ingest(self,r):
        stamp,mm,angle,speed,current,status,vol,bus,drv,mot=r
        st=dict(Status=hex(int(status)),Voltage=vol,BusCurrent=bus,DriverTemp=drv,MotorTemp=mot)
        obj=dict(motor=dict(Position=angle,Speed=speed,Current=current),motorstatus=st)
        bad=impossible_fields(obj,self.status)
        self.status=st
        if bad:self.identified.append((stamp,sorted(bad.get('motor',()))))
        # Only the position field feeds the policy. Never infer health from the imputed width.
        if 'Position' in bad.get('motor',()):
            if self.good is not None:self.by_time[stamp]=self.good
        else:self.good=(stamp,mm)
    def frame(self,query,history,feedback):
        q=dict(query)
        state=[list(r)for r in query['state_rows']]
        replaced=[]
        for k,b in enumerate(feedback):
            stamp=b['gripper_ns']
            prev=self.by_time.get(stamp)
            if prev is not None:
                assert prev[0]<stamp
                state[k][6]=prev[1]
                replaced.append((k,stamp-prev[0],history[k],prev[1]))
        q['state_rows']=state
        if replaced and replaced[-1][0]==len(state)-1:
            q['q']=list(q['q'])
            q['q'][6]=state[-1][6]
        return q,replaced
