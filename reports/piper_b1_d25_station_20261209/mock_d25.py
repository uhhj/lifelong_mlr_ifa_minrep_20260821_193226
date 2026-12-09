"""Exercise the B1 D25 control session with memory-only arm and gripper substitutes."""
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

stage,station,out=map(Path,sys.argv[1:4])
sys.path[:0]=[str(stage),str(station)]
runner=runpy.run_path(str(stage/'runner.py'))
from bus import DRIVES,State
class Arm:
    def __init__(self):self.calls=[]
    def drain(self,state):pass
    def start_joint_mode(self):self.calls.append('joint_mode')
    def command(self,target,receipts):
        assert len(target)==7 and target[6]==0
        self.calls.append(target)
        receipts.extend([0x155,0x156,0x157])
class Usb:
    def __init__(self):self.calls=[]
    def drain(self,state):pass
    def enable(self):self.calls.append('enable')
    def move(self,width):self.calls.append(width);return clock.now

clock=SimpleNamespace(now=0)
clock.monotonic_ns=lambda:clock.now
runner['Session'].begin.__globals__['time']=clock
p=runner['PROFILES']['B1-Train50-D25-20261209']
assert runner['uses_i1_pika_usb17'](p)
base=10_000_000_000
q=[math.radians((lo+hi)/2) for lo,hi in p['start_range'][:6]]+[70.]
arm=Arm();usb=Usb();events=[]
s=State(base-2_000_000_000)
session=runner['Session'](s,arm,events.append,base,b3_tracking=True,profile=p)
session.gripper=usb
def predict(n,aperture):
    sent=base+n*33_000_000
    clock.now=sent
    s.status=(sent,bytes((1,0,1,0,0,0,0,0)))
    s.drives.update({i:(sent,0x40) for i in DRIVES})
    s.joints.append((sent,sent,q[:6]));s.widths.append((sent,q[6],0x40,None))
    session.beat=sent;session.requested=sent
    session.prediction(dict(stamp=sent,q=q,p=q[:6]+[aperture],full=True,images={}),sent)
predict(0,70)
assert not arm.calls and not usb.calls
session.begin(base)
assert arm.calls==['joint_mode'] and usb.calls==['enable']
for n,aperture in enumerate((72.,50.,49.99,32.,50.,71.),1):
    predict(n,aperture)
    assert events[-1]['sent_ids']==[0x155,0x156,0x157]
assert usb.calls==['enable',70,30,70]
r=dict(preview_usb_writes=0,preview_can_writes=0,arm_can_ids=['0x155','0x156','0x157'],gripper_transport='USB 0x17',
       predicted_mm=[72,50,49.99,32,50,71],actual_position_targets_mm=usb.calls[1:],
       gripper_midpoint_mm=50,updated_at_intent_change=True)
out.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r))
