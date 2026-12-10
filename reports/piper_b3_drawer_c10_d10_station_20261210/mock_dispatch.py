"""Check both B3 routes would dispatch continuous native jaw positions using memory substitutes."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def check(stage):
    sys.path.insert(0,str(stage))
    import runner
    from i1_native_can import I1CanArm,I1CanState
    from bus import DRIVES

    class Arm:
        def __init__(self):
            self.calls=[]
            self.interface=SimpleNamespace(JointCtrl=lambda *v:self.calls.append(("joints",*v)),
                                            GripperCtrl_V3=lambda *v:self.calls.append(("jaw",*v)))
        def _call(self, receipt, count, function, *args):
            function(*args)
            receipt.extend([0x155,0x156,0x157] if count==3 else [0x159])
        def drain(self, state):
            pass
        def start_joint_mode(self):
            self.calls.append(("joint_mode",))
        command=I1CanArm.command

    result={}
    for group in ("D","C"):
        profile=runner.PROFILES[f"B3-Drawer-{group}10-20261210"]
        q=[math.radians(x) for x in (-20.,55.,-35.,37.,68.,-42.)]+[51.]
        arm=Arm()
        events=[]
        base=10_000_000_000
        clock=SimpleNamespace(now=base,monotonic_ns=lambda:clock.now)
        state=I1CanState(base-2_000_000_000)
        session=runner.Session(state,arm,events.append,base,profile=profile,b3_tracking=True)

        def frame(n, gripper):
            now=base+n*33_000_000
            clock.now=now
            state.status=(now,bytes((1,0,1,0,0,0,0,0)))
            state.drives.update({i:(now,0x40) for i in DRIVES})
            state.joints.append((now,now,q[:6]))
            state.widths.append((now,q[6],0x40,None))
            session.beat=session.requested=now
            session.prediction(dict(stamp=now,q=q,p=q[:6]+[gripper],full=True,images={}),now)

        with patch.object(runner,"time",clock):
            frame(0,51)
            assert arm.calls==[]
            session.begin(base)
            frame(1,8)
            frame(2,16)
            frame(3,48)
        widths=[c[1]/1000 for c in arm.calls if c[0]=="jaw"]
        assert len(set(widths))==3 and all(w not in (30,70) for w in widths)
        assert all(e["sent_ids"]==[0x155,0x156,0x157,0x159] for e in events if "sent_ids" in e)
        result[group]=dict(preview_can_writes=0,preview_usb_writes=0,simulated_can_widths_mm=widths,
                           simulated_sent_ids=["0x155","0x156","0x157","0x159"],new_pose_gate=False)
    return result


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),ensure_ascii=False))
