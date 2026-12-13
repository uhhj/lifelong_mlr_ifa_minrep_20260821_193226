"""In-memory dispatch regression. Does not instantiate arm or USB devices."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def check(station):
    sys.path.insert(0,str(station))
    import runner
    from bus import DRIVES
    output={}
    for key,p in runner.PROFILES.items():
        if p.get("staged",{}).get("variant")!="OBS":
            continue
        q=[math.radians(x) for x in (-20.,55.,-35.,37.,68.,-42.)]+[51.]
        calls=[]
        goals=[]
        events=[]
        def command(target,ids):
            calls.append(target)
            ids.extend([0x155,0x156,0x157])
        def move(width):
            goals.append(width)
            return clock.now
        arm=SimpleNamespace(start_joint_mode=lambda:None,command=command)
        jaw=SimpleNamespace(enable=lambda:None,move=move)
        base=10_000_000_000
        clock=SimpleNamespace(now=base,monotonic_ns=lambda:clock.now)
        state=runner.I1PikaState(base-2_000_000_000)
        session=runner.Session(state,arm,events.append,base,profile=p,b3_tracking=True)
        session.gripper=jaw

        def frame(n, target):
            now=base+n*33_000_000
            clock.now=now
            state.status=(now,bytes((1,0,1,0,0,0,0,0)))
            state.drives.update({i:(now,0x40) for i in DRIVES})
            state.joints.append((now,now,q[:6]))
            state.widths.append((now,q[6],0x40,None))
            session.beat=session.requested=now
            session.prediction(dict(stamp=now,q=q,p=q[:6]+[target],full=True,images={}),now)

        with patch.object(runner,"time",clock):
            frame(0,55)
            assert not calls and not goals
            session.begin(base)
            for i, target in enumerate([55,30,30,55],1):
                frame(i,target)
        assert goals==[55,30,55] and all(t[-1]==0 for t in calls) and len(calls)==4
        assert [r["pika_target_mm"] for r in events if r.get("sent")]==[55,30,30,55]
        output[p["staged"]["variant"]]=dict(mock_switches=goals,preview_writes=0,can_gripper_targets=0,arm_steps=len(calls))
    assert set(output) == {"OBS"}
    return output


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
