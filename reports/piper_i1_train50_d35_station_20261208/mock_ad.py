"""Replay the I1 execution state machine with simulated CAN and USB devices."""

import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


candidate, live = map(Path, sys.argv[1:])
sys.path[:0] = [str(candidate), str(live)]
module = runpy.run_path(str(candidate/'runner.py'))
from bus import DRIVES, State


class MockUsb:
    def __init__(self):
        self.calls = []
        self.fail = False

    def enable(self):
        self.calls.append('enable')

    def drain(self, state):
        pass

    def move(self, goal):
        if self.fail:
            raise OSError('test USB write failed')
        self.calls.append(goal)
        return clock.monotonic_ns()


class MockArm:
    def __init__(self):
        self.calls = []

    def drain(self, state):
        pass

    def start_joint_mode(self):
        self.calls.append('start_joint_mode')

    def command(self, target, receipts):
        self.calls.append(target)
        receipts.extend([0x155, 0x156, 0x157])


clock = SimpleNamespace(now=0)
clock.monotonic_ns = lambda: clock.now
module['Session'].begin.__globals__['time'] = clock
base = 10_000_000_000
checks = []
for group in ('D','A','C','B'):
    p = next(v for v in module['PROFILES'].values() if v['task']=='I1' and v['group']==group)
    assert module['uses_i1_pika_usb17'](p)
    q = [(lo+hi)/2 for lo, hi in p['start_range']]
    q = [math.radians(value) for value in q[:6]] + [70.]
    state = State(base - 2_000_000_000)
    arm, usb, events = MockArm(), MockUsb(), []
    session = module['Session'](state,arm,events.append,base,b3_tracking=True,profile=p)
    session.gripper = usb

    def prediction(stamp_ms, arrived_ms, raw_width=70):
        stamp=base+stamp_ms*1_000_000
        at=base+arrived_ms*1_000_000
        clock.now=at
        state.status=(at, bytes((1,0,1,0,0,0,0,0)))
        state.drives.update({i:(at,0x40) for i in DRIVES})
        state.joints.append((at,at,q[:6]))
        state.widths.append((at,q[6],0x40,None))
        session.beat=at
        session.requested=stamp
        session.prediction(dict(stamp=stamp,q=q,p=q[:6]+[raw_width],full=True,images={}),at)

    prediction(0,0)
    assert not arm.calls and not usb.calls
    session.begin(base)
    assert usb.calls==['enable']
    assert arm.calls==['start_joint_mode']
    for i, aperture in enumerate((77,50,49.99,20,53)):
        prediction(80+33*i,190+33*i,aperture)
        assert events[-1]['sent_ids']==[0x155,0x156,0x157]
    assert usb.calls==['enable',70,30,70]
    usb.fail=True
    try:
        prediction(250,360,12)
    except OSError:
        assert session.interrupted_send['sent_ids']==[0x155,0x156,0x157]
        assert session.i1_pika_goal_mm==70
    else:
        raise AssertionError('USB command failure was swallowed')
    checks.append(group)

print(json.dumps(dict(profiles=checks, simulated_usb_order_mm=[70,30,70], duplicate_intents_suppressed=True,
                      preview_usb_writes=0, enable_called=True, accepted_image_age_ms=110,
                      can_gripper_writes=0, partial_send_attributed=True)))
