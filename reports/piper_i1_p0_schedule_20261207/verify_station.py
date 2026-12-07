"""Check existing I1 behavior and the authorized USB binary mapping without hardware."""

import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


candidate, live = map(Path, sys.argv[1:])
sys.path[:0] = [str(candidate), str(live)]
module = runpy.run_path(str(candidate/'runner.py'))
from bus import DRIVES

clock = SimpleNamespace(now=0)
clock.monotonic_ns = lambda: clock.now
module['Session'].begin.__globals__['time'] = clock
base = 10_000_000_000

for group in ('clean','noise','zero'):
    profile = module['PROFILES'][f'I1-ode50-{group}-20261207']
    q = [(lo+hi)/2 for lo, hi in profile['start_range']]
    q = [math.radians(angle) for angle in q[:6]] + [93.69]
    events, calls = [], []
    state = module['I1PikaState'](base-2_000_000_000)

    def command(target, receipts):
        assert target[-1] == 0
        receipts.extend((0x155,0x156,0x157))

    arm = SimpleNamespace(start_joint_mode=lambda: calls.append('MoveJ'), command=command)
    usb = SimpleNamespace(enable=lambda: calls.append('USB ON'),
                          move=lambda width: calls.append(width) or clock.now)
    session = module['Session'](state,arm,events.append,base,b3_tracking=True,profile=profile)
    session.gripper = usb

    def prediction(stamp_ms, arrival_ms, width):
        now = base+arrival_ms*1_000_000
        clock.now = now
        state.status = (now,bytes((1,0,1,0,0,0,0,0)))
        state.drives.update({i:(now,0x40) for i in DRIVES})
        state.joints.append((now,now,q[:6]))
        state.widths.append((now-35_000_000,q[6],0x04,1200))
        stamp = base+stamp_ms*1_000_000
        session.requested = stamp
        session.beat = now
        session.prediction(dict(p=q[:6]+[width],q=q,stamp=stamp,full=True,images={}),now)

    prediction(0,0,74.)
    assert not calls
    session.begin(base)
    assert calls == ['USB ON','MoveJ']
    for index, aperture in enumerate((75.,76.,49.99,0.,50.)):
        prediction(33*(index+1),33*(index+1)+110,aperture)
        assert events[-1]['sent_ids'] == [0x155,0x156,0x157]
    assert calls == ['USB ON','MoveJ',70,30,70], calls

print(json.dumps(dict(groups=['clean','noise','zero'], preview_sends=0, width_mm=93.69,
                      usb_feedback_age_ms=35, usb_reported_status_code='0x04',
                      immediate_start_without_usb_ack=True, prediction_age_ms=110,
                      movement_requests_mm=[70,30,70], no_native_can_jaw_commands=True)))
