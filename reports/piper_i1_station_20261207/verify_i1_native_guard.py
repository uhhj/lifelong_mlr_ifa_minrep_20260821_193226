"""Exercise the staged I1 Session and native SDK adapter with mock transport only."""

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace


def validate(stage):
    sys.path.insert(0, str(stage))
    from bus import DRIVES
    from i1_native_can import I1CanArm, I1CanState
    from runner import FRESH_NS, PROFILES, Session

    profile = PROFILES['I1-ode50-clean-20261207']
    now = 10_000_000_000
    q = [(lo+hi)/2 for lo, hi in profile['start_range']]
    q[:6] = [math.radians(x) for x in q[:6]]
    state = I1CanState(now - 2_000_000_000)
    state.status = (now, bytes((1,0,1,0,0,0,0,0)))
    state.drives.update({cid: (now, 0x40) for cid in DRIVES})
    state.joints.append((now, now, q[:6]))
    state.widths.append((now, q[6], 0x40, None))
    arm = I1CanArm.__new__(I1CanArm)
    arm.submitted = None
    calls = []

    def sdk(ids):
        def call(*positions):
            calls.append((tuple(ids), positions))
            arm.submitted.extend(ids)
        return call

    reading = SimpleNamespace(time_stamp=100.0, gripper_state=SimpleNamespace(mode=0, status_code=0xC0, grippers_val=76700))
    arm.interface = SimpleNamespace(MotionCtrl_2=sdk([0x151]), JointCtrl=sdk([0x155,0x156,0x157]),
                                    GripperCtrl_V3=sdk([0x159]), EmergencyStop=sdk([0x150]),
                                    GetArmGripperMsgs_V3=lambda: reading)
    try:
        state.ready(now)
    except ValueError as error:
        assert '70 mm' in str(error)
    else:
        raise AssertionError('Unverified gripper range accepted')
    arm._observe(state, 0x2A8, now, reading.time_stamp)
    assert state.observed_large_gripper and state.widths[-1][1:3] == (76.7,0x40)
    state.widths.append((now, q[6], 0x40, None))
    state.ready(now)
    rows = []
    session = Session(state, arm, rows.append, now, b3_tracking=True, profile=profile)
    assert session.native_i1 and session.gripper is None

    def predict(at, *, full=True, stale_ns=0):
        state.joints.append((at, at, q[:6]))
        state.widths.append((at, q[6], 0x40, None))
        session.requested = at
        pred = list(q)
        pred[6] = max(0, q[6]-10.0)
        session.prediction(dict(p=pred,q=q,stamp=at,full=full,images={}), at+stale_ns)

    predict(now)
    assert not calls and rows[-1]['mode'] == 'preview'
    session.begin(now)
    assert [entry[0] for entry in calls] == [(0x151,)]
    predict(now+33_333_334)
    assert [entry[0] for entry in calls] == [(0x151,), (0x155,0x156,0x157), (0x159,)]
    sent = rows[-1]
    assert sent['mode'] == 'execute' and sent['sent_ids'] == [0x155,0x156,0x157,0x159]
    assert sent['native_can_target_mm'] == sent['sent'][6]
    assert abs(q[6]-sent['sent'][6] - 35*0.033333334) < 1e-8
    for t,opts in [(now+66_666_668,dict(full=False)),(now+100_000_002,dict(stale_ns=FRESH_NS+1))]:
        try:
            predict(t,**opts)
        except ValueError as error:
            assert '过期' in str(error)
        else:
            raise AssertionError('Stale or incomplete prediction passed')
        assert len(calls) == 3
    reading.gripper_state.status_code = 0
    try:
        arm._observe(state, 0x2A8, now, reading.time_stamp)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Disabled native gripper accepted in execution')
    state.active = False
    arm.stop()
    assert [ids for ids,args in calls][-1] == (0x150,)
    return dict(preview_sends=0, physical_can_sends=0, simulated_command_ids=sent['sent_ids'],
                requested_limit_mm_s=35, simulated_stop_id=0x150, stale_and_incomplete_rejected=True,
                unknown_gripper_range_rejected=True, disabled_feedback_rejected=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.stage.resolve(strict=True))))


if __name__ == '__main__':
    main()
