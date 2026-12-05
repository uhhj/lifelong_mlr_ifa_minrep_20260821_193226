"""Exercise the installed classes with archived and synthetic feedback, without devices."""
import json
from collections import deque
from pathlib import Path
import sys
from threading import Lock


def verify(station, audit_path):
    sys.path.insert(0, str(station))
    from bus import DRIVES, NS, State, bounded_target
    from catalog import catalog, outside_start
    from passive_fingers import PassiveFingers

    archived = json.loads(audit_path.read_bytes())
    now = 2 * NS
    state = State(0)
    state.status = now, bytes((1, 0, 1, 0, 0, 0, 0, 0))
    state.drives = {cid: (now, 0x40) for cid in DRIVES}
    state.active = state.passive_fingers = True
    joints = [0.0, 0.91, -0.72, 0.0, 1.22, 0.0]
    state.joints.append((now, now, joints))
    gripper = PassiveFingers.__new__(PassiveFingers)
    gripper.lock = Lock()
    gripper.error = None
    gripper.queue = deque()
    samples_mm = [r["width_at_send_mm"] for r in archived["snapshots"]]
    profile = catalog()["B1-native-roi74-six-20261204"]
    assert outside_start(joints + [66.13], profile) == []
    assert outside_start(joints + [72.17], profile)
    for opening in [*samples_mm, 68.01, 69.0, 72.17, 63.99]:
        gripper.queue.append((now, opening, 0, 0.0))
        gripper.drain(state)
        state.ready(now)
        feedback = state.observation(now)
        assert feedback == joints + [opening]
        assert bounded_target(feedback, feedback, feedback, 0, arm_only=True) == joints

    kept = {}
    for label, status in (("unexpected_enable", 0x40), ("invalid_feedback", -1)):
        gripper.queue.append((now, 66.13, status, 0.0))
        try:
            gripper.drain(state)
        except ValueError as error:
            kept[label] = str(error)
        else:
            raise AssertionError(label)
    late = now + 61_000_000
    state.status = late, state.status[1]
    state.drives = {cid: (late, 0x40) for cid in DRIVES}
    state.joints.append((late, late, joints))
    try:
        state.ready(late)
    except ValueError as error:
        kept["lost_fresh_feedback"] = str(error)
    else:
        raise AssertionError("Missing fresh Pika feedback did not block")
    return dict(archived_openings_tested=len(samples_mm),
                additional_openings_accepted=[68.01, 69.0, 72.17, 63.99],
                start_opening_range_mm=profile["start_range"][-1],
                independent_rejections=kept)


if __name__ == "__main__":
    print(json.dumps(verify(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2))
