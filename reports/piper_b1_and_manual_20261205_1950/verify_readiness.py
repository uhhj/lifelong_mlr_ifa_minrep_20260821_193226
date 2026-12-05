"""Reproduce the rejected start without touching the Pika device or CAN interface."""
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace


def verify(console):
    sys.path.insert(0, str(console))
    from pika_binary_usb import PikaBinaryUSB
    from runner import NATIVE_SIX, PROFILES, Session

    now = time.monotonic_ns()
    device = PikaBinaryUSB.__new__(PikaBinaryUSB)
    device.condition = threading.Condition()
    device.owned = False
    device.error = None
    device.boundary = SimpleNamespace(fault=None, bad_since=None)
    calls = []
    device.switch = lambda enable: calls.append(("enable", enable))
    arm = SimpleNamespace(start_joint_mode=lambda: calls.append(("arm_start", True)))
    state = SimpleNamespace(active=False, ready=lambda _: None)
    session = Session(state, arm, lambda _: None, now, b3_tracking=True, profile=PROFILES[NATIVE_SIX])
    session.gripper = device
    session.latest = dict(stamp=now, full=True, p=[0.0, .93, -.72, 0., 1.22, 0., 66.])
    boundary_values = {}
    for width in [64.74171465327086, 65.34, 65.35, 66.65, 66.66]:
        now = time.monotonic_ns()
        device.feedback = deque((now-i*5_000_000,width,0,0.,0.) for i in reversed(range(31)))
        try:
            device.check_start()
            boundary_values[str(width)] = True
        except ValueError:
            boundary_values[str(width)] = False
    assert list(boundary_values.values()) == [False,False,True,True,False]
    width = 64.74171465327086
    now = time.monotonic_ns()
    session.beat = session.latest["stamp"] = now
    device.feedback = deque((now-i*5_000_000,width,0,0.,0.) for i in reversed(range(31)))
    state.observation = lambda _: [0.0, .93, -.72, 0., 1.22, 0., width]
    try:
        session.begin(now)
    except ValueError as error:
        text = str(error)
    else:
        raise AssertionError("Archived invalid opening allowed hardware start")
    assert not calls and not state.active and "64.74" in text and "65.35" in text
    return dict(hardware_calls_on_rejected_start=len(calls), archived_rejection=text,
                opening_cases=boundary_values)


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
