"""Exercise the installed startup and feedback paths with a virtual clock and a fake USB device."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib
import json
import socket
import sys


def offline(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise RuntimeError("CAN is unavailable during replay")
    if event == "open" and isinstance(args[0], str) and args[0].startswith(("/dev/tty", "/dev/serial", "/dev/video", "/dev/bus/usb")):
        raise RuntimeError("Devices are unavailable during replay")


sys.addaudithook(offline)
tree, live, field, previous, output = map(Path, sys.argv[1:6])
sys.path[:0] = [str(tree), str(live), str(live / "pika_vendor")]
import b1_gripper
import manual_sdk
import pure74_usb
import runner

modules = (b1_gripper, manual_sdk, pure74_usb, runner)
for module in modules:
    assert Path(module.__file__).parent.resolve() == tree.resolve()
clock = SimpleNamespace(ns=0)
clock.monotonic_ns = lambda: clock.ns
clock.monotonic = lambda: clock.ns / 1e9


def advance(seconds):
    clock.ns += round(seconds * 1e9)


clock.sleep = advance
for module in modules:
    module.time = clock


def start(cls, base):
    clock.ns = 1_000_000_000
    history = [(clock.monotonic() - i * .006, base, 24.2, 0) for i in reversed(range(50))]
    device = Mock()
    device.recent.side_effect = lambda: history
    device.recent_with_current.side_effect = lambda: (history, [9.] * len(history))

    def enable():
        advance(.002)
        history.append((clock.monotonic(), base, 24.2, 64))
        return True

    device.enable.side_effect = enable
    b1_gripper.open_gripper = lambda: device
    gripper = cls()
    gripper.switch(True)
    assert not gripper.enabling and not gripper.pending
    return gripper, history


def feed(gripper, history, t, width, volts=24.2, status=64):
    clock.ns = t
    history.append((clock.monotonic(), width, volts, status))
    gripper._update()


def reject(action):
    try:
        action()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("Feedback unexpectedly passed")


run = [json.loads(line) for line in field.open()]
base = next(r["initial"][6] for r in run if r["event"] == "start")
trace = [json.loads(line) for line in (field.with_suffix("") / "pika.jsonl").open()]
frames = [f for r in trace if r["event"] == "pika_usb_read" for f in r["frames"] if f["status"] == 64]
assert run[-1]["event"] == "end" and len(frames) == 137
targets = []
for cls in (b1_gripper.B1Gripper, pure74_usb.StreamGripper):
    g, history = start(cls, base)
    bounds = list(g.bounds)
    origin = clock.ns + 6_000_000
    passed = 0
    error = None
    for f in frames:
        try:
            feed(g, history, origin + f["rx_ns"] - frames[0]["rx_ns"], f["width_mm"], f["voltage_v"], f["status"])
        except ValueError as exc:
            error = str(exc)
            break
        passed += 1
    assert not g.device.set_gripper_distance.called
    targets.append(dict(path=cls.__name__, bounds_mm=bounds, accepted_frames=passed, error=error))
assert "55.46" in targets[0]["error"]
old = len(sys.argv) == 7 and sys.argv[6] == "old"
q = next(r["initial"] for r in run if r["event"] == "start")
state = Mock(active=False)
state.observation.side_effect = [q, [*q[:6], 55.461279178415964]]
arm = Mock()
session = runner.Session(state, arm, lambda r: None, clock.ns, b3_tracking=True, profile=runner.PROFILES[runner.PURE_KEY])
session.latest = {"full": True, "stamp": clock.ns, "p": q}
session.gripper = Mock(armed=True)
try:
    session.begin(clock.ns)
    assert session.grip_settling and not old
    handshake = "entered settling"
except RuntimeError as exc:
    assert old and "1 mm" in str(exc)
    handshake = str(exc)
assert not arm.command.called and not session.gripper.send_width.called
if old:
    assert targets[0]["error"] == targets[1]["error"]
else:
    assert targets[1]["error"] is None and targets[1]["accepted_frames"] == len(frames)

controls = {}
if not old:
    cases = json.loads(previous.read_bytes())
    for name in ("negative", "zeros"):
        original = cases[name]["frames"]
        g, history = start(pure74_usb.StreamGripper, original[0]["opening_mm"])
        start_ns = clock.ns + 5_000_000
        for index, f in enumerate(original):
            args = (g, history, start_ns + f["rx_ns"] - original[0]["rx_ns"],
                    f["opening_mm"], f["voltage_v"], f["status"])
            if name == "zeros" and index == 2:
                controls["double_zero"] = reject(lambda: feed(*args))
                break
            feed(*args)
            if index == 1:
                assert g.pending and not g.device.set_gripper_distance.called
        if name == "negative":
            assert not g.pending and g.recoveries[-1]["kind"] == "negative"
            controls["single_negative"] = "recovered"

    for label, sample in {"absolute_travel": (91., 24.2, 64), "drive_fault": (56., 24.2, 128),
                          "voltage_fault": (56., 18., 64)}.items():
        g, history = start(pure74_usb.StreamGripper, base)
        controls[label] = reject(lambda: feed(g, history, clock.ns + 5_000_000, *sample))
    g, history = start(pure74_usb.StreamGripper, 0.)
    feed(g, history, clock.ns + 5_000_000, 0.)
    assert not g.pending
    controls["closed_start_zero_valid"] = True
    g, history = start(pure74_usb.StreamGripper, base)
    clock.ns = g.ready_after_ns + 1
    feed(g, history, clock.ns, base)
    assert g.send_width(56., clock.ns, clock.ns + 100_000_000)
    assert g.bounds == (44., 68.)
    controls["after_target_12mm_tracking"] = reject(lambda: feed(g, history, clock.ns + 5_000_000, 69.))
    controls["stale_feedback"] = reject(lambda: (advance(.1), g._update()))
result = dict(real_enabled_frames=len(frames), handshake_at_same_excursion=handshake,
              procedure="mock startup; replay archived enabled feedback in order",
              paths=targets, controls=controls, hashes={Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules})
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
