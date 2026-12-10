"""Replay archived C10 predictions through the native CAN dispatch with an in-memory arm."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def replay(station, logs):
    sys.path.insert(0, str(station))
    import runner
    from bus import DRIVES
    from i1_native_can import I1CanArm, I1CanState

    key = "B3-Drawer-C10-20261210"
    profile = runner.PROFILES[key]
    assert profile["gripper_transport"] == "piper_native_can"
    assert not runner.uses_i1_pika_usb17(profile)
    results = {}
    for stamp in ("143210", "143319", "143524"):
        path, = logs.glob(f"20261210_{stamp}_*{key}.jsonl")
        events = [json.loads(row) for row in path.read_bytes().splitlines()]
        header = events[0]
        assert header["policy"]["sha256"] == profile["sha256"]
        assert header["gripper_control"]["mode"] == "ode_stream_mm"
        assert header["gripper_transport"]["transport"] == "CAN"
        start = next(e for e in events if e["event"] == "start")
        sent = [e for e in events if e.get("sent") and e.get("mode") == "execute"]
        t0, initial = start["mono_ns"], start["initial"]
        clock = SimpleNamespace(now=t0)
        clock.monotonic_ns = lambda: clock.now
        jaws = []

        class Arm:
            command = I1CanArm.command
            interface = SimpleNamespace(JointCtrl=lambda *j: None,
                                        GripperCtrl_V3=lambda width, *args: jaws.append(width))
            def _call(self, receipt, count, fn, *args):
                fn(*args)
                receipt.extend([0x155, 0x156, 0x157] if count == 3 else [0x159])
            def start_joint_mode(self):
                pass
            def drain(self, state):
                pass

        trace = []
        state = I1CanState(t0 - 2_000_000_000)
        session = runner.Session(state, Arm(), trace.append, t0, profile=profile, b3_tracking=True)
        assert session.gripper is None
        def feedback(now, values):
            state.status = (now, bytes((1, 0, 1, 0, 0, 0, 0, 0)))
            state.drives.update({i: (now, 0x40) for i in DRIVES})
            state.joints.append((now, now, values[:6]))
            state.widths.append((now, values[6], 0x40, None))

        with patch.object(runner, "time", clock):
            feedback(t0, initial)
            session.requested = session.beat = t0
            session.prediction(dict(stamp=t0, q=initial, p=initial, full=True, images={}), t0)
            assert not jaws
            session.begin(t0)
            for record in sent:
                now = record["mono_ns"]
                clock.now = session.beat = now
                feedback(now, record["measured_at_send"])
                session.requested = record["stamp"]
                session.prediction({k:record[k] for k in ("stamp","q","p","full","images")}, now)
                assert trace[-1]["sent_ids"] == record["sent_ids"] == [0x155,0x156,0x157,0x159]
                assert not trace[-1].get("pika_write_sent")
                assert jaws[-1] == round(record["native_can_target_mm"] * 1000)
        assert len(jaws) == len(sent)
        results[stamp] = dict(frames=len(sent), distinct_targets=len(set(jaws)),
                              min_mm=min(jaws)/1000, max_mm=max(jaws)/1000,
                              historical_can_targets_matched=len(jaws))
    return results


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), Path(sys.argv[2]))))
