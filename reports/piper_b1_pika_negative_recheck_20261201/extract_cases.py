"""Extract the original Pika feedback windows from two archived, ended runs."""

import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(work, name, kind):
    path = work / "policy_runs" / (name + ".jsonl")
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert events[-1]["event"] == "end"
    stop = next(r for r in events if r["event"] == "pika_stop_trace")
    raw = stop["frames"]
    if kind == "negative":
        indices = [i for i, r in enumerate(raw) if r["width_mm"] is not None and r["width_mm"] < 0]
        assert len(indices) == 1
    else:
        indices = [i for i, r in enumerate(raw) if r["width_mm"] == 0]
        assert len(indices) == 2 and indices[1] == indices[0] + 1
    first, last = indices[0] - 1, indices[-1] + 1
    assert 0 <= first < last < len(raw)
    parsed = []
    for r in raw[first:last+1]:
        wire = json.loads(r["usb_frame"])
        assert int(wire["motorstatus"]["Status"], 16) == r["status"]
        parsed.append(dict(rx_ns=r["rx_ns"], opening_mm=r["width_mm"], voltage_v=r["voltage_v"], status=r["status"],
                           motor_position=wire["motor"]["Position"], motor_speed=wire["motor"]["Speed"]))
    assert all(a["rx_ns"] < b["rx_ns"] for a, b in zip(parsed, parsed[1:]))
    return dict(log_sha256=sha(path), stop_ns=stop["stop_requested_ns"], frames=parsed, bounds_mm=stop["bounds_mm"],
                end=events[-1]["detail"])


def main(work, negative, zeros):
    live = work / "piper_test_console_pika_b1_full_v1"
    names = ("manual_sdk.py", "b1_gripper.py", "runner.py", "bus.py", "b1_placement.py")
    return dict(installed_hashes={name: sha(live / name) for name in names},
                negative=case(work, negative, "negative"), zeros=case(work, zeros, "zeros"))


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), *sys.argv[2:]), indent=2, ensure_ascii=False, allow_nan=False))
