"""Reconstruct enable/disable ordering in a usbmon recording. Offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("capture", type=Path)
parser.add_argument("reports", type=Path)
parser.add_argument("result", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.reports / "piper_pika_three_way_20261204"))
from compare import collect, ms, width

writes, frames, _ = collect(args.capture)
enable = next(w.t for w in writes if w.raw[0] == 11)
frames = [(t, f) for t, f in frames if f["motorstatus.Status"] in ("0x00", "0x40")]
def row(t, f):
    return dict(ms=ms(t, enable), status=f["motorstatus.Status"],
                phase_mA=f["motor.Current"], bus_current=f["motorstatus.BusCurrent"],
                speed=f["motor.Speed"], mm=round(width(f["motor.Position"]), 3))
changes = []
for t, f in frames:
    if not changes or f["motorstatus.Status"] != changes[-1]["status"]:
        changes.append(row(t, f))
near = [row(t, f) for t, f in frames if -30 <= ms(t, enable) <= 175]
before = [f for t, f in frames if t < enable]
result = dict(sha256=hashlib.sha256(args.capture.read_bytes()).hexdigest(),
              writes=[dict(ms=ms(w.t, enable), completion_ms=ms(w.completed, enable),
                           opcode=hex(w.raw[0])) for w in writes],
              before_current_range=[min(f["motor.Current"] for f in before),
                                    max(f["motor.Current"] for f in before)],
              pre_frames=len(before), changes=changes, near=near, last=row(*frames[-1]))
args.result.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
print(json.dumps({k:result[k] for k in ("writes","pre_frames","before_current_range","changes","last")}))
