"""Recompute passive PiPER CAN, Pika USB and archived footage coverage."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_speed_source_20261203"))
from passive_status import finger_offset, summarize

TZ = timezone(timedelta(hours=8))


def can_status(path):
    speeds, drive = defaultdict(list), defaultdict(list)
    arm = Counter()
    errors = 0
    first = last = None
    for row in path.read_text().splitlines():
        stamp, bus, payload = row.split()
        assert bus == "can0"
        t = float(stamp[1:-1])
        if first is None:
            first = t
        last = t
        key, encoded = payload.split("#")
        code = int(key, 16)
        data = bytes.fromhex(encoded)
        if 0x251 <= code <= 0x256:
            assert len(data) == 8
            speeds[code - 0x250].append(int.from_bytes(data[:2], "big", signed=True))
        elif 0x261 <= code <= 0x266:
            assert len(data) == 8
            drive[code - 0x260].append(data[5])
        elif code == 0x2a1:
            arm[encoded] += 1
        elif code & 0x20000000:
            errors += 1
    axes = {}
    for j in range(1, 7):
        assert speeds[j] and drive[j]
        axes[str(j)] = dict(speed_frames=len(speeds[j]), max_absolute_speed_raw=max(map(abs, speeds[j])),
                            drive_frames=len(drive[j]), enabled_frames=sum(bool(v & 64) for v in drive[j]))
    return dict(time_beijing=[datetime.fromtimestamp(t, TZ).isoformat(timespec="milliseconds") for t in (first, last)],
                axes=axes, arm_status=dict(arm), error_frames=errors, sha256=sha256(path.read_bytes()).hexdigest())


def archive_coverage(path):
    rows = sorted(json.loads(path.read_bytes()), key=lambda r: (r["run"], r["t"]))
    spans = []
    period = []
    def record():
        angles = [r["q"] for r in period]
        widths = [2 * (finger_offset(q) - finger_offset(0)) for q in angles]
        spans.append(max(widths) - min(widths))
    for r in rows:
        if period and (r["status"] != 0 or r["run"] != period[-1]["run"] or r["t"] - period[-1]["t"] > 100_000_000):
            record()
            period = []
        if r["status"] == 0:
            period.append(r)
    if period:
        record()
    return dict(total_wrist_motor_pairs=len(rows), disabled_pairs=sum(r["status"] == 0 for r in rows),
                disabled_segments=len(spans), max_disabled_span_mm=round(max(spans), 6), max_gap_ms=100)


def audit(root):
    tx = [int((root / f).read_text()) for f in ("tx_before", "tx_after")]
    return dict(first_can=can_status(root / "can.log"), synchronous_can=can_status(root / "static-can.log"),
                synchronous_usb=summarize(root / "static.pcap"), tx_before_after=tx,
                archive=archive_coverage(root / "archived_camera_motor_pairs.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
