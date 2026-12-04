"""Recompute the two physical RX-only samples and the separate ROS simulation."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_pika_posvel_steps_20261203"))
from read_wire import width


def read_json(path):
    return json.loads(path.read_bytes())


def verify_rx(archive, stem, expected_angle=0.7698):
    sample = read_json(archive / (stem + ".json"))
    raw = (archive / (stem + ".raw")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sample["raw_sha256"]
    pattern = rb'\{\s*"motor"\s*:\s*\{[^{}]*\}\s*,\s*"motorstatus"\s*:\s*\{[^{}]*\}\s*\}'
    readings = []
    for record in re.findall(pattern, raw):
        try:
            frame = json.loads(record)
            motor, status = frame["motor"], frame["motorstatus"]
            readings.append((float(motor["Position"]), float(motor["Speed"]),
                             status["Status"], float(status["Voltage"])))
        except (KeyError, TypeError, ValueError):
            continue
    assert len(readings) == sample["reports"]
    assert set(readings) == {(expected_angle, 0.0, "0x00", 24.2)}
    tz = timezone(timedelta(hours=8))
    def local(stamp):
        return datetime.fromtimestamp(stamp / 1e9, tz).isoformat(timespec="milliseconds")
    return dict(start=local(sample["start_ns"]), end=local(sample["end_ns"]),
                valid_frames=len(readings), position_rad=readings[0][0],
                width_mm=round(width(readings[0][0]), 4), speed_rad_s=0,
                status="0x00", voltage_V=24.2, sha256=sample["raw_sha256"])


def verify_sim(archive):
    wire = read_json(archive / "sim_summary.json")
    log = [json.loads(line) for line in (archive / "sim.jsonl").read_bytes().splitlines()]
    goals = [70.0] + [35.0, 66.0] * 20
    requests = [r for r in log if r["event"] == "position_request"]
    settled = [r for r in log if r["event"] == "target_settled"]
    assert [r["target_mm"] for r in requests] == [r["target_mm"] for r in settled] == goals
    assert [r["velocity"] for r in requests] == [.2] + [0] * 40
    assert wire["velocity_packet"] == struct.pack("<Bff2s", 13, .2, .2, b"\r\n").hex()
    assert (wire["position_writes"], wire["mit_writes"], wire["injected_bad_fields"],
            wire["false_zero"]) == (41, 0, 8, False)
    assert all(r["mm"] != 0 for r in log if r["event"] == "feedback")
    assert log[-1]["event"] == "result" and log[-1]["outcome"] == "settled"
    return wire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--closed", type=Path, help="Check the subsequent disabled endpoint against the last open sample.")
    args = parser.parse_args()
    if args.closed:
        before = verify_rx(args.archive, "photo_check")
        after = verify_rx(args.closed, "closed", expected_angle=0.0134)
        assert before["end"] < after["start"]
        assert read_json(args.closed / "axes_before.json") == [[60, 12, 0, 0]] * 6
        print(json.dumps({"before": before, "after": after,
                          "width_decrease_mm": round(before["width_mm"] - after["width_mm"], 4)}, indent=2))
        return
    axes = read_json(args.archive / "initial_axes.json")
    assert axes == [[60, 12, 0, 0]] * 6
    results = {"actual_passive_rx": [verify_rx(args.archive, name) for name in ("ready2", "photo_check")],
               "axes_initial_per_joint_counts_and_maxima": axes,
               "simulator_only": verify_sim(args.archive)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
