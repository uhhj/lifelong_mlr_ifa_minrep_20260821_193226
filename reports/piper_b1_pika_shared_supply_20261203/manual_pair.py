"""Compare archived requests to the same gripper opening, without device I/O."""
import argparse
import hashlib
import json
from pathlib import Path


CASES = [
    ("reverse_15", "sdk-1795771313479386767.json", 15.0),
    ("reached_15", "sdk-1795771328016148807.json", 15.0),
    ("reverse_40", "sdk-1795782406700225426.json", 40.0),
    ("reached_40", "sdk-1795782484181623436.json", 40.0),
]


def span(values):
    return [round(min(values), 4), round(max(values), 4)]


def check(folder):
    result = {}
    requests = {}
    for case, name, target in CASES:
        data = (folder / name).read_bytes()
        report = json.loads(data)
        goal, = [g for g in report["goals"] if g["target_mm"] == target]
        request = goal["request_ns"]
        requests[case] = request
        entry = dict(source=name, sha256=hashlib.sha256(data).hexdigest(),
                     start_mm=round(goal["start_mm"], 4), target_mm=target,
                     reached_mm=goal.get("observed_mm"))
        result[case] = entry
        completed = report.get("last_completed_motion", {})
        if completed.get("request_ns") == request:
            frames = completed["frames"]
        elif report["goals"][-1]["request_ns"] == request:
            frames = report["last_motion_frames"]
        else:
            entry["raw_window_available"] = False
            continue
        entry["raw_window_available"] = True
        cut = report["disable_requested_ns"]
        entry["disable_requested_ms"] = round((cut - request) / 1e6, 3)
        before = []
        after = []
        for frame in frames:
            delta = frame["rx_ns"] - request
            if not -60_000_000 <= delta <= 40_000_000 or frame["rx_ns"] >= cut:
                continue
            raw = json.loads(frame["usb_frame"])
            row = dict(ms=round(delta / 1e6, 3), width_mm=round(frame["width_mm"], 4),
                       angle_rad=raw["motor"]["Position"], speed_rad_s=raw["motor"]["Speed"],
                       current_ma=raw["motor"]["Current"], voltage_v=raw["motorstatus"]["Voltage"],
                       status=raw["motorstatus"]["Status"])
            (before if delta < 0 else after).append(row)
        assert before and after
        entry["baseline_60ms"] = dict(count=len(before), time_ms=span([r["ms"] for r in before]),
                                      width_mm=span([r["width_mm"] for r in before]),
                                      speed_rad_s=span([r["speed_rad_s"] for r in before]))
        entry["voltage_v"] = span([r["voltage_v"] for r in before + after])
        entry["status"] = sorted({r["status"] for r in before + after})
        # Display only landmarks, so identical motor samples arriving in separate
        # USB frames cannot be counted as independent response measurements.
        moving = [r for r in after if abs(r["speed_rad_s"]) > 0.1]
        entry["first_motion_sample"] = moving[0]
        entry["last_sample_within_40ms_before_disable"] = after[-1]
    return dict(cases=result, interval_between_15mm_requests_s=round(
        (requests["reached_15"] - requests["reverse_15"]) / 1e9, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manual_archive", type=Path)
    print(json.dumps(check(parser.parse_args().manual_archive), indent=2, allow_nan=False))
