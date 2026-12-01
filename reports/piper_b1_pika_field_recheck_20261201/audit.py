"""Read ended B1 logs and source files without opening USB, CAN, or cameras."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys


TZ = timezone(timedelta(hours=8))
CONTROL_FILES = ("manual_sdk.py", "b1_gripper.py", "runner.py")


def read_jsonl(path):
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        raise ValueError(f"Archive has an incomplete final line: {path.name}")
    return [json.loads(line) for line in data.splitlines()], hashlib.sha256(data).hexdigest()


def at(stamp_ns):
    return datetime.fromtimestamp(stamp_ns / 1e9, TZ).isoformat(timespec="milliseconds")


def ms(duration_ns):
    return round(duration_ns / 1e6, 3)


def widths(values):
    values = [value for value in values if value is not None]
    return dict(count=len(values), min_mm=round(min(values), 6) if values else None,
                max_mm=round(max(values), 6) if values else None,
                negative=sum(value < 0 for value in values), zero=sum(value == 0 for value in values))


def audit(work, run):
    if Path(run).name != run or "_B1-" not in run:
        raise ValueError("Expected an archived B1 run name")
    folder = work / "policy_runs"
    rows, log_sha = read_jsonl(folder / (run + ".jsonl"))
    header, end = rows[0], rows[-1]
    if not header["task"].startswith("B1-") or end["event"] != "end":
        raise ValueError("Expected a finished B1 run")
    inputs, input_sha = read_jsonl(folder / header.get("capture_dir", run) / "inputs.jsonl")
    [trace] = [row for row in rows if row["event"] == "pika_stop_trace"]
    [start] = [row["mono_ns"] for row in rows if row["event"] == "gripper_stable"]
    stop = trace["stop_requested_ns"]
    offset = header["wall_ns"] - header["mono_ns"]
    events = Counter(row["event"] for row in rows)
    sends = [row for row in rows if row["event"] == "prediction" and row.get("sent")]
    if not sends:
        raise ValueError("The archive contains no B1 target dispatches")

    frames = trace["frames"]
    before_stop = [row for row in frames if start <= row["rx_ns"] < stop]
    after_stop = [row for row in frames if row["rx_ns"] >= stop]
    anomalies = []
    for row in before_stop:
        width = row.get("width_mm")
        if width is not None and width <= 0:
            timestamp = row["rx_ns"]
            next_frame = next((candidate for candidate in before_stop if candidate["rx_ns"] > timestamp), None)
            until = min(timestamp + 25_000_000, stop, next_frame["rx_ns"] if next_frame else stop)
            arm_in_window = [r for r in sends if timestamp <= r["send_started_ns"] < until]
            pika_in_window = [r for r in sends if r.get("pika_target_mm") is not None
                              and r["send_started_ns"] < until and r["pika_write_finished_ns"] >= timestamp]
            anomalies.append(dict(at=at(timestamp + offset), width_mm=width, status=row["status"],
                                  next_mm=next_frame["width_mm"] if next_frame else None,
                                  candidate_window_ms=ms(until - timestamp), arm_target_starts=len(arm_in_window),
                                  pika_dispatch_intervals_overlapping=len(pika_in_window)))

    live = work / "piper_test_console_pika_b1_full_v1"
    fingerprints = {}
    for name in CONTROL_FILES:
        path = live / name
        fingerprints[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  predates_session=path.stat().st_mtime_ns <= header["wall_ns"])

    return dict(run=run, profile_sha256=header["policy"]["sha256"], shell_started=at(header["wall_ns"]),
                execution_begin=at(start + offset), stop_requested=at(stop + offset), elapsed_ms=ms(stop - start),
                hashes=dict(run_log=log_sha, input_index=input_sha, installed=fingerprints),
                events=dict(events), arm_goals=len(sends), pika_goals=sum(row.get("pika_target_mm") is not None for row in sends),
                decision_opening=widths([row["measured_at_send"][-1] for row in sends]),
                observation_opening=widths([row["q"][-1] for row in inputs if row.get("q")
                                            and row.get("mode_at_query") == "execute"]),
                joint_goals_last_before_stop_ms=ms(stop - sends[-1]["send_finished_ns"]),
                usb_trace=dict(total_frames=len(frames), first_raw_after_execution_begin_ms=ms(frames[0]["rx_ns"] - start),
                               first_raw_before_stop_ms=ms(stop - frames[0]["rx_ns"]),
                               last_raw_after_stop_ms=ms(frames[-1]["rx_ns"] - stop),
                               before_stop=widths([row.get("width_mm") for row in before_stop]),
                               after_stop=widths([row.get("width_mm") for row in after_stop]),
                               before_stop_status=dict(Counter(row.get("status") for row in before_stop)),
                               before_stop_incomplete=sum(any(row.get(key) is None for key in ("width_mm", "voltage_v", "status"))
                                                          for row in before_stop), anomaly_candidates=anomalies),
                end_detail=end["detail"], end_outcome=end["outcome"])


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]), sys.argv[2])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
