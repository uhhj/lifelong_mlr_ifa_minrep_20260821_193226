"""Read a snapshot of the latest B1 height preview. No device access or control."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


TZ = timezone(timedelta(hours=8))
NS_MS = 1_000_000


def clock(ns):
    return datetime.fromtimestamp(ns / 1e9, TZ).isoformat(timespec="milliseconds")


def summary(values):
    if not values:
        return None
    return {"min": round(min(values), 3), "median": round(statistics.median(values), 3),
            "p95": round(sorted(values)[math.ceil(len(values) * .95) - 1], 3), "max": round(max(values), 3)}


def snapshot(path):
    if not path.is_file():
        return [], b""
    with path.open("rb") as f:
        data = f.read(os.fstat(f.fileno()).st_size)
    end = data.rfind(b"\n") + 1
    complete = data[:end]
    return [json.loads(line) for line in complete.splitlines()], complete


def newest(work, *, height_only=False):
    for p in sorted((work / "policy_runs").glob("*B1-ode50-wrist-20261127.jsonl"),
                    key=lambda f: f.stat().st_mtime_ns, reverse=True)[:12]:
        with p.open("rb") as fh:
            head = fh.readline()
        if head.endswith(b"\n") and (not height_only or json.loads(head).get("b1_relative_height_preview_only")):
            return p
    return None


def startup_errors():
    command = ["journalctl", "--user", "--since=-20min", "--no-pager", "-o", "short-iso"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    terms = ("RuntimeError:", "PermissionError:", "OSError:", "ValueError:", "ModuleNotFoundError:")
    return [line for line in result.stdout.splitlines() if any(term in line for term in terms)][-10:]


def gate_review(rows, offset):
    streak, last, emitted, disagreements = 0, None, [], 0
    reasons, sources, methods, wrist_details = Counter(), Counter(), Counter(), Counter()
    ages, heights, processing, stale_ns, overhead, overhead_missing = [], [], [], [], [], 0
    complete_gate_fields = 0
    for row in rows:
        stamp = row["stamp"]
        evidence = row["observations"]
        complete_gate_fields += int({"relative_height_mm", "wrist_source", "wrist_evidence"} <= evidence.keys()
                                    and {"aligned_ticks", "virtual_close_mm"} <= row.keys())
        ages.append(row["sample_age_ms"])
        if not (0 <= row["sample_age_ms"] <= 100):
            stale_ns.append(stamp)
        reasons[str(evidence.get("reason"))] += 1
        sources[str(evidence.get("wrist_source"))] += 1
        methods[str(evidence.get("height_source"))] += 1
        wrist_details[str(evidence.get("wrist_evidence"))] += 1
        if (height := evidence.get("relative_height_mm")) is not None:
            heights.append(height)
        if (duration := evidence.get("post_prediction_ms")) is not None:
            processing.append(duration)
        if (distance := evidence.get("distance_mm")) is None:
            overhead_missing += 1
        else:
            overhead.append(distance)

        valid = row["valid_prediction"]
        aligned = (evidence.get("stamp") == stamp and evidence.get("aligned") is True
                   and evidence.get("height_source") in ("primary", "settled_wrist"))
        if not emitted:
            if not valid:
                streak, last = 0, None
            else:
                if last is not None and stamp - last > 50_000_000:
                    streak = 0
                streak = streak + 1 if aligned else 0
                last = stamp
        expect = not emitted and valid and aligned and streak >= 3 and row["close_intent"]
        got = row["virtual_close_mm"] is not None
        disagreements += int(expect != got or streak != row["aligned_ticks"] or bool(valid and aligned) != row["sample_eligible"])
        if got:
            emitted.append(dict(stamp=stamp, beijing=clock(stamp + offset), goal_mm=row["virtual_close_mm"],
                                height_mm=evidence.get("relative_height_mm"), streak=row["aligned_ticks"],
                                wrist_source=evidence.get("wrist_source"), intent=row["close_intent"]))
    return dict(rows=len(rows), complete_gate_fields=complete_gate_fields,
                valid=sum(r["valid_prediction"] for r in rows),
                with_height=len(heights), height_mm=summary(heights), reasons=reasons, sources=sources, methods=methods,
                wrist_evidence=wrist_details, overhead_distance_mm=summary(overhead), missing_overhead=overhead_missing,
                eligible=sum(r["sample_eligible"] for r in rows), close_intent=sum(r["close_intent"] for r in rows),
                longest=max((r["aligned_ticks"] for r in rows), default=0), virtual=emitted, disagreements=disagreements,
                sample_age_ms=summary(ages), post_prediction_wait_ms=summary(processing), expired=len(stale_ns),
                last_expired=clock(stale_ns[-1] + offset) if stale_ns else None)


def audit(path):
    events, raw = snapshot(path)
    header = events[0]
    offset = header["wall_ns"] - header["mono_ns"]
    folder = path.parent / header.get("capture_dir", path.stem)
    source, inputs_raw = snapshot(folder / "inputs.jsonl")
    height = [r for r in events if r.get("event") == "b1_height_preview"]
    predictions = [r for r in events if r.get("event") == "prediction"]
    source_by_stamp = {r["stamp"]: r for r in source}
    widths, issues, alignment_age = {}, Counter(), {key: [] for key in ("pair_skew_ms", "joint_first_age_ms",
        "joint_last_age_ms", "joint_frame_span_ms", "pika_age_ms", "joint_pika_gap_ms", "inference_age_ms")}
    times = []
    for r in source:
        stamp, q = r["stamp"], r["q"]
        pair = [r["cameras"][key]["host_monotonic_ns"] for key in ("external", "wrist")]
        gap = abs(pair[0] - pair[1])
        stamps = r["feedback_ns"]
        a, b, c = [stamps[k] for k in ("joint_first_ns", "joint_last_ns", "gripper_ns")]
        if gap > 20_000_000 or max(pair) != stamp or gap != r["skew_ns"]:
            issues["camera"] += 1
        if not (a <= b <= stamp and c <= stamp and stamp - min(a, c) <= 60_000_000 and len(q) == 7):
            issues["feedback"] += 1
        for key, value in zip(alignment_age, (gap, stamp-a, stamp-b, b-a, stamp-c, abs(b-c), r["predicted_ns"]-stamp)):
            alignment_age[key].append(value / NS_MS)
        if c in widths and widths[c] != q[6]:
            issues["pika_duplicate_changed"] += 1
        widths[c] = q[6]
        times.append(stamp)
    for row in height + predictions:
        if (paired := source_by_stamp.get(row["stamp"])) is None:
            issues["not_in_archive_snapshot"] += 1
            continue
        if row.get("images") != paired["images"] or row.get("feedback_ns") != paired["feedback_ns"]:
            issues["log_join"] += 1
        if row.get("event") == "prediction":
            usb = row.get("gripper_at_image", {})
            if row["q"] != paired["q"] or usb.get("width_mm") != paired["q"][6] or usb.get("stamp_ns") != paired["feedback_ns"]["gripper_ns"]:
                issues["pika_or_joint_log"] += 1
    for p in {path for row in source[-24:] for path in row["images"].values()}:
        if not (folder / p).is_file():
            issues["missing_recent_image"] += 1

    accepted = {r["stamp"] for r in predictions}
    observed = accepted | {r["stamp"] for r in height}
    # The input archive is written by the producer before the guard sees a sample.
    # Exclude the unconsumed tail from dropped-frame conclusions.
    cutoff = max(observed, default=0)
    ready_missing = [r for r in source if r["stamp"] < cutoff and r["stamp"] not in observed
                     and len(set(r["history"])) == 8 and r.get("plan", {}).get("ready")]
    producer_late = sum(r["predicted_ns"] - r["stamp"] > 100_000_000 for r in source)
    prediction_ages = [(r["mono_ns"] - r["stamp"]) / NS_MS for r in predictions]
    missing_written_late = 0
    missing_write_age = []
    for row in ready_missing:
        path = folder / row["images"]["model"]
        if path.is_file():
            age = (path.stat().st_mtime_ns - offset - row["stamp"]) / NS_MS
            missing_write_age.append(age)
            missing_written_late += int(age > 100)

    delayed = []
    for row in height:
        if row["sample_age_ms"] <= 100:
            continue
        stamp = row["stamp"]
        source_row = source_by_stamp.get(stamp)
        note = dict(beijing=clock(stamp+offset), guard_age_ms=round(row["sample_age_ms"], 3),
                    post_prediction_wait_ms=round(row["observations"].get("post_prediction_ms", 0), 3))
        if source_row:
            note["inference_age_ms"] = round((source_row["predicted_ns"]-stamp)/NS_MS, 3)
            path = folder / source_row["images"]["model"]
            if path.is_file():
                note["image_mtime_age_ms"] = round((path.stat().st_mtime_ns-offset-stamp)/NS_MS, 3)
        delayed.append(note)

    values = [widths[stamp] for stamp in sorted(widths)]
    jumps = sum(abs(a-b) >= 10 for a, b in zip(values, values[1:]))
    span_ms = (times[-1] - times[0]) / NS_MS if len(times) > 1 else 0
    return dict(session=folder.name, start=clock(header["wall_ns"]),
                height_mode=bool(header.get("b1_relative_height_preview_only")),
                coverage=dict(archive_pairs=len(source), normal_predictions=len(predictions),
                              through=clock(times[-1]+offset) if times else None, seconds=round(span_ms / 1000, 3),
                              pair_interval_ms=summary([(b-a)/NS_MS for a,b in zip(times,times[1:])])),
                alignment={key: summary(values) for key, values in alignment_age.items()}, issues=issues,
                preview=gate_review(height,offset),
                timing=dict(accepted_age_ms=summary(prediction_ages), producer_inference_over_100ms=producer_late,
                            ready_input_missing_from_guard_log=len(ready_missing),
                            ready_missing_file_mtime_over_100ms=missing_written_late,
                            ready_missing_image_mtime_age_ms=summary(missing_write_age),
                            recent_expired_cases=delayed[-8:]),
                pika=dict(samples=len(values), opening_mm=summary(values), zero_samples=sum(w == 0 for w in values),
                          consecutive_step_ge_10mm=jumps,
                          logged_states=Counter(str(row.get("gripper_at_image",{}).get("status")) for row in predictions)),
                execution_rows=sum(bool(r.get("sent")) for r in predictions),
                terminal=[r.get("detail") for r in events if r.get("event") == "end"],
                input_sha256=hashlib.sha256(inputs_raw).hexdigest(), input_prefix_bytes=len(inputs_raw),
                log_sha256=hashlib.sha256(raw).hexdigest(), log_prefix_bytes=len(raw))


def main(work, wait_for_height):
    path = newest(work, height_only=wait_for_height)
    until = time.monotonic() + 42
    while wait_for_height and time.monotonic() < until:
        if path is not None:
            rows, _ = snapshot(path)
            if sum(r.get("event") == "b1_height_preview" for r in rows) >= 30 or any(r.get("event") == "end" for r in rows):
                break
        time.sleep(3)
        path = newest(work, height_only=True)
    result = audit(path) if path else {"session": None}
    result["observed_at"] = clock(time.time_ns())
    if not path or not result["coverage"]["archive_pairs"]:
        result["recent_errors"] = startup_errors()
    tx = Path("/sys/class/net/can0/statistics/tx_packets")
    result["can_tx_packets"] = int(tx.read_text()) if tx.is_file() else None
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--wait-height" in sys.argv[2:])
