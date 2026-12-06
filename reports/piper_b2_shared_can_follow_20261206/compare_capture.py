"""Recompute same-axis tracking aggregates from a private PiPER can0 capture."""

from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import correlation, median, quantiles
import sys


BEIJING = timezone(timedelta(hours=8))
MAX_TARGET_AGE_NS = 20_000_000


def clock(ns):
    return datetime.fromtimestamp(ns / 1e9, BEIJING).isoformat(timespec="milliseconds")


def degrees(mdeg):
    return round(mdeg / 1000, 3)


def percentile95(values):
    return quantiles(values, n=20, method="inclusive")[18] if len(values) > 1 else values[0]


def axis_metrics(paired, feedback_stream, feedback_times, axis):
    target = [command["mdeg"][axis] for command, _ in paired]
    feedback = [measured["mdeg"][axis] for _, measured in paired]
    difference = [actual - desired for desired, actual in zip(target, feedback)]
    error = [abs(value) for value in difference]
    peak = max(range(len(error)), key=error.__getitem__)
    peak_ns = paired[peak][1]["ns"]
    earlier = bisect_left(feedback_times, peak_ns - 20_000_000)
    next_match = bisect_left(paired, peak_ns + 100_000_000, key=lambda pair: pair[1]["ns"])
    later_error = error[next_match] if next_match < len(error) else None
    later_ns = paired[next_match][1]["ns"] if later_error is not None else None
    return {
        "axis": f"J{axis + 1}",
        "target_span_deg": degrees(max(target) - min(target)),
        "feedback_span_deg": degrees(max(feedback) - min(feedback)),
        "correlation": round(correlation(target, feedback), 4)
        if min(target) < max(target) and min(feedback) < max(feedback) else None,
        "median_feedback_minus_target_deg": degrees(median(difference)),
        "median_absolute_error_deg": degrees(median(error)),
        "p95_absolute_error_deg": degrees(percentile95(error)),
        "max_absolute_error_deg": degrees(error[peak]),
        "max_error_at": clock(peak_ns),
        "feedback_change_in_20_ms_at_max_error_deg": degrees(feedback[peak] - feedback_stream[earlier]["mdeg"][axis]),
        "absolute_error_at_first_pair_after_100_ms_deg": degrees(later_error) if later_error is not None else None,
        "later_pair_delay_ms": round((later_ns - peak_ns) / 1e6, 2) if later_ns is not None else None,
    }


def summarize_window(target, feedback):
    times = [row["ns"] for row in target]
    feedback_times = [row["ns"] for row in feedback]
    paired = []
    for measured in feedback:
        idx = bisect_right(times, measured["ns"]) - 1
        if idx >= 0 and measured["ns"] - times[idx] <= MAX_TARGET_AGE_NS:
            paired.append((target[idx], measured))
    target_ages = [measured["ns"] - command["ns"] for command, measured in paired]
    return {
        "first_target_at": clock(times[0]),
        "last_target_at": clock(times[-1]),
        "target_groups": len(target),
        "matched_target_groups": len({command["ns"] for command, _ in paired}),
        "matched_feedback_groups": len(paired),
        "p95_target_age_ms": round(percentile95(target_ages) / 1e6, 2) if paired else None,
        "axes": [axis_metrics(paired, feedback, feedback_times, axis) for axis in range(6)] if paired else [],
    }


def summarize(records):
    ready = next(row for row in records if row["kind"] == "ready")
    status = [row for row in records if row["kind"] == "status"]
    target = [row for row in records if row["kind"] == "target"]
    feedback = [row for row in records if row["kind"] == "feedback"]
    final = status[-1]
    assert final["complete"] == {"target": len(target), "feedback": len(feedback)}
    for stream in (target, feedback):
        assert all(a["ns"] < b["ns"] for a, b in zip(stream, stream[1:]))
    # Keep command bursts separated by a gap longer than one second in distinct windows.
    groups = [[target[0]]]
    for before, after in zip(target, target[1:]):
        if after["ns"] - before["ns"] > 1_000_000_000:
            groups.append([])
        groups[-1].append(after)
    return {
        "ready_at": ready["observed_at"],
        "first_feedback_at": clock(feedback[0]["ns"]),
        "last_feedback_at": clock(feedback[-1]["ns"]),
        "max_target_age_ms": MAX_TARGET_AGE_NS / 1e6,
        "target_windows": [summarize_window(group, feedback) for group in groups],
        "first_status": status[0],
        "last_status": final,
    }


if __name__ == "__main__":
    records = [json.loads(line) for line in Path(sys.argv[1]).read_bytes().splitlines()]
    print(json.dumps(summarize(records), indent=2))
