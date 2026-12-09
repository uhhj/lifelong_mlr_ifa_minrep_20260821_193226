"""Reduce the B3 addendum's reused technical audit to per-episode review evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def continuous_windows(row):
    first=row["first_valid_target"]
    if first is None:
        return 0
    bad=set(row["gap_after_rows"])
    return sum(not bad.intersection(range(i-7,i+7)) for i in range(first+7,row["pairs"]-7))


def summarize(rows):
    successful=[r for r in rows if r["outcome"]=="success"]
    checks=("overhead","wrist","target","feedback")
    return dict(
        labels=Counter(r["outcome"] for r in rows),
        pairs=sum(r["pairs"] for r in rows),
        valid_targets=sum(r["valid_targets"] for r in rows),
        valid_feedback=sum(r["valid_feedback"] for r in rows),
        files_checked=sum(r["streams"][k]["checked"] for r in rows for k in checks),
        files_flagged=sum(len(r["streams"][k]["bad_rows"]) for r in rows for k in checks),
        worst_skew_ms=max(r["camera_skew_max_ms"] for r in rows),
        success_pairs=sum(r["pairs"] for r in successful),
        success_valid_targets=sum(r["valid_targets"] for r in successful),
        success_internal_null=sum(r["internal_invalid_targets"] for r in successful),
        success_with_gap=sum(bool(r["gap_after_rows"]) for r in successful),
        success_with_negative_aperture=sum(bool(r["negative_target_grip_rows"]) for r in successful),
        success_with_either=sum(bool(r["gap_after_rows"] or r["negative_target_grip_rows"]) for r in successful),
        success_with_neither=sum(not(r["gap_after_rows"] or r["negative_target_grip_rows"]) for r in successful),
        maximum_pair_gap_ms=max(r["pair_gap_max_ms"] for r in rows),
        median_success_frames=median(r["pairs"] for r in successful),
        median_success_joint_tracking_deg=median(r["tracking_max_axis_p95_deg"] for r in successful),
        median_start_no_target=median(r["leading_invalid_targets"] for r in successful),
        success_windows=sum(continuous_windows(r) for r in successful),
    )


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",type=Path)
    args=parser.parse_args()
    records=read(args.audit)
    print(json.dumps(summarize(records["records"] if isinstance(records,dict) else records),indent=2))
