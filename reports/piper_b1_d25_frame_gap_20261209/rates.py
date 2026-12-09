"""Recompute the host-side image-delivery counters from the original private archives."""
import argparse
from collections import Counter
import json
from pathlib import Path

GAP_NS = 50_000_000


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def demonstration_stats(recordings, names):
    counts = {role: Counter() for role in ("overhead", "wrist")}
    assert len(set(names)) == len(names) == 50
    for name in names:
        alignment = rows(recordings / name / "alignment.jsonl")
        for role, stats in counts.items():
            cameras = [r["cameras"][role] for r in alignment]
            gaps = 0
            for prev, curr in zip(cameras, cameras[1:]):
                if curr["sequence"] != prev["sequence"] + 1:
                    continue
                stats["adjacent"] += 1
                interval = curr["monotonic_ns"] - prev["monotonic_ns"]
                gaps += interval > GAP_NS
                stats["60_to_75_ms"] += 60_000_000 <= interval <= 75_000_000
            stats["above_50_ms"] += gaps
            stats["episodes_with_gap"] += gaps > 0
    return counts


def live_session(path):
    commands = rows(path)
    start = next((r["mono_ns"] for r in commands if r["event"] == "start"), None)
    if start is None:
        return None
    end = commands[-1]["mono_ns"]
    inputs = rows(path.with_suffix("") / "inputs.jsonl")
    active = [r for r in inputs if r["mode_at_query"] == "execute" and start <= r["stamp"] <= end]
    frames = {}
    for r in inputs:
        for pair in r["window"]:
            wrist = pair["cameras"]["wrist"]
            stamp = wrist["host_monotonic_ns"]
            if start <= stamp <= end:
                seq = wrist["sequence"]
                assert frames.setdefault(seq, stamp) == stamp
    intervals = [stamp - frames[seq - 1] for seq, stamp in frames.items() if seq - 1 in frames]
    first_full = next(r["stamp"] for r in inputs if r["mode_at_query"] == "preview" and len(r["window"]) == 8)
    preview = [len(r["window"]) for r in inputs if r["mode_at_query"] == "preview" and first_full <= r["stamp"] < start]
    return dict(
        inputs=len(active),
        short_windows=sum(len(r["window"]) < 8 for r in active),
        wrist_adjacent=len(intervals),
        wrist_above_50_ms=sum(i > GAP_NS for i in intervals),
        preview_short_clusters=sum(a == 8 and b < 8 for a, b in zip(preview, preview[1:])),
        query_above_50_ms=sum(b["stamp"] - a["stamp"] > GAP_NS for a, b in zip(active, active[1:])),
    )


def audit(project, data, logs):
    b1_manifest = project / "offline_diagnostics/b1_d_train50_20261209/cache/selection.json"
    b1_train = [r["id"] for r in json.loads(b1_manifest.read_bytes())["splits"]["train"]]
    i1_train = (data / "expert_sets/I1_20261206_v3_train50_20261208/train.txt").read_text().split()
    cohorts = [
        ("B1", b1_train, "20261209*B1-Train50-D25-20261209.jsonl"),
        ("I1", i1_train, "20261208*I1-Train50-D35-20261208.jsonl"),
    ]
    result = {}
    for label, train, pattern in cohorts:
        sessions = {}
        for path in sorted(logs.glob(pattern)):
            if path.name[:15] > "20261209_165427":
                continue
            metrics = live_session(path)
            if metrics is not None:
                sessions[path.stem.split("_")[1]] = metrics
        result[label] = {
            "live_by_session_start": sessions,
            "original_demonstrations": demonstration_stats(data / "recordings", train),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "logs"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.project, args.data, args.logs), indent=2))
