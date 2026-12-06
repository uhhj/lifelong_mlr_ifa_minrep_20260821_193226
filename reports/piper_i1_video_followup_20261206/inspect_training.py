"""Read only the frozen I1 training manifest and timestamped states and commands."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


MANIFEST = "795bbed46c980296fb2ce822180d33306c04a7d533cf1e27703d8a39755df856"
JOINT_QUIET_DEG = 0.15
GRIP_QUIET_MM = 0.75
QUIET_S = 0.30


def spans(t, target, feedback):
    # Require both joint position and jaw width to stay within the band over each interval.
    series = np.column_stack((target, feedback))
    limits = np.tile([JOINT_QUIET_DEG] * 6 + [GRIP_QUIET_MM], 2)
    first = 0
    lo = hi = series[0]
    out = []
    for i in range(1, len(t) + 1):
        if i < len(t):
            a = np.minimum(lo, series[i])
            b = np.maximum(hi, series[i])
            if np.all(b - a <= limits):
                lo, hi = a, b
                continue
        last = i - 1
        elapsed = t[last] - t[first]
        if elapsed >= QUIET_S:
            phase = "opening" if first == 0 else "ending" if i == len(t) else "interior"
            out.append(dict(rows=[first, last], phase=phase, start_s=round(float(t[first]), 3),
                            duration_s=round(float(elapsed), 3)))
        if i < len(t):
            first = i
            lo = hi = series[i]
    return out


def percentiles(values, levels):
    return np.round(np.percentile(values, levels, axis=0), 3).tolist()


def read(root):
    raw = (root / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("The training manifest differs from the frozen export")
    manifest = json.loads(raw)
    rows = []
    values = {"target": [], "feedback": [], "target_delta": [], "target_minus_state": []}
    gaps = []
    for episode in manifest["episodes"]:
        ep = root / episode["episode_dir"]
        raw = (ep / "alignment.jsonl").read_bytes()
        if sha256(raw).hexdigest() != episode["alignment_sha256"]:
            raise ValueError(f"Changed synchronization log in {ep.name}")
        matched = list(map(json.loads, raw.splitlines()))
        t = np.array([r["sample_monotonic_ns"] for r in matched], dtype="int64")
        t = (t - t[0]) / 1e9
        dt = np.diff(t)
        if len(matched) != episode["action_count"] or not np.all(dt > 0):
            raise ValueError(f"Invalid episode rows in {ep.name}")
        vector = {}
        for kind in ("target", "feedback"):
            vector[kind] = np.array([[*np.rad2deg(r[kind]["joints_rad"]), r[kind]["gripper_mm"]] for r in matched])
            if not np.isfinite(vector[kind]).all():
                raise ValueError(f"Non-finite {kind} values in {ep.name}")
            values[kind].append(vector[kind])
        target, feedback = vector["target"], vector["feedback"]
        step = np.diff(target, axis=0)
        values["target_delta"].append(step)
        relative = target - feedback
        values["target_minus_state"].append(relative)
        quiet = spans(t, target, feedback)
        grip = feedback[:, 6]
        release = None
        if len(grip) > 4:
            closes = np.flatnonzero(np.maximum.accumulate(grip) - grip >= 8)
            if len(closes):
                opening = grip[4:] - grip[:-4]
                opening[:int(closes[0])] = -np.inf
                if opening.max() >= 5:
                    release = int(opening.argmax()) + 2
        times = [r["cameras"] for r in matched]
        skew = [abs(c["overhead"]["monotonic_ns"] - c["wrist"]["monotonic_ns"]) / 1e6 for c in times]
        gap_rows = np.flatnonzero(dt > .05)
        gaps.extend(dt[gap_rows].tolist())
        speed = abs(step[:, :6]) / dt[:, None]
        rows.append(dict(episode=ep.name, frames=len(t), duration_s=round(float(t[-1]), 3),
                         seconds_to_release=round(float(t[release]), 3) if release is not None else None,
                         quiet=quiet, camera_host_skew_max_ms=round(max(skew), 3),
                         pair_gap_ms=round(float(dt.max()) * 1000, 3), pairs_over_50ms=len(gap_rows),
                         camera_sequence_skips={k: int(np.maximum(np.diff([c[k]["sequence"] for c in times])-1, 0).sum())
                                                for k in ("overhead", "wrist")},
                         max_command_step_deg=round(float(abs(step[:, :6]).max()), 3),
                         p95_fastest_joint_speed_deg_s=round(float(np.percentile(speed.max(axis=1), 95)), 3),
                         target_gripper_under_0_count=int((target[:, 6] < 0).sum()),
                         final_grip_target_feedback_abs_mm=round(float(abs(relative[-1, 6])), 3)))
    grouped_quiet = {}
    for phase in ("opening", "interior", "ending"):
        these = [(row["episode"], span) for row in rows for span in row["quiet"] if span["phase"] == phase]
        longest = sorted(these, key=lambda e: e[1]["duration_s"], reverse=True)[:5]
        grouped_quiet[phase] = dict(episodes=len({name for name, _ in these}), spans=len(these),
            frames=sum(span["rows"][1]-span["rows"][0]+1 for _, span in these),
            longest=[dict(episode=name, **span) for name, span in longest])
    stack = {key: np.vstack(v) for key, v in values.items()}
    levels = [1, 50, 99]
    return dict(snapshot=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                manifest_sha256=MANIFEST, episode_count=len(rows), frames=sum(r["frames"] for r in rows),
                quiet_threshold=dict(joint_deg=JOINT_QUIET_DEG, gripper_mm=GRIP_QUIET_MM, min_seconds=QUIET_S),
                quiet=grouped_quiet, timing=dict(host_skew_max_ms=max(e["camera_host_skew_max_ms"] for e in rows),
                    pair_gap_max_ms=max(e["pair_gap_ms"] for e in rows), gaps_over_50ms=len(gaps),
                    episodes_with_gaps_over_50ms=sum(bool(e["pairs_over_50ms"]) for e in rows),
                    duration_p0_p25_p50_p75_p100_s=percentiles([e["duration_s"] for e in rows], [0, 25, 50, 75, 100]),
                    release_p0_p25_p50_p75_p100_s=percentiles([e["seconds_to_release"] for e in rows
                                                            if e["seconds_to_release"] is not None], [0, 25, 50, 75, 100])),
                percentile_levels=levels, axes=["J1_deg", "J2_deg", "J3_deg", "J4_deg", "J5_deg", "J6_deg", "gripper_mm"],
                value_percentiles={key: percentiles(v, levels) for key, v in stack.items()},
                target_gripper_extrema_mm=np.round([stack["target"][:, 6].min(), stack["target"][:, 6].max()], 3).tolist(),
                target_gripper_under_0_count=int((stack["target"][:, 6] < 0).sum()), episodes=rows)


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1])), indent=2))
