"""Check motion before the first command and context for retained command samples."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from audit import NAME, ZONE, episodes, emit


def numeric(sample):
    if sample is None:
        return [float("nan")] * 7
    return [*np.rad2deg(sample["joints_rad"]), sample["gripper_mm"]]


def motion_context(rows):
    t = np.array([r["sample_monotonic_ns"] for r in rows], dtype=np.int64)
    target = [r["target"] for r in rows]
    valid = np.flatnonzero([r is not None for r in target])
    if not len(valid):
        return {"has_valid_action": False}
    feedback = np.array([numeric(r["feedback"]) for r in rows])
    first = int(valid[0])
    pre = feedback[:first+1]
    valid_pre = pre[np.isfinite(pre).all(axis=1)]
    pre_range = np.ptp(valid_pre, axis=0).round(3).tolist() if len(valid_pre) else None
    # Aged samples are bounds on time since a bus command, measured per component.
    # Command retention is expected where no replacement command is transmitted.
    age = np.zeros(len(rows))
    age[valid] = (t[valid] - [target[i]["sample_monotonic_ns"] for i in valid]) / 1e6
    stale = age > 100
    starts = np.flatnonzero(stale & ~np.r_[False, stale[:-1]])
    ends = np.flatnonzero(stale & ~np.r_[stale[1:], False])
    longest = []
    for start, end in zip(starts, ends):
        if not longest or age[end] > longest[0]:
            longest = [round(float(age[end]), 3), int(start), int(end)]
    context = {"has_valid_action": True, "first_valid_row": first,
               "first_valid_s": round((int(t[first])-int(t[0]))/1e9, 3),
               "pre_command_feedback_range_deg_and_mm": pre_range,
               "aged_over_100ms_frames": int(stale.sum())}
    gaps = np.flatnonzero(np.diff(t) > 80_000_000)
    context["camera_gaps_over_80ms"] = [dict(left_row=int(i),
        time_s=round((int(t[i])-int(t[0]))/1e9, 3), gap_ms=round((int(t[i+1])-int(t[i]))/1e6, 3),
        in_action_range=bool(i >= first), feedback_delta_deg_and_mm=(feedback[i+1] - feedback[i]).round(3).tolist(),
        gripper_feedback_mm=feedback[i:i+2, 6].round(3).tolist(),
        camera_sequence_steps={role: rows[i+1]["cameras"][role]["sequence"]-rows[i]["cameras"][role]["sequence"]
                               for role in ("overhead", "wrist")}) for i in gaps]
    if longest:
        age_peak, start, end = longest
        source = target[end]["sample_monotonic_ns"]
        previous = max(int(t.searchsorted(source, side="right")) - 1, 0)
        section = feedback[start:end+1]
        section = section[np.isfinite(section).all(axis=1)]
        use = np.array([numeric(target[i]) for i in range(start, end+1)])
        context["oldest_held_command"] = dict(age_ms=age_peak, rows=[start, end],
            time_s=[round((int(t[i])-int(t[0]))/1e9, 3) for i in (previous, start, end)],
            distinct_joint_and_gripper_targets=len(np.unique(use, axis=0)),
            range_feedback_deg_and_mm=np.ptp(section, axis=0).round(3).tolist() if len(section) else None)
    return context


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--last")
    parser.add_argument("--held", action="append", default=[])
    args = parser.parse_args()
    for ep in episodes(args.store, args.batch, args.last):
        try:
            rows = [json.loads(line) for line in (ep / "alignment.jsonl").read_bytes().splitlines()]
            context = motion_context(rows)
            if ep.name in args.held:
                import sys

                sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piper_b2_direct_episode_20261120"))
                from check_held_events import inspect

                segments = sorted((args.store.parents[1] / "diagnostics/piper_passive_autoreconnect").glob("frames-*.bin"))
                context["held_events"] = inspect(args.store.parent, ep.name, segments)
            emit("motion_context", episode=ep.name, **context)
        except (ValueError, OSError, IndexError, KeyError, TypeError) as error:
            emit("motion_context", episode=ep.name, error=str(error))
    chosen = episodes(args.store, args.batch, None)
    most_recent = max(p.name for p in args.store.iterdir() if NAME.fullmatch(p.name) and p.is_dir())
    emit("inventory_confirmation", observed=datetime.now(ZONE).isoformat(timespec="seconds"),
         finalized=[p.name for p in chosen if (p / "episode_summary.json").is_file()],
         unfinished=[p.name for p in chosen if not (p / "episode_summary.json").is_file()],
         most_recent_any_batch=most_recent)
