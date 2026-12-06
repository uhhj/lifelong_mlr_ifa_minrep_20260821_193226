"""Read saved direct-CAN episodes. Optional contact sheets remain private."""

import argparse
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piper_b1_direct_episode_20261120"))
from batch_quality import image_files, inspect_streams, passive_window, stats
from check_can import check


ZONE = timezone(timedelta(hours=8))
NAME = re.compile(r"\d{8}_\d{6}_\d+")


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), ensure_ascii=True, allow_nan=False), flush=True)


def episodes(store, batch, last, first=None):
    return sorted(p for p in store.iterdir() if NAME.fullmatch(p.name) and p.is_dir()
                  and p.name.endswith("_" + batch) and (first is None or p.name >= first)
                  and (last is None or p.name <= last))


def action_stats(samples, t, role):
    valid = np.flatnonzero([s is not None for s in samples])
    if not len(valid):
        return dict(valid=0, leading=len(t), internal=0), np.full(len(t), np.nan)
    present = [samples[i] for i in valid]
    width = np.full(len(t), np.nan)
    width[valid] = [s["gripper_mm"] for s in present]
    age = (t[valid] - [s["sample_monotonic_ns"] for s in present]) / 1e6
    stamps = ([s["joint_bus_monotonic_ns"] + [s["gripper_bus_monotonic_ns"]] for s in present]
              if role == "target" else [s["component_monotonic_ns"] for s in present])
    stamps = np.asarray(stamps, dtype=np.int64)
    joint_age = (t[valid] - stamps[:, :3].min(axis=1)) / 1e6
    grip_age = (t[valid] - stamps[:, 3]) / 1e6
    return dict(valid=len(valid), leading=int(valid[0]),
                internal=len(t) - len(valid) - int(valid[0]),
                leading_span_ms=round(float(t[valid[0]] - t[0]) / 1e6, 3),
                age_ms=stats(age), joint_oldest_component_age_ms=stats(joint_age),
                gripper_age_ms=stats(grip_age), over_50ms=int((age > 50).sum()),
                first_min_final_gripper_mm=np.round([width[valid[0]], np.nanmin(width), width[valid[-1]]], 3).tolist()), width


def event_rows(feedback):
    n = len(feedback)
    closure = release = None
    if np.isfinite(feedback).sum() >= 8:
        running = np.maximum.accumulate(np.nan_to_num(feedback, nan=-np.inf))
        closes = np.flatnonzero(running - feedback >= 8)
        if len(closes):
            closure = int(closes[0])
            opening = feedback[4:] - feedback[:-4]
            opening[:closure] = np.nan
            if np.isfinite(opening).any() and np.nanmax(opening) >= 5:
                release = int(np.nanargmax(opening)) + 2
    return closure, release


def review_panel(episode, stamps, widths, events, label):
    n = len(stamps)
    closed, release = events
    release = release if release is not None else n * 3 // 4
    early = min(closed + 8, n - 1) if closed is not None else n // 3
    files = [sorted(image_files(episode / "episode0/camera/color" / role).values(),
                    key=lambda p: Decimal(p.stem)) for role in ("overhead", "wrist")]
    frames = ((0, 0, "start"), (0, early, "pick"), (0, min(release + 10, n - 1), "after release"),
              (0, n - 1, "end"), (1, release, "wrist release"), (1, n - 1, "wrist end"))
    tiles = []
    for role, row, phase in frames:
        image = cv2.imread(str(files[role][row])) if row < len(files[role]) else None
        if image is None:
            image = np.zeros((480, 640, 3), dtype="uint8")
        image = cv2.resize(image, (200, 150), interpolation=cv2.INTER_AREA)
        image = cv2.copyMakeBorder(image, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        t = (stamps[row] - stamps[0]) / 1e9
        header = f"{phase} {t:.1f}s {widths['feedback'][row]:.0f}/{widths['target'][row]:.0f}"
        cv2.putText(image, header, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .37, (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(image)
    panel = cv2.copyMakeBorder(np.hstack(tiles), 20, 0, 0, 0, cv2.BORDER_CONSTANT, value=(52, 52, 52))
    cv2.putText(panel, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def audit(episode, segments):
    summary = json.loads((episode / "episode_summary.json").read_bytes())
    sidecar = (episode / "alignment.jsonl").read_bytes()
    rows = list(map(json.loads, sidecar.splitlines()))
    t = np.array([r["sample_monotonic_ns"] for r in rows], dtype=np.int64)
    if len(t) < 2 or t[-1] <= t[0]:
        raise ValueError("Insufficient valid sample timestamps")
    keys = [f"{Decimal(int(v)) / Decimal(10**9):.6f}" for v in t]
    result = dict(episode=episode.name, task=summary["task"], outcome=summary["outcome"],
                  source=summary.get("action_source"), summary_counts=[summary[k] for k in ("pairs", "valid_targets", "valid_feedback")],
                  alignment_sha256=sha256(sidecar).hexdigest(), pairs=len(t),
                  duration_s=round(float(t[-1] - t[0]) / 1e9, 3),
                  pair_rate_hz=round((len(t)-1)*1e9/int(t[-1]-t[0]), 3),
                  pair_gap_ms=stats(np.diff(t) / 1e6), nonincreasing_pairs=int((np.diff(t) <= 0).sum()),
                  camera_skew_ms=stats([abs(r["cameras"]["overhead"]["monotonic_ns"] -
                                             r["cameras"]["wrist"]["monotonic_ns"]) / 1e6 for r in rows]),
                  streams=inspect_streams(episode, rows, keys))
    widths = {}
    for role in ("target", "feedback"):
        result[role], widths[role] = action_stats([r[role] for r in rows], t, role)
    both = [r for r in rows if r["target"] is not None and r["feedback"] is not None]
    if both:
        a = np.array([r["target"]["joints_rad"] for r in both])
        b = np.array([r["feedback"]["joints_rad"] for r in both])
        result["joint_tracking_p95_deg"] = np.percentile(np.abs(np.rad2deg(a - b)), 95, axis=0).round(3).tolist()
    events = event_rows(widths["feedback"])
    result["grip_events"] = {label: None if i is None else dict(row=i, time_s=round(float(t[i]-t[0])/1e9, 3),
                             target_present=bool(np.isfinite(widths["target"][i])))
                             for label, i in zip(("closing", "release"), events)}
    matching, result["passive_can"] = passive_window(segments, int(t[0]), int(t[-1]))
    if matching:
        try:
            result["independent_can"] = check(episode, matching)
        except ValueError as error:
            result["independent_can"] = {"error": str(error)}
    return result, t, widths, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--batch")
    parser.add_argument("--first")
    parser.add_argument("--last")
    parser.add_argument("--private-sheets", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    all_episodes = sorted(p for p in args.store.iterdir() if NAME.fullmatch(p.name) and p.is_dir())
    batch = args.batch or all_episodes[-1].name.split("_")[-1]
    chosen = episodes(args.store, batch, args.last, args.first)
    inventory = []
    for p in chosen:
        summary = p / "episode_summary.json"
        meta = json.loads(summary.read_bytes()) if summary.is_file() else {}
        inventory.append(dict(episode=p.name, task=meta.get("task"), outcome=meta.get("outcome"),
                              description=meta.get("description"), pairs=meta.get("pairs"),
                              saved=datetime.fromtimestamp(summary.stat().st_mtime, ZONE).isoformat(timespec="seconds")
                              if summary.is_file() else None))
    emit("inventory", observed=datetime.now(ZONE).isoformat(timespec="seconds"), batch=batch, episodes=inventory)
    if args.inventory_only:
        return
    segments = sorted((args.store.parents[1] / "diagnostics/piper_passive_autoreconnect").glob("frames-*.bin"))
    panels = []
    if not chosen:
        return
    offset = episodes(args.store, batch, args.last).index(chosen[0])
    for num, episode in enumerate(chosen, start=offset + 1):
        try:
            result, stamps, widths, events = audit(episode, segments)
            emit("audit", **result)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            emit("audit", episode=episode.name, error=f"{type(error).__name__}: {error}")
            continue
        if args.private_sheets:
            panel = review_panel(episode, stamps, widths, events, f"{num:03d}  {episode.name[9:15]}  {result['outcome']}")
            panels.append(panel)
            if len(panels) == 6:
                sheet(num, panels)
                panels.clear()
    if panels:
        sheet(offset + len(chosen), panels)


def sheet(last, panels):
    ok, jpg = cv2.imencode(".jpg", np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("Cannot encode the private review sheet")
    emit("private_sheet", name=f"ending_{last:03d}", jpeg=b64encode(jpg).decode("ascii"))


if __name__ == "__main__":
    main()
