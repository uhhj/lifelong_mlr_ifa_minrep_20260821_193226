"""Inspect the newest saved B2 recording and return selected private review images."""

from base64 import b64encode
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from batch_quality import image_files, inspect_streams, passive_window, stats
from check_can import check
import cv2
import numpy as np


def latest_b2(mount, day):
    stores = list(mount.glob("*/agilex_data_tools/recordings"))
    if (mount / "agilex_data_tools/recordings").is_dir():
        stores.append(mount / "agilex_data_tools/recordings")
    summaries = sorted((p for store in stores for p in store.glob(f"{day}_*/episode_summary.json")),
                       key=lambda p: p.parent.name, reverse=True)
    recent = []
    latest = None
    for path in summaries:
        metadata = json.loads(path.read_bytes())
        recent.append({"episode": path.parent.name, "task": metadata.get("task"),
                       "outcome": metadata.get("outcome")})
        if latest is None:
            latest = (path.parent, metadata)
        if metadata.get("task") == "B2":
            return path.parent, metadata, recent[:8], "latest_b2_label"
    if latest is not None:
        return latest[0], latest[1], recent[:8], "latest_recording_with_other_label"
    return None, None, recent[:8], "no_finalized_recording"


def number_list(row):
    return [*row["joints_rad"], row["gripper_mm"]]


def from_can_target(target):
    if len(target.get("frame_hex", [])) != 4:
        return False
    frames = [bytes.fromhex(s) for s in target["frame_hex"]]
    angles = np.deg2rad([v / 1000 for frame in frames[:3] for v in struct.unpack(">ii", frame)])
    width = struct.unpack_from(">i", frames[3])[0] / 1000
    return bool(np.allclose(number_list(target), [*angles, width], rtol=0, atol=1e-9))


def align_episode(ep, meta):
    sidecar = (ep / "alignment.jsonl").read_bytes()
    rows = [json.loads(line) for line in sidecar.splitlines()]
    t = np.array([r["sample_monotonic_ns"] for r in rows], dtype="i8")
    keys = [f"{Decimal(int(v))/Decimal(10**9):.6f}" for v in t]
    cameras = {role: np.array([r["cameras"][role]["monotonic_ns"] for r in rows], dtype="i8")
               for role in ("overhead", "wrist")}
    summary = {
        "episode": ep.name, "task": meta.get("task"), "description": meta.get("description"),
        "outcome": meta.get("outcome"), "source": meta.get("action_source"),
        "alignment_sha256": sha256(sidecar).hexdigest(), "pairs": len(t),
        "duration_s": round(float(t[-1] - t[0]) / 1e9, 3),
        "pair_rate_hz": round((len(t)-1) * 1e9 / int(t[-1] - t[0]), 3),
        "pair_gap_min_median_p95_max_ms": stats(np.diff(t) / 1e6),
        "camera_skew_min_median_p95_max_ms": stats(abs(cameras["overhead"] - cameras["wrist"]) / 1e6),
        "nonincreasing_pairs": int((np.diff(t) <= 0).sum()),
        "saved_streams": inspect_streams(ep, rows, keys),
    }
    width = {}
    for role in ("feedback", "target"):
        samples = [r[role] for r in rows]
        valid = [i for i, item in enumerate(samples) if item is not None]
        width[role] = np.array([float("nan") if item is None else item["gripper_mm"] for item in samples])
        if not valid:
            summary[role] = {"valid": 0}
            continue
        age = np.array([(t[i] - samples[i]["sample_monotonic_ns"]) / 1e6 for i in valid])
        joints = np.asarray([samples[i]["joints_rad"] for i in valid], dtype=float)
        grip_stamps = [(samples[i].get("gripper_bus_monotonic_ns") if role == "target" else
                       (samples[i].get("component_monotonic_ns") or [None])[-1]) for i in valid]
        joint_stamps = [max(samples[i].get("joint_bus_monotonic_ns", []) if role == "target" else
                            samples[i].get("component_monotonic_ns", [])[:3], default=None) for i in valid]
        sample_t = (t - t[0]) / 1e9
        oldest = int(np.argmax(age))
        summary[role] = {
            "valid": len(valid), "missing_at_start": valid[0],
            "missing_after_first_valid": len(t) - valid[0] - len(valid),
            "age_min_median_p95_max_ms": stats(age), "age_over_50ms_count": int((age > 50).sum()),
            "worst_age_at_s": round(float(sample_t[valid[oldest]]), 3),
            "gripper_age_min_median_p95_max_ms": stats([(t[i] - stamp) / 1e6 for i, stamp in zip(valid, grip_stamps)])
            if all(stamp is not None for stamp in grip_stamps) else None,
            "joint_age_min_median_p95_max_ms": stats([(t[i] - stamp) / 1e6 for i, stamp in zip(valid, joint_stamps)])
            if all(stamp is not None for stamp in joint_stamps) else None,
            "gripper_first_min_last_mm": [round(float(value), 3) for value in
                                          (width[role][valid[0]], np.nanmin(width[role]), width[role][valid[-1]])],
            "joint_span_deg": np.rad2deg(np.ptp(joints, axis=0)).round(3).tolist(),
        }
        if role == "target":
            summary[role]["matching_raw_own_can_bytes"] = sum(from_can_target(samples[i]) for i in valid)
    have_both = [r for r in rows if r["target"] is not None and r["feedback"] is not None]
    if have_both:
        targets = np.asarray([r["target"]["joints_rad"] for r in have_both])
        measured = np.asarray([r["feedback"]["joints_rad"] for r in have_both])
        error = np.abs(np.rad2deg(targets - measured))
        summary["joint_error_p95_deg"] = np.percentile(error, 95, axis=0).round(3).tolist()
        summary["joint_error_max_deg"] = error.max(axis=0).round(3).tolist()
    saved = sorted((ep.parents[2] / "diagnostics").glob("piper_passive_*/frames-*.bin"))
    matching, summary["passive"] = passive_window(saved, int(t[0]), int(t[-1]))
    if matching:
        try:
            summary["independent_can"] = check(ep, matching)
        except ValueError as error:
            summary["independent_can"] = {"error": str(error)}
    return summary, t, width


def encode(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("Could not encode a review image")
    return b64encode(encoded.tobytes()).decode("ascii")


def review_images(ep, t, width):
    by_camera = {}
    for role in ("overhead", "wrist"):
        files = image_files(ep / "episode0" / "camera" / "color" / role)
        by_camera[role] = [files[k] for k in sorted(files, key=Decimal)]
    n = len(t)
    this_time = (t - t[0]) / 1e9
    overview = sorted(set(np.linspace(0, n - 1, 8, dtype=int).tolist()))
    feedback = width["feedback"]
    # Find an opening after the first sizeable closure, excluding an initial jaw opening.
    arrival = opening_strength = None
    if n > 10 and np.isfinite(feedback).sum() > 10:
        lower = np.nanmin(feedback)
        upper = np.nanmax(feedback)
        gap = max(5.0, (upper - lower) * .12)
        peaked = np.maximum.accumulate(np.nan_to_num(feedback, nan=-np.inf))
        plausible_closures = np.flatnonzero((peaked > (upper + lower) / 2) & (peaked - feedback >= gap))
        close = int(plausible_closures[0]) if len(plausible_closures) else n - 1
        changes = feedback[4:] - feedback[:-4]
        changes[:close] = float("nan")
        release = min(int(np.nanargmax(changes)) + 2, n - 1) if np.isfinite(changes).any() else n - 1
        if release != n - 1:
            arrival = {"first_closing_row": close, "largest_opening_midpoint_row": release}
            opening_strength = round(float(np.nanmax(changes)), 3)
    else:
        release = n - 1
    focus = sorted({min(max(release + k, 0), n - 1) for k in (-12, -6, -2, 2, 6, 12, 23)} | {n - 1})
    images = {}
    metadata = {}

    def tile(i, role):
        image = cv2.imread(str(by_camera[role][i]))
        image = cv2.resize(image, (400, 300), interpolation=cv2.INTER_AREA)
        image = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        label = f"{role}  {i}  {this_time[i]:.3f}s  mm {feedback[i]:.1f}/{width['target'][i]:.1f}"
        cv2.putText(image, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .51, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    for label, indices in (("overview", overview), ("release", focus)):
        for start in range(0, len(indices), 4):
            key = f"{label}_{start // 4 + 1}"
            section = indices[start:start + 4]
            images[key] = encode(np.vstack([np.hstack([tile(i, role) for role in by_camera]) for i in section]))
            metadata[key] = section
    images["final_overhead"] = encode(cv2.imread(str(by_camera["overhead"][-1])))
    images["final_wrist"] = encode(cv2.imread(str(by_camera["wrist"][-1])))
    summary = [{"row": i, "time_s": round(float(this_time[i]), 3),
                **{f"{role}_width_mm": round(float(values[i]), 3) if np.isfinite(values[i]) else None
                   for role, values in width.items()}}
               for i in sorted(set(overview + focus))]
    return images, metadata, summary, {"rows": arrival, "opening_mm_over_four_frames": opening_strength}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    source = subprocess.check_output(["findmnt", "-rn", "--source", "/dev/sdb1", "--output", "TARGET"], text=True)
    root = next((Path(x) / "ZPWang" for x in source.splitlines() if (Path(x) / "ZPWang").is_dir()))
    episode, metadata, recent, selection = latest_b2(root, "20261206")
    result = {"recent": recent, "selection": selection}
    if episode:
        result["audit"], timestamps, widths = align_episode(episode, metadata)
        (result["images"], result["panels"], result["review_timing"],
         result["release_locator"]) = review_images(episode, timestamps, widths)
    print(json.dumps(result, ensure_ascii=True))
