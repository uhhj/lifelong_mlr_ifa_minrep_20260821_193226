"""Offline I1 audit. Run with Python audit.py POLICY_RUNS I1_CACHE. Prints aggregate evidence only."""

import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

logs, cache = map(Path, sys.argv[1:])


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


metadata = hashfile(cache / "metadata.json")
assert metadata == "315d7742701f830acb4456b113fb5eba66c900ed3850ae573c5d8e3a8c4b56b5"


def load(key):
    return np.load(cache / (key + ".npy"), mmap_mode="r", allow_pickle=False)


eps = [
    x for x in json.loads((cache / "metadata.json").read_bytes())["episodes"] if x["split"] == "train"
]
q, c, t, im = [load(x) for x in ("state", "command", "stamps_ns", "images")]


def wood_center(chw):
    """Find the wood-colored connected region at the fixed I1 pickup station."""
    x0, y0, x1, y1 = 52, 53, 93, 94
    crop = np.ascontiguousarray(chw[:, y0:y1, x0:x1].transpose(1, 2, 0))
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    selected = cv2.inRange(
        hsv, np.array((10, 28, 45), dtype=np.uint8), np.array((37, 255, 230), dtype=np.uint8)
    )
    count, _, stats, centers = cv2.connectedComponentsWithStats(selected)
    options = []
    for i in range(1, count):
        left, top, w, h, area = stats[i]
        if (
            38 <= area <= 145
            and 5 <= w <= 17
            and 5 <= h <= 17
            and area >= 0.48 * w * h
            and left > 0
            and top > 0
            and left + w < x1 - x0
            and top + h < y1 - y0
        ):
            options.append(centers[i] + [x0, y0])
    return options[0] if len(options) == 1 else None


def first(a):
    return next((i for i in range(len(a) - 2) if a[i : i + 3].all()), None)


# Same overhead wood locator as the frozen I1 evaluation.
def center(frames):
    xy = [p for x in frames if (p := wood_center(x)) is not None]
    return np.median(xy, axis=0) if len(xy) >= 4 else None


def arr(a):
    return np.round(a, 3).tolist()


def summary(x):
    return arr(np.percentile(x, [0, 10, 50, 90, 100], axis=0))


ct = []

pts = []

vel = []
for e in eps:
    lo, hi = e["start"], e["stop"]
    k = first(c[lo:hi, 6] < 50)
    if k is None:
        continue
    point = center(im[lo : lo + 12, 0])

    ct.append((t[lo + k] - t[lo]) / 1e9)
    if point is not None:
        pts.append(point)

    vel.append(
        np.max(
            abs(np.degrees(np.diff(c[lo : lo + k + 1, :6], axis=0)))
            / (np.diff(t[lo : lo + k + 1]) * 1e-9)[:, None],
            axis=0,
        )
    )
ref = eps[51]["start"]

out = {
    "metadata_sha256": metadata,
    "training_episodes": len(ct),
    "centers": len(pts),
    "percentiles": [0, 10, 50, 90, 100],
    "wood_xy": summary(pts),
    "close_s": summary(ct),
    "peak_j2_command_speed_deg_s": summary(np.asarray(vel)[:, 1]),
    "preset_demo": {
        "close_s": round(ct[51], 3),
        "start_width": float(q[ref, 6]),
        "wood_xy": arr(center(im[ref : ref + 12, 0])),
    },
    "trials": [],
}
preset = np.array([-0.605, 55.581, -41.567, -8.603, 69.043, 1.370])
assert len(ct) == 61 and np.allclose(np.degrees(q[ref, :6]), preset, atol=0.0001)


folder = logs.parent.parent / "diagnostics/piper_passive_autoreconnect"
rec = struct.Struct("<QQIBBH8s")


# Read the passive ring by monotonic time. No hardware access.
def window(lo, hi):
    for p in sorted(folder.glob("frames-*.bin")):
        with p.open("rb") as f:
            n = f.seek(0, 2) // rec.size

            def mono(i):
                f.seek(i * rec.size + 8)
                return struct.unpack("<Q", f.read(8))[0]

            if not n or mono(0) > hi or mono(n - 1) < lo:
                continue
            l, r = 0, n
            while l < r:
                m = (l + r) // 2
                if mono(m) < lo:
                    l = m + 1
                else:
                    r = m
            f.seek(l * rec.size)
            while True:
                data = f.read(rec.size * 512)
                if not data:
                    break
                ended = False
                for w, mo, cid, port, dlc, flags, b in rec.iter_unpack(
                    data[: len(data) // rec.size * rec.size]
                ):
                    if mo > hi:
                        ended = True
                        break
                    if port == 0:
                        yield mo, cid, dlc, flags, b
                if ended:
                    break


sessions = ["153320", "154836", "155150", "161104", "184028"]


def analyze_session(key):
    (p,) = logs.glob("20261207_" + key + "_*I1*.jsonl")
    inp = p.with_suffix("") / "inputs.jsonl"
    rows = list(map(json.loads, p.read_bytes().splitlines()))
    plans = {
        x["stamp"]: x
        for x in map(json.loads, inp.read_bytes().splitlines())
        if x["mode_at_query"] == "execute"
    }
    (start,) = [x for x in rows if x["event"] == "start"]
    first_ns = start["mono_ns"]
    header = rows[0]
    assert header["policy"]["metadata_sha256"] == metadata
    wall = header["wall_ns"] + first_ns - header["mono_ns"]
    clock = datetime.fromtimestamp(wall / 1e9, timezone(timedelta(hours=8))).isoformat(
        timespec="milliseconds"
    )
    r = [x for x in rows if x.get("mode") == "execute" and x.get("sent")]
    sent = np.array([x["send_started_ns"] for x in r])
    frames = np.array([x["stamp"] for x in r])
    age = (sent - frames) / 1e6
    chunks = np.array([plans[x]["plan"]["chunk_stamp"] for x in frames])
    offsets = np.array([plans[x]["plan"]["offset"] for x in frames])
    skew = np.array([plans[x]["skew_ns"] for x in frames]) / 1e6
    changed = (
        np.abs(np.degrees(np.array([x["sent"][:6] for x in r]) - np.array([x["p"][:6] for x in r])))
        > 0.001
    )
    replans = (offsets[1:] == 0) & (offsets[:-1] != 7)
    drift = np.degrees(
        np.array([x["measured_at_send"][:6] for x in r]) - np.array([x["q"][:6] for x in r])
    )
    v = np.array([x["p"][6] for x in r])
    coords = center(
        [
            cv2.imread(str(p.with_suffix("") / x["images"]["model"]))[:, :192, ::-1].transpose(2, 0, 1)
            for x in r[:12]
        ]
    )
    dist = np.linalg.norm(np.asarray(pts) - coords, axis=1) if coords is not None else None

    def ms(x):
        return round(float(x), 3)

    def one(i):
        x = r[i]
        return {
            "index": i,
            "frame_s": ms((frames[i] - first_ns) / 1e9),
            "send_s": ms((sent[i] - first_ns) / 1e9),
            "age_ms": ms(age[i]),
            "chunk_age_ms": ms((sent[i] - chunks[i]) / 1e6),
            "j2_image_deg": ms(np.degrees(x["q"][1])),
            "j2_send_deg": ms(np.degrees(x["measured_at_send"][1])),
            "model_mm": ms(v[i]),
            "measured_mm": ms(x["measured_at_send"][6]),
            "model_image_sha256": hashfile(p.with_suffix("") / x["images"]["model"]),
        }

    item = {
        "start": clock,
        "group": header["policy"]["group"],
        "transport": header["gripper_transport"]["transport"],
        "log_sha256": hashfile(p),
        "inputs_sha256": hashfile(inp),
        "sent_count": len(r),
        "elapsed_s": ms((rows[-1]["mono_ns"] - first_ns) / 1e9),
        "end": rows[-1]["detail"],
        "wood_xy": None if coords is None else arr(coords),
        "nearest_train_wood_px": None if dist is None else ms(dist.min()),
        "pose_max_delta_to_preset_deg": ms(max(abs(np.degrees(start["initial"][:6]) - preset))),
        "start_mm": ms(start["initial"][6]),
        "min_model_mm": ms(v.min()),
        "min_command_mm": ms(min(x["sent"][6] for x in r)),
        "min_feedback_at_send_mm": ms(min(x["measured_at_send"][6] for x in r)),
        "first_model_under_50_s": ms((sent[np.argmax(v < 50)] - first_ns) / 1e9)
        if (v < 50).any()
        else None,
        "usb_written_mm": [x["pika_17_dispatch"]["sent_mm"] for x in r if x.get("pika_write_sent")],
        "age_ms": summary(age),
        "chunk_age_ms": summary((sent - chunks) / 1e6),
        "max_camera_skew_ms": ms(max(skew)),
        "max_image_send_joint_drift_deg": ms(np.abs(drift).max()),
        "changed_steps": int(changed.any(axis=1).sum()),
        "changed_on_axis": changed.sum(axis=0).tolist(),
        "steps_with_tracking_reductions": sum(bool(x.get("tracking_reductions")) for x in r),
        "chunks_started": int((offsets == 0).sum()),
        "early_replans": int(replans.sum()),
        "early_replans_after_change": int((replans & changed[:-1].any(axis=1)).sum()),
        "snapshots": [
            one(i)
            for i in ([0, 35, 50, 60, 86] if key == "184028" else sorted({int(v.argmin()), len(r) - 1}))
        ],
    }
    for name, mask in [("new_chunk", offsets[1:] == 0), ("reuse", offsets[1:] != 0)]:
        if mask.any():
            item[name + "_median_send_interval_ms"] = ms(np.median(np.diff(sent)[mask]) / 1e6)
    if key == "184028":
        a, b = 16, 56
        item["interval_16_to_56"] = {
            "camera_ms": ms((frames[b] - frames[a]) / 1e6),
            "send_ms": ms((sent[b] - sent[a]) / 1e6),
            "early_replans": int(replans[a:b].sum()),
            "age_growth_ms": ms(age[b] - age[a]),
        }
        end = rows[-1]["mono_ns"]
        wire = list(window(end - 4_000_000_000, end + 2_000_000_000))
        errors = [x for x in wire if x[1] & 0x20000000]
        item["archive_minus4_plus2_s"] = {
            "errors": len(errors),
            "ack_flags": sum(bool(x[1] & 32) for x in errors),
            "first_error_rel_end_ms": ms((errors[0][0] - end) / 1e6) if errors else None,
            "normal_frames_after_end": sum(x[0] > end and not x[1] & 0x20000000 for x in wire),
        }
    if key == "161104":
        (fault,) = [x for x in rows if x["event"] == "target_guard_fault"]
        item["grip_fault_mm"] = {
            k: ms(fault["axes"][0][k]) for k in ("previous", "measured", "gap", "tracking_limit")
        }
    return item


out["trials"] = [analyze_session(key) for key in sessions]
print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
