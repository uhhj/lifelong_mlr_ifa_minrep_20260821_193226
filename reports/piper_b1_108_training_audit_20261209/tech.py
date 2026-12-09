"""Audit one native B1 episode with the I1 imaging, timing and motion checks.

Intervals are inclusive, zero-based indices into the original alignment.jsonl.
No hardware interfaces, directory writes or data repairs.
"""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


ROUTES = {"overhead": "camera/color/overhead", "wrist": "camera/color/wrist",
          "target": "array/float32/follower_target", "feedback": "array/float32/follower_feedback"}


def runs(mask):
    i = np.flatnonzero(mask)
    if not len(i):
        return []
    return [[int(v[0]), int(v[-1])] for v in np.split(i, np.flatnonzero(np.diff(i) != 1) + 1)]


def vector(sample):
    if sample is None:
        return np.full(7, np.nan)
    return np.asarray([*sample["joints_rad"], sample["gripper_mm"]], dtype=float)


def width_events(width):
    # Exact I1 batch_review event_rows rule. Absolute jaw feedback is also
    # retained at the event for reviewers checking contact and dish release.
    c = r = None
    if np.isfinite(width).sum() >= 8:
        high = np.maximum.accumulate(np.nan_to_num(width, nan=-np.inf))
        drops = np.flatnonzero(high - width >= 8)
        if len(drops):
            c = int(drops[0])
            opening = width[4:] - width[:-4]
            opening[:c] = np.nan
            if np.isfinite(opening).any() and np.nanmax(opening) >= 5:
                r = int(np.nanargmax(opening)) + 2
    return {"closing": c, "release": r}


def quiet_edges(t, target, feedback, valid):
    # Original I1 spans: successive range-bounded runs, at least 0.30 s.
    # For an internal null, restart with the next contiguous valid sequence.
    limits = np.tile([0.15] * 6 + [0.75], 2)
    series = np.column_stack((target, feedback))
    quiet = []
    for a, b in runs(valid):
        start = a
        low = high = series[a]
        for i in range(a + 1, b + 2):
            if i <= b:
                lo, hi = np.minimum(low, series[i]), np.maximum(high, series[i])
                if np.all(hi - lo <= limits):
                    low, high = lo, hi
                    continue
            if int(t[i-1] - t[start]) >= 300_000_000:
                quiet.append([start, i-1])
            if i <= b:
                start = i
                low = high = series[i]
    return quiet


def read_array(path):
    value = np.load(path, allow_pickle=False)
    if isinstance(value, np.lib.npyio.NpzFile):
        with value:
            return np.asarray(value["data"]).ravel()
    if value.dtype.names:
        return value["data"].ravel()
    return value.ravel()


def audit_stream(ep, role, route, rows, t, reference):
    folder = ep / "episode0" / route
    files = sorted((p for p in folder.iterdir() if p.stem.replace(".", "").isdigit()), key=lambda p: Decimal(p.stem))
    stamps = np.array([int(Decimal(p.stem) * 10**9) for p in files], dtype=np.int64)
    stems = [p.stem for p in files]
    expected_suffix = ".jpg" if role in ("overhead", "wrist") else ".npy"
    names_match = reference is None or stems == reference
    same_count = len(files) == len(rows)
    residuals = abs(stamps - t) if same_count else np.array([], dtype=np.int64)
    max_ns = int(max(residuals)) if len(residuals) else None
    key_ok = bool(same_count and max_ns is not None and max_ns <= 500 and names_match)
    bad, repeated = [], []
    previous = None
    # Mismatched native counts/names require a technical review. Avoid
    # attributing the values of a shifted file stream to the wrong source row.
    if key_ok:
        for i, path in enumerate(files):
            if path.suffix.lower() != expected_suffix:
                bad.append(i)
                continue
            if role in ("overhead", "wrist"):
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None or image.shape != (480, 640, 3):
                    bad.append(i)
                elif previous is not None and np.array_equal(image, previous):
                    repeated.append(i)
                previous = image
            else:
                expected = [] if rows[i][role] is None else vector(rows[i][role])
                try:
                    actual = read_array(path)
                    ok = np.shape(expected) == actual.shape and np.allclose(actual, expected, rtol=1e-7, atol=1e-9)
                except (OSError, ValueError, TypeError, KeyError, EOFError):
                    ok = False
                if not ok:
                    bad.append(i)
    notes = dict(files=len(files), max_filename_error_ns=max_ns, matches_reference=names_match,
                 indexes_ok=key_ok, checked=len(files) if key_ok else 0,
                 bad_rows=bad, repeated_pixels_rows=repeated)
    return notes, stems


def audit_episode(episode):
    cv2.setNumThreads(1)
    ep = Path(episode)
    raw_meta = (ep / "episode_summary.json").read_bytes()
    raw_rows = (ep / "alignment.jsonl").read_bytes()
    meta = json.loads(raw_meta)
    rows = [json.loads(line) for line in raw_rows.splitlines() if line.strip()]
    n = len(rows)
    if n < 2:
        raise ValueError(f"Insufficient synchronized rows in {ep.name}")
    t = np.array([r["sample_monotonic_ns"] for r in rows], dtype=np.int64)
    targets, feedback = [np.array([vector(r[k]) for r in rows]) for k in ("target", "feedback")]
    valid_t, valid_f = np.isfinite(targets).all(1), np.isfinite(feedback).all(1)
    n_target, n_feedback = int(valid_t.sum()), int(valid_f.sum())
    errors = []
    if meta["action_source"] != "direct_can_rx":
        errors.append("action_source_is_not_direct_can_rx")
    if (n, n_target, n_feedback) != (meta["pairs"], meta["valid_targets"], meta["valid_feedback"]):
        errors.append("summary_counts_disagree")
    if n_feedback != n:
        errors.append("invalid_feedback")
    first = int(np.flatnonzero(valid_t)[0]) if n_target else None
    leading = first if n_target else n
    internal = n - n_target - leading
    if not n_target:
        errors.append("no_valid_target")
    if internal:
        errors.append("null_or_invalid_target_after_first_complete")
    dt = np.diff(t)
    if np.any(dt <= 0):
        errors.append("pair_time_not_increasing")
    sequences = {k: np.diff([r["cameras"][k]["sequence"] for r in rows]) for k in ("overhead", "wrist")}
    if any(np.any(v <= 0) for v in sequences.values()):
        errors.append("camera_sequence_not_increasing")
    skews = np.array([abs(r["cameras"]["overhead"]["monotonic_ns"] - r["cameras"]["wrist"]["monotonic_ns"]) for r in rows])
    ages = {}
    for k in ("target", "feedback"):
        age_ns = [int(ts) - r[k]["sample_monotonic_ns"] for ts, r in zip(t, rows) if r[k] is not None]
        ages[k] = np.round(np.percentile(age_ns, [0, 50, 95, 100])/1e6, 3).tolist() if age_ns else None
        if age_ns and min(age_ns) < 0:
            errors.append(f"{k}_from_future")
    streams = {}
    reference = None
    for role, route in ROUTES.items():
        record, stems = audit_stream(ep, role, route, rows, t, reference)
        streams[role] = record
        if reference is None:
            reference = stems
        if not record["indexes_ok"] or record["bad_rows"] or record["repeated_pixels_rows"]:
            errors.append(f"{role}_native_stream")
    events = width_events(feedback[:, 6])
    event_ok = all(i is not None and bool(valid_t[i]) for i in events.values())
    if not event_ok:
        errors.append("missing_gripper_event_or_target")
    # All angle-based statistics below are in degrees, aperture in millimetres.
    targets[:, :6] = np.rad2deg(targets[:, :6])
    feedback[:, :6] = np.rad2deg(feedback[:, :6])
    valid = valid_t & valid_f
    quiet = quiet_edges(t, targets, feedback, valid)
    start_idle = next(([a, b-1] for a, b in quiet if a == first and b<n-1 and
                      (events["closing"] is None or b < events["closing"])), None)
    end_idle = next(([a+1, b] for a, b in quiet if b == n-1 and events["release"] is not None and
                    a > events["release"]), None)
    gaps_long = []
    for i in np.flatnonzero(dt > 80_000_000):
        j = int(i)
        delta = np.round(feedback[j+1] - feedback[j], 3).tolist() if valid_f[j:j+2].all() else None
        gaps_long.append(dict(left=j, right=j+1, ms=round(float(dt[j])/1e6, 3),
                              feedback_delta_deg_mm=delta, steps={k:int(v[j]) for k,v in sequences.items()}))
    actual_feedback = feedback[:leading+1][valid_f[:leading+1]]
    diff = abs(targets[valid, :6] - feedback[valid, :6])
    return dict(episode=ep.name, task=meta["task"], outcome=meta["outcome"],
                source_summary_sha256=sha256(raw_meta).hexdigest(), source_alignment_sha256=sha256(raw_rows).hexdigest(),
                pairs=n, valid_targets=n_target, valid_feedback=n_feedback,
                invalid_target_ranges=runs(~valid_t), invalid_feedback_ranges=runs(~valid_f), first_valid_target=first,
                leading_invalid_targets=leading, internal_invalid_targets=internal,
                leading_feedback_range_deg_mm=np.ptp(actual_feedback, axis=0).round(3).tolist() if len(actual_feedback) else None,
                target_feedback_joint_p95_deg=np.percentile(diff,95,axis=0).round(3).tolist() if len(diff) else None,
                events=events, event_targets_present=bool(event_ok), errors=errors, streams=streams,
                trim=dict(leading_no_target=[0,leading-1] if leading else None,
                          initial_idle=start_idle, terminal_idle=end_idle),
                quiet_ranges=quiet, gaps_over_80ms=gaps_long,
                gap_after_rows=np.flatnonzero((dt>50_000_000)|(sequences["overhead"]>1)|(sequences["wrist"]>1)).tolist(),
                pair_rate_hz=round(float((n-1)*1e9/(t[-1]-t[0])),3) if t[-1]>t[0] else None,
                pair_gap_max_ms=round(float(max(dt))/1e6,3), camera_skew_max_ms=round(float(max(skews))/1e6,3),
                skipped_camera_frames={k:int(np.maximum(v-1,0).sum()) for k,v in sequences.items()}, age_ms=ages)
