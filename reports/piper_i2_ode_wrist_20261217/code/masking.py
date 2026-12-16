"""I1 v2 annotations and ODE ordinary 8-history/8-target indices in raw B1 coordinates."""
import numpy as np


VIEWS = ("overhead", "wrist")
HORIZON = 8
GAP_NS = 50_000_000
QUIET_NS = 300_000_000
QUIET_DEG = 0.15
QUIET_MM = 0.75
GRIP_GAP_MM = 15.0


def runs(mask):
    """Inclusive zero-based ranges of consecutive true entries."""
    a = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, a, False].astype(np.int8))
    return np.column_stack((np.flatnonzero(edges == 1),
                            np.flatnonzero(edges == -1) - 1)).tolist()


def vectors(rows, role):
    out = np.full((len(rows), 7), np.nan)
    for i, row in enumerate(rows):
        obs = row.get(role)
        if isinstance(obs, dict):
            try:
                arm = np.asarray(obs["joints_rad"], dtype=np.float64)
                jaw = float(obs["gripper_mm"])
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
            if arm.shape == (6,) and np.isfinite(arm).all() and np.isfinite(jaw):
                out[i] = [*np.rad2deg(arm), jaw]
    return out


def quiet_mask(stamps, series, valid):
    # Reproduce I1's greedy range test within each intact numeric segment.
    mask = np.zeros(len(stamps), dtype=bool)
    limits = np.tile([QUIET_DEG]*6 + [QUIET_MM], 2)
    for first, last in runs(valid):
        start = first
        low = high = series[first]
        for j in range(first+1, last+2):
            if j <= last:
                a = np.minimum(low, series[j])
                b = np.maximum(high, series[j])
                if np.all(b-a <= limits):
                    low, high = a, b
                    continue
            if stamps[j-1]-stamps[start] >= QUIET_NS:
                mask[start:j] = True
            if j <= last:
                start = j
                low = high = series[j]
    return mask


def terminal_grip(stamps, paired_widths, valid, end):
    mask = np.zeros(len(stamps), dtype=bool)
    if end is None or not valid[end]:
        return mask
    direction = np.sign(paired_widths[end, 0]-paired_widths[end, 1])
    low = high = paired_widths[end]
    first = end + 1
    for j in range(end, -1, -1):
        if not valid[j]:
            break
        pair = paired_widths[j]
        low, high = np.minimum(low, pair), np.maximum(high, pair)
        if direction*(pair[0]-pair[1]) < GRIP_GAP_MM or np.any(high-low > QUIET_MM):
            break
        first = j
    if first <= end and stamps[end]-stamps[first] >= QUIET_NS:
        mask[first:end+1] = True
    return mask


def startup_anchor(rows, lo, valid, feedback, gaps):
    """One optional v3 start with seven real pre-trim observations."""
    if lo is None or lo < HORIZON-1 or lo+HORIZON > len(rows):
        return None
    if any(row.get("target") is not None for row in rows[:lo]):
        return None
    if not valid[lo:lo+HORIZON].all() or gaps[lo-7:lo+7].any():
        return None
    history = feedback[lo-7:lo+1]
    if not np.isfinite(history).all() or np.any(np.ptp(history, axis=0) > [QUIET_DEG]*6+[QUIET_MM]):
        return None
    for row in rows[lo-7:lo+HORIZON]:
        cam = row["cameras"]
        if abs(cam["overhead"]["monotonic_ns"]-cam["wrist"]["monotonic_ns"]) > 20_000_000:
            return None
    return int(lo)


def make_masks(rows, lo, hi):
    """lo/hi are inclusive source rows. None/None denotes no proposed usable segment.

    Counts describe the proposed segment independently of episode-level QC.
    gap_after lists edge indices i for i -> i+1. Gripper flags are annotations
    only. Future windows use i..i+7; strict windows also require i-7..i.
    Source-side invalid-target ranges can overlap the trimmed head/tail.
    """
    n = len(rows)
    if (lo is None) != (hi is None) or (lo is not None and not 0 <= lo <= hi < n):
        raise ValueError("invalid inclusive trim bounds")
    idx = np.arange(n, dtype=int)
    trimmed = np.zeros(n, dtype=bool) if lo is None else (idx >= lo) & (idx <= hi)
    targets = vectors(rows, "target")
    feedback = vectors(rows, "feedback")
    target_ok = np.isfinite(targets).all(axis=1)
    feedback_ok = np.isfinite(feedback).all(axis=1)
    paired = trimmed & target_ok & feedback_ok
    stamp = np.asarray([r["sample_monotonic_ns"] for r in rows], dtype="int64")
    dt = np.diff(stamp)
    seq = np.asarray([[r["cameras"][v]["sequence"] for v in VIEWS]
                      for r in rows], dtype=np.int64).reshape(-1, 2)
    seq_gap = np.any(np.diff(seq, axis=0) != 1, axis=1)
    gap = (dt <= 0) | (dt > GAP_NS) | seq_gap
    quiet = quiet_mask(stamp, np.column_stack((targets, feedback)), paired)
    terminal = terminal_grip(stamp, np.column_stack((targets[:,6], feedback[:,6])), paired, hi)
    spans = {k: np.zeros(n, dtype=bool) for k in ("forward8", "strict8x8", "future_cross_gap",
                                                  "history_cross_gap", "future_invalid_target",
                                                  "forward8_quiet_anchor")}
    if lo is not None:
        for i in range(lo, hi-HORIZON+2):
            future = slice(i, i+HORIZON)
            spans["future_invalid_target"][i] = not target_ok[future].all()
            spans["future_cross_gap"][i] = gap[i:i+HORIZON-1].any()
            spans["forward8_quiet_anchor"][i] = quiet[i]
            future_ok = paired[future].all() and not spans["future_cross_gap"][i] and not quiet[i]
            spans["forward8"][i] = future_ok
            if i >= lo+HORIZON-1:
                hist = slice(i-HORIZON+1, i+1)
                spans["history_cross_gap"][i] = gap[i-HORIZON+1:i].any()
                spans["strict8x8"][i] = future_ok and paired[hist].all() and not spans["history_cross_gap"][i]
    anchor = startup_anchor(rows, lo, paired, feedback, gap)
    masks = dict(invalid_target_all=~target_ok, missing_target_all=[r.get("target") is None for r in rows],
                 invalid_feedback_all=~feedback_ok, trim_head=idx < (lo or 0),
                 trim_tail=idx > (hi if hi is not None else n), valid_pairs=paired,
                 gap_after=gap, time_gap_after=(dt <= 0) | (dt > GAP_NS), camera_gap_after=seq_gap, quiet=quiet,
                 gripper_negative_all=target_ok & (targets[:,6] < 0),
                 gripper_negative=paired & (targets[:,6] < 0), gripper_terminal=terminal, **spans)
    covered = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(spans["strict8x8"]):
        covered[i:i+HORIZON] = True
    masks["strict8x8_label_coverage"] = covered
    counts = dict(raw_rows=n, kept_rows=int(trimmed.sum()), valid_pair_rows=int(paired.sum()),
                  invalid_target_rows=int((~target_ok).sum()), trim_head_rows=int(np.sum(masks["trim_head"])),
                  trim_tail_rows=int(np.sum(masks["trim_tail"])), strict8x8_covered_rows=int(covered.sum()),
                  forward8_windows=int(spans["forward8"].sum()), strict8x8_windows=int(spans["strict8x8"].sum()),
                  quiet_rows=int(quiet.sum()), gap_edges_all=int(gap.sum()), startup_windows=int(anchor is not None),
                  negative_gripper_rows=int(np.sum(masks["gripper_negative"])), terminal_gripper_rows=int(terminal.sum()))
    return {"ranges": {k:runs(v) for k,v in masks.items()}, "counts": counts, "startup_anchor": anchor,
            "startup_eligible": anchor is not None}
