"""Replay the frozen held-out I1 recordings and score matched two-camera swaps."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import cv2
import numpy as np


HISTORY = HORIZON = 8
GROUPS = ("clean", "noise", "zero")
SOURCE_SHA = "f317e2461ca3edab1d7d0fc5d408a8ea7a4ea53e02c4da390dad62a1892aa83a"
SAMPLING_SHA = "351b9c2e8d934c98cfbf42e8bd35cd789279e42a59b2eeabaa00d4a97563b5f5"
CLOSE_MM = 35.0
OPEN_MM = 55.0
CONFIRM = 3
MIN_OPTICAL_SEPARATION = 1.75
MIN_EXPERT_SEPARATION = 6.0
# The PiPER SDK's 0x01 DH convention, also used in the archived B1 analyses.
DH = ((0.0, 0.0, 0.0, 123.0), (-172.22, -90.0, 0.0, 0.0),
      (-102.78, 0.0, 285.03, 0.0), (0.0, 90.0, -21.98, 250.75),
      (0.0, -90.0, 0.0, 0.0), (0.0, 90.0, 0.0, 91.0))
# Nominal geometry for scoring only. This earlier B1 estimate is not an I1 calibration.
TIP_MM = (11.359578220352521, 2.539541747091103, 198.68010113799787)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def pose_mm(joints, tip=TIP_MM):
    shape = joints.shape[:-1]
    x, y, z = np.broadcast_to(tip, (*shape, 3)).transpose(-1, *range(len(shape)))
    for index, (offset, twist, length, height) in reversed(list(enumerate(DH))):
        theta = joints[..., index] + np.deg2rad(offset)
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(np.deg2rad(twist)), np.sin(np.deg2rad(twist))
        across = s * x + c * y
        x, y, z = c * x - s * y + length, ca * across - sa * (z + height), sa * across + ca * (z + height)
    return np.stack((x, y, z), axis=-1)


def runs(flag, gap_after, minimum=CONFIRM):
    rows = np.flatnonzero(flag)
    if not len(rows):
        return []
    breaks = (np.diff(rows) != 1) | gap_after[rows[:-1]]
    return [(int(block[0]), int(block[-1]) + 1) for block in
            np.split(rows, np.flatnonzero(breaks) + 1) if len(block) >= minimum]


def grip_events(width, valid, gap):
    """Return the first sustained closed state after open, and its sustained reopening."""
    opens = runs(valid & (width >= OPEN_MM), gap)
    closes = runs(valid & (width <= CLOSE_MM), gap)
    close, release = None, None
    if opens:
        close = next((lo for lo, _ in closes if lo >= opens[0][1]), None)
    if close is not None:
        release = next((lo for lo, _ in opens if lo >= close + CONFIRM), None)
    return {"close": close, "release": release}


def load_dataset_gaps(dataset, episodes):
    if sha(dataset / "manifest.json") != SOURCE_SHA or sha(dataset / "sampling_manifest.json") != SAMPLING_SHA:
        raise ValueError("The evaluation dataset differs from the verified I1 v2 export")
    manifest = json.loads((dataset / "sampling_manifest.json").read_bytes())
    entries = {row["episode_id"]: row for row in manifest["episodes"]}
    gaps = {}
    for ep in episodes:
        entry = entries[ep["episode_id"]]
        mask = dataset / entry["mask"]
        if sha(mask) != entry["mask_sha256"]:
            raise ValueError(f"Source sampling mask changed: {ep['episode_id']}")
        with np.load(mask, allow_pickle=False) as raw:
            gap = raw["gap_after"]
            if gap.shape != (ep["stop"] - ep["start"] - 1,) or gap.dtype != bool:
                raise ValueError(f"Unexpected gap mask shape: {ep['episode_id']}")
            gaps[ep["episode_id"]] = np.r_[gap, True]
    return gaps


def wood_center(chw):
    """Find the wood-colored connected region at the fixed I1 pickup station."""
    x0, y0, x1, y1 = 52, 53, 93, 94
    crop = np.ascontiguousarray(chw[:, y0:y1, x0:x1].transpose(1, 2, 0))
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    selected = cv2.inRange(hsv, np.array((10, 28, 45), dtype=np.uint8), np.array((37, 255, 230), dtype=np.uint8))
    count, _, stats, centers = cv2.connectedComponentsWithStats(selected)
    options = []
    for i in range(1, count):
        left, top, w, h, area = stats[i]
        if 38 <= area <= 145 and 5 <= w <= 17 and 5 <= h <= 17 and area >= 0.48 * w * h:
            if left > 0 and top > 0 and left + w < x1-x0 and top + h < y1-y0:
                options.append(centers[i] + [x0, y0])
    return options[0] if len(options) == 1 else None


def contact_row(width, start, stop):
    """Estimate the expert grasp pose from sustained jaw feedback near the close command."""
    candidates = np.flatnonzero(width[start:stop] <= 50.0) + start
    return next((int(i) for i in candidates if i+CONFIRM <= stop
                 and np.all(width[i:i+CONFIRM] <= 50.0)), None)


def case_for(ep, images, state, start_rows, expert):
    """Collect pre-close frames where the actual block remains visible overhead."""
    lo, hi = ep["start"], ep["stop"]
    close, release = expert["close"], expert["release"]
    if close is None or release is None:
        return None, "expert_close_release_incomplete"
    contact = contact_row(state[lo:hi, 6], max(0, close-4), min(hi-lo, close+25, release))
    if contact is None:
        return None, "no_confirmed_expert_contact_proxy"
    centers = [uv for i in range(lo, min(lo+12, hi)) if (uv := wood_center(images[i, 0])) is not None]
    if len(centers) < 4:
        return None, "pickup_object_not_located_in_opening_frames"
    goal_uv = np.median(centers, axis=0)
    if np.max(np.linalg.norm(np.asarray(centers) - goal_uv, axis=1)) > 2.0:
        return None, "opening_block_detection_unstable"
    goal_joints = state[lo+contact, :6]
    choices = []
    for row in start_rows[(start_rows >= lo+close-35) & (start_rows <= lo+close-12)]:
        uv = wood_center(images[row, 0])
        if uv is not None and np.linalg.norm(uv - goal_uv) <= 2.5:
            choices.append((int(row), pose_mm(state[row, :6]), int(row-lo-close)))
    if not choices:
        return None, "no_continuous_pre_close_window_with_visible_block"
    return dict(episode=ep["episode_id"], start=lo, goal_uv=goal_uv, contact_row=contact,
                goal=pose_mm(goal_joints)[:2], flange=pose_mm(goal_joints, (0., 0., 0.))[:2], choices=choices), None


def pair_candidates(cases, state):
    pairs = []
    rejected = {}
    for a, b in combinations(cases, 2):
        pixel_gap = np.linalg.norm(b["goal_uv"]-a["goal_uv"])
        direction = b["goal"]-a["goal"]
        flange = b["flange"]-a["flange"]
        separation = float(np.linalg.norm(direction))
        flange_length = np.linalg.norm(flange)
        agreement = float(direction @ flange / (separation*flange_length)) if min(separation, flange_length) > 0 else -1.
        reason = None
        if pixel_gap < MIN_OPTICAL_SEPARATION:
            reason = "block_displacement_below_optical_floor"
        elif separation < MIN_EXPERT_SEPARATION or agreement < 0.25:
            reason = "weak_expert_direction_or_tool_offset_agreement"
        best = None
        if reason is None:
            for row_a, tcp_a, phase_a in a["choices"]:
                for row_b, tcp_b, phase_b in b["choices"]:
                    distance = float(np.linalg.norm(tcp_a - tcp_b))
                    joint = float(np.rad2deg(np.max(np.abs(state[row_a, :6] - state[row_b, :6]))))
                    grip = float(abs(state[row_a, 6] - state[row_b, 6]))
                    if distance <= 55.0 and joint <= 18.0 and grip <= 20.0 and abs(phase_a-phase_b) <= 6:
                        cost = distance/55.0 + joint/18.0 + grip/20.0
                        cost += (abs(phase_a+18) + abs(phase_b+18)) / 35.0
                        option = (cost, row_a, row_b, distance, joint, grip)
                        if best is None or option < best:
                            best = option
            if best is None:
                reason = "no_pose_and_phase_matched_windows"
        if reason is not None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        score, row_a, row_b, distance, joint, grip = best
        pairs.append(dict(episodes=[a["episode"], b["episode"]], global_rows=[row_a, row_b],
                          trimmed_rows=[row_a-a["start"], row_b-b["start"]], contact_rows=[a["contact_row"], b["contact_row"]],
                          block_centers_uv=[np.round(a["goal_uv"], 3).tolist(), np.round(b["goal_uv"], 3).tolist()],
                          optical_separation_px=round(float(pixel_gap), 3), expert_separation_mm=round(separation, 3),
                          unit_xy=(direction/separation).tolist(), flange_direction_cosine=round(agreement, 3),
                          recipient_donor_pose_gap_mm=round(distance, 3), max_joint_gap_deg=round(joint, 3),
                          open_gripper_gap_mm=round(grip, 3), match_cost=round(score, 6)))
    return pairs, rejected


def replay_starts(gap):
    starts = []
    for lo, hi in runs(np.ones(len(gap), dtype=bool), gap, minimum=HISTORY + HORIZON - 1):
        starts.extend(range(lo+HISTORY-1, hi-HORIZON+1, HORIZON))
    return starts


def infer(predict_raw, model, images, state, command, camera_rows, recipient_rows, batch):
    output = []
    for start in range(0, len(camera_rows), batch):
        recipients = np.asarray(recipient_rows[start:start+batch], dtype=np.int64)
        cameras = np.asarray(camera_rows[start:start+batch], dtype=np.int64)
        pixels = images[cameras[:, None] + np.arange(1-HISTORY, 1)]
        pred = np.asarray(predict_raw(model, pixels, state[recipients], command[recipients-1]))
        if pred.shape != (len(recipients), HORIZON, 7) or not np.isfinite(pred).all():
            raise ValueError("Unexpected actions during held-out inference")
        output.append(pred)
    return np.concatenate(output) if output else np.empty((0, HORIZON, 7))


def compare_grip(ep, grip, command, valid, stamp, gap, reference):
    evaluated = valid & np.isfinite(grip)
    predicted = grip_events(grip, evaluated, gap)
    covered = np.flatnonzero(evaluated)
    starts_closed = False
    if len(covered):
        first = int(covered[0])
        closes = runs(evaluated & (grip <= CLOSE_MM), gap)
        starts_closed = bool(first > 0 and not gap[first-1] and command[first-1] >= OPEN_MM
                             and closes and closes[0][0] == first)
        if starts_closed:
            opens = runs(evaluated & (grip >= OPEN_MM), gap)
            predicted = dict(close=first, release=next((lo for lo, _ in opens if lo >= first+CONFIRM), None))
    result = {"episode": ep["episode_id"], "replay_rows": int(np.isfinite(grip).sum()),
              "gripper_valid_replay_rows": int(evaluated.sum()), "predicted_closed_at_first_replay_row": starts_closed,
              "phases": {}}
    for phase in ("close", "release"):
        expected = reference[phase]
        observed = predicted[phase]
        if expected is None:
            status = "no_clean_expert_event"
        elif not evaluated[expected:expected+CONFIRM].all():
            status = "expert_event_outside_covered_clean_rows"
        elif observed is None:
            status = "missed"
        else:
            status = "timed"
        event = dict(status=status, expert_row=expected, predicted_row=observed)
        if status == "timed":
            event["offset_frames"] = observed-expected
            event["offset_ms"] = round(float((stamp[observed]-stamp[expected])/1e6), 3)
        result["phases"][phase] = event
    if reference["close"] is not None and reference["release"] is not None:
        lo, hi = reference["close"] + CONFIRM, reference["release"]
        open_intent = evaluated & (grip >= OPEN_MM) & (command <= CLOSE_MM)
        result["sustained_open_during_expert_carry"] = bool(runs(open_intent[lo:hi], gap[lo:hi]))
    else:
        result["sustained_open_during_expert_carry"] = None
    return result


def summarize_timing(rows):
    out = {}
    for phase in ("close", "release"):
        events = [r["phases"][phase] for r in rows]
        scored = [e for e in events if e["status"] in ("missed", "timed")]
        timed = [e for e in scored if e["status"] == "timed"]
        out[phase] = dict(scored=len(scored), timed=len(timed), missed=len(scored)-len(timed),
                          within_8_frames=sum(abs(e["offset_frames"]) <= 8 for e in timed),
                          more_than_8_frames_early=sum(e["offset_frames"] < -8 for e in timed),
                          more_than_8_frames_late=sum(e["offset_frames"] > 8 for e in timed),
                          signed_median_ms=round(float(np.median([e["offset_ms"] for e in timed])), 3) if timed else None,
                          abs_median_ms=round(float(np.median([abs(e["offset_ms"]) for e in timed])), 3) if timed else None)
    out["sustained_open_during_expert_carry"] = sum(r["sustained_open_during_expert_carry"] is True for r in rows)
    return out


def evaluate_model(predict_raw, model, arrays, episodes, gaps, references, pairs, batch):
    images, state, command, stamp, valid = arrays
    plans = [(ep, replay_starts(gaps[ep["episode_id"]])) for ep in episodes]
    anchors = [ep["start"]+row for ep, local in plans for row in local]
    actions = infer(predict_raw, model, images, state, command, anchors, anchors, batch)
    timing = []
    cursor = 0
    for ep, starts in plans:
        lo, hi = ep["start"], ep["stop"]
        jaw = np.full(hi-lo, np.nan)
        for start in starts:
            jaw[start:start+HORIZON] = actions[cursor, :, 6]
            cursor += 1
        name = ep["episode_id"]
        timing.append(compare_grip(ep, jaw, command[lo:hi, 6], valid[lo:hi], stamp[lo:hi], gaps[name], references[name]))
    recipients = [row for pair in pairs for row in pair["global_rows"]]
    donors = [row for pair in pairs for row in reversed(pair["global_rows"])]
    direct = infer(predict_raw, model, images, state, command, recipients, recipients, batch)
    swapped = infer(predict_raw, model, images, state, command, donors, recipients, batch)
    delta = pose_mm(swapped[:, -1, :6])[:, :2] - pose_mm(direct[:, -1, :6])[:, :2]
    swaps = []
    for i, pair in enumerate(pairs):
        a, b = pair["episodes"]
        direct_xy = np.asarray(pair["unit_xy"])
        for j, key in enumerate(((a, b), (b, a))):
            change = delta[2*i+j]
            signed = float(change @ (direct_xy if j == 0 else -direct_xy))
            swaps.append(dict(recipient=key[0], donor=key[1], projection_mm=round(signed, 5),
                              shift_mm=round(float(np.linalg.norm(change)), 5)))
    values = [x["projection_mm"] for x in swaps]
    summary = dict(qualified_pairs=len(pairs), directed_swaps=len(swaps),
                   towards_donor_gt_1mm=sum(x > 1.0 for x in values), away_from_donor_gt_1mm=sum(x < -1.0 for x in values),
                   median_projection_mm=round(float(np.median(values)), 5) if values else None)
    return dict(swap=summary, gripper=summarize_timing(timing), swap_outcomes=swaps, gripper_outcomes=timing)


def contact_sheet(path, images, pairs):
    panels = []
    done = set()
    for pair in pairs:
        for name, row, uv in zip(pair["episodes"], pair["global_rows"], pair["block_centers_uv"]):
            if (name, row) in done:
                continue
            done.add((name, row))
            overhead, wrist = [cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR) for img in images[row]]
            cv2.circle(overhead, tuple(np.rint(uv).astype(int)), 7, (40, 240, 40), 1)
            panel = cv2.hconcat((overhead, wrist))
            cv2.putText(panel, f"{name[9:15]} row {row}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
            panels.append(panel)
    if panels and not cv2.imwrite(str(path), cv2.vconcat(panels)):
        raise OSError(f"Could not write private contact sheet: {path}")


def matched_runs(out, cache, checkpoint_name):
    """Bind the comparison to a common finished training schedule and cache."""
    import torch

    selected_epoch = int(re.fullmatch(r"ema_(\d{3})\.pt", checkpoint_name).group(1))
    cache_hashes = {name: sha(cache / name) for name in ("metadata.json", "train.npy", "val.npy", "test.npy")}
    selected = {}
    match = None
    for group in GROUPS:
        root = out / group
        status = json.loads((root / "status.json").read_bytes())
        protocol = json.loads((root / "protocol.json").read_bytes())
        checkpoint = root / checkpoint_name
        digest = sha(checkpoint)
        if (status["stage"], status["group"], status["epochs"], protocol["group"], protocol["epochs"]) != (
                "complete", group, 50, group, 50):
            raise ValueError(f"Training did not complete its 50-epoch budget: {group}")
        if protocol["cache"] != cache_hashes or status["steps"] != 50*protocol["batches_per_epoch"]:
            raise ValueError(f"Training cache or optimizer budget differs: {group}")
        core = {key: value for key, value in protocol.items() if key != "group"}
        if match is None:
            match = core
        if match != core:
            raise ValueError(f"Training protocols differ beyond the state augmentation group: {group}")
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if record["epoch"] != selected_epoch or record["protocol"] != protocol:
            raise ValueError(f"Checkpoint epoch or training protocol mismatch: {group}")
        del record
        if selected_epoch == 50 and status["final_ema_sha256"] != digest:
            raise ValueError(f"Final EMA fingerprint differs from the completion status: {group}")
        selected[group] = dict(checkpoint=checkpoint, checkpoint_sha256=digest, checkpoint_epoch=selected_epoch,
                               epochs_completed=status["epochs"], optimizer_steps=status["steps"])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, help="Optional verified native I1 v2 set for an independent gap-mask comparison.")
    parser.add_argument("--out", required=True, type=Path, help="Run root containing the clean/noise/zero groups.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--checkpoint-name", default="ema_050.pt")
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--sheet", type=Path, help="Private diagnostic JPEG, outside any publication path.")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if not re.fullmatch(r"ema_\d{3}\.pt", args.checkpoint_name):
        parser.error("--checkpoint-name must identify a saved common epoch, e.g. ema_050.pt")
    cv2.setNumThreads(1)
    metadata = json.loads((args.cache / "metadata.json").read_bytes())
    if (metadata["dataset_manifest_sha256"], metadata["sampling_manifest_sha256"]) != (SOURCE_SHA, SAMPLING_SHA):
        raise ValueError("The cache references a different I1 training export")
    episodes = [ep for ep in metadata["episodes"] if ep["split"] == "test"]
    if len(episodes) != 8 or len({ep["episode_id"] for ep in episodes}) != 8:
        raise ValueError("The archive evaluation requires eight held-out episodes")
    images, state, command, stamp, valid = [np.load(args.cache / f"{k}.npy", mmap_mode="r", allow_pickle=False)
                                            for k in ("images", "state", "command", "stamps_ns", "gripper_valid")]
    start_rows = np.load(args.cache / "test.npy", allow_pickle=False)
    if not all(any(ep["start"] + HISTORY-1 <= row <= ep["stop"]-HORIZON for ep in episodes) for row in start_rows):
        raise ValueError("Test index reaches outside the held-out episodes")
    cached_gaps = np.load(args.cache / "gap_after.npy", allow_pickle=False, mmap_mode="r")
    if cached_gaps.shape != (len(stamp),) or cached_gaps.dtype != bool:
        raise ValueError("Unexpected cached gap-mask dtype or length")
    gaps = {ep["episode_id"]: cached_gaps[ep["start"]:ep["stop"]] for ep in episodes}
    if args.dataset is not None:
        native_gaps = load_dataset_gaps(args.dataset, episodes)
        if any(not np.array_equal(gap, native_gaps[name]) for name, gap in gaps.items()):
            raise ValueError("Cached held-out gap masks differ from source")
    for ep in episodes:
        lo, hi = ep["start"], ep["stop"]
        flags = gaps[ep["episode_id"]]
        indices = start_rows[(start_rows >= lo) & (start_rows < hi)] - lo
        if not flags[-1] or any(np.any(flags[t-HISTORY+1:t+HORIZON-1]) for t in indices):
            raise ValueError(f"Test index crosses source discontinuity: {ep['episode_id']}")
    cases, exclusions, references = [], {}, {}
    for ep in episodes:
        name, lo, hi = ep["episode_id"], ep["start"], ep["stop"]
        expert = grip_events(command[lo:hi, 6], valid[lo:hi], gaps[name])
        references[name] = expert
        case, excluded = case_for(ep, images, state, start_rows, expert)
        if case is None:
            exclusions[name] = excluded
        else:
            cases.append(case)
    pairs, pair_exclusions = pair_candidates(cases, state)
    args.out.mkdir(parents=True, exist_ok=True)
    design = dict(source_manifest_sha256=SOURCE_SHA, sampling_manifest_sha256=SAMPLING_SHA,
                  held_out_episodes=[ep["episode_id"] for ep in episodes], references=references,
                  close_threshold_mm=CLOSE_MM, release_threshold_mm=OPEN_MM, consecutive_rows=CONFIRM,
                  minimum_block_separation_on_resized_overhead_px=MIN_OPTICAL_SEPARATION,
                  minimum_expert_contact_separation_mm=MIN_EXPERT_SEPARATION,
                  qualification=dict(episode_exclusions=exclusions, pair_exclusions=pair_exclusions,
                                     qualified_episodes=len(cases), qualified_pairs=len(pairs)), pairs=pairs)
    design_path = args.out / "evaluation_design.json"
    if design_path.exists() and json.loads(design_path.read_bytes()) != design:
        raise ValueError("The frozen evaluation design changed")
    save(design_path, design)
    if args.sheet is not None:
        contact_sheet(args.sheet, images, pairs)
    print(json.dumps(dict(stage="evaluation_design", **design["qualification"])), flush=True)
    if args.design_only:
        return
    from train import load_model, predict_raw

    checkpoints = matched_runs(args.out, args.cache, args.checkpoint_name)
    result = dict(evaluation_design_sha256=sha(design_path),
                  timing_method="disjoint 8-step teacher-forced archive replay with clean measured state and the expert previous command",
                  swap_method="fixed receiving proprioception and previous command, replace both 8-frame camera histories, project the eighth goal shift onto the expert contact direction",
                  swap_geometry="approximate PiPER DH jaw tip and flange direction checks, same-batch archived placement variation",
                  groups={})
    for name in GROUPS:
        info = checkpoints[name]
        checkpoint = info.pop("checkpoint")
        model = load_model(checkpoint, metadata, args.device)
        detail = evaluate_model(predict_raw, model, (images, state, command, stamp, valid), episodes, gaps, references,
                                pairs, args.batch)
        result["groups"][name] = dict(**info, **detail)
        print(json.dumps(dict(group=name, swap=detail["swap"], gripper=detail["gripper"])), flush=True)
        del model
    save(args.out / "offline_evaluation.json", result)


if __name__ == "__main__":
    main()
