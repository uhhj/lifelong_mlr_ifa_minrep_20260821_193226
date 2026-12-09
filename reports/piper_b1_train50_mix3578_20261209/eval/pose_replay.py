"""Paired teacher-forced grasp pose, jaw events and recorded-reversal replay on B1."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def median(values):
    return round(float(np.median(values)), 4) if values else None


def number(value):
    return round(float(value), 4)


def episode_hash(cache, episode):
    meta = episode["ep"]
    cut = slice(meta["start"], meta["stop"])
    h = hashlib.sha256()
    for name in ("images", "state", "command", "stamps_ns", "gap_after", "gripper_valid"):
        h.update(np.ascontiguousarray(getattr(cache, name)[cut]).tobytes())
    h.update(np.ascontiguousarray(cache.prefix[episode["j"]]).tobytes())
    h.update((episode["bases"] - meta["start"]).astype("<i8").tobytes())
    return h.hexdigest()


def disjoint_bases(bases):
    selected = []
    for row in bases:
        if not selected or row >= selected[-1] + 8:
            selected.append(int(row))
    return selected


def predicted_blocks(cache, episode, local_indices, predict, model, training):
    packed = {}
    start = episode["ep"]["start"]
    local_indices = sorted(set(local_indices))
    for offset in range(0, len(local_indices), 8):
        indices = local_indices[offset:offset + 8]
        source = np.asarray(indices) + start
        args = predict.vectors(cache, episode, source)
        xyz, rotations, opening = training.E.predict(model, "D", *args)
        assert np.isfinite(xyz).all() and np.isfinite(rotations).all() and np.isfinite(opening).all()
        for j, row in enumerate(indices):
            packed[row] = (xyz[j], rotations[j], opening[j])
    return packed


def closure_pose(pred_ix, expert_ix, positions, rotations, commands, geometry):
    reference, orientation = geometry.fk(commands[expert_ix, :6].astype(float))
    residual = positions[pred_ix] - reference
    return dict(distance_mm=number(np.linalg.norm(residual)),
                horizontal_mm=number(np.linalg.norm(residual[:2])),
                vertical_signed_mm=number(residual[2]),
                angle_deg=number(geometry.rotation_deg(rotations[pred_ix], orientation)))


def recovery(cache, episode, events, blocks, goal, geometry):
    start, stop = episode["ep"]["start"], episode["ep"]["stop"]
    pose = geometry.fk(cache.state[start:stop, :6].astype(float))[0][:, :2]
    command = geometry.fk(cache.command[start:stop, :6].astype(float))[0][:, :2]
    result = []
    for event in events:
        scored = []
        for window in event["windows"]:
            i = window["row"]
            path = blocks[i][0][:, :2]
            delta = goal - pose[i]
            d = np.linalg.norm(delta)
            axis = delta / d
            ref = float((command[i + 7] - pose[i]) @ axis)
            observed = d - np.linalg.norm(goal - pose[i + 7])
            eligible = bool(d >= 5 and observed >= 2 and ref > 1)
            assert eligible == window["eligible"]
            if not eligible:
                continue
            change = d - np.linalg.norm(goal - path[-1])
            projected = float((path[-1] - pose[i]) @ axis)
            scored.append(dict(row=i, phase=window["phase"], radial_gain_mm=number(change),
                               projection_mm=number(projected), expert_projection_mm=number(ref),
                               half_to_1p5_expert=bool(ref * .5 <= projected <= ref * 1.5),
                               overshoot=bool(np.max((path - pose[i]) @ axis) > d + 1),
                               gain_above_mm={str(t): bool(change > t) for t in (0, 1, 2)}))
        result.append(dict(peak=event["peak"], comparable=scored))
    return result


def summarize(records):
    scored = [r for r in records if r["timing"]["phases"]["close"]["status"] in ("timed", "no_predicted_event")]
    windows = [w for r in records for e in r["recovery"] for w in e["comparable"]]
    first = [e["comparable"][0] for r in records for e in r["recovery"] if e["comparable"]]
    jaw = {}
    for mode in ("close", "release"):
        events = [r["timing"]["phases"][mode] for r in records]
        jaw[mode] = dict(status=dict(Counter(e["status"] for e in events)),
                         hit_within8=sum(e.get("abs_within_eight", False) for e in events))
    thresholds = ("5", "10", "15")
    return dict(episodes=len(records), scored_grasp=len(scored),
                grasp_pose_time_hits={t: sum(r["pose_time_hits"][t] is True for r in scored) for t in thresholds},
                grasp_distance_mm_median=median([r["pose_at_close"]["distance_mm"] for r in scored if r["pose_at_close"]]),
                jaw=jaw,
                premature_open=sum(r["timing"]["early_carry_open"] is True for r in records),
                carry_scored=sum(r["timing"]["early_carry_open"] is not None for r in records),
                combined_pose_carry_release={str(k): sum(r["combined"]==k for r in records) for k in (True,False,None)},
                correction_events=len(first),
                correction_source_episodes=sum(any(e["comparable"] for e in r["recovery"]) for r in records),
                first_recovery_radial_hits={str(t):sum(w["gain_above_mm"][str(t)] for w in first) for t in (0,1,2)},
                all_recovery_windows=len(windows),
                all_recovery_radial_hits={str(t):sum(w["gain_above_mm"][str(t)] for w in windows) for t in (0,1,2)},
                direction_toward_gt1=sum(w["projection_mm"] > 1 for w in windows),
                calibrated_amplitude=sum(w["half_to_1p5_expert"] for w in windows),
                overshot=sum(w["overshoot"] for w in windows))


@torch.inference_mode()
def replay(project, run, policy_cache, fixture):
    reference = project / "offline_diagnostics/b1_d_train50_20261209"
    sys.path.insert(0, str(reference / "code"))
    import b1train as training
    import b1eval as scorer
    training.initialize(run.parent / "i1_ode_v3_bc_20261207", run.parent / "i1_train50_ode_eef_abcd_20261208")
    cache = scorer.Cache(reference / "cache")
    training_cache = scorer.Cache(policy_cache)
    test_episodes = cache.episodes("test")
    other_episodes = {e["ep"]["episode_id"]: e for e in training_cache.episodes("test")}
    assert len(other_episodes) == len(test_episodes) == len(fixture) == 8
    selection = read(run / "evaluation/selection.json")
    weight = run / "D" / f"ema_{selection['epoch']:03}.pt"
    assert scorer.digest(weight) == selection["weight"]
    model = training.load_ema(training.Dataset(policy_cache), weight, read(run / "preflight.json")).eval()
    geometry = training.E.G
    records = []
    for episode in test_episodes:
        meta = episode["ep"]
        rank = str(meta["reverse_rank"])
        counterpart = other_episodes[meta["episode_id"]]
        fingerprint = episode_hash(cache, episode)
        assert fingerprint == episode_hash(training_cache, counterpart)
        start, stop = meta["start"], meta["stop"]
        cut = slice(start, stop)
        command = cache.command[cut]
        mask = cache.gripper_valid[cut].astype(bool)
        gap = cache.gap_after[cut].astype(bool)
        local_bases = set(episode["bases"] - start)
        chosen = disjoint_bases(sorted(local_bases))
        known_events = fixture[rank]
        special = [w["row"] for e in known_events for w in e["windows"]]
        assert set(special) <= local_bases
        blocks = predicted_blocks(cache, episode, chosen + special, scorer, model, training)
        width = np.full(stop-start, np.nan)
        xyz = np.full((stop-start, 3), np.nan)
        rot = np.full((stop-start, 3, 3), np.nan)
        for i in chosen:
            xyz[i:i+8], rot[i:i+8], width[i:i+8] = blocks[i]
        timing = scorer.timing(width, command[:, 6], mask, gap, cache.stamps_ns[cut], 3)
        close, release = [timing["phases"][p] for p in ("close", "release")]
        assert close["expert_row"] is not None
        pose = None
        passed = {str(t): None for t in (5, 10, 15)}
        if close["status"] == "timed":
            pose = closure_pose(close["predicted_row"], close["expert_row"], xyz, rot, command, geometry)
            passed = {str(t): bool(close["abs_within_eight"] and pose["distance_mm"] <= t) for t in (5, 10, 15)}
        elif close["status"] == "no_predicted_event":
            passed = {str(t): False for t in (5, 10, 15)}
        release_hit = release.get("abs_within_eight") if release["status"] == "timed" else (False if release["status"]=="no_predicted_event" else None)
        carry = timing["early_carry_open"]
        # A failing available condition determines the conjunction even if another is unknown.
        parts = (passed["10"], None if carry is None else not carry, release_hit)
        combined = False if False in parts else (None if None in parts else True)
        goal = geometry.fk(command[close["expert_row"], :6].astype(float))[0][:2]
        records.append(dict(reverse_rank=meta["reverse_rank"], group=meta["group"], test_input_sha256=fingerprint,
                            scored_rows=int(np.isfinite(width).sum()), timing=timing,
                            pose_at_close=pose, pose_time_hits=passed, combined=combined,
                            recovery=recovery(cache, episode, known_events, blocks, goal, geometry)))
    return dict(selection=selection, summary=summarize(records), episodes=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = replay(args.project, args.run, args.run / "cache", read(args.fixture))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
