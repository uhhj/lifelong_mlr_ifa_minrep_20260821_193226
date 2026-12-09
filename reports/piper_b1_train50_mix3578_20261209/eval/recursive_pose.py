"""Propagate one, two or four recorded-image action blocks into predicted first closure."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pose_replay import disjoint_bases, median, number, predicted_blocks, read


def transform(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def replay_blocks(starts, last_step, chunks, measured, reference):
    simulated = measured[starts[0]]
    oracle = simulated.copy()
    for j, i in enumerate(starts):
        last = last_step if i == starts[-1] else 7
        shift = np.linalg.inv(measured[i])
        xyz, rotation, _ = chunks[i]
        destination = transform(xyz[last], rotation[last])
        simulated = simulated @ shift @ destination
        oracle = oracle @ shift @ reference[i + last]
        if i != starts[-1]:
            next_i = starts[j + 1]
            # Transfer the observed command-to-feedback discrepancy at this block boundary.
            tracking = np.linalg.inv(reference[i+7]) @ measured[next_i]
            simulated = simulated @ tracking
            oracle = oracle @ tracking
    oracle_error = float(np.max(np.abs(oracle - reference[starts[-1]+last_step])))
    assert oracle_error < 1e-7
    return simulated, oracle_error


@torch.inference_mode()
def run_stress(project, run, companion):
    ref_run = project / "offline_diagnostics/b1_d_train50_20261209"
    sys.path.insert(0, str(ref_run / "code"))
    import b1eval as scorer
    import b1train as training
    training.initialize(run.parent / "i1_ode_v3_bc_20261207", run.parent / "i1_train50_ode_eef_abcd_20261208")
    geometry = training.E.G
    cache = scorer.Cache(ref_run / "cache")
    selection = read(run / "evaluation/selection.json")
    assert selection == companion["selection"]
    weight = run / "D" / f"ema_{selection['epoch']:03}.pt"
    assert scorer.digest(weight) == selection["weight"]
    model = training.load_ema(training.Dataset(run / "cache"), weight, read(run / "preflight.json")).eval()
    scores = {r["reverse_rank"]: r for r in companion["episodes"]}
    result = []
    for episode in cache.episodes("test"):
        meta = episode["ep"]
        a, b = meta["start"], meta["stop"]
        row = scores[meta["reverse_rank"]]
        close = row["timing"]["phases"]["close"]
        out = dict(reverse_rank=meta["reverse_rank"], group=meta["group"], close_status=close["status"], blocks={})
        result.append(out)
        if close["status"] != "timed":
            continue
        i, g = close["predicted_row"], close["expert_row"]
        selected = set(disjoint_bases(episode["bases"]-a))
        current = next(x for x in selected if x <= i < x + 8)
        measured_pose = geometry.fk(cache.state[a:b, :6].astype(float))
        target_pose = geometry.fk(cache.command[a:b, :6].astype(float))
        measured = [transform(p, r) for p, r in zip(*measured_pose)]
        reference = [transform(p, r) for p, r in zip(*target_pose)]
        anchors = {}
        for count in (1, 2, 4):
            starts = [current - (count - j - 1) * 8 for j in range(count)]
            if set(starts) <= selected and not cache.gap_after[a+starts[0]:a+i].any():
                anchors[count] = starts
        blocks = predicted_blocks(cache, episode, set(x for starts in anchors.values() for x in starts), scorer, model, training)
        for count, starts in anchors.items():
            pose, oracle = replay_blocks(starts, i - current, blocks, measured, reference)
            error = pose[:3, 3] - reference[g][:3, 3]
            d = float(np.linalg.norm(error))
            held = float(np.linalg.norm(measured[starts[0]][:3, 3] - reference[g][:3, 3]))
            out["blocks"][str(count)] = dict(start=starts[0], end=i,
                milliseconds=number((int(cache.stamps_ns[a+i])-int(cache.stamps_ns[a+starts[0]]))/1e6),
                distance_mm=number(d), horizontal_mm=number(np.linalg.norm(error[:2])),
                vertical_signed_mm=number(error[2]), angle_deg=number(geometry.rotation_deg(pose[:3,:3], reference[g][:3,:3])),
                hit={str(t):bool(close["abs_within_eight"] and d <= t) for t in (5,10,15)},
                hold_position_distance_mm=number(held),
                motion_improves_on_hold=bool(d < held), expert_oracle_max_abs=oracle)
        # Under a one-block span this check should match the independent closure-pose replay.
        # Different inference batch shapes can cause small numerical variation under mixed precision.
        assert abs(out["blocks"]["1"]["distance_mm"]-row["pose_at_close"]["distance_mm"]) < .4
    summaries = {}
    for count in ("1", "2", "4"):
        entries = [r["blocks"][count] for r in result if count in r["blocks"]]
        summaries[count] = dict(scored=len(entries), episodes=len(result),
            hits={str(t):sum(v["hit"][str(t)] for v in entries) for t in (5,10,15)},
            median_mm=median([v["distance_mm"] for v in entries]),
            median_ms=median([v["milliseconds"] for v in entries]),
            median_hold_mm=median([v["hold_position_distance_mm"] for v in entries]),
            improves_hold=sum(v["motion_improves_on_hold"] for v in entries),
            max_oracle_error=max((v["expert_oracle_max_abs"] for v in entries), default=None))
    return dict(selection=selection, summaries=summaries, episodes=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("companion", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = run_stress(args.project, args.run, read(args.companion))
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
