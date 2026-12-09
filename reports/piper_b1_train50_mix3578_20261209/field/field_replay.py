"""Replay both selected B1 policies on exactly the D25 field inputs and plan offsets."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


FIELD_WINDOWS = ("164709", "164921", "165010", "165116")
ORIGINAL_D25 = "1c23856e43d81f397027d5ffbd98da26eb33c95f31db0413a96ea8f0d494513c"


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def load_model(run):
    selection = json.loads((run / "evaluation/selection.json").read_bytes())
    model_file = run / "D" / f"ema_{selection['epoch']:03d}.pt"
    assert digest(model_file) == selection["weight"]
    model_def = run.parent / "i1_ode_v3_bc_20261207/code"
    sys.path.insert(0, str(model_def))
    from model import I1Policy

    saved = torch.load(model_file, map_location="cpu", weights_only=True)
    meta_path = run / "cache/metadata.json"
    assert digest(meta_path) == saved["protocol"]["indices"]["metadata.json"]
    assert digest(model_def / "model.py") == saved["protocol"]["frozen"]["model.py"]
    model = I1Policy(json.loads(meta_path.read_bytes()))
    for key in ("command_center", "command_scale", "state_center", "state_scale"):
        assert torch.equal(getattr(model, key), saved["ema"][key])
    model.load_state_dict(saved["ema"], strict=True)
    return model.to(device="cuda", memory_format=torch.channels_last).eval(), selection


def score(path, model, selection, camera):
    from b1eval import wrist_offset
    from evaluate_v3 import wrist_left
    from i1_eef_ik import fk
    from i1_train50 import local_actions

    commands = read_lines(path)
    start = next(r["mono_ns"] for r in commands if r["event"] == "start")
    sent = [r["stamp"] for r in commands if r.get("sent_ids")]
    directory = path.with_suffix("")
    inputs = {r["stamp"]: r for r in read_lines(directory / "inputs.jsonl") if r["mode_at_query"] == "execute"}

    @lru_cache(maxsize=24)
    def pixels(relative):
        pair = cv2.imread(str(directory / relative), cv2.IMREAD_COLOR)
        assert pair.shape == (144, 384, 3)
        return np.stack([img[:, :, ::-1].transpose(2, 0, 1) for img in np.hsplit(pair, 2)])

    predictions = {}
    comparison = []
    proposals = []
    for stamp in sent:
        row = inputs[stamp]
        plan = row["plan"]
        assert plan["ready"] and len(row["window"]) == 8
        if plan["recomputed"]:
            assert plan["chunk_stamp"] == stamp
            frames = np.stack([pixels(t["images"]["model"]) for t in row["window"]])
            actions = local_actions(model, frames[None])[0]
            predictions[stamp] = actions
            # One direction check per actual policy-block boundary. Avoid counting offsets as separate replans.
            if row["q"][6] >= 60:
                dx = wrist_offset(frames[-1, 1])
                if dx is not None and abs(dx) >= 5:
                    q = np.asarray(row["q"][:6], dtype=float)
                    _, rotation = fk(q)
                    step_xy = (rotation @ actions[-1, :3])[:2]
                    sign = -np.sign(dx)
                    toward = float(step_xy @ wrist_left(q, camera) * sign)
                    proposals.append((stamp, toward))
        action = predictions[plan["chunk_stamp"]][plan["offset"]]
        comparison.append((stamp, float(action[-1]), float(row["p"][-1])))
    assert len(comparison) == len(sent) and len(set(sent)) == len(sent)
    recorded_width = np.array([r[2] for r in comparison])
    replay_width = np.array([r[1] for r in comparison])
    if selection["weight"] == ORIGINAL_D25:
        assert np.array_equal(recorded_width < 50, replay_width < 50)
    # Stop direction scoring at the actual D25's first close. Later observations are post-grasp.
    observed_close = next((stamp for stamp, _, w in comparison if w < 50), None)
    proposal_values = [mm for stamp, mm in proposals if observed_close is None or stamp < observed_close]
    transitions = []
    old = False
    for stamp, width, _ in comparison:
        closed = width < 50
        if closed != old:
            transitions.append(dict(seconds=round((stamp-start)/1e9, 4), intent="close" if closed else "open"))
            old = closed
    return dict(
        session_window=path.stem.split("_")[1], sent_steps=len(sent), blocks=len(predictions),
        start_to_last_scored_seconds=round((sent[-1]-start)/1e9, 4),
        min_width_mm=round(float(replay_width.min()), 3), transitions=transitions,
        recorded_vs_replay_binary_mismatches=int(np.count_nonzero((recorded_width < 50) != (replay_width < 50))),
        recorded_vs_replay_max_width_diff_mm=round(float(abs(recorded_width-replay_width).max()), 5),
        detectable_offset_blocks=len(proposal_values), toward_gt_1mm=sum(x>1 for x in proposal_values),
        away_gt_1mm=sum(x<-1 for x in proposal_values),
        horizontal_signed_median_mm=round(float(np.median(proposal_values)), 3) if proposal_values else None,
        inputs_sha256=digest(directory / "inputs.jsonl"), execution_sha256=digest(path),
    )


def main(project, run):
    station = project / "agilex_data_tools/piper_test_console_pika_b1_full_v1"
    logs = station.parent / "policy_runs"
    sys.path[:0] = [str(run/"code"), str(station), str(run.parent/"i1_ode_v3_bc_20261207/code")]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, selection = load_model(run)
    camera = json.loads((station/"wrist_camera.json").read_bytes())
    records = []
    for clock in FIELD_WINDOWS:
        path, = logs.glob("20261209_" + clock + "*B1-Train50-D25-20261209.jsonl")
        records.append(score(path, model, selection, camera))
    return dict(epoch=selection["epoch"], weight=selection["weight"], records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.project, args.run), allow_nan=False))
