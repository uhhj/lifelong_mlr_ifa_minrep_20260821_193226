"""Independently check and summarize the finished local I1 ODE experiment receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


GROUPS = ("clean", "noise", "zero")
EPOCHS, STEPS, BATCHES = 50, 16050, 321
SOURCE = "f317e2461ca3edab1d7d0fc5d408a8ea7a4ea53e02c4da390dad62a1892aa83a"
SAMPLING = "351b9c2e8d934c98cfbf42e8bd35cd789279e42a59b2eeabaa00d4a97563b5f5"
SPLITS = {"train": {"episodes": 61, "frames": 12510, "windows": 10243},
          "val": {"episodes": 8, "frames": 1711, "windows": 1429},
          "test": {"episodes": 8, "frames": 1601, "windows": 1335}}
PHASES = ("close", "release")
SCORED = {"timed", "missed"}
STATUSES = SCORED | {"no_clean_expert_event", "expert_event_outside_covered_clean_rows"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, name):
    return json.loads((root / name).read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def median(values, digits):
    return round(float(statistics.median(values)), digits) if values else None


def verify_training(root, preflight, suite, result):
    require((preflight["index_verified"], preflight["frames"], preflight["splits"],
             preflight["dataset_manifest_sha256"], preflight["sampling_manifest_sha256"]) ==
            (True, 15822, SPLITS, SOURCE, SAMPLING), "Wrong preflight identity or split counts")
    require(set(preflight["index_sha256"]) == set(SPLITS)
            and all(fingerprint(x) for x in preflight["index_sha256"].values())
            and len(set(preflight["index_sha256"].values())) == 3, "Invalid preflight index fingerprints")
    require(suite["phase"] == "complete" and suite["cpu_smoke_passed"] is True
            and tuple(suite["groups"]) == GROUPS and set(suite["completed"]) == set(GROUPS),
            "The matched training/evaluation suite has not completed")
    require(set(result["groups"]) == set(GROUPS), "Missing or unexpected evaluation conditions")
    protocol_core = None
    valid_slot_counts = None
    last_val = {}
    for group in GROUPS:
        status = read(root, f"{group}_status.json")
        protocol = read(root, f"{group}_protocol.json")
        history = read(root, f"{group}_history.json")
        evaluation = result["groups"][group]
        require(status == suite["completed"][group], f"Suite and individual completion receipts differ: {group}")
        require((status["stage"], status["group"], status["epochs"], status["steps"]) ==
                ("complete", group, EPOCHS, STEPS), f"Unfinished or unmatched training: {group}")
        require((protocol["group"], protocol["epochs"], protocol["batches_per_epoch"], protocol["batch_size"],
                 protocol["history"], protocol["horizon"], protocol["noise_std_deg"], protocol["noise_clip_deg"],
                 protocol["zero_probability"], protocol["windows"]) ==
                (group, EPOCHS, BATCHES, 32, 8, 8, .22, .60, .10, {s: v["windows"] for s, v in SPLITS.items()}),
                f"Window, budget or treatment protocol mismatch: {group}")
        # The trainer records the same possible augmentation parameters in every group.
        # `group` alone selects which treatment is active.
        core = {key: value for key, value in protocol.items() if key != "group"}
        if protocol_core is None:
            protocol_core = core
        require(core == protocol_core, f"Protocol differs beyond treatment: {group}")
        require(set(protocol["cache"]) == {"metadata.json", "train.npy", "val.npy", "test.npy"}
                and all(fingerprint(x) for x in protocol["cache"].values()), f"Invalid cache hashes: {group}")
        require((evaluation["checkpoint_epoch"], evaluation["epochs_completed"], evaluation["optimizer_steps"]) ==
                (EPOCHS, EPOCHS, STEPS), f"Evaluation did not use epoch 50 with matched steps: {group}")
        require(fingerprint(status["final_ema_sha256"])
                and evaluation["checkpoint_sha256"] == status["final_ema_sha256"], f"Final EMA hash mismatch: {group}")
        require(len(history) == EPOCHS, f"Incomplete epoch history: {group}")
        for i, row in enumerate(history, start=1):
            require((row["epoch"], row["steps"]) == (i, i*BATCHES), f"Unexpected epoch or update count: {group} {i}")
            slots = []
            for split in ("train", "val"):
                metrics = row[split]
                require(metrics["windows"] == SPLITS[split]["windows"] and
                        0 < metrics["valid_gripper_slots"] <= 8*metrics["windows"],
                        f"Invalid split or supervision counts: {group} {i} {split}")
                slots.append(metrics["valid_gripper_slots"])
                require(all(math.isfinite(metrics[k]) and metrics[k] >= 0 for k in
                            ("arm", "gripper", "joint_mae_deg", "gripper_mae_mm", "score", "seconds")) and
                        math.isclose(metrics["score"], metrics["arm"] + metrics["gripper"], abs_tol=1e-12),
                        f"Invalid reported epoch metrics: {group} {i} {split}")
            if valid_slot_counts is None:
                valid_slot_counts = slots
            require(slots == valid_slot_counts, f"Label masks differ across epochs or groups: {group} {i}")
        best = min(history, key=lambda row: row["val"]["score"])
        require((status["best_epoch"], status["best_score"]) == (best["epoch"], best["val"]["score"]),
                f"Best validation receipt disagrees with epoch history: {group}")
        last_val[group] = {k: history[-1]["val"][k] for k in ("score", "joint_mae_deg", "gripper_mae_mm")}
    require(len({result["groups"][group]["checkpoint_sha256"] for group in GROUPS}) == 3,
            "A checkpoint fingerprint was reused across treatments")
    return last_val


def direction(values):
    forward = sum(x > 1 for x in values)
    backward = sum(x < -1 for x in values)
    return dict(directed_swaps=len(values), towards_donor_gt_1mm=forward, away_from_donor_gt_1mm=backward,
                median_projection_mm=median(values, 5))


def timing(rows, phase):
    events = [r["phases"][phase] for r in rows]
    timed = [e for e in events if e["status"] == "timed"]
    missed = sum(e["status"] == "missed" for e in events)
    return dict(scored=len(timed)+missed, timed=len(timed), missed=missed,
                within_8_frames=sum(abs(e["offset_frames"]) <= 8 for e in timed),
                more_than_8_frames_early=sum(e["offset_frames"] < -8 for e in timed),
                more_than_8_frames_late=sum(e["offset_frames"] > 8 for e in timed),
                signed_median_ms=median([e["offset_ms"] for e in timed], 3),
                abs_median_ms=median([abs(e["offset_ms"]) for e in timed], 3))


def audit_eval(design, evaluation):
    episodes = set(design["held_out_episodes"])
    require(len(episodes) == len(design["held_out_episodes"]) == 8 and set(design["references"]) == episodes,
            "Held-out design must contain eight unique recordings and their references")
    require((design["source_manifest_sha256"], design["sampling_manifest_sha256"], design["close_threshold_mm"],
             design["release_threshold_mm"], design["consecutive_rows"]) == (SOURCE, SAMPLING, 35.0, 55.0, 3),
            "Unexpected held-out data or gripper reference criteria")
    pairs = set()
    for item in design["pairs"]:
        endpoints = frozenset(item["episodes"])
        require(len(endpoints) == 2 and endpoints <= episodes and endpoints not in pairs, "Invalid or repeated pair")
        pairs.add(endpoints)
    require(len(pairs) == design["qualification"]["qualified_pairs"] == 13, "Expected 13 frozen pairs")
    keys = {key for pair in pairs for key in (tuple(pair), tuple(reversed(tuple(pair))))}
    swaps, grips, summaries = {}, {}, {}
    support = {}
    for group in GROUPS:
        output = evaluation["groups"][group]
        outcomes = output["swap_outcomes"]
        swaps[group] = {(x["recipient"], x["donor"]): x["projection_mm"] for x in outcomes}
        require(len(outcomes) == len(swaps[group]) == 26 and swaps[group].keys() == keys,
                f"Swap directions do not match the paired design: {group}")
        require(all(math.isfinite(x["projection_mm"]) and math.isfinite(x["shift_mm"]) and x["shift_mm"] >= 0
                    and abs(x["projection_mm"]) <= x["shift_mm"] + 0.00002 for x in outcomes),
                f"Invalid swap projection or shift: {group}")
        grip = output["gripper_outcomes"]
        grips[group] = {row["episode"]: row for row in grip}
        require(len(grip) == len(grips[group]) == 8 and grips[group].keys() == episodes,
                f"Gripper recordings do not match the frozen holdout: {group}")
        for row in grip:
            name = row["episode"]
            require(type(row["sustained_open_during_expert_carry"]) is bool
                    or row["sustained_open_during_expert_carry"] is None, f"Invalid carry flag: {group} {name}")
            for phase in PHASES:
                event = row["phases"][phase]
                expert = design["references"][name][phase]
                status = event["status"]
                pred = event["predicted_row"]
                require(status in STATUSES and event["expert_row"] == expert and
                        (pred is None or isinstance(pred, int) and pred >= 0) and
                        (expert is None) == (status == "no_clean_expert_event"),
                        f"Changed or malformed gripper event: {group} {name} {phase}")
                if status == "timed":
                    require(pred is not None and event["offset_frames"] == pred-expert and
                            math.isfinite(event["offset_ms"]) and
                            ((event["offset_ms"] > 0)-(event["offset_ms"] < 0)) == ((pred > expert)-(pred < expert)),
                            f"Invalid time offset: {group} {name} {phase}")
                if status == "missed":
                    require(pred is None, f"Missed event has predicted row: {group} {name} {phase}")
                present = (status in SCORED, row["replay_rows"], row["gripper_valid_replay_rows"])
                same = support.setdefault((name, phase), present)
                require(same == present, f"Holdout replay coverage differs: {group} {name} {phase}")
        swap_summary = dict(qualified_pairs=len(pairs), **direction(list(swaps[group].values())))
        grip_summary = {p: timing(grip, p) for p in PHASES}
        grip_summary["sustained_open_during_expert_carry"] = sum(r["sustained_open_during_expert_carry"] is True for r in grip)
        require(swap_summary == output["swap"] and grip_summary == output["gripper"],
                f"Published score summary disagrees with the episode rows: {group}")
        summaries[group] = dict(swap=swap_summary, gripper=grip_summary)
    return summaries, episodes, swaps, grips


def comparison(episodes, swaps, grips):
    def direction_score(value):
        return (value > 1) - (value < -1)

    def paired(name, retained):
        keys = [key for key in swaps["clean"] if set(key) <= retained]
        a, b = swaps["clean"], swaps[name]
        clean, aug = [[grips[group][ep] for ep in sorted(retained)] for group in ("clean", name)]
        return dict(directed_swaps=len(keys), toward_gain=sum((b[k] > 1)-(a[k] > 1) for k in keys),
                    net_direction_gain=sum(direction_score(b[k])-direction_score(a[k]) for k in keys),
                    median_paired_projection_gain_mm=median([b[k]-a[k] for k in keys], 5),
                    close_within_8_gain=timing(aug, "close")["within_8_frames"]-timing(clean, "close")["within_8_frames"],
                    release_within_8_gain=timing(aug, "release")["within_8_frames"]-timing(clean, "release")["within_8_frames"],
                    carry_open_delta=sum(r["sustained_open_during_expert_carry"] is True for r in aug)-
                    sum(r["sustained_open_during_expert_carry"] is True for r in clean))

    result = {}
    for group in GROUPS[1:]:
        full = paired(group, episodes)
        omitted = [paired(group, episodes-{ep}) for ep in sorted(episodes)]
        ranges = {}
        for field in full:
            values = [x[field] for x in omitted if x[field] is not None]
            ranges[field] = [min(values), max(values)] if values else None
        result[group] = dict(versus_clean=full, leave_one_recording_out_range=ranges)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().root
    try:
        evaluation = read(root, "offline_evaluation.json")
        design = read(root, "evaluation_design.json")
        # evaluate.py rewrites the frozen design with indent=2, then hashes its UTF-8/LF bytes.
        design_hash = sha((json.dumps(design, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        require(evaluation["evaluation_design_sha256"] == design_hash, "Evaluator design hash differs")
        preflight, suite = [read(root, name) for name in ("preflight.json", "suite_status.json")]
        last_val = verify_training(root, preflight, suite, evaluation)
        summaries, episodes, swaps, grips = audit_eval(design, evaluation)
        result = dict(verified=True, epochs=EPOCHS, optimizer_steps=STEPS, design_sha256=design_hash,
                      final_ema_sha256={g: evaluation["groups"][g]["checkpoint_sha256"] for g in GROUPS},
                      groups=summaries, final_validation=last_val, paired=comparison(episodes, swaps, grips))
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps(dict(verified=False, error=str(error)), ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
