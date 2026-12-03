"""Compare archived starts and subsequent J6 movement on the frozen two field runs."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def describe(values):
    return dict(zip(("min", "median", "max"), np.percentile(values, [0, 50, 100]).round(4).tolist()))


def evaluate(work, reference):
    rows = read(reference)
    profile = read(work / "piper_test_console_pika_b1_full_v1/profiles.json")["B1-pure-ode74-20261202"]
    folder = work / profile["dataset"]
    meta = read(folder / "metadata.json")
    assert meta["manifest_sha256"] == profile["manifest"] and len(meta["episodes"]) == 74
    state = np.load(folder / "state.npy", mmap_mode="r")
    starts = {r["id"]: np.degrees(float(state[r["start"], 5])) for r in meta["episodes"]}
    experts = rows["expert"]
    assert len(experts) == 23 and len({r["id"] for r in experts}) == 23
    initial = np.array([starts[r["id"]] for r in experts])
    delta = np.array([np.degrees(r["q"][5]) - starts[r["id"]] for r in experts])
    result = dict(experts_23_start_deg=describe(initial), experts_74_start_deg=describe(list(starts.values())),
                  experts_23_change_to_close_deg=describe(delta), runs={})
    for key, track in rows["field"].items():
        event_path, = (work/"policy_runs").glob("20261202_" + key + "*_B1-pure-ode74-*.jsonl")
        log = [json.loads(line) for line in event_path.open("rb")]
        start, = [r for r in log if r["event"] == "start"]
        stable, = [r for r in log if r["event"] == "gripper_stable"]
        # Both events archive the actual feedback vector at that time.
        j0 = np.degrees(start["initial"][5])
        j1 = np.degrees(stable["initial"][5])
        field_j6 = np.degrees([r["q"][5] for r in track])
        result["runs"][key] = dict(n=len(track), start_deg=j0, stable_deg=j1,
            start_minus_23_median_deg=round(j0-np.median(initial), 4),
            low_j6_deg=describe(field_j6), start_to_low_median_deg=round(np.median(field_j6)-j0, 4),
            start_minus_same_nearest_orientation_expert_start_deg=describe(
                [j0-starts[r["nearest_orientation_expert_id"]] for r in track]),
            experts_with_start_difference_within_2deg_of_11=int((np.abs(np.abs(initial-j0)-11) <= 2).sum()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("private_pose_rows", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.work, args.private_pose_rows), indent=2, allow_nan=False))
