"""Recompute paired state-ablation results from the archived per-episode metrics."""
import json
from pathlib import Path
from statistics import median

REPORTS = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((REPORTS / relative).read_bytes())


def paired(d, c, rows, episode):
    lhs = {r[episode]: r["approach_mm"] for r in d[rows]}
    rhs = {r[episode]: r["approach_mm"] for r in c[rows]}
    assert len(lhs) == 8 and lhs.keys() == rhs.keys()
    result = {
        "no_state_median_mm": round(median(lhs.values()), 2),
        "full_state_median_mm": round(median(rhs.values()), 2),
        "no_state_lower_on_paired_episodes": sum(lhs[k] < rhs[k] for k in lhs),
        "full_state_lower_on_paired_episodes": sum(lhs[k] > rhs[k] for k in lhs),
        "test_episodes": len(lhs),
    }
    for model in (d, c):
        assert abs(median(r["approach_mm"] for r in model[rows]) - model["summary"]["approach_mm"]) < 0.00002
    if "wrist_swap" in d:
        result["toward_on_wrist_swap_no_state_full_state_total"] = [
            d["wrist_swap"]["toward_gt1"], c["wrist_swap"]["toward_gt1"],
            d["wrist_swap"]["toward_gt1"] + d["wrist_swap"]["away_gt1"] + d["wrist_swap"]["within_1"],
        ]
    return result


def summarize():
    b1 = paired(read("piper_b1_train50_d_20261209/test_results.json"),
                read("piper_b1_d25_clean_state_20261209/test_results.json"), "outcomes", "episode")
    i1 = read("piper_i1_train50_eef_20261208/evidence.json")["results"]
    i1 = paired(i1["D"]["acceptance"]["selected"], i1["C"]["acceptance"]["selected"], "outcomes", "episode")
    b3_root = "piper_b3_drawer50_state4_20261210"
    b3 = paired(read(f"{b3_root}/none/test_results.json"), read(f"{b3_root}/full/test_results.json"), "episodes", "rank")
    field = read("piper_b3_d10_approach_20261210/evidence.json")
    blocks = [block for run in field["runs"].values() if run["kind"] == "D" for block in run["matched_blocks"]]
    b3["matched_field_blocks"] = len(blocks)
    b3["no_state_away_full_state_toward_reference"] = sum(block["D"] < 0 < block["C"] for block in blocks)
    b3["training_example"] = field["selected_reference_example"]
    return {"B1": b1, "I1": i1, "B3": b3}


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
