"""Cross-check the frozen training budget and realized sampling from a completed run's receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(root, baseline):
    before = read(baseline / "training_preflight.json")["protocol"]
    preflight = read(root / "training_preflight.json")
    after = preflight["protocol"]
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert changed == ["cache_manifest_sha256", "indices", "trainer"]
    smoke = read(root / "smoke.json")
    assert smoke["passed"] and smoke["ema_reload"] and smoke["protocol"] == after
    assert smoke["batch"]["n"] == 32 and min(smoke["batch"]["vision"]) > 0
    assert smoke["graph_max_difference"] == smoke["feedback_max_change"] == smoke["prior_max_change"] == 0

    split = read(root / "split.json")["splits"]
    former = read(baseline / "fixed_split.json")["splits"]
    assert former["val"] == split["val"] and former["test"] == split["test"]
    identity = read(root / "holdout_identity.json")
    groups = after["grouping"]
    quotas = [35, 7, 8]
    group_counts = Counter(r["group"] for r in split["train"])
    assert [group_counts[g] for g in groups] == quotas
    for s in ["val", "test"]:
        assert len(identity[s]) == len(split[s]) == 8
        assert set(r["rank"] for r in identity[s]) == set(r["reverse_rank"] for r in split[s])
        assert all(len(r["sha256"]) == 9 for r in identity[s])

    history = read(root / "history.json")
    audit = read(root / "final_audit.json")
    assert len(history) == len(audit["epochs"]) == len(preflight["epoch_plan"]) == 50
    totals = [0, 0, 0]
    for epoch, (h, a, p) in enumerate(zip(history, audit["epochs"], preflight["epoch_plan"]), 1):
        assert a["epoch"] == h["epoch"] == epoch and h["steps"] == epoch * 321
        assert h["sample_counts"] == a["counts"] == p["count"]
        assert h["sampling_sha256"] == a["batch_file_sha256"]
        assert sum(h["sample_counts"]) == 10243
        totals = [x + y for x, y in zip(totals, h["sample_counts"])]
    assert sum(totals) == 512150 and audit["updates"] == history[-1]["steps"] == 16050
    assert totals == read(root / "sample_totals.json")["counts"]

    winner = read(root / "selection.json")
    val = read(root / "validation_scores.json")
    assert [r["epoch"] for r in val] == list(range(5, 51, 5))
    best = min(val, key=lambda r: tuple(r[k] for k in winner["rule"]))
    assert best["epoch"] == audit["selected_epoch"] == winner["epoch"]
    assert best["weight"] == winner["weight"] == audit["selected_sha256"]
    test = read(root / "test_results.json")
    assert test["locked"] == winner and len(test["outcomes"]) == 8
    old_test = read(baseline / "test_results.json")
    assert sorted(r["reverse_rank"] for r in test["outcomes"]) == sorted(r["reverse_rank"] for r in old_test["outcomes"])
    return {
        "training_quota": dict(zip(groups, quotas)),
        "realized_windows": dict(zip(groups, totals)),
        "fraction": dict(zip(groups, [n / sum(totals) for n in totals])),
        "updates": audit["updates"],
        "selected_epoch": winner["epoch"],
        "selected_hash": winner["weight"],
        "identical_holdouts": {s: len(v) for s, v in identity.items()},
        "baseline_approach_mm": old_test["summary"]["approach_mm"],
        "new_approach_mm": test["summary"]["approach_mm"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.baseline), ensure_ascii=False, indent=2))
