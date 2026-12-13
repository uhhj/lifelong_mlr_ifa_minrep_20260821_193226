"""Recompute training totals, validation decisions and offline outcomes from lightweight evidence."""
from pathlib import Path
import math
import json
from statistics import median

RULE = ["approach_mm", "endpoint_mm", "rotation_deg", "epoch"]


def validate_test(test, ranks):
    rows = test["episodes"]
    s = test["summary"]
    assert s["n"] == len(rows) == 8 and sorted(r["rank"] for r in rows) == ranks
    for k in RULE[:3] + ["pull_mm", "switches"]:
        assert abs(median(r[k] for r in rows) - s[k]) < 1e-6
    for k in ("close", "release"):
        events = [r[k] for r in rows]
        for e in events:
            assert e["hit"] == (e["covered"] and e["offset"] is not None and abs(e["offset"]) <= 8)
        assert s[k] == [sum(e["hit"] for e in events), sum(e["covered"] for e in events)]
    assert s["early"] == sum(r["early"] for r in rows)
    assert s["hold"] == sum(r["hold_all"] for r in rows)
    assert s["pull_direction"] == [sum(v) for v in zip(*(r["pull_direction"] for r in rows))]
    assert s["confusion"] == [
        [sum(r["confusion"][i][j] for r in rows) for j in range(4)] for i in range(4)
    ]
    assert all(0 < r["hold_coverage"][0] <= r["hold_coverage"][1] for r in rows)
    return {k: v for k, v in s.items() if k != "confusion"}


def validate(a, pre):
    assert a["code"] == pre["code_sha256"]
    for k in ["recordings", "cache_hashes", "phase_source"]:
        assert a["source"][k] == pre["data"][k]
    assert {k: len(v) for k, v in a["splits"].items()} == dict(train=50, val=8, test=8)
    assert len(set().union(*a["splits"].values())) == 66
    results = {}
    for g in "EFGH":
        run = a["runs"][g]
        assert run["indices"] == pre["frozen_indices"]
        p = pre["preflight"][g]
        assert (run["labels"], run["stages"], run["mask"]) == (p["label_hash"], p["stage_hash"], p["mask"])
        assert run["sampling_sha256"] == p["sampling_sha256"]
        assert run["updates"] == 16050 == a["sampling"][g]["updates"]
        assert run["epoch_steps"] == list(range(321, 16051, 321))
        assert len(run["phase_counts"]) == 50
        assert all(len(row) == 5 and sum(row) == 10243 and min(row) >= 0 for row in run["phase_counts"])
        counts = list(map(sum, zip(*run["phase_counts"])))
        assert counts == a["sampling"][g]["counts"]
        percentages = [x * 100 / sum(counts) for x in counts]
        assert all(abs(x-y) < 1e-5 for x, y in zip(percentages, a["sampling"][g]["shares_percent"]))
        if g != "E":
            assert run["phase_counts"] == a["runs"]["F"]["phase_counts"]
            assert all(abs(x-y) < .001 for x, y in zip(percentages, [15, 30, 25, 20, 10]))
        vals = run["validation"]
        assert [r["epoch"] for r in vals] == list(range(5, 51, 5))
        assert all(r["n"] == 8 and all(math.isfinite(r[k]) for k in RULE) for r in vals)
        best = min(vals, key=lambda row: tuple(row[k] for k in RULE))
        lock, test = a["selection"][g], a["test"][g]
        assert lock["rule"] == RULE and run["last_validation_ns"] <= a["lock_ns"] <= run["test_ns"]
        assert g == lock["group"] == test["group"] and test["split"] == "test"
        assert lock["epoch"] == best["epoch"] == test["epoch"]
        assert lock["weight"] == best["weight"] == test["weight"]
        assert lock["evaluator"] == test["evaluator"] == a["code"]["evaluate.py"]
        results[g] = dict(epoch=best["epoch"], val=best["approach_mm"],
                          **validate_test(test, a["splits"]["test"]))
    baseline = pre["archived_baseline"]
    assert len(baseline) == 5 and len({r["source_sha256"] for r in baseline}) == 5
    fields = {}
    for g in ["C10", "E", "F", "G", "H"]:
        rows = a["field"][g]
        assert len(rows) == 5
        for ref, r in zip(baseline, rows):
            for k in ("window", "source_sha256", "commands", "nearest_s", "after_blocks"):
                assert ref[k] == r[k]
            assert 0 <= r["after_over5"] <= r["after_positive"] <= r["after_blocks"]
            assert not r["sustained"] or r["after_over5"] >= 2
            assert not r["early_half_second"] or r["first_close_s"] <= r["nearest_s"] - .4999
            assert 0 <= r["fraction_closed_after"] <= 1
        fields[g] = dict(
            early=sum(r["early_half_second"] for r in rows),
            close=sum(r["closed_at_nearest"] for r in rows),
            changes=sum(r["changes"] for r in rows),
            all_closed_after=sum(r["fraction_closed_after"] == 1 for r in rows),
            outward=sum(r["after_positive"] for r in rows),
            blocks=sum(r["after_blocks"] for r in rows),
            over5=sum(r["after_over5"] for r in rows),
            sustained=sum(r["sustained"] for r in rows),
            median_mm=median(r["median_after_mm"] for r in rows),
        )
    return dict(test=results, replay=fields)


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent
    evidence = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "evidence.json"
    ref = root.parent / "piper_b3_phase4_preflight_20261212" / "evidence.json"
    if len(sys.argv) > 2:
        ref = Path(sys.argv[2])
    print(json.dumps(validate(json.loads(evidence.read_bytes()), json.loads(ref.read_bytes())), indent=2))
