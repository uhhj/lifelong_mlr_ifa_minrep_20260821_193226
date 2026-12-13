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
    for k in ["initiation", "closed_pull"]:
        assert s[k] == [sum(v) for v in zip(*(r[k] for r in rows))]
    assert s["first_initiation"] == [
        sum(r["first_initiation"] is True for r in rows),
        sum(r["first_initiation"] is not None for r in rows),
    ]
    return {k: v for k, v in s.items() if k != "confusion"}


def pairs(x):
    return sum(a and b for a, b in zip(x, x[1:]))


def count_blocks(items):
    outward = [r["out"] for r in items]
    closed = [all(s in "CH" for s in r["intent"]) for r in items]
    joint = [a and b for a, b in zip(outward, closed)]
    exact = [r["missing"] == 0 for r in items]
    valid = [a and b for a, b in zip(joint, exact)]
    hold = [r["out"] and r["intent"] == "H" * 8 for r in items]
    return dict(
        over5=sum(outward),
        out_pairs=pairs(outward),
        closed_blocks=sum(closed),
        joint_blocks=sum(joint),
        joint_pairs=pairs(joint),
        exact=sum(exact),
        exact_available=pairs(exact),
        exact_joint_blocks=sum(valid),
        exact_pairs=pairs(valid),
        hold_pairs=pairs(hold),
    )


def audit(a, ref):
    assert a["splits"] == ref["splits"]
    assert a["budget"]["updates"] == 16050 and a["budget"]["batch"] == 32
    for name in ["phase_source", "recordings", "cache_hashes"]:
        assert a["source"][name] == ref["source"][name]
    reference = ref["runs"]["F"]
    assert a["runs"]["L"]["features"] == a["runs"]["M"]["features"]
    assert len({r["features"]["normalized_sha"] for r in a["runs"].values()}) == 4
    assert len({r["features"]["history_sha"] for r in a["runs"].values()}) == 1
    assert [a["runs"][g]["features"]["width"] for g in "IJKLM"] == [7, 7, 43, 50, 50]
    summaries = {}
    for g in "IJKLM":
        run = a["runs"][g]
        for k in [
            "indices",
            "mask",
            "stages",
            "labels",
            "phase_counts",
            "epoch_steps",
            "sampling_sha256",
        ]:
            assert run[k] == reference[k]
        assert run["smoke"]["passed"] and run["smoke"]["ema_reload"]
        assert run["smoke"]["batch"]["n"] == 32 and min(run["smoke"]["batch"]["vision"]) > 0
        assert run["epoch_steps"] == list(range(321, 16051, 321))
        assert run["updates"] == 16050 and len(run["phase_counts"]) == 50
        assert all(sum(r) == 10243 for r in run["phase_counts"])
        assert list(map(sum, zip(*run["phase_counts"]))) == a["sampling"][g]["counts"]
        assert a["sampling"][g] == ref["sampling"]["F"]
        assert run["last_validation_ns"] <= a["lock_ns"] <= run["test_ns"]
        assert [v["epoch"] for v in run["validation"]] == list(range(5, 51, 5))
        assert all(v["n"] == 8 and all(math.isfinite(v[k]) for k in RULE) for v in run["validation"])
        best = min(run["validation"], key=lambda v: tuple(v[k] for k in RULE))
        choice, test = a["selection"][g], a["test"][g]
        assert (
            choice["rule"] == RULE and test["split"] == "test" and choice["group"] == test["group"] == g
        )
        assert test["epoch"] == choice["epoch"] == best["epoch"]
        assert test["weight"] == choice["weight"] == best["weight"]
        assert test["evaluator"] == choice["evaluator"] == a["code"]["score5.py"]
        s = validate_test(test, a["splits"]["test"])
        assert s["initiation"][1] == 89
        rows = a["field"][g]
        assert len(rows) == 5
        for r, q, p in zip(rows, ref["field"]["C10"], a["field"]["I"]):
            for k in ["window", "commands", "nearest_s", "source_sha256"]:
                assert r[k] == q[k]
            assert r["archive_sha256"] == p["archive_sha256"] and r["input_sha256"] == p["input_sha256"]
            items = r["detail"]
            assert len(items) == q["after_blocks"] == r["after"]
            assert all(i["index"] + 1 == j["index"] for i, j in zip(items, items[1:]))
            assert all(len(i["intent"]) == 8 and set(i["intent"]) <= set("OCHR") for i in items)
            assert all(i["out"] == (i["mm"] > 5) or i["mm"] == 5 for i in items)
            for k, v in count_blocks(items).items():
                assert r[k] == v, (k, v, r[k])
            assert r["used_pairs"] == pairs([i["out"] and i["used_closed"] for i in items])
            assert abs(r["after_median_mm"] - median(i["mm"] for i in items)) < 1e-5
        totals = {
            k: sum(r[k] for r in rows)
            for k in [
                "after",
                "exact",
                "exact_available",
                "over5",
                "closed_blocks",
                "joint_blocks",
                "joint_pairs",
                "exact_joint_blocks",
                "exact_pairs",
                "changes",
            ]
        }
        assert [totals[k] for k in ("after", "exact", "exact_available")] == [43, 35, 26]
        for k in (
            "out_pairs",
            "joint_pairs",
            "exact_pairs",
            "hold_pairs",
            "used_pairs",
            "early",
            "closed_at_nearest",
        ):
            totals[k + "_sessions"] = sum(bool(r[k]) for r in rows)
        candidates = []
        assert [p["epoch"] for p in a["post"][g]] == list(range(5, 51, 5))
        for p in a["post"][g]:
            assert len(p["blocks"]) == 5
            counts = []
            for block, r in zip(p["blocks"], rows):
                assert block["n"] == r["after"] and block["window"] == r["window"]
                outside = dict(block["out"])
                flags = count_blocks(
                    [
                        dict(out=i in outside, intent=outside.get(i, ""), missing=row["missing"])
                        for i, row in enumerate(r["detail"])
                    ]
                )
                if p["epoch"] == best["epoch"]:
                    assert all(
                        flags[k] == r[k]
                        for k in ("joint_pairs", "out_pairs", "hold_pairs", "joint_blocks", "exact_pairs")
                    )
                counts.append(flags)
            candidates.append(
                dict(
                    epoch=p["epoch"],
                    **{
                        k: sum(bool(v[k]) for v in counts)
                        for k in ("joint_pairs", "hold_pairs", "exact_pairs", "out_pairs")
                    },
                )
            )
        dense = a["dense"][g]
        assert [r["window"] for r in dense] == [r["window"] for r in rows] and sum(
            r["n"] for r in dense
        ) == 340
        assert all(0 <= r["exact_joint"] <= r["joint"] <= r["over5"] <= r["n"] for r in dense)
        totals["dense"] = dict(
            n=sum(r["n"] for r in dense),
            exact=sum(r["exact"] for r in dense),
            positive=sum(r["positive"] for r in dense),
            joint=sum(r["joint"] for r in dense),
            over5=sum(r["over5"] for r in dense),
            peak=max(r["peak"] for r in dense),
        )
        summaries[g] = dict(
            epoch=best["epoch"], test=s, field=totals, post=[r for r in candidates if r["joint_pairs"]]
        )
    return summaries


if __name__ == "__main__":
    import sys, hashlib

    home = Path(__file__).resolve().parent
    ref = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else home.parent / "piper_b3_phase4_final_20261213" / "evidence.json"
    )
    a = json.loads((home / "evidence.json").read_bytes())
    for f, h in a["code"].items():
        assert hashlib.sha256((home / "code" / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h
    for f, h in a["helpers"].items():
        src = (home / f).read_bytes().replace(b"\r\n", b"\n").rstrip() + b"\n"
        assert hashlib.sha256(src).hexdigest() == h["lf"]
    print(json.dumps(audit(a, json.loads(ref.read_bytes())), indent=2))
