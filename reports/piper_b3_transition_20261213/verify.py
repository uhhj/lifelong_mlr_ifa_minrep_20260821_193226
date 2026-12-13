"""Check the public diagnostic summary against the original locked evaluation."""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
a = json.loads((here / "evidence.json").read_bytes())
ref = json.loads((here.parent / "piper_b3_phase4_final_20261213" / "evidence.json").read_bytes())
assert a["source"] == [r["source_sha256"] for r in ref["field"]["C10"]]
assert a["anchors"] == [r["after_blocks"] for r in ref["field"]["C10"]]
assert a["order"] == [r["window"] for r in ref["field"]["C10"]]
assert sum(a["anchors"]) == 43 and a["field"]["n"] == 340 and a["field"]["exact"] == 35
total = sustained = strong = 0
for g in "EFGH":
    check = a["locked"][g]
    assert check["test"]["windows"] == check["test"]["hold"] == 89
    assert check["test"]["joint"] in (82, 84)
    assert sum(check["field"]["jaw"]) == 43 * 8 and check["field"]["dense_peak"] < 5
    assert check["field"]["max_batch_error"] < 0.032
    for event in ("pre10", "at10"):
        p = a["swaps"][g][event]
        assert p["max_reconstruction_error"] < 0.011
        assert len(p["conditions"]) == 16
        for item in p["conditions"].values():
            assert 0 <= sum(item["per_session"]) == item["strong"] <= item["pos"] <= item["n"] == 344
    candidates = a["epochs"][g]
    assert [row["epoch"] for row in candidates] == list(range(5, 51, 5))
    for row in candidates:
        assert row["jaw"] == [8 * row["strong"], 0, 0, 0]
        assert (row["peak"] > 5) == bool(row["strong"])
        total += row["strong"]
        strong += int(row["strong"] > 0)
        sustained += int(bool(row["sustained"]))
        assert set(row["sustained"]) <= set(["185250", "213027"])
        if row["epoch"] == ref["selection"][g]["epoch"]:
            assert abs(row["peak"] - max(v["max_after_mm"] for v in ref["field"][g])) < 0.032
assert (total, strong, sustained) == (53, 16, 15)
r = a["late"]["F50"][1]
assert r["tag"] == "213027" and min(r["actual"][-4:]) > 9
assert max(r["first_joints"][-4:]) < 0 and min(r["first_wrist"][-4:]) > 11
assert not any(r["closed"][-4:])
print(
    "Verified",
    total,
    "outward blocks,",
    8 * total,
    "OPEN steps,",
    sustained,
    "checkpoints with consecutive outward predictions",
)
