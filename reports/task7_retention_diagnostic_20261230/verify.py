"""Recompute scalar diagnostic ratios and check their sampling point. Standard library only."""
from pathlib import Path
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
ROLLOUT = REPORTS / "gated_rollout_bc_20261229" / "worker"
DEBR = {
    "GOAL": ("support_gate_full_s_goal_20261029", "final_readonly_20261030_111546"),
    "OBJECT": ("support_gate_full_s_object_20261028", "final_readonly_20261029_201235"),
}


def source(directory, name):
    return (directory / name).read_text(encoding="utf-8-sig")


def verify_worker(directory, arm):
    train = source(directory, "train.py")
    assert "gate_admission.admission(a,ds,memory,scale,info,pr,'G')" in train
    code = source(directory, "gate_admission.py")
    start = code.index("first=step(a,b,'Q' if arm=='G' else arm,m,scale,info);one=capture(a)")
    sample = code.index("restore(a,one);dg=directional_diagnostic(a,b,m,pr,arm)")
    restore = code.rindex("restore(a,initial);assert equal(initial,capture(a))")
    assert start < sample < restore
    fork = source(directory, "fork_tools.py")
    assert "checks=dict(bc_new=q['bc_new']<=c['bc_new'],exec_new=q['exec_new']<=c['exec_new'],retain_improved=q['retain_support']<c['retain_support'])" in fork
    assert ("re=.1*rx;" if arm == "RBC" else "re=.1*(rx+.1*rt);") in fork
    assert "eligible=(tasks<stage)&valid" in source(directory, "updates.py")


def main():
    with (HERE / "norms.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {(s, str(i), a) for s in DEBR for i in (41, 42, 43) for a in ("RBC", "DEBR")}
    assert len(rows) == 12
    assert {(r["suite"], r["seed"], r["method"]) for r in rows} == expected
    verify_worker(ROLLOUT, "RBC")
    out = {"RBC": [], "DEBR": []}
    for row in rows:
        suite, seed, arm = row["suite"], row["seed"], row["method"]
        bc = float(row["current_bc_norm"])
        ret = float(row["weighted_retention_norm"])
        assert math.isfinite(bc) and math.isfinite(ret) and bc > 0 and ret >= 0
        assert int(row["valid_current"]) == int(row["history_windows"]) == 4
        if arm == "DEBR":
            impl, final = DEBR[suite]
            verify_worker(REPORTS / impl / ("seed" + seed), arm)
            path = REPORTS / impl / final / "light" / ("seed" + seed) / "ADMISSION_S_7.json"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["source_sha256"]
            dg = json.loads(path.read_text(encoding="utf-8-sig"))["diagnostic"]
            assert dg["norms"]["retain"] == ret and dg["norms"]["bc_new"] == bc
            assert dg["contributions"]["6"]["weighted_route"] == 0
        out[arm].append(ret / bc)
        print(suite, seed, arm, f"{ret / bc:.10g}")
    for method, values in out.items():
        print(method, "range (ratio)", min(values), max(values))
    print("PASS: six suite-seed cases per method, one isolated diagnostic per case.")


if __name__ == "__main__":
    main()
