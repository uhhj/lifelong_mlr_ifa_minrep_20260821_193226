"""Read the archived outcomes and recompute the historical four-row contrast."""
import csv
import json
import sys
from fractions import Fraction as F
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
R = HERE.parent
D = R / "debr_ex_diagnostics_20261227"
O = R / "support_gate_full_s_object_20261028/final_readonly_20261029_201235"
G = R / "support_gate_full_s_goal_20261029/final_readonly_20261030_111546"
TASKS = range(6, 10)
SEEDS = (41, 42, 43)
POINTS = [(s, t) for s in TASKS for t in TASKS if t <= s]
WEIGHT = {(s, t): F(1, 4 * (10 - t)) for s,t in POINTS}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x]


def stats(seq):
    xs = list(map(float, seq))
    return [round(mean(xs), 6), round(stdev(xs), 6)]


def rates(bits, ref):
    assert len(bits) == 200 and set(bits) <= set("01")
    cells = {k: F(5 * bits[i*20:i*20+20].count("1")) for i,k in enumerate(POINTS)}
    fwt = mean(cells[t,t] for t in TASKS)
    nbt = mean(cells[t,t] - mean(cells[s,t] for s in range(t+1,10)) for t in range(6,9))
    auc = mean(mean(cells[s,t] for s in range(t,10)) for t in TASKS)
    assert auc == sum(cells[k]*WEIGHT[k] for k in POINTS)
    metrics = dict(AUC=auc, FWT=fwt, NBT=nbt)
    for k,v in metrics.items():
        assert abs(float(v) - float(ref[k])) < 1e-8
    assert all(cells[s,t] == float(ref[f"p{s}_{t}"]) for s,t in POINTS)
    return cells, metrics


def suite_data(suite, root):
    archive = read(root / "PRIMARY_C_COMPARISON.json")
    assert archive["status"] == "PASS_ACCEPTED_C_S_600_EPISODE_PAIRING"
    paired = archive["paired_outcomes"]
    assert len(paired) == 600
    trace = read(D / "trace_comparison.json")
    cases = lines(D / "cases.jsonl")[:-1]
    sheet = csv.DictReader((D / "per_seed.csv").read_text(encoding="utf-8-sig").splitlines())
    rows = {(c["group"],int(c["seed"])): c for c in sheet if c["suite"] == suite}
    signs = {"Random":1, "RA":-1, "Random_EX":-1, "CADL_archive":1}
    values = {g:[] for g in signs}
    contrib = []
    checks = []
    for seed in SEEDS:
        group = {c["group"]:c for c in cases if c["seed"] == seed and c["suite"] == suite}
        for field in ("schedule", "pretrain", "stage6", "pair", "eval_code"):
            assert len({v[field] for v in group.values()}) == 1
        historical = sorted((x for x in paired if int(x["seed"]) == seed),
                            key=lambda x:(x["stage"],x["task"],x["initial_index"]))
        assert [(x["stage"],x["task"],x["initial_index"]) for x in historical] == [
            (s,t,i) for s,t in POINTS for i in range(20)]
        bits = "".join(str(int(x["C_success"])) for x in historical)
        proof = trace[f"{suite}_{seed}"]
        assert bits == proof["historical_C_bits"]
        assert proof["equal"]["pairs"] and proof["equal"]["order"]
        assert group["RA_EX"]["bits"] == proof["repeat_bits"]
        changed = sum(a != b for a,b in zip(bits,proof["repeat_bits"]))
        assert changed == proof["changed_binary_outcomes"]
        checks.append(changed)
        mat = {}
        for arm in signs:
            raw = bits if arm == "CADL_archive" else group[arm]["bits"]
            mat[arm], scores = rates(raw, rows[arm,seed])
            values[arm].append(scores)
            if arm == "CADL_archive":
                for name,val in scores.items():
                    assert 100 * F(archive["seeds"][str(seed)]["C_metrics"][name]["fraction"]) == val
        diff = {k: sum(signs[g] * mat[g][k] for g in signs) * WEIGHT[k] for k in POINTS}
        total = sum(diff.values())
        diagonal = sum(diff[t,t] for t in TASKS)
        later = sum(diff[s,t] for s,t in POINTS if s>t)
        assert total == diagonal + later == sum(signs[g]*values[g][-1]["AUC"] for g in signs)
        contrib.append(dict(all=total, acquisition=diagonal, later=later,
                            first_task_at_acquisition=diff[6,6], last_task_at_acquisition=diff[9,9]))
    return dict(
        metrics_mean_sd={g:{k:stats(row[k] for row in entries) for k in ("FWT","NBT","AUC")}
                         for g,entries in values.items()},
        contrast_mean_sd={k:stats(a[k] for a in contrib) for k in contrib[0]},
        contributions_order_41_42_43=[{k:round(float(v),6) for k,v in a.items()} for a in contrib],
        changed_outcomes_vs_repeat_order_41_42_43=checks)


def implementation():
    profile = read(O.parent / "PERFORMANCE_AUDIT_20261029.json")
    z = profile["category_samples"]
    n = sum(z.values())
    assert n == profile["main_thread_samples"] == 5999
    copies = sum(z[k] for k in ("state_capture","state_restore","state_equality"))
    valid = O / "light/engineering_copy_20261029_v1"
    assert read(valid / "VALIDATION.json")["status"] == "PASS_FULL_TRAINING_PATH_EXACT"
    checks = [read(valid / "SEED43_CAPTURE_EQ.json")] + [
        read(G / f"light/seed{k}/COPY_EQ.json") for k in SEEDS]
    assert len({c["candidate_sha256"] for c in checks}) == 1
    for c in checks:
        assert len(c["checked"]) == 4 and c["status"] == "PASS_OBSERVED_STAGE_STARTS"
    sources = {k:read(O / f"light/seed{k}/EPOCHS_S.json") for k in SEEDS}
    stage6 = [sum(x["seconds"] for x in entries if x["stage"] == 6)/60 for entries in sources.values()]
    return dict(profile_samples=n, capture_restore_check_samples=copies,
                capture_restore_check_pct=round(100*copies/n,6), fixed_probe_pct=round(100*z["fixed_probe"]/n,6),
                object_first_stage_loop_min_order_41_42_43=[round(x,5) for x in stage6])


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert sum(WEIGHT.values()) == 1
    report = {s:suite_data(s,root) for s,root in [("OBJECT",O),("GOAL",G)]}
    report["implementation"] = implementation()
    if sys.argv[1:] == ["--print"]:
        print(json.dumps(report,indent=2))
    else:
        assert report == read(HERE / "summary.json")
        print("Verified four-arm row metrics, 4,800 outcome entries, stage decomposition and profile counts.")


if __name__ == "__main__":
    main()
