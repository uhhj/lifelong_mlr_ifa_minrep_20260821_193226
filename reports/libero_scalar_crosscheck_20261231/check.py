"""Recalculate published LIBERO aggregates from scalar records, using the standard library."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SEEDS = (41, 42, 43)
SUITES = ("OBJECT", "GOAL")
TASKS = range(6, 10)
CELLS = [(s, t) for s in TASKS for t in range(6, s+1)]
REV = "reverse_order_main_protocol_20261110"
CURVES = "stage_success_curves_20261117/data"
SELECT = "debr_ex_diagnostics_20261227"
GATE = "main_text_figures_20261107/data"
ROLLOUT = "gated_rollout_bc_20261229/final"


def read(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def summarize(v):
    x = list(v)
    assert len(x) == 3
    return [round(mean(x), 8), round(stdev(x), 8)]


def metrics(m):
    assert set(m) == set(CELLS)
    assert all(0 <= n <= 100 and n % 5 == 0 for n in m.values())
    initial = mean(m[t, t] for t in (6, 7, 8))
    later = mean(mean(m[s, t] for s in range(t+1, 10)) for t in (6, 7, 8))
    return dict(FWT=mean(m[t, t] for t in TASKS), NBT=initial-later,
                AUC=mean(mean(m[s, t] for s in range(t, 10)) for t in TASKS),
                OldFinal=mean(m[9, t] for t in (6, 7, 8)),
                FinalAll=mean(m[9, t] for t in TASKS),
                initial_three=initial, later_three=later)


def bucket(data, key, cell, val):
    assert cell not in data[key]
    data[key][cell] = val


def get_matrices():
    data = defaultdict(dict)
    for x in rows(CURVES + "/stage_task_success.csv"):
        k = (x["suite"], "stage_" + x["method"], int(x["seed"]))
        assert int(x["episodes"]) == 20
        bucket(data, k, (int(x["stage"]), int(x["task"])), 5*int(x["successes"]))
    for x in rows(GATE + "/stage_task_success.csv"):
        for seed in SEEDS:
            k = (x["suite"], "gate_" + x["method"], seed)
            bucket(data, k, (int(x["stage"]), int(x["task"])), float(x[f"seed{seed}"]))
    for x in rows(SELECT + "/per_seed.csv"):
        k = (x["suite"], x["group"], int(x["seed"]))
        for s, t in CELLS:
            bucket(data, k, (s, t), float(x[f"p{s}_{t}"]))
        for metric, v in metrics(data[k]).items():
            if metric in x:
                assert abs(v-float(x[metric])) < 1e-7
    for x in rows(ROLLOUT + "/cells.csv"):
        for which in ("rollout_BC", "DEBR"):
            assert int(x["attempts_per_method"]) == 20
            k = (x["suite"], which, int(x["seed"]))
            bucket(data, k, (int(x["stage"]), int(x["task"])), 5*int(x[which+"_successes"]))
    rev = json.loads(read(REV + "/FINAL_ANALYSIS.json"))
    assert rev["order"][-4:] == [9, 8, 7, 6] and len(rev["results"]) == 12
    for case, record in rev["results"].items():
        suite, arm, seed = case.split("_")
        for where, cell in record["matrix"].items():
            s, t = map(int, where.split("_"))
            assert cell["episodes"] == 20 and cell["original_task"] == 15-t
            bucket(data, (suite, "reverse_" + arm, int(seed)), (s, t), 5*cell["successes"])
    for suite in SUITES:
        for seed in SEEDS:
            assert data[suite,"stage_C",seed] == data[suite,"CADL_archive",seed]
            assert data[suite,"stage_Q",seed] == data[suite,"gate_Q",seed]
            assert data[suite,"stage_S",seed] == data[suite,"gate_S",seed] == data[suite,"DEBR",seed]
    return data


def process():
    data = get_matrices()
    totals = {}
    revcode = []
    for suite in SUITES:
        scores, lines = {}, {}
        for name in sorted({k[1] for k in data if k[0] == suite}):
            series = [data[suite,name,seed] for seed in SEEDS]
            values = [metrics(x) for x in series]
            scores[name] = {m:summarize(a[m] for a in values) for m in values[0]}
            if name in ("Random","stage_C","stage_Q","stage_S"):
                lines[name] = [summarize(mean(x[s,t] for t in range(6,s+1)) for x in series)
                               for s in TASKS]
        for prefix, source, group in [
            ("initial_", "random_kcenter_ra_20261109/FULL_METRICS.csv", "method"),
            ("lambda_", "lambda_sensitivity_table_20261107/per_seed_metrics.csv", "lambda_R")]:
            subset = [x for x in rows(source) if x["suite"] == suite]
            for g in sorted({x[group] for x in subset}):
                sel = [x for x in subset if x[group] == g]
                assert sorted(int(x["seed"]) for x in sel) == list(SEEDS)
                scores[prefix+g] = {m:summarize(float(x[m]) for x in sel) for m in ("FWT","NBT","AUC")}
        differences = {}
        for name in ("Random", "stage_MLR_IFA", "gate_C", "rollout_BC"):
            differences[name] = {m:round(scores["DEBR"][m][0]-scores[name][m][0],6)
                                 for m in ("FWT","NBT","AUC")}
        gap = {}
        for cfg in ("CADL_archive","RA_EX"):
            bycell = {}
            for s,t in CELLS:
                delta = mean(data[suite,cfg,i][s,t]-data[suite,"RA",i][s,t]-
                             data[suite,"Random_EX",i][s,t]+data[suite,"Random",i][s,t]
                             for i in SEEDS)
                bycell[s,t] = delta/(4*(10-t))
            gap[cfg] = [round(sum(bycell.values()),6),
                        round(sum(bycell[t,t] for t in TASKS),6),
                        round(sum(v for (s,t),v in bycell.items() if s > t),6)]
        heat = {}
        for cm in ("C", "Q"):
            vals = []
            for s,t in CELLS:
                vals.append(round(mean(data[suite,"gate_S",i][s,t]-data[suite,"gate_"+cm,i][s,t]
                                       for i in SEEDS),6))
            heat["S-"+cm] = vals
        for x in rows(GATE+"/stage_task_differences.csv"):
            if x["suite"] == suite:
                i = CELLS.index((int(x["stage"]),int(x["task"])))
                assert abs(heat[x["comparison"]][i]-float(x["delta_pp"])) < 1e-6
        gates = {int(x["failure_mask"]):int(x["blocks"]) for x in rows(GATE+"/gate_condition_patterns.csv")
                 if x["suite"] == suite}
        n = sum(gates.values())
        assert set(gates) == set(range(8))
        bc = [x for x in rows(ROLLOUT+"/case_audits.csv") if x["case"].startswith(suite+"_")]
        assert len(bc) == 3 and sum(int(x["gate_decisions"]) for x in bc) == n
        assert all(int(x["physical"]) == (195300 if suite=="OBJECT" else 142200) for x in bc)
        rates = dict(blocks=n,accepted=gates[0],accepted_pct=round(100*gates[0]/n,5),
                     rbc_pct=round(100*sum(int(x["chosen_Q"]) for x in bc)/n,5),
                     retention_failure_pct=round(100*sum(x for k,x in gates.items() if k&4)/n,5))
        grad = {}
        for method in ("DEBR","RBC"):
            arr = [float(x["weighted_retention_norm"])/float(x["current_bc_norm"])
                   for x in rows("task7_retention_diagnostic_20261230/norms.csv")
                   if x["suite"]==suite and x["method"]==method]
            assert len(arr)==3
            grad[method] = [min(arr),max(arr)]
        for seed in SEEDS:
            src = REV + "/cases/" + suite + "_MLR_" + str(seed) + "/"
            c = json.loads(read(src+"INPUT_COUNTS.json"))
            assert c["population"] == c["valid"]
            assert 'self.policy.module.compute_loss(data[0],None,None)' in read(src+"source/coreset_exp/train.py")
            assert 'data["actions"].squeeze(1)' in read(src+"source/libero/lifelong/models/base_policy.py")
            assert 'gmm.log_prob(target[:,-1,:])' in read(src+"source/libero/lifelong/models/policy_head.py")
            revcode.append(suite+"_"+str(seed))
        totals[suite] = dict(mean_sample_sd=scores,stage_mean_sample_sd=lines,DEBR_minus=differences,
                             contrast_total_acquisition_later=gap,cell_differences=heat,gate_rates=rates,
                             initial_norm_ratio_min_max=grad)
    return dict(suites=totals,reverse_loader_checks=revcode)


if __name__ == "__main__":
    observed = process()
    if "--print" in sys.argv:
        print(json.dumps(observed,indent=2))
    else:
        assert observed == json.loads((BASE/"results.json").read_text(encoding="utf-8"))
        print("PASS: stage metrics, gate rates, paired differences and reverse training dispatch")
