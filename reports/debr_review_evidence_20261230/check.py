"""Recompute descriptive checks from previously released scalar records. No model or simulator is loaded."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
R = HERE.parent
S = {
    "OBJECT": R / "support_gate_full_s_object_20261028/final_readonly_20261029_201235/light",
    "GOAL": R / "support_gate_full_s_goal_20261029/final_readonly_20261030_111546/light",
}
C = R / "equal_optimizer_budget_cs_two_suites_20261030/final_readonly_20261031_065009/light"
EX = R / "debr_ex_diagnostics_20261227"
SELECT = R / "goal_ra_coreset_seed42/completion/final_evidence/ra_coreset/storage"
seeds = (41, 42, 43)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))


def small(x):
    return round(x, 7)


def dataset(suite):
    q = read(R / "q1_user_resume_20261109/FULL_COMPARISON.json")["suites"][suite]["cases"]
    auc = {(r["group"], int(r["seed"])): float(r["AUC"])
           for r in rows(EX / "per_seed.csv") if r["suite"] == suite}
    rb = {(r["method"], int(r["seed"])): float(r["AUC"])
          for r in rows(R / "gated_rollout_bc_20261229/final/per_seed.csv") if r["suite"] == suite}
    cases, ratios, cosines = [], [], []
    for i in seeds:
        d = S[suite] / f"seed{i}"
        train = read(d / "TRAIN_S.json")
        epochs = read(d / "EPOCHS_S.json")
        control = read(C / f"{suite}_{i}/EPOCHS_C.json")
        assert len(epochs) == 400 and len(control) == 700
        assert train["physical_optimizer_calls"] == control[-1]["steps"]
        assert abs(sum(e["seconds"] for e in epochs) - train["summed_epoch_seconds"]) < 1e-4
        gradients = read(d / "GRADIENTS_S.json")
        assert len(gradients) == 12
        late = [e for e in gradients if e["epoch"] in (49, 99)]
        assert {(e["stage"], e["epoch"]) for e in late} == {(t, k) for t in (7, 8, 9) for k in (49, 99)}
        ratios.extend(e["norms"]["retain"] / e["norms"]["bc_new"] for e in late)
        cosines.extend(e["retain_vs_bc"]["cosine"] for e in late)
        for t in (7, 8, 9):
            probe = read(d / f"PROBES_{t}.json")
            assert len(probe["new_indices"]) == 64
            assert set(probe["old_indices"]) == {str(j) for j in range(6, t)}
            assert all(len(x) == 8 for x in probe["old_indices"].values())
        mem = [read(d / f"MEMORY_S_{t}.json") for t in (6, 7, 8, 9)]
        assert all(m["count"] <= m["limit"] == 128 for m in mem)
        m = q[str(i)]["metrics"]
        a = m["S"]["AUC"]
        assert abs(a - rb["archived_DEBR", i]) < 1e-6
        cases.append(dict(seed=i, DEBR=a, q1_first=m["q1_previous"]["AUC"], q1_repeat=m["q1_rerun"]["AUC"],
                          aligned=auc["Random", i], DEBR_minus_aligned=a-auc["Random", i],
                          DEBR_minus_gated_BC=a-rb["rollout_BC", i],
                          CADL_archive=auc["CADL_archive", i], CADL_repeat=auc["RA_EX", i],
                          EX_interaction_repeat=auc["RA_EX", i]-auc["RA", i]-auc["Random_EX", i]+auc["Random", i],
                          gate_blocks=train["gate_blocks"], committed=train["steps"],
                          physical=train["physical_optimizer_calls"], DEBR_epoch_hours=train["summed_epoch_seconds"]/3600,
                          matched_CADL_epoch_hours=sum(e["seconds"] for e in control)/3600,
                          cache_windows_after_6_7_8=sum(x["count"] for x in mem[:3])))
    avg = {k: small(mean(e[k] for e in cases)) for k in cases[0] if k != "seed"}
    assert len(cosines) == len(ratios) == 18
    geometry = {r["selector"]: {k: small(float(r[k])) for k in ("radius", "dense10", "sparse10")}
                for r in rows(EX / "density.csv") if r["suite"] == suite}
    routing = {r["EX"]: {k: small(float(r[k])) for k in ("hit", "selected_cost")}
               for r in rows(EX / "route.csv") if r["suite"] == suite and r["selector"] == "RA"}
    return dict(means=avg, by_seed=[{k: small(v) for k, v in x.items()} for x in cases],
                DEBR_epochs_50_100=dict(n=len(cosines), negative_cosine=sum(c < 0 for c in cosines),
                                        median_cosine=small(median(cosines)), median_norm_ratio_pct=small(100*median(ratios))),
                geometry=geometry, RA_with_EX_0_or_1=routing)


def selection():
    result = {}
    for t in (6, 7, 8, 9):
        v = read(SELECT / f"task{t}.json")["selection"]
        assert v["swap_count"] == len(set(v["anchor_ids"]) - set(v["original_ids"]))
        assert set(v["anchor_ids"]).issubset(v["selected_ids"])
        result[t] = dict(n=v["population"], quota=v["quota"], swaps=v["swap_count"],
                         selector_sec=small(v["seconds"]), included_kcenter_sec=small(v["original_selection"]["seconds"]))
    return result


if __name__ == "__main__":
    data = {s: dataset(s) for s in S}
    data["GOAL_42_selector_example"] = selection()
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--print"]:
        sys.stdout.write(content)
    elif not sys.argv[1:]:
        if content != (HERE / "summary.json").read_text(encoding="utf-8"):
            raise SystemExit("Mismatch in summary.json")
        print("PASS: 6 runs, 36 later diagnostics, 18 probe sets, 4 archived selections")
    else:
        raise SystemExit("Use --print to emit the recomputation or no options to verify it.")
