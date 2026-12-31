"""Verify device-memory observations from completed DEBR and gated-BC trials.
Run with --local to reconstruct the small observation file from the workspace.
No access to models, observations, or remote machines is needed.
"""
from pathlib import Path
from statistics import mean, stdev
import csv
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
X = R.parents[1] / "execution"
REV = R / "reverse_order_main_protocol_20261110"
RB = R / "gated_rollout_bc_20261229/final"
MAIN = R / "support_gate_full_s_object_20261028"
SUITES = ("OBJECT", "GOAL")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_evidence():
    """Keep only scalar records with matched training processes, or known formal evaluations."""
    records = []
    archive = X / "20261110_reverse_order_main_protocol"
    contract = read(REV / "final_readonly_20261112_155150/LOCAL_FINAL_AUDIT.json")["contract"]
    logs = read(REV / "final_readonly_20261112_155150/EVIDENCE.json")["light"]
    amendment = json.loads(logs["coordinator/EVALUATION_PROTOCOL_AMENDMENT.json"]["text"])
    parent = amendment["parent_root_contract_sha256"]
    for p in sorted(archive.glob("check_readonly_*/LOCAL_AUDIT.json")):
        a = read(p)
        q = p.with_name("EVIDENCE.json")
        e = read(q)
        assert a["status"] == "PASS_PROGRESS_NOT_FINAL"
        assert a["contract"] == e["contract_sha256"] and a["contract"] in (parent, contract)
        active = {u["pid"] for u in e["processes"]}
        jobs = []
        for name, data in e["light"].items():
            if name.endswith("/TRAIN_STATUS.json"):
                t = json.loads(data["text"])
                if t.get("pid") in active and t["phase"] == "train":
                    jobs.append(name.split("/")[0])
        key = a["environment_held"]
        if key and key[1] == "formal" and "_DEBR_" in key[0] and not jobs:
            phase, jobs = "formal", [key[0]]
        elif key is None and len(jobs) == 2 and all("_DEBR_" in j for j in jobs):
            phase = "train"
        else:
            continue
        assert a["contract"] == contract and len({j.split("_")[0] for j in jobs}) == 1
        used = int(e["gpu"].split(",")[2].split()[0])
        records.append([q.parent.name, phase, sorted(jobs), used, [], digest(q)])

    path = X / "20261229_gated_rollout_bc/.local"
    contract = read(RB / "acceptance.json")["contract_sha256"]
    final = path / "evidence/lanes_20261230_183654.json"
    state = read(final)
    assert state["parallel"]["phase"] == "VERIFIED_SERVER"
    for q in sorted((path / "evidence").glob("lanes_*.json")):
        v = read(q)
        assert v["parallel"]["contract"] == contract and not v["error"]
        workers = {k: u["x"] for k, u in v["cases"].items() if u["active_pid"]}
        names = sorted(workers)
        running_eval = [k for k, u in v["cases"].items() if u["ev_start"] and not u["ev_end"]]
        mem = []
        if len(names) == 3 and not running_eval:
            phase = "train"
            procs = dict(tuple(map(int, line.split(","))) for line in v["pids"].splitlines())
            assert {w["pid"] for w in workers.values()} == set(procs)
            for k in names:
                w = workers[k]
                assert w["phase"] == "train" and w["arm"] == "RBC" and w["epoch_complete"] > 0
                st = state["cases"][k]["stages"][str(w["stage"])]
                assert st["start"] <= v["server_epoch"] <= st["end"]
                mem.append(procs[w["pid"]])
        elif len(running_eval) == 1 and not workers and v["parallel"]["phase"] == "EVALUATING":
            phase, names = "formal", running_eval
        else:
            continue
        assert len({k.split("_")[0] for k in names}) == 1
        records.append([q.stem, phase, names, int(v["gpu"].split(",")[1]), mem, digest(q)])

    edges = {}
    for case, v in sorted(state["cases"].items()):
        t = v["stages"]
        assert v["verified"] and not any(v["exits"].values()) and v["ev"] == 200
        assert all(s["epochs"] == 100 and s["collect"] == 10 for s in t.values())
        assert t["9"]["collect_end"] <= v["ev_start"]
        u = read(path / "accepted_evidence" / case / "TRAIN_RBC.json")
        assert u["variant"] == "GATED_ROLLOUT_BC" and u["epochs"] == 400
        assert abs(u["summed_epoch_seconds"] - sum(s["core"] for s in t.values())) < .005
        edges[case] = [t["6"]["start"], t["9"]["collect_end"]]
    return dict(row_fields=["snapshot", "phase", "jobs", "used_device_MiB",
                           "per_job_MiB_if_logged", "sha256"], observations=records,
                bc_time_source_sha256=digest(final), bc_admission_to_last_collection_s=edges)


def describe(rows):
    return [round(mean(rows), 4), round(stdev(rows), 4)]


def report(data):
    # The main cost report independently reconstructs all serial timing intervals.
    prior = read(R / "debr_training_costs_20261231/summary.json")
    interval = read(MAIN / "capacity_readonly_20261029_093957/EVIDENCE.json")
    single = read(MAIN / "capacity_readonly_20261029_093718/EVIDENCE.json")["gpu"]["out"]
    pid = interval["pid"]
    one = int(re.search(r"Used GPU Memory\s*:\s*(\d+) MiB", single.split("Process ID")[-1])[1])
    assert str(pid) in single.split("Process ID")[-1] and one == 2108
    assert "seed42/train.py S" in interval["command"]
    values = [int(u["gpu"]["out"].split(",")[-1]) for u in interval["samples"]]
    assert len(values) == 60 and set(values) == {2124} and interval["seed"] == 42
    assert {t["stage"] for t in interval["new_epoch_rows"]} == {8}
    assert prior["training_slice"]["device_used_MiB_max"] == max(values)
    assert read(MAIN / "final_readonly_20261029_201235/light/seed42/ADMISSION_S_6.json")["parameters"] == 21633611
    print("Main DEBR process MiB (separate point), device MiB (60 samples)", one, max(values))
    for s in SUITES:
        rows = prior[s]["DEBR"]["per_seed"]
        print("Main", s, "hours per run, mean and SD", describe([r["elapsed_h"] for r in rows]))

    path = REV / "final_readonly_20261112_155150"
    acc = read(path / "LOCAL_FINAL_AUDIT.json")
    assert acc["status"] == "PASS_COMPLETE_REVERSE_LOCAL_ACCEPTANCE"
    assert acc["evidence_sha256"] == digest(path / "EVIDENCE.json")
    light = read(path / "EVIDENCE.json")["light"]
    events = [json.loads(x) for x in light["coordinator/EVENTS.jsonl"]["text"].splitlines()]
    for suite in SUITES:
        periods = []
        for seed in (41, 42, 43):
            case = f"{suite}_DEBR_{seed}"
            start, end = [e for e in events if e.get("case") == case and e["kind"] in ("train_dispatch", "train_exit")]
            assert start["kind"] == "train_dispatch" and end["returncode"] == 0
            costs = json.loads(light[case + "/TRAIN_S.json"]["text"])
            assert costs["epochs"] == 400 and costs["training_collection_episodes"] == 40
            assert costs["physical_optimizer_calls"] == {"OBJECT":191000, "GOAL":161700}[suite]
            periods.append([start["time"], end["time"]])
        hours = [(b-a)/3600 for a,b in periods]
        assert max(sum(a <= t < b for a,b in periods) for t,_ in periods) == 2
        print("Reverse", suite, "seed hours", [round(h,4) for h in hours], "mean and SD", describe(hours),
              "span", round((max(b for _,b in periods)-min(a for a,_ in periods))/3600,4))

    assert read(RB / "acceptance.json")["status"] == "VERIFIED_SIX_CASES"
    with (RB / "case_audits.csv").open(encoding="utf-8-sig") as f:
        trials = {v["case"]:v for v in csv.DictReader(f)}
    assert len(trials) == 6 and set(trials) == set(data["bc_admission_to_last_collection_s"])
    for suite in SUITES:
        cases = [k for k in trials if k.startswith(suite)]
        spans = [data["bc_admission_to_last_collection_s"][k] for k in cases]
        assert len(spans) == 3 and all(trials[k]["train_exit"] == "0" for k in cases)
        assert max(a for a,b in spans) < min(b for a,b in spans)
        print("Gated BC",suite,"group span h",round((max(b for a,b in spans)-min(a for a,b in spans))/3600,4))

    for m in ["DEBR", "RBC"]:
        for s in SUITES:
            for phase in ["train", "formal"]:
                rows = [r for r in data["observations"] if r[1] == phase and m in r[2][0] and r[2][0].startswith(s)]
                assert all(len(u[2]) == (1 if phase == "formal" else 2 if m == "DEBR" else 3) for u in rows)
                if m == "RBC" and phase == "train":
                    assert all(len(r[4]) == 3 and sum(r[4]) <= r[3] for r in rows)
                mx = max(rows,key=lambda r:r[3])
                print(m, s, phase, "n",len(rows), "highest MiB and GiB",mx[3],round(mx[3]/1024,4),mx[0],mx[4])
    sensitivity = read(R / "lambda_r_object_sensitivity_20261101/capacity_readonly_20261102_183609/EVIDENCE.json")
    assert set(sensitivity["training"]) == {"L005_42", "L005_43"}
    assert len(sensitivity["rows"]) == 30
    print("Sensitivity 0.05, highest MiB", max(r["values"][1] for r in sensitivity["rows"]))


if __name__ == "__main__":
    assert __debug__
    target = HERE / "observations.json"
    if sys.argv[1:] == ["--local"]:
        obj = local_evidence()
        report(obj)
        assert obj == read(target)
        print("Matched local sources.")
    else:
        report(read(target))
