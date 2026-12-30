"""Check the Task 7 trial learning rate with scalar records and archived call sites."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from verify import DEBR, HERE, REPORTS, ROLLOUT, source, verify_worker


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_order(worker, method):
    verify_worker(worker, method)
    train = source(worker, "train.py")
    setup = train.index("loader,sampler=setup(a,ds)")
    admission = train.index("own=gate_admission.admission(")
    log = train.index("lr=a.optimizer.param_groups[0]['lr']")
    assert setup < admission < log < train.index("lr_first=lr,lr_after=")
    runtime = source(worker, "case_runtime.py" if method == "RBC" else "runtime.py")
    assert "a.start_task(-1,loader)" in runtime
    assert "a.optimizer.load_state_dict(x['optimizer']);a.scheduler.load_state_dict(x['scheduler'])" in runtime
    gate = source(worker, "gate_admission.py")
    assert "restore(a,initial);first=step(" in gate
    assert "a.optimizer.step();a.scheduler.step();a.step+=1" in source(worker, "updates.py")
    assert "step*ANCHOR_BATCH+slot" in source(worker, "memory.py")
    assert "assert equal(before,capture(a));return out" in source(worker, "fork_tools.py")


def extract(norm, local):
    suite, seed, method = (norm[k] for k in ("suite", "seed", "method"))
    if method == "RBC":
        path = local / f"{suite}_{seed}_RBC"
        hashes = read(path / "DIGESTS.json")
        for name in ("LOCK.json", "EPOCHS_RBC.json", "ADMISSION_RBC_7.json", "SCHEDULE_RBC_7.json"):
            assert digest(path / name) == hashes[name]
        lock = read(path / "LOCK.json")
        for name in ("train", "updates", "fork_tools", "gate_admission", "case_runtime", "memory"):
            filename = name + ".py"
            assert digest(ROLLOUT / filename) == lock[filename]
        code = "RBC"
    else:
        impl, final = DEBR[suite]
        check_order(REPORTS / impl / ("seed" + seed), method)
        path = REPORTS / impl / final / "light" / ("seed" + seed)
        code = "S"
    admission_path = path / f"ADMISSION_{code}_7.json"
    assert digest(admission_path) == norm["source_sha256"]
    rec = read(admission_path)
    assert rec["stage"] == 7 and rec["measurement_state_exact"] and rec["roundtrip_next_step_exact"]
    dg = rec["diagnostic"]
    assert dg["norms"]["bc_new"] == float(norm["current_bc_norm"])
    assert dg["norms"]["retain"] == float(norm["weighted_retention_norm"])
    assert dg["current_valid"] == 4 and dg["contributions"]["6"]["windows"] == 4
    epoch_path = path / f"EPOCHS_{code}.json"
    rows = [r for r in read(epoch_path) if r["stage"] == 7 and r["epoch"] == 0]
    assert len(rows) == 1
    row = rows[0]
    schedule_sha = ""
    if method == "RBC":
        sch = path / "SCHEDULE_RBC_7.json"
        data = read(sch)
        assert data["stage"] == 7 and data["status"] == "PASS"
        assert data["warmup"] == data["closure"]["warmup_steps"] == 500
        assert data["total_updates"] == data["closure"]["total_steps"] == row["batches"] * 100
        schedule_sha = digest(sch)
    return dict(suite=suite, seed=seed, method=method, lr_first=str(row["lr_first"]),
                batches=str(row["batches"]), lr_after=str(row["lr_after"]),
                epochs_sha256=digest(epoch_path), schedule_sha256=schedule_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rbc-evidence", type=Path, help="Optional directory of accepted cases")
    parser.add_argument("--export", action="store_true", help="Create a new timing.csv from verified inputs")
    args = parser.parse_args()
    if args.export and args.rbc_evidence is None:
        parser.error("--export needs --rbc-evidence")
    check_order(ROLLOUT, "RBC")
    base = REPORTS.parent / "libero" / "lifelong"
    assert "self.policy.parameters()," in source(base / "algos", "base.py")
    assert "make_linear_schedule_with_warmup(warmup_steps, total_steps)" in source(base / "algos", "base.py")
    assert "return float(step) / float(max(1, warmup_steps))" in source(base, "utils.py")
    with (HERE / "norms.csv").open(encoding="utf-8", newline="") as f:
        norms = list(csv.DictReader(f))
    path = HERE / "timing.csv"
    if args.export:
        rows = [extract(norm, args.rbc_evidence) for norm in norms]
    else:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    assert len(rows) == len(norms) == 12
    keys = ("suite", "seed", "method")
    expected = {(s, str(i), m) for s in DEBR for i in (41, 42, 43) for m in ("RBC", "DEBR")}
    assert {tuple(row[k] for k in keys) for row in rows} == expected
    for norm, row in zip(norms, rows):
        assert all(row[k] == norm[k] for k in keys)
        if row["method"] == "DEBR" or args.rbc_evidence:
            assert row == extract(norm, args.rbc_evidence)
        n = int(row["batches"])
        assert n == {"OBJECT": 227, "GOAL": 139}[row["suite"]]
        assert float(row["lr_first"]) == 0.0
        assert math.isclose(float(row["lr_after"]), 1e-4 * n / 500, rel_tol=1e-12)
        print(*(row[k] for k in keys), "first LR", row["lr_first"], "epoch end LR", row["lr_after"])
    if args.export:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("PASS: 12 zero starting rates and consistent first-epoch warmup.")
    print("Rollout evidence:", "checked against local files" if args.rbc_evidence else "exported scalar records")


if __name__ == "__main__":
    main()
