"""Complete validation selection, held-out tests, and archived failure replay after all training workers finish."""

import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from runner import ROOT, GROUPS, REF, read, write, digest, now, launch, log, verify


def validate_training():
    plans = {}
    stats = {}
    for group in GROUPS:
        base = ROOT / "variants" / group
        weights = base / "weights"
        status = read(weights / "status.json")
        assert status["stage"] == "complete" and status["steps"] == 16050 and status["epoch"] == 50
        assert len(status["sha"]) == 10
        for name, checksum in status["sha"].items():
            assert digest(weights / name) == checksum
        pre = read(base / "preflight.json")
        history = read(weights / "history.json")
        assert len(history) == 50
        for i, r in enumerate(history):
            assert r["rows"] == pre["epoch_plan"][i]["rows"] and r["steps"] == 321 * (i + 1)
            assert sum(r["phase_counts"]) == 10243 and sum(r["episode_counts"]) == 10243
            assert np.isfinite(r["losses"]).all()
        assert read(base / "smoke/eval_pass.json")["evaluator"] == digest(ROOT / "code/score5.py")
        plans[group] = [r["rows"] for r in history]
        total = np.sum([r["phase_counts"] for r in history], axis=0)
        stats[group] = dict(
            counts=total.tolist(),
            shares_percent=(100 * total / total.sum()).round(5).tolist(),
            updates=status["steps"],
        )
        assert np.max(abs(100 * total / total.sum() - np.array([15, 30, 25, 20, 10]))) < 0.001
    expected = [r["rows"] for r in read(REF / "variants/F/weights/history.json")]
    assert all(plans[g] == expected for g in GROUPS)
    return stats


def evaluate():
    sampling = validate_training()
    write(ROOT / "sampling.json", sampling)
    log("validated_training")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda g: launch(g, "select"), GROUPS))
    selections = {}
    for group in GROUPS:
        folder = ROOT / "variants" / group / "evaluation"
        selection = read(folder / "selection.json")
        scores = read(folder / "validation_scores.json")
        assert len(scores) == 10
        best = min(scores, key=lambda r: tuple(r[k] for k in selection["rule"]))
        assert selection["weight"] == best["weight"] and selection["epoch"] == best["epoch"]
        selections[group] = selection
    write(ROOT / "locked.json", selections)
    log("all_selections_locked")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda g: launch(g, "test"), GROUPS))
    tests = {g: read(ROOT / "variants" / g / "evaluation/test_results.json") for g in GROUPS}
    ids = [row["rank"] for row in tests["I"]["episodes"]]
    assert len(set(ids)) == 8
    for g, t in tests.items():
        assert t["weight"] == selections[g]["weight"] and [r["rank"] for r in t["episodes"]] == ids
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-B", str(ROOT / "code/replay5.py")], env=env, check=True)
    field = read(ROOT / "field_replay.json")
    assert all(len(field[g]) == 5 for g in GROUPS)
    smoke = read(ROOT / "field_smoke.json")
    for g in GROUPS:
        assert [r["archive_sha256"] for r in field[g]] == [r["archive_sha256"] for r in smoke[g]]
        assert [r["input_sha256"] for r in field[g]] == [r["input_sha256"] for r in smoke[g]]
        assert tests[g]["summary"]["initiation"][1] == 89
    source = verify()
    assert source["phase_source"] == read(ROOT / "data_checked.json")["phase_source"]
    write(
        ROOT / "final_audit.json",
        dict(
            checked_at=now(),
            code={p.name: digest(p) for p in (ROOT / "code").glob("*.py")},
            source=source,
            sampling=sampling,
            selection=selections,
            test=tests,
            field=field,
        ),
    )
    log("complete")


if __name__ == "__main__":
    with (ROOT / "pipeline.lock").open("a") as lock:
        log("waiting_for_training")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (ROOT / "final_audit.json").exists():
            evaluate()
