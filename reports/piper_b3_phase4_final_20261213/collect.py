"""Read only completed B3 phase results, excluding weights, tensors and raw inputs."""
from pathlib import Path
import json
import hashlib
import math


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(root):
    old = root.parent / "b3_drawer_state4_20261209"
    final = read(root / "final_audit.json")
    assert read(root / "locked.json") == final["selection"]
    assert read(root / "sampling.json") == final["sampling"]
    assert read(root / "field_replay.json") == final["field"]
    assert any('"complete"' in line for line in (root / "finish.log").read_text().splitlines())
    evidence = dict(
        audit_sha256=digest(root / "final_audit.json"),
        lock_ns=(root / "locked.json").stat().st_mtime_ns,
        code={fn: digest(root / "code" / fn) for fn in
              ["evaluate.py", "phase_train.py", "pipeline.py", "stages.py", "field_replay.py", "finish.py"]},
        splits={}, runs={}, **final,
    )
    markers = read(root / "variants/E/phase_marks.json")
    for split in ("train", "val", "test"):
        evidence["splits"][split] = sorted(m["rank"] for m in markers if m["split"] == split)
    old_history = read(old / "variants/full/C/history.json")
    for g in "EFGH":
        d = root / "variants" / g
        pre = read(d / "preflight.json")
        cfg = pre["protocol"]
        w = d / "weights"
        ev = d / "evaluation"
        status = read(w / "status.json")
        assert status["stage"] == "complete" and status["steps"] == 16050 and status["epoch"] == 50
        assert read(d / "phase_marks.json") == markers
        hist = read(w / "history.json")
        assert len(hist) == 50 == len(pre["epoch_plan"])
        if g == "E":
            assert [r["rows"] for r in hist] == [r["rows"] for r in old_history]
        for i, (r, plan) in enumerate(zip(hist, pre["epoch_plan"]), 1):
            assert r["epoch"] == i and r["steps"] == 321 * i
            assert r["rows"] == plan["rows"] and r["batch_counts"] == plan["count"]
            assert sum(r["episode_counts"]) == sum(r["phase_counts"]) == sum(r["batch_counts"]) == 10243
            assert all(math.isfinite(v) for v in r["losses"])
        assert read(ev / "test_results.json") == final["test"][g]
        assert read(ev / "selection.json") == final["selection"][g]
        vals = []
        for epoch in range(5, 51, 5):
            name = f"ema_{epoch:03d}.pt"
            v = read(ev / f"val_{epoch:03d}.json")
            assert v["group"] == g and v["split"] == "val" and v["epoch"] == epoch
            assert v["weight"] == status["sha"][name] == digest(w / name)
            assert v["evaluator"] == evidence["code"]["evaluate.py"]
            assert sorted(r["rank"] for r in v["episodes"]) == evidence["splits"]["val"]
            vals.append(dict(epoch=epoch, weight=v["weight"], **v["summary"]))
        assert vals == read(ev / "validation_scores.json")
        choice = final["selection"][g]["epoch"]
        test = ev / f"test_{choice:03d}.json"
        assert read(test) == final["test"][g]
        evidence["runs"][g] = dict(
            completed=status["at"], updates=status["steps"], indices=cfg["indices"],
            last_validation_ns=max(p.stat().st_mtime_ns for p in ev.glob("val_*.json")),
            test_ns=test.stat().st_mtime_ns, validation=vals,
            sampling_sha256=hashlib.sha256(json.dumps(pre["epoch_plan"], sort_keys=True).encode()).hexdigest(),
            phase_counts=[r["phase_counts"] for r in hist],
            epoch_steps=[r["steps"] for r in hist],
            losses_final=hist[-1]["losses"], observation=cfg["observation_mode"],
            labels=cfg["intent_sha"], stages=cfg["stages_sha"], mask=cfg["mask_sha"],
        )
    return evidence


if __name__ == "__main__":
    import sys
    print(json.dumps(collect(Path(sys.argv[1])), allow_nan=False))
