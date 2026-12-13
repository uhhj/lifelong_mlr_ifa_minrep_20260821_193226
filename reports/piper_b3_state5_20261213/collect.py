"""Read only completed B3 motion history results, excluding weights, tensors and raw inputs."""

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
    ref = root.parent / "b3_drawer_phase4_20261212"
    final = read(root / "final_audit.json")
    assert read(root / "locked.json") == final["selection"]
    assert read(root / "sampling.json") == final["sampling"]
    assert read(root / "field_replay.json") == final["field"]
    assert any('"complete"' in line for line in (root / "finish.log").read_text().splitlines())
    evidence = dict(
        audit_sha256=digest(root / "final_audit.json"),
        lock_ns=(root / "locked.json").stat().st_mtime_ns,
        splits={},
        runs={},
        **final,
    )
    assert evidence["code"] == {p.name: digest(p) for p in (root / "code").glob("*.py")}
    markers = read(root / "variants/I/phase_marks.json")
    evidence["helpers"] = {}
    for path in [
        root / "postcheck/postcheck.py",
        root / "recovery/resume_queue.py",
        root / "postcheck/dense.py",
    ]:
        evidence["helpers"][path.name] = dict(
            raw=digest(path), lf=hashlib.sha256(path.read_bytes().rstrip() + b"\n").hexdigest()
        )
    records = [
        json.loads(x) for x in (root / "recovery.log").read_text().splitlines() if x.startswith("{")
    ]
    evidence["resumed"] = [
        dict(group=x["group"], epoch=x["epoch"], checkpoint_sha256=x["weight"])
        for x in records
        if x.get("event") == "resume_from_checkpoint"
    ]
    if (root / "recovery/M21/history.json").exists():
        assert (
            read(root / "recovery/M21/history.json")
            == read(root / "variants/M/weights/history.json")[:21]
        )
        assert any(
            x["group"] == "M" and x["checkpoint_sha256"] == digest(root / "recovery/M21/latest.pt")
            for x in evidence["resumed"]
        )
    assert records[-1]["event"] == "postcheck_complete"
    evidence["dense"] = read(root / "postcheck/dense.json")
    evidence["post"] = {}
    evidence["budget"] = read(root / "variants/I/preflight.json")["protocol"]["budget"]
    for split in ("train", "val", "test"):
        evidence["splits"][split] = sorted(m["rank"] for m in markers if m["split"] == split)
    old_history = read(ref / "variants/F/weights/history.json")
    for g in "IJKLM":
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
            assert v["evaluator"] == evidence["code"]["score5.py"]
            assert sorted(r["rank"] for r in v["episodes"]) == evidence["splits"]["val"]
            vals.append(dict(epoch=epoch, weight=v["weight"], **v["summary"]))
        assert vals == read(ev / "validation_scores.json")
        choice = final["selection"][g]["epoch"]
        test = ev / f"test_{choice:03d}.json"
        assert read(test) == final["test"][g]
        smoke = read(d / "smoke/pass.json")
        assert smoke.pop("protocol") == cfg
        assert cfg["budget"] == evidence["budget"]
        assert read(d / "smoke/eval_pass.json")["passed"] and smoke["passed"]
        evidence["post"][g] = []
        for epoch in range(5, 51, 5):
            record = read(root / "postcheck" / f"{g}_{epoch:03d}.json")
            assert record["group"] == g and record["epoch"] == epoch
            assert record["audit"] == evidence["audit_sha256"]
            assert record["weight"] == status["sha"][f"ema_{epoch:03d}.pt"]
            blocks = []
            for row, primary in zip(record["field"], final["field"][g]):
                assert (
                    row["archive_sha256"] == primary["archive_sha256"]
                    and row["window"] == primary["window"]
                )
                items = row["detail"]
                blocks.append(
                    dict(
                        window=row["window"],
                        peak=max(p["mm"] for p in items),
                        n=len(items),
                        out=[(j, p["intent"]) for j, p in enumerate(items) if p["out"]],
                        closed_context=[
                            dict(offset=j, window=items[max(j - 1, 0) : j + 2])
                            for j, p in enumerate(items)
                            if p["out"] and set(p["intent"]) <= set("CH")
                        ],
                    )
                )
                if choice == epoch:
                    assert [s["intent"] for s in row["detail"]] == [
                        s["intent"] for s in primary["detail"]
                    ]
                    assert all(abs(s["mm"] - p["mm"]) < 0.01 for s, p in zip(items, primary["detail"]))
            assert len(blocks) == 5
            evidence["post"][g].append(dict(epoch=epoch, blocks=blocks))
        evidence["runs"][g] = dict(
            smoke=smoke,
            features=cfg["observation_contract"],
            visual=cfg["vision"],
            completed=status["at"],
            updates=status["steps"],
            indices=cfg["indices"],
            last_validation_ns=max(p.stat().st_mtime_ns for p in ev.glob("val_*.json")),
            test_ns=test.stat().st_mtime_ns,
            validation=vals,
            sampling_sha256=hashlib.sha256(
                json.dumps(pre["epoch_plan"], sort_keys=True).encode()
            ).hexdigest(),
            phase_counts=[r["phase_counts"] for r in hist],
            epoch_steps=[r["steps"] for r in hist],
            losses_final=hist[-1]["losses"],
            observation=cfg["observation_mode"],
            labels=cfg["intent_sha"],
            stages=cfg["stages_sha"],
            mask=cfg["mask_sha"],
        )
    return evidence


if __name__ == "__main__":
    import sys

    print(json.dumps(collect(Path(sys.argv[1])), allow_nan=False))
