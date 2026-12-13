"""Check the original B3 split, original source hashes and the derived supervision before training."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "b3_drawer_state4_20261209"
RECORDS = ROOT.parents[1] / "agilex_data_tools/recordings"
GROUPS = "IJKLM"
REF = ROOT.parent / "b3_drawer_phase4_20261212"


def read(p):
    return json.loads(p.read_bytes())


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for part in iter(lambda: stream.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def log(event, **kw):
    print(json.dumps(dict(event=event, at=now(), **kw)), flush=True)


def verify():
    src = read(OLD / "audit/source_fingerprints.json")
    for row in src:
        rec = RECORDS / row["episode"]
        assert digest(rec / "episode_summary.json") == row["summary_sha256"]
        assert digest(rec / "alignment.jsonl") == row["alignment_sha256"]
    hashes = read(OLD / "cache/preflight.json")["hashes"]
    for name, h in hashes.items():
        assert digest(OLD / "cache" / name) == h, name
    return dict(
        recordings=len(src),
        cache_hashes=len(hashes),
        at=now(),
        phase_source=digest(OLD / "audit/episode_audit.json"),
    )


def launch(g, action):
    folder = ROOT / "variants" / g
    folder.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    args = (
        ["train5.py", g, action]
        if action in ("preflight", "smoke", "train")
        else ["score5.py", g, action]
    )
    args[0] = str(ROOT / "code" / args[0])
    with (folder / (action + ".log")).open("a") as out:
        log("start", group=g, action=action)
        subprocess.run(
            [sys.executable, "-B", "-u", *args], env=env, stdout=out, stderr=subprocess.STDOUT, check=True
        )
        log("done", group=g, action=action)


def prepare():
    report = verify()
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda g: launch(g, "preflight"), GROUPS))
    pre = [read(ROOT / "variants" / g / "preflight.json") for g in GROUPS]
    assert all(p["protocol"]["indices"] == pre[0]["protocol"]["indices"] for p in pre)
    assert all(p["protocol"]["intent_sha"] == pre[0]["protocol"]["intent_sha"] for p in pre)
    assert all(p["epoch_plan"] == pre[1]["epoch_plan"] for p in pre[1:])
    prev = read(REF / "variants/F/preflight.json")
    assert all(p["epoch_plan"] == prev["epoch_plan"] for p in pre)
    for p in pre:
        for k in [
            "budget",
            "indices",
            "intent_sha",
            "stages_sha",
            "mask_sha",
            "frozen",
            "stage_code",
            "imagenet",
        ]:
            assert p["protocol"][k] == prev["protocol"][k], k
    feats = [p["protocol"]["observation_contract"] for p in pre]
    assert len(set(r["history_sha"] for r in feats)) == 1 and feats[3] == feats[4]
    assert [r["width"] for r in feats] == [7, 7, 43, 50, 50]
    assert len(set(r["normalized_sha"] for r in feats)) == 4
    assert report["phase_source"] == read(REF / "data_checked.json")["phase_source"]
    log("indices_verified", recordings=report["recordings"], hashes=report["cache_hashes"])
    assert all(
        read(ROOT / "variants" / g / "phase_marks.json") == read(ROOT / "variants/I/phase_marks.json")
        for g in GROUPS
    )
    write(ROOT / "data_checked.json", report)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda g: launch(g, "smoke"), GROUPS))
    tests = {g: read(ROOT / "variants" / g / "smoke/pass.json") for g in GROUPS}
    assert all(t["passed"] for t in tests.values())
    write(ROOT / "ready.json", dict(checked=report, smoke=tests, at=now()))
    log("smoke_complete")


if __name__ == "__main__":
    with (ROOT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1] == "prepare":
            prepare()
        elif sys.argv[1] == "train":
            ready = read(ROOT / "ready.json")
            for g in GROUPS:
                assert ready["smoke"][g]["passed"]
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(lambda g: launch(g, "train"), GROUPS))
            log("training_complete")
