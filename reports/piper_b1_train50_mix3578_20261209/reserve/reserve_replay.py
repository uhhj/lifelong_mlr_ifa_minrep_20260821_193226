"""Evaluate the intersection of both B1 reserve lists independently of checkpoint selection."""
import argparse
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def vector(row, role):
    sample = row[role]
    return [*sample["joints_rad"], sample["gripper_mm"]]


def evaluate_case(model, training, scorer, raw, audit, candidate):
    from b1data import decode, expand

    rows_bytes = (raw / "alignment.jsonl").read_bytes()
    assert sha256(rows_bytes).hexdigest() == audit["source_hashes"]["alignment_sha256"]
    rows = [json.loads(line) for line in rows_bytes.splitlines()]
    first, last = candidate["source_rows_inclusive"]
    subset = rows[first:last+1]
    state = np.asarray([vector(r, "feedback") for r in subset], dtype=np.float32)
    command = np.asarray([vector(r, "target") for r in subset], dtype=np.float32)
    times = np.array([r["sample_monotonic_ns"] for r in subset], dtype=np.int64)
    gaps = np.zeros(len(subset), dtype=bool)
    for i in expand(audit["mask"]["ranges"]["gap_after"]):
        if first <= i <= last:
            gaps[i-first] = True
    gaps[-1] = True
    valid = np.ones(len(subset), dtype=bool)
    for kind in ("gripper_negative", "gripper_terminal"):
        valid[expand(candidate[kind])-first] = False

    bases = expand(candidate["valid_8x8_anchors"]).tolist()
    if candidate["optional_startup_anchor"] is not None:
        bases.insert(0, first)
    starts = []
    for i in bases:
        if not starts or i >= starts[-1]+8:
            starts.append(i)
    folder = raw/"episode0/camera/color"
    names = [p.name for p in sorted((folder/"overhead").glob("*.jpg"), key=lambda p:Decimal(p.stem))]
    assert len(names) == len(rows) and all((folder/"wrist"/name).exists() for name in names)
    stamps_match = all(abs(int(Decimal(Path(name).stem)*10**9)-r["sample_monotonic_ns"])<=500 for name,r in zip(names,rows))
    assert stamps_match
    @lru_cache(maxsize=64)
    def pair(i):
        assert i >= 0
        return np.stack([decode(folder/v/names[i]) for v in ("overhead","wrist")])

    width = np.full(len(subset), np.nan)
    xyz = np.full((len(subset),3), np.nan)
    fingerprint = sha256(rows_bytes)
    fingerprint.update(np.asarray(starts, dtype="<i8").tobytes())
    for offset in range(0, len(starts), 8):
        ix = np.array(starts[offset:offset+8])
        histories = np.stack([np.stack([pair(t) for t in range(i-7,i+1)]) for i in ix])
        fingerprint.update(histories.tobytes())
        local = ix-first
        previous = np.stack([state[j] if j == 0 else command[j-1] for j in local])
        p, _, opening = training.E.predict(model, "D", histories, state[local], previous)
        for j, i in enumerate(local):
            xyz[i:i+8] = p[j]
            width[i:i+8] = opening[j]
    timing = scorer.timing(width, command[:,6], valid, gaps, times, 3)
    close = timing["phases"]["close"]
    release = timing["phases"]["release"]
    assert close["expert_row"] is not None
    error = None
    hits = {str(t): None for t in (5,10,15)}
    if close["status"] == "timed":
        target = training.E.G.fk(command[close["expert_row"],:6].astype(float))[0]
        error = float(np.linalg.norm(xyz[close["predicted_row"]]-target))
        hits = {str(t): bool(error <= t and close["abs_within_eight"]) for t in (5,10,15)}
    elif close["status"] == "no_predicted_event":
        hits = dict.fromkeys(hits, False)
    release_hit = release.get("abs_within_eight")
    if release["status"] == "no_predicted_event":
        release_hit = False
    carry_ok = None if timing["early_carry_open"] is None else not timing["early_carry_open"]
    conditions = [hits["10"], release_hit, carry_ok]
    composite = False if False in conditions else (None if None in conditions else True)
    return dict(rank=candidate["reverse_rank"], group=candidate["group"], blocks=len(starts),
                pose_error_mm=None if error is None else round(error,4), hits=hits, timing=timing,
                composite=composite, input_sha256=fingerprint.hexdigest())


def main(project, run, old, new):
    audit_dir = project/"diagnostics/b1_train_audit_20261209/results"
    recordings = project/"agilex_data_tools/recordings"
    candidates = read(audit_dir/"train_candidates.json")
    audit = {r["episode"]: r for r in read(audit_dir/"episode_audit.json")}
    manifests = [read(p/"cache/selection.json") for p in (old,new)]
    reserve_ids = set(manifests[0]["reserve_ids"]) & set(manifests[1]["reserve_ids"])
    for split in manifests:
        used = {r["id"] for group in split["splits"].values() for r in group}
        assert not used.intersection(reserve_ids)
    cases = [c for c in candidates if c["id"] in reserve_ids]
    assert len(cases)==len(reserve_ids)==10
    # One already-scored official held-out episode cross-checks the raw recording reader.
    control, = [c for c in candidates if c["reverse_rank"] == 59]
    sys.path.insert(0,str(run/"code"))
    import b1eval as scorer
    import b1train as training
    training.initialize(run.parent/"i1_ode_v3_bc_20261207", run.parent/"i1_train50_ode_eef_abcd_20261208")
    selected = read(run/"evaluation/selection.json")
    weight = run/"D"/f"ema_{selected['epoch']:03d}.pt"
    assert scorer.digest(weight)==selected["weight"]
    model=training.load_ema(training.Dataset(run/"cache"),weight,read(run/"preflight.json"))
    cv2.setNumThreads(1)
    with torch.inference_mode():
        results=[evaluate_case(model,training,scorer,recordings/c["id"],audit[c["id"]],c) for c in [control,*cases]]
    return dict(weight=selected["weight"], epoch=selected["epoch"], positive_control=results[0], common_reserve=results[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project","run","old","new"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(main(args.project,args.run,args.old,args.new),ensure_ascii=False,allow_nan=False))
