"""Score a locked policy on complete recorded trajectories. This module never opens a robot device."""

import argparse
import numpy as np
import torch

import train5 as tr
from train5 import ROOT, OLD, T, geom, read
import b1eval as common

RULE = ["approach_mm", "endpoint_mm", "rotation_deg", "epoch"]


@torch.inference_mode()
def predict(model, images, q, prepared):
    device = model.state_center.device
    im = torch.as_tensor(np.ascontiguousarray(images), device=device)
    obs = torch.as_tensor(prepared, device=device, dtype=torch.float32)
    assert obs.shape == (len(q), model.input_width)
    anchor = torch.zeros((len(q), 6), device=device)
    history = torch.arange(8 * len(im), device=device).reshape(-1, 8)
    with T.precision(device):
        arm, logits = model(im.flatten(0, 1), history, obs, anchor)
        relative = (arm.float() * model.command_scale[:6]).cpu().numpy().astype(float)
    xyz, rotation = geom.compose(np.asarray(q, dtype=float)[:, None, :6], relative)
    scores = logits.float().cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(xyz).all() and np.isfinite(rotation).all()
    return xyz, rotation, scores.argmax(-1)


def round6(x):
    return round(float(x), 6)


def direction(ds):
    rows = [r for r in ds.markers if r["split"] == "train"]
    pt = lambda k: geom.fk(ds.state[[r[k] for r in rows], :6].astype(float))[0]
    v = (pt("release") - pt("close"))[:, :2]
    d = np.median(v / np.linalg.norm(v, axis=1, keepdims=True), axis=0)
    return d / np.linalg.norm(d), pt("close")[next(i for i, r in enumerate(rows) if r["rank"] == 87)]


def episode_scores(ds, cache, episode, model):
    ep = episode["ep"]
    m = ds.markers[episode["j"]]
    assert m["rank"] == ep["reverse_rank"]
    a, b = ep["start"], ep["stop"]
    idx = episode["bases"]
    target, orn = geom.fk(ds.command[idx + 7, :6].astype(float))
    current = geom.fk(ds.state[idx, :6].astype(float))[0]
    pred = []
    rot = []
    classes = []
    for ids in np.array_split(idx, (len(idx) + 15) // 16):
        images, q, _ = common.vectors(cache, episode, ids)
        xyz, r, jaw = predict(model, images, q, ds.inputs[ids])
        pred.append(xyz[:, -1])
        rot.append(r[:, -1])
        classes.append(jaw)
    xyz = np.concatenate(pred)
    delta = np.linalg.norm(xyz - target, axis=1)
    rotation = geom.rotation_deg(np.concatenate(rot), orn)
    labels = np.concatenate(classes)
    c, r = m["close"], m["release"]
    approach = idx + 7 <= c
    pulling = (idx >= c) & (idx + 7 <= r)
    start, end = geom.fk(ds.state[[c, r], :6].astype(float))[0]
    axis = (end - start) / np.linalg.norm(end - start)
    outward = (xyz - current) @ axis
    moving = pulling & (((target - current) @ axis) > 1.0)
    pull_axis, _ = direction(ds)
    expected = (target - current)[:, :2] @ pull_axis
    projected = (xyz - current)[:, :2] @ pull_axis
    initiation = (idx >= m["hold"]) & (idx < m["pull10"]) & (expected > 5)
    together = initiation & (projected > 5) & (labels[:, -1] == 2)
    allclosed = np.isin(labels, [1, 2]).all(1)
    block_hits = initiation & (projected > 5) & allclosed
    pred_jaw = np.full(b - a, -1, dtype=np.int64)
    next_free = a
    for base, block in zip(idx, labels):
        if base >= next_free:
            pred_jaw[base - a : base - a + 8] = block
            next_free = base + 8
    valid = ds.valid[a:b] & (pred_jaw >= 0)
    closed = np.isin(pred_jaw, [1, 2])
    gap = ds.gap[a:b]

    def first(flag, lo):
        intervals = common.spans(flag & valid & (np.arange(b - a) >= lo), gap, 3)
        return intervals[0][0] if intervals else None

    pc = first(closed, 0)
    pr = first(~closed, pc + 3) if pc is not None else None

    def event(actual, estimated):
        ref = actual - a
        covered = bool(valid[ref : ref + 3].all() and not gap[ref : ref + 2].any())
        offset = estimated - ref if estimated is not None else None
        return dict(
            covered=covered, offset=offset, hit=bool(covered and offset is not None and abs(offset) <= 8)
        )

    contact = (np.arange(a, b) >= m["pull10"]) & (np.arange(a, b) <= m["pull50"]) & valid
    assert contact.any()
    confusion = np.bincount(4 * ds.jaw[a:b][valid] + pred_jaw[valid], minlength=16).reshape(4, 4)
    adjacent = valid[1:] & valid[:-1] & ~gap[:-1]
    early = (np.arange(a, b) < c - 15) & valid
    return dict(
        rank=m["rank"],
        initiation=[int(together.sum()), int(initiation.sum())],
        closed_pull=[int(block_hits.sum()), int(initiation.sum())],
        first_initiation=bool(together[initiation][0]) if initiation.any() else None,
        approach_mm=round6(delta[approach].mean()),
        endpoint_mm=round6(delta.mean()),
        rotation_deg=round6(rotation.mean()),
        pull_mm=round6(delta[pulling].mean()),
        pull_direction=[int(np.sum(moving & (outward > 1.0))), int(moving.sum())],
        close=event(c, pc),
        release=event(r, pr),
        early=bool(np.any(closed & early)),
        hold_all=bool(closed[contact].all()),
        hold_coverage=[int(contact.sum()), m["pull50"] - m["pull10"] + 1],
        switches=int(np.sum(adjacent & (closed[1:] != closed[:-1]))),
        confusion=confusion.tolist(),
    )


def aggregate(rows):
    summary = {k: round6(np.median([row[k] for row in rows])) for k in RULE[:3] + ["pull_mm", "switches"]}
    for k in ("close", "release"):
        summary[k] = [sum(r[k]["hit"] for r in rows), sum(r[k]["covered"] for r in rows)]
    summary.update(
        n=len(rows),
        initiation=np.sum([r["initiation"] for r in rows], axis=0).tolist(),
        closed_pull=np.sum([r["closed_pull"] for r in rows], axis=0).tolist(),
        first_initiation=[
            sum(r["first_initiation"] is True for r in rows),
            sum(r["first_initiation"] is not None for r in rows),
        ],
        early=sum(r["early"] for r in rows),
        hold=sum(r["hold_all"] for r in rows),
        pull_direction=np.sum([r["pull_direction"] for r in rows], axis=0).tolist(),
        confusion=np.sum([r["confusion"] for r in rows], axis=0).tolist(),
    )
    return summary


def evaluate(group, action):
    ds = tr.Dataset(group)
    cache = common.Cache(OLD / "cache")
    run = ROOT / "variants" / group
    out = run / "evaluation"
    out.mkdir(exist_ok=True)
    pre = read(run / "preflight.json")
    assert pre["protocol"] == tr.protocol(ds)

    def score(epoch, split):
        weight = run / "weights" / f"ema_{epoch:03d}.pt"
        signature = T.file_hash(weight)
        assert signature == status["sha"][weight.name]
        filename = out / f"{split}_{epoch:03d}.json"
        if filename.exists():
            old = read(filename)
            assert old["weight"] == signature and old["evaluator"] == T.file_hash(__file_path)
            return old
        model = tr.load_ema(ds, weight, pre)
        episodes = [episode_scores(ds, cache, e, model) for e in cache.episodes(split)]
        result = dict(
            group=group,
            epoch=epoch,
            weight=signature,
            evaluator=T.file_hash(__file_path),
            split=split,
            summary=aggregate(episodes),
            episodes=episodes,
        )
        T.json_write(filename, result)
        return result

    if action == "eval_smoke":
        model = tr.load_ema(ds, run / "smoke/smoke_ema.pt", pre)
        sample = episode_scores(ds, cache, cache.episodes("val")[0], model)
        T.json_write(
            run / "smoke/eval_pass.json",
            dict(group=group, passed=True, evaluator=T.file_hash(__file_path), sample=sample),
        )
        return
    status = read(run / "weights/status.json")
    assert status["stage"] == "complete" and status["steps"] == 16050
    if action == "select":
        scores = []
        for epoch in range(5, 51, 5):
            v = score(epoch, "val")
            scores.append(dict(epoch=epoch, weight=v["weight"], **v["summary"]))
        best = min(scores, key=lambda v: tuple(v[k] for k in RULE))
        T.json_write(out / "validation_scores.json", scores)
        T.json_write(
            out / "selection.json",
            dict(
                group=group,
                rule=RULE,
                epoch=best["epoch"],
                weight=best["weight"],
                evaluator=T.file_hash(__file_path),
            ),
        )
    elif action == "test":
        locked = read(ROOT / "locked.json")[group]
        assert locked == read(out / "selection.json")
        result = score(locked["epoch"], "test")
        assert result["weight"] == locked["weight"]
        T.json_write(out / "test_results.json", result)


if __name__ == "__main__":
    from pathlib import Path

    __file_path = Path(__file__)
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=tr.MODES)
    parser.add_argument("action", choices=("eval_smoke", "select", "test"))
    args = parser.parse_args()
    evaluate(args.group, args.action)
