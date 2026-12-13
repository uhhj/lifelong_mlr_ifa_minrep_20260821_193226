"""Read-only B3 transition diagnostics. Run with the private phase4 result directory as argument."""

import sys
import json
from pathlib import Path
import numpy as np
import cv2
import torch

base = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(base / "code"))
import phase_train as tr
import field_replay as fr
from phase_train import geom, read, T, OLD, ROOT

cv2.setNumThreads(1)
torch.set_num_threads(1)
ds = tr.Dataset("E")
axis, point = fr.direction(ds)
marks = ds.markers
cache = OLD / "cache"
images = np.load(cache / "images.npy", mmap_mode="r")
stamps = np.load(cache / "stamps_ns.npy", mmap_mode="r")
audit = read(base / "final_audit.json")


def fk(q):
    return geom.fk(np.asarray(q, float)[..., :6])[0]


def project(x):
    return x[..., :2] @ axis


def nums(x):
    return np.asarray(x).astype(float).round(5).tolist()


X = fk(ds.state)
Y = fk(ds.command)


def demo_info(m):
    c, h, k, t = [m[b] for b in ("close", "hold", "pull10", "pull50")]
    ids = ds.starts[m["split"]]
    ids = np.sort(ids[(ids >= c - 8) & (ids <= t)])
    assert not np.any([ds.gap[i - 7 : i].any() for i in ids])
    moved = project(X[ids] - X[c])
    target = project(Y[ids + 7] - X[ids])
    recent = project(X[ids] - X[ids - 7])
    r = dict(
        rank=m["rank"],
        split=m["split"],
        hold=h - c,
        p10=k - c,
        p50=t - c,
        timing=nums((stamps[[h, k, t]] - stamps[c]) * 1e-9),
        widths=nums(ds.state[[c, h, k, t], 6]),
        rel=nums(ids - c),
        mm=nums(moved),
        prev7=nums(recent),
        expert=nums(target),
        w=nums(ds.state[ids, 6]),
        sec=nums((stamps[ids] - stamps[c]) * 1e-9),
    )
    return r, ids


demos = [demo_info(m) for m in marks]


def field_info(tag):
    p, start, sent, blocks, anchors, (block, step) = fr.load_archive(tag)
    records = {r["stamp"]: r for r in fr.rows(p.with_suffix("") / "inputs.jsonl")}
    obs = [records[s["stamp"]] for s in sent]
    q = np.array([r["q"] for r in obs])
    z = fk(q)
    tx = np.array([s["mono_ns"] - start["mono_ns"] for s in sent]) * 1e-9
    actual = fk([r["measured_at_send"] for r in sent])
    j = int(np.argmin(np.linalg.norm(actual - point, axis=1)))
    use = anchors[anchors >= j]
    assert len(use) > 0
    assert np.allclose(q[anchors], np.stack([v[1] for v in blocks]))
    assert (
        np.max(
            np.abs(
                q[anchors] - np.stack([r["plan"]["anchor"] for i, r in enumerate(obs) if i in anchors])
            )
        )
        < 1e-4
    )
    continuous = []
    frames = {}
    for i in range(j, len(sent)):
        w = obs[i]["window"]
        assert len(w) == 8 and w[-1]["stamp"] == obs[i]["stamp"]
        assert all(
            0 < b["stamp"] - a["stamp"] <= 50000000
            and all(
                b["cameras"][cam]["sequence"] == a["cameras"][cam]["sequence"] + 1
                for cam in ("wrist", "external")
            )
            for a, b in zip(w, w[1:])
        )
        for f in w:
            if f["stamp"] not in frames:
                im = cv2.cvtColor(
                    cv2.imread(str(p.with_suffix("") / f["images"]["model"])), cv2.COLOR_BGR2RGB
                )
                frames[f["stamp"]] = np.stack(np.split(im, 2, axis=1)).transpose(0, 3, 1, 2)
        continuous.append(np.stack([frames[f["stamp"]] for f in w]))
    continuous = np.stack(continuous)
    for i in use:
        assert np.array_equal(continuous[i - j], blocks[block[i]][0])
    delta7 = []
    for i in use:
        old = records.get(obs[i]["window"][0]["stamp"])
        delta7.append(round(float(project(z[i] - fk(np.array(old["q"])[None])[0])), 4) if old else None)
    ref = fk(np.array([ds.state[m["close"]] for m in marks if m["split"] == "train"]))
    dist = np.linalg.norm(z[j:, None] - ref[None], axis=-1).min(axis=1)
    out = dict(
        tag=tag,
        nearest=j,
        seconds=nums(tx[[j, -1]]),
        anchors=nums(use - j),
        widths=nums(q[j:, 6]),
        move=nums(project(z[j:] - z[j])),
        prev7=delta7,
        near_train=nums(dist),
        source_sha256=T.file_hash(p),
    )
    return out, continuous, q[j:], use - j, anchors, block, step, blocks


fields = [field_info(s["window"]) for s in audit["field"]["C10"]]


def net_for(g, epoch=None):
    d = ROOT / "variants" / g
    if epoch is None:
        epoch = audit["selection"][g]["epoch"]
    w = d / "weights" / f"ema_{epoch:03d}.pt"
    assert T.file_hash(w) == read(d / "weights/status.json")["sha"][w.name]
    return tr.load_ema(tr.Dataset(g), w, read(d / "preflight.json"))


@torch.inference_mode()
def predict(net, views, q, size=12, features=False):
    dx, jaw, feat = [], [], []

    def capture(model, args):
        feat.append(args[0].detach().clone())

    if features:
        hook = net.condition.register_forward_pre_hook(capture)
    for i in range(0, len(q), size):
        part = q[i : i + size]
        xyz, _, cl = fr.predict(net, views[i : i + size], part)
        dx.append(project(xyz - fk(part)[:, None]))
        jaw.append(cl)
    if features:
        hook.remove()
    return np.concatenate(dx), np.concatenate(jaw), torch.cat(feat) if features else None


def success_views(ids):
    return images[ids[:, None] + np.arange(-7, 1)]


def onset_indices(split):
    ids = []
    for r, idx in demos:
        if r["split"] != split:
            continue
        rel = np.array(r["rel"])
        good = (rel >= r["hold"]) & (rel < r["p10"]) & (np.array(r["expert"]) > 5)
        if good.any():
            ids.append(idx[good][0])
    return np.array(ids)


def field_scores(net, g):
    results = []
    for (r, views, q, ix, anchors, block, step, blocks), ref in zip(fields, audit["field"][g]):
        dx, jaw, _ = predict(net, views, q)
        exact, cl, _ = predict(net, views[ix], q[ix], size=1)
        tail = exact[:, -1]
        assert len(tail) == ref["after_blocks"] and abs(np.median(tail) - ref["median_after_mm"]) < 0.001
        assert abs(tail.max() - ref["max_after_mm"]) < 0.001
        assert (tail > 0).sum() == ref["after_positive"]
        start = int(r["nearest"])
        used = np.arange(start, len(block))
        kept = np.isin(anchors[block[used]] - start, ix)
        ids = used[kept]
        b = np.searchsorted(ix, anchors[block[ids]] - start)
        subset = exact[b, step[ids]]
        gap = float(abs(dx[ix] - exact).max())
        dx[ix] = exact
        jaw[ix] = cl
        obs = q[ix].copy()
        obs[:, 6] = 14.5
        small, closed, _ = predict(net, views[ix], obs, size=1)
        obs[:, 6] = 20.0
        mid, _, _ = predict(net, views[ix], obs, size=1)
        last = np.repeat(views[ix, -1:], 8, axis=1)
        still, _, _ = predict(net, last, q[ix], size=1)
        results.append(
            dict(
                tag=r["tag"],
                delta=nums(dx[:, -1]),
                first=nums(dx[:, 0]),
                peak=nums(dx.max(1)),
                at_anchor=nums(exact),
                intent=nums(cl),
                small=nums(small[:, -1]),
                mid=nums(mid[:, -1]),
                still=nums(still[:, -1]),
                small_intent=nums(closed),
                batch_error=gap,
                used=len(subset),
                used_positive=int((subset > 0).sum()),
                used_over5=int((subset > 5).sum()),
            )
        )
    return results


def demo_scores(net, split):
    out = []
    for r, ids in demos:
        if r["split"] != split:
            continue
        views = success_views(ids)
        q = ds.state[ids].copy()
        dx, cl, _ = predict(net, views, q)
        q[:, 6] = 45
        wide, _, _ = predict(net, views, q)
        out.append(
            dict(
                rank=r["rank"],
                delta=nums(dx[:, -1]),
                wide=nums(wide[:, -1]),
                first=nums(dx[:, 0]),
                intent=nums(cl[:, -1]),
            )
        )
    return out


@torch.inference_mode()
def cross_predictions(net, field, donor):
    vf, qf = field
    vd, qd = donor
    p, _, a = predict(net, vf, qf, size=1, features=True)
    target, _, b = predict(net, vd, qd, size=1, features=True)
    device = net.state_center.device
    rows, cols = np.indices((len(qf), len(qd))).reshape(2, -1)

    # Decode against each original field anchor, even when changing joint inputs.
    def mixed(mask):
        f0, f1 = a[rows].chunk(2, dim=1)
        s0, s1 = b[cols].chunk(2, dim=1)
        both = torch.cat((s0 if mask & 1 else f0, s1 if mask & 2 else f1), 1)
        inp = qf[rows].copy()
        if mask & 4:
            inp[:, :6] = qd[cols, :6]
        if mask & 8:
            inp[:, 6] = qd[cols, 6]
        obs = net.state_normalized(torch.as_tensor(inp, dtype=torch.float32, device=device))
        with T.precision(device):
            cond = net.condition(both)
            arm = net.integrate(torch.zeros_like(obs[:, :6]).contiguous(), obs, cond)
            delta = (arm.float() * net.command_scale[:6]).cpu().numpy().astype(float)
        xyz = geom.compose(qf[rows, None, :6].astype(float), delta)[0]
        return project(xyz[:, -1] - fk(qf[rows]))

    raw = mixed(0)
    results = {}
    for m in range(16):
        vals = mixed(m) if m else raw
        labels = (
            "+".join(name for b, name in enumerate(["top", "wrist", "joints", "width"]) if m & (1 << b))
            or "base"
        )
        results[labels] = dict(
            n=len(vals),
            pos=int(np.sum(vals > 0)),
            strong=int(np.sum(vals > 5)),
            change=nums(np.median(vals - raw)),
            median=nums(np.median(vals)),
            peak=nums(vals.max()),
            per_session=[
                int(np.sum(vals[(rows >= lo) & (rows < hi)] > 5)) for lo, hi in zip(bounds, bounds[1:])
            ],
        )
    return dict(
        donor=nums(target[:, -1]),
        max_reconstruction_error=nums(abs(raw - p[rows, -1]).max()),
        conditions=results,
    )


def eval_checkpoints(groups):
    vf = np.concatenate([v[ix] for _, v, q, ix, *_ in fields])
    qf = np.concatenate([q[ix] for _, v, q, ix, *_ in fields])
    index = onset_indices("val")
    assert len(index) == 8
    views = np.concatenate([vf, success_views(index)])
    states = np.concatenate([qf, ds.state[index]])
    out = {}
    for g in groups:
        out[g] = []
        d = ROOT / "variants" / g
        dataset = tr.Dataset(g)
        pre = read(d / "preflight.json")
        for ep in range(5, 51, 5):
            w = d / "weights" / f"ema_{ep:03d}.pt"
            assert T.file_hash(w) == read(d / "weights/status.json")["sha"][w.name]
            net = tr.load_ema(dataset, w, pre)
            dx, cl, _ = predict(net, views, states)
            v = dx[: len(vf), -1]
            if np.any(v > 4.8):
                exact, _, _ = predict(net, vf[v > 4.8], qf[v > 4.8], size=1)
                v[v > 4.8] = exact[:, -1]
            out[g].append(
                dict(
                    epoch=ep,
                    field=nums(v),
                    val=nums(dx[len(vf) :, -1]),
                    hold=int((cl[: len(vf), -1] == 2).sum()),
                )
            )
            del net
    return out


def late():
    out = {}
    for g, e in [("F", 10), ("F", 35), ("F", 50), ("G", 50)]:
        net = net_for(g, e)
        row = []
        for data, view, q, ix, *_ in fields:
            x, z = view[ix], q[ix]
            changes = {}
            for mode in ("actual", "first_joints", "first_wrist", "first_width"):
                frames = x.copy()
                obs = z.copy()
                if mode == "first_joints":
                    obs[:, :6] = z[0, :6]
                if mode == "first_wrist":
                    frames[:, :, 1] = x[0, :, 1]
                if mode == "first_width":
                    obs[:, 6] = z[0, 6]
                if mode == "actual":
                    dx, jaw, _ = predict(net, frames, obs, 1)
                    changes.update(
                        first=nums(dx[:, 0]),
                        counts=nums((jaw == 2).sum(1)),
                        closed=nums(np.isin(jaw, [1, 2]).sum(1)),
                    )
                    changes[mode] = nums(dx[:, -1])
                else:
                    changes[mode] = nums(changed_state(net, frames, obs, z))
            row.append(dict(tag=data["tag"], **changes))
        out[g + str(e)] = row
        del net
    return out


@torch.inference_mode()
def changed_state(net, v, q, decode):
    device = net.state_center.device
    state = torch.as_tensor(q, dtype=torch.float32, device=device)
    view = torch.as_tensor(np.ascontiguousarray(v), device=device)
    history = torch.arange(8 * len(q), device=device).reshape(-1, 8)
    with T.precision(device):
        arm, _ = net(
            view.flatten(0, 1),
            history,
            net.state_normalized(state),
            torch.zeros_like(state[:, :6]).contiguous(),
        )
        delta = (arm.float() * net.command_scale[:6]).cpu().numpy().astype(float)
    xyz = geom.compose(decode[:, None, :6].astype(float), delta)[0]
    return project(xyz[:, -1] - fk(decode))


def match():
    onset = onset_indices("train")
    ids = []
    for r, idx in demos:
        if r["split"] != "train":
            continue
        d = np.array(r["rel"])
        ids.extend(idx[(d >= r["hold"]) & (d < r["p10"]) & (np.array(r["expert"]) > 5)])
    ids = np.array(ids)
    pts, R = geom.fk(ds.state[ids, :6].astype(float))

    def distance(q):
        xyz, rot = geom.fk(q[:, :6].astype(float))
        pos = np.linalg.norm(xyz[:, None] - pts, axis=-1)
        angle = np.degrees(np.arccos(np.clip((np.einsum("ijk,ajk->ia", rot, R) - 1) / 2, -1, 1)))
        best = np.argmin(pos, axis=1)
        return dict(
            min_pos=nums(pos.min(1)),
            angle_at_min=nums(angle[np.arange(len(q)), best]),
            min_angle=nums(angle.min(1)),
            joint_rms=nums(
                np.sqrt(((np.degrees(q[:, None, :6] - ds.state[ids, :6])) ** 2).mean(-1)).min(1)
            ),
            paired=nums(np.any((pos < 10) & (angle < 5), 1).astype(int)),
        )

    return dict(
        train=len(ids),
        field=[distance(q[ix]) for _, v, q, ix, *_ in fields],
        test=distance(ds.state[onset_indices("test")]),
        val=distance(ds.state[onset_indices("val")]),
    )


def check_jaws(groups):
    vf = np.concatenate([v[ix] for _, v, q, ix, *_ in fields])
    qf = np.concatenate([q[ix] for _, v, q, ix, *_ in fields])
    index = onset_indices("val")
    assert len(index) == 8
    views = np.concatenate([vf, success_views(index)])
    states = np.concatenate([qf, ds.state[index]])
    out = {}
    for g in groups:
        out[g] = []
        d = ROOT / "variants" / g
        dataset = tr.Dataset(g)
        pre = read(d / "preflight.json")
        for ep in strong_epochs[g]:
            w = d / "weights" / f"ema_{ep:03d}.pt"
            assert T.file_hash(w) == read(d / "weights/status.json")["sha"][w.name]
            net = tr.load_ema(dataset, w, pre)
            where = np.array(strong_epochs[g][ep])
            dx, cl, _ = predict(net, vf[where], qf[where], size=1)
            out[g].append(dict(epoch=ep, ix=where.tolist(), d=nums(dx[:, -1]), jaw=cl.tolist()))
            del net
    return out


# Output only diagnostic summaries to disk in a private working folder.
# Run modes separately to limit peak memory. See the report for invocation order.
mode = sys.argv[2]
if mode == "transition1":
    out = dict(
        demos=[r for r, _ in demos],
        field=[r[0] for r in fields],
        groups={},
        eligible={s: len(onset_indices(s)) for s in ("train", "val", "test")},
    )
    for g in "EFGH":
        net = net_for(g)
        out["groups"][g] = dict(
            test=demo_scores(net, "test"), val=demo_scores(net, "val"), real=field_scores(net, g)
        )
        del net
    print(json.dumps(out, allow_nan=False))
elif mode == "swaps1":
    bounds = np.cumsum([0] + [len(row[3]) for row in fields])
    field_inputs = (
        np.concatenate([v[ix] for _, v, q, ix, *_ in fields]),
        np.concatenate([q[ix] for _, v, q, ix, *_ in fields]),
    )
    early = onset_indices("test")
    later = np.array([m["pull10"] for m in marks if m["split"] == "test"])
    assert all(not ds.gap[i - 7 : i].any() for i in later)
    out = dict(group={}, donors={})
    for name, ids in [("pre10", early), ("at10", later)]:
        out["donors"][name] = [
            dict(
                rank=m["rank"],
                rel=int(i - m["close"]),
                mm=nums(project(X[i] - X[m["close"]])),
                w=nums(ds.state[i, 6]),
                recent=nums(project(X[i] - X[i - 7])),
            )
            for i in ids
            for m in marks
            if m["start"] <= i < m["stop"]
        ]
    for g in "EFGH":
        net = net_for(g)
        out["group"][g] = {}
        for name, ids in [("pre10", early), ("at10", later)]:
            out["group"][g][name] = cross_predictions(
                net, field_inputs, (success_views(ids), ds.state[ids])
            )
        del net
    print(json.dumps(out, allow_nan=False))
elif mode in ("epoch_ef", "epoch_gh"):
    print(json.dumps(eval_checkpoints(mode[-2:].upper())))
elif mode == "context1":
    print(json.dumps(dict(matches=match(), late=late())))
elif mode == "jaw_check":
    scores = {**read(Path("epoch_ef.out")), **read(Path("epoch_gh.out"))}
    strong_epochs = {
        g: {
            r["epoch"]: [i for i, x in enumerate(r["field"]) if x > 5]
            for r in rows
            if max(r["field"]) > 5
        }
        for g, rows in scores.items()
    }
    print(json.dumps(check_jaws("EFGH")))
else:
    raise ValueError(mode)
