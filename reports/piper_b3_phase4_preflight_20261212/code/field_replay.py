"""Use the same recorded B3 field inputs for locked E-H policies and the C10 reference."""

import json
import sys
import cv2
import numpy as np
import torch

import phase_train as tr
from phase_train import ROOT, T, geom, read
import runpy

predict = runpy.run_path(str(ROOT / "code/evaluate.py"))["predict"]

work = ROOT.parents[1] / "agilex_data_tools"
station = work / "piper_test_console_pika_b1_full_v1"
sys.path.insert(0, str(station))
from b3_drawer_policy import local_actions, load
from catalog import catalog


def rows(file):
    return [json.loads(s) for s in file.read_bytes().splitlines() if s.strip()]


def direction(ds):
    markers = [r for r in ds.markers if r["split"] == "train"]
    c = np.array([r["close"] for r in markers])
    r = np.array([r["release"] for r in markers])
    x = geom.fk(ds.state[c, :6].astype(float))[0]
    y = geom.fk(ds.state[r, :6].astype(float))[0]
    xy = (y - x)[:, :2]
    u = np.median(xy / np.linalg.norm(xy, axis=1, keepdims=True), axis=0)
    return u / np.linalg.norm(u), x[next(i for i, m in enumerate(markers) if m["rank"] == 87)]


@torch.inference_mode()
def reference(model, images, q):
    raw = local_actions(model, images, np.asarray(q, dtype=np.float32), use_state=True)
    xyz, _ = geom.compose(np.asarray(q, dtype=float)[:, None, :6], raw[:, :, :6])
    return xyz, raw[:, :, 6]


def load_archive(stamp):
    (path,) = (work / "policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
    ev = rows(path)
    s = next(r for r in ev if r["event"] == "start")
    sent = [r for r in ev if r.get("sent") and r.get("mode") == "execute"]
    input_map = {r["stamp"]: r for r in rows(path.with_suffix("") / "inputs.jsonl")}
    anchors = []
    blocks = []
    keys = []
    last = None
    for i, r in enumerate(sent):
        plan = input_map[r["stamp"]]["plan"]
        key = plan["chunk_stamp"]
        if key != last:
            frames = []
            window = input_map[key]["window"]
            assert len(window) == 8 and all(
                0 < b["stamp"] - a["stamp"] <= 50000000
                and all(
                    b["cameras"][cam]["sequence"] == a["cameras"][cam]["sequence"] + 1
                    for cam in ("external", "wrist")
                )
                for a, b in zip(window, window[1:])
            )
            for z in window:
                im = cv2.cvtColor(
                    cv2.imread(str(path.with_suffix("") / z["images"]["model"])), cv2.COLOR_BGR2RGB
                )
                frames.append(np.stack(np.split(im, 2, axis=1)).transpose(0, 3, 1, 2))
            anchors.append(i)
            blocks.append((np.stack(frames), input_map[key]["q"]))
            last = key
        keys.append((len(blocks) - 1, plan["offset"]))
    return path, s, sent, blocks, np.array(anchors), np.array(keys).T


def assess(model, group, archive, axis, point):
    path, start, sent, blocks, anchors, (block, step) = archive
    xyz = []
    jaw = []
    # Batch size one reproduces the deployed numeric path at each original replan.
    for view, q in blocks:
        images = view[None]
        state = np.array(q)[None]
        if group == "C10":
            x, w = reference(model, images, state)
            jaw.append(w[0])
        else:
            x, _, w = predict(model, images, state)
            jaw.append(w[0])
        xyz.append(x[0])
    xyz = np.array(xyz)
    q = np.array([p[1] for p in blocks])
    dx = (xyz[:, -1, :2] - geom.fk(q[:, :6].astype(float))[0][:, :2]) @ axis
    measured = np.array([r["measured_at_send"] for r in sent])
    actual = geom.fk(measured[:, :6])[0]
    nearest = int(np.argmin(np.linalg.norm(actual - point, axis=1)))
    t = np.array([(r["mono_ns"] - start["mono_ns"]) * 1e-9 for r in sent])
    selected = np.array(jaw)[block, step]
    closed = (
        (selected < 50) & (selected < measured[:, 6]) if group == "C10" else np.isin(selected, [1, 2])
    )
    c = np.flatnonzero(closed)
    after = dx[anchors >= nearest]
    assert len(after)
    result = dict(
        window=path.name[9:15],
        source_sha256=T.file_hash(path),
        commands=len(sent),
        nearest_s=round(t[nearest], 4),
        early_half_second=bool(np.any(closed[t < t[nearest] - 0.5])),
        first_close_s=round(t[c[0]], 4) if len(c) else None,
        changes=int(np.count_nonzero(np.diff(closed))),
        closed_at_nearest=bool(closed[nearest]),
        fraction_closed_after=round(float(closed[nearest:].mean()), 5),
        after_blocks=len(after),
        after_positive=int((after > 0).sum()),
        after_over5=int((after > 5).sum()),
        sustained=bool(np.any((after[:-1] > 5) & (after[1:] > 5))),
        median_after_mm=round(float(np.median(after)), 4),
        max_after_mm=round(float(after.max()), 4),
    )
    if group == "C10":
        pred = geom.fk(np.array([r["p"][:6] for r in sent], float))[0]
        assert np.max(np.linalg.norm(xyz[block, step] - pred, axis=1)) < 0.001
        assert np.max(np.abs(np.array([r["p"][6] for r in sent]) - selected)) < 0.001
        result["simple_50_changes"] = int(np.count_nonzero(np.diff(selected < 50)))
    return result


def main(smoke):
    cv2.setNumThreads(1)
    ds = tr.Dataset("E")
    axis, point = direction(ds)
    keys = ["214114"] if smoke else ["185124", "185250", "185443", "213027", "214114"]
    archives = [load_archive(stamp) for stamp in keys]
    out = {}
    for group in ["C10", "E"] if smoke else ["C10", "E", "F", "G", "H"]:
        if group == "C10":
            profile = catalog()["B3-Drawer-C10-20261210"]
            assert profile["sha256"].startswith("0513047b5037")
            model = load(profile, torch.device("cuda"), work)[0]
        else:
            run = ROOT / "variants" / group
            ds = tr.Dataset(group)
            if smoke:
                path = run / "smoke/smoke_ema.pt"
            else:
                choice = read(ROOT / "locked.json")[group]
                path = run / "weights" / f"ema_{choice['epoch']:03d}.pt"
                assert T.file_hash(path) == choice["weight"]
            model = tr.load_ema(ds, path, read(run / "preflight.json"))
        out[group] = [assess(model, group, record, axis, point) for record in archives]
        del model
    T.json_write(ROOT / ("field_smoke.json" if smoke else "field_replay.json"), out)


if __name__ == "__main__":
    main("--smoke" in sys.argv)
