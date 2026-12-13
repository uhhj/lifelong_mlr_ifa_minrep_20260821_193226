"""Check whether evaluating every available window changes the locked results."""

import sys
from pathlib import Path
import numpy as np
import torch, cv2

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "code"))
from replay5 import rows, work, direction, normalize, predict, consecutive
from train5 import MODES, T, geom, read, Dataset, load_ema


def history(stamp, point):
    (path,) = (work / "policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
    ev = rows(path)
    s = next(r for r in ev if r["event"] == "start")
    sent = [r for r in ev if r.get("sent") and r.get("mode") == "execute"]
    input_map = {r["stamp"]: r for r in rows(path.with_suffix("") / "inputs.jsonl")}
    times = np.array(sorted(t for t, v in input_map.items() if v.get("q") is not None))

    def state_at(t, key):
        if t in input_map and input_map[t].get("q") is not None:
            return np.array(input_map[t]["q"], float), 0
        j = int(np.searchsorted(times, t))
        assert 0 < j < len(times)
        lo, hi = times[j - 1], times[j]
        assert lo < t < hi <= key
        a, b = [np.asarray(input_map[k]["q"], float) for k in (lo, hi)]
        return a + (b - a) * ((t - lo) / (hi - lo)), int(hi - lo)

    actual = geom.fk(np.array([r["measured_at_send"][:6] for r in sent], float))[0]
    nearest = int(np.argmin(np.linalg.norm(actual - point, axis=1)))
    anchors = []
    blocks = []
    last = None
    for i, r in enumerate(sent):
        plan = input_map[r["stamp"]]["plan"]
        key = plan["chunk_stamp"]
        if key != last:
            anchors.append(i)
        last = key
        if i >= nearest:
            key = r["stamp"]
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
            assert window[-1]["stamp"] == key
            q, gaps = zip(*(state_at(z["stamp"], key) for z in window))
            assert not gaps[-1]
            blocks.append((np.stack(frames), np.stack(q), list(gaps)))
    return nearest, np.asarray(anchors), blocks, T.file_hash(path)


def evaluate(ds, net, archive, ref, axis):
    start, old, blocks, sig = archive
    assert sig == ref["source_sha256"]
    ix = old[old >= start] - start
    single = set(ix.tolist())
    states = np.stack([b[1] for b in blocks])
    exact = np.array([not any(b[2]) for b in blocks])
    x = normalize(
        states,
        MODES[ds.group],
        ds.metadata["state_center"],
        ds.metadata["state_scale"],
        ds.motion["delta_scale"],
        geom,
    )
    anchors = states[:, -1, :]
    origin = geom.fk(anchors[:, :6])[0]

    def infer(ids):
        xyz, _, jaw = predict(net, np.stack([blocks[i][0] for i in ids]), anchors[ids], x[ids])
        return (xyz[:, :, :2] - origin[ids, None, :2]) @ axis, jaw

    dx = np.zeros((len(states), 8), float)
    cl = np.zeros(dx.shape, int)
    for offset in range(0, len(states), 12):
        ids = np.arange(offset, min(offset + 12, len(states)))
        dx[ids], cl[ids] = infer(ids)
    err = []
    for i in sorted(single | set(np.flatnonzero(dx[:, -1] > 4.8).tolist())):
        a, j = infer(np.array([i]))
        err.append(float(np.max(abs(dx[i] - a[0]))))
        dx[i] = a[0]
        cl[i] = j[0]
    for i, r in zip(ix, ref["detail"]):
        assert abs(dx[i, -1] - r["mm"]) < 0.01
        assert "".join("OCHR"[k] for k in cl[i]) == r["intent"]
    joint = (dx[:, -1] > 5) & np.isin(cl, [1, 2]).all(1)
    return dict(
        window=ref["window"],
        n=len(dx),
        exact=int(exact.sum()),
        error=max(err),
        over5=int(sum(dx[:, -1] > 5)),
        positive=int(sum(dx[:, -1] > 0)),
        peak=float(max(dx[:, -1])),
        joint=int(joint.sum()),
        joint_pairs=consecutive(joint),
        exact_joint=int((joint & exact).sum()),
        joint_stride8=int((joint[8:] & joint[:-8]).sum()),
    )


torch.set_num_threads(1)
cv2.setNumThreads(1)
audit = read(root / "final_audit.json")
axis, point = direction(Dataset("I"))
data = [history(row["window"], point) for row in audit["field"]["I"]]
out = {}
for g in MODES:
    cfg = audit["selection"][g]
    d = root / "variants" / g
    ds = Dataset(g)
    path = d / "weights" / f"ema_{cfg['epoch']:03d}.pt"
    assert T.file_hash(path) == cfg["weight"]
    net = load_ema(ds, path, read(d / "preflight.json"))
    out[g] = [evaluate(ds, net, item, r, axis) for item, r in zip(data, audit["field"][g])]
    assert sum(r["n"] for r in out[g]) == 340
    del net
T.json_write(root / "postcheck/dense.json", out)
