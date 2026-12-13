"""Locked open-loop replay of five B3 failures. Never writes to a hardware interface."""

import json, sys, hashlib
import numpy as np
import torch, cv2
from train5 import ROOT, REF, T, geom, read, Dataset, load_ema
from motion import normalize, MODES
from score5 import predict, direction

work = ROOT.parents[1] / "agilex_data_tools"


def rows(path):
    return [json.loads(b) for b in path.read_bytes().splitlines() if b.strip()]


def load_archive(stamp):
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
            assert window[-1]["stamp"] == key
            q, gaps = zip(*(state_at(z["stamp"], key) for z in window))
            assert not gaps[-1]
            blocks.append((np.stack(frames), np.stack(q), list(gaps)))
            last = key
        keys.append((len(blocks) - 1, plan["offset"]))
    return path, s, sent, blocks, np.array(anchors), np.array(keys).T


def consecutive(x):
    return int(np.sum(x[:-1] & x[1:]))


def score(ds, model, arc, axis, point, ref):
    path, start, sent, blocks, anchors, (block, step) = arc
    actual = geom.fk(np.array([r["measured_at_send"][:6] for r in sent], float))[0]
    nearest = int(np.argmin(np.linalg.norm(actual - point, axis=1)))
    t = np.array([r["mono_ns"] - start["mono_ns"] for r in sent]) * 1e-9
    snap = T.file_hash(path)
    assert snap == ref["source_sha256"] and len(sent) == ref["commands"]
    assert round(t[nearest], 4) == ref["nearest_s"]
    d = []
    cls = []
    missing = []
    h = hashlib.sha256()
    for view, state, spans in blocks:
        h.update(view.tobytes())
        h.update(state.astype("<f8").tobytes())
        missing.append(sum(t > 0 for t in spans))
        x = normalize(
            state[None],
            MODES[ds.group],
            ds.metadata["state_center"],
            ds.metadata["state_scale"],
            ds.motion["delta_scale"],
            geom,
        )
        anchor = state[-1:, :6]
        xyz, _, jaw = predict(model, view[None], state[-1:], x)
        d.append((xyz[0, :, :2] - geom.fk(anchor)[0][0, :2]) @ axis)
        cls.append(jaw[0])
    dx = np.array(d)
    j = np.array(cls)
    assert np.isfinite(dx).all()
    use = anchors >= nearest
    assert use.sum() == ref["after_blocks"]
    exact = np.array(missing) == 0
    eligible = use & exact
    # Two adjacent original recomputations, with every predicted step closed.
    allclosed = np.isin(j, [1, 2]).all(1)
    held = (j == 2).all(1)
    outward = dx[:, -1] > 5
    joint = outward & allclosed
    strong = outward & held
    actual_cls = j[block, step]
    commanded = np.isin(actual_cls, [1, 2])
    used_closed = np.array([commanded[block == i].all() for i in range(len(j))])
    rows = []
    for i in np.flatnonzero(use):
        rows.append(
            dict(
                index=int(i),
                at=round(float(t[anchors[i]]), 4),
                missing=missing[i],
                mm=round(float(dx[i, -1]), 6),
                first_mm=round(float(dx[i, 0]), 6),
                intent="".join("OCHR"[k] for k in j[i]),
                used_closed=bool(used_closed[i]),
                out=bool(outward[i]),
            )
        )
    return dict(
        window=ref["window"],
        source_sha256=snap,
        archive_sha256=h.hexdigest(),
        input_sha256=T.file_hash(path.with_suffix("") / "inputs.jsonl"),
        commands=len(sent),
        nearest_s=ref["nearest_s"],
        blocks=len(j),
        missing=int(sum(missing)),
        max_bracket_ms=max(max(s) for _, _, s in blocks) / 1e6,
        closed_at_nearest=bool(commanded[nearest]),
        early=bool(commanded[t < t[nearest] - 0.5].any()),
        changes=int(np.count_nonzero(np.diff(commanded))),
        fraction_after=float(commanded[nearest:].mean()),
        after=int(use.sum()),
        exact=int(eligible.sum()),
        positive=int((use & (dx[:, -1] > 0)).sum()),
        over5=int((use & outward).sum()),
        closed_blocks=int((use & allclosed).sum()),
        joint_blocks=int((use & joint).sum()),
        joint_pairs=consecutive(use & joint),
        hold_pairs=consecutive(use & strong),
        exact_pairs=consecutive(eligible & joint),
        exact_available=consecutive(eligible),
        exact_joint_blocks=int((eligible & joint).sum()),
        out_pairs=consecutive(use & outward),
        used_pairs=consecutive(use & outward & used_closed),
        after_median_mm=round(float(np.median(dx[use, -1])), 5),
        detail=rows,
    )


def main(smoke):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reference = read(REF / "final_audit.json")["field"]["C10"]
    assert [r["window"] for r in reference] == ["185124", "185250", "185443", "213027", "214114"]
    archives = [load_archive(r["window"]) for r in reference]
    result = {}
    for group in MODES:
        ds = Dataset(group)
        axis, pt = direction(ds)
        run = ROOT / "variants" / group
        pre = read(run / "preflight.json")
        if smoke:
            path = run / "smoke/smoke_ema.pt"
        else:
            choice = read(ROOT / "locked.json")[group]
            path = run / "weights" / f"ema_{choice['epoch']:03d}.pt"
            assert T.file_hash(path) == choice["weight"]
        model = load_ema(ds, path, pre)
        result[group] = [score(ds, model, arc, axis, pt, ref) for arc, ref in zip(archives, reference)]
        assert sum(r["after"] for r in result[group]) == 43
        assert sum(r["blocks"] for r in result[group]) == 100
        assert sum(r["missing"] for r in result[group]) == 19
        assert [r["archive_sha256"] for r in result[group]] == [r["archive_sha256"] for r in result["I"]]
        del model
        print(group, "replayed", len(result[group]), flush=True)
    T.json_write(ROOT / ("field_smoke.json" if smoke else "field_replay.json"), result)


if __name__ == "__main__":
    main("--smoke" in sys.argv)
