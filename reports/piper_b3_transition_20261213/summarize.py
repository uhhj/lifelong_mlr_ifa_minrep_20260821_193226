"""Aggregate transition diagnostics without model weights or images."""

from pathlib import Path
import json
import numpy as np


def load(n):
    return json.loads(Path(n + ".out").read_bytes())


a = load("transition1")
c = load("context1")
sw = load("swaps1")
check = load("jaw_check")
scores = {**load("epoch_ef"), **load("epoch_gh")}


def quant(v):
    return np.round(np.percentile(v, [10, 50, 90]), 4).tolist()


def cat(rs, k):
    return np.concatenate([r[k] for r in rs])


def phase(r):
    d = np.array(r["rel"])
    return (d >= r["hold"]) & (d < r["p10"]) & (np.array(r["expert"]) > 5)


def count(v):
    return int(np.sum(v))


def categories(x):
    return np.bincount(np.asarray(x, int).ravel(), minlength=4).tolist()


train = [r for r in a["demos"] if r["split"] == "train"]
assert len(train) == 50
first = [int(np.flatnonzero(phase(r))[0]) for r in train]
recent = cat(train, "prev7")
w = cat(train, "w")
chosen = np.concatenate([phase(r) for r in train])
paired = chosen & (w >= 29.1) & (recent <= -2)
f = a["field"]
original = [u for r in f for u in r["prev7"] if u is not None]
m = c["matches"]
e = dict(
    source=[r["source_sha256"] for r in f],
    order=[r["tag"] for r in f],
    anchors=[len(r["anchors"]) for r in f],
    train=dict(
        first_width=quant([r["w"][i] for r, i in zip(train, first)]),
        first_history=quant([r["prev7"][i] for r, i in zip(train, first)]),
        first_seconds=quant([r["sec"][i] for r, i in zip(train, first)]),
        initiation=count(chosen),
        wide=count(chosen & (w >= 29.1)),
        inward=count(chosen & (recent <= -2)),
        both=count(paired),
    ),
    field=dict(
        n=len(cat(f, "widths")),
        min_width=[min(r["widths"]) for r in f],
        exact=len(original),
        previous_range=[min(original), max(original)],
        pos_mm=quant(cat(m["field"], "min_pos")),
        test_mm=quant(m["test"]["min_pos"]),
        val_mm=quant(m["val"]["min_pos"]),
        joint_rms_deg=quant(cat(m["field"], "joint_rms")),
        test_joint_rms_deg=quant(m["test"]["joint_rms"]),
    ),
    locked={},
    swaps=sw["group"],
    epochs={},
    late={},
)
assert m["train"] == count(chosen)
bounds = np.cumsum([0] + e["anchors"])
for g, p in a["groups"].items():
    results = {}
    for split in ("val", "test"):
        rows = [r for r in a["demos"] if r["split"] == split]
        assert [r["rank"] for r in rows] == [r["rank"] for r in p[split]]
        sel = np.concatenate([phase(r) for r in rows])
        at = np.array([np.flatnonzero(phase(r))[0] for r in rows])
        dx = cat(p[split], "delta")
        jaw = cat(p[split], "intent")
        slow = sel & (np.abs(cat(rows, "prev7")) < 2)
        hit = (dx > 5) & (jaw == 2)
        results[split] = dict(
            windows=count(sel),
            hold=count(sel & (jaw == 2)),
            joint=count(sel & hit),
            slow=count(slow),
            slow_joint=count(slow & hit),
            first=count([r["delta"][k] > 5 for r, k in zip(p[split], at)]),
        )
    runs = p["real"]
    assert [r["tag"] for r in runs] == e["order"]
    results["field"] = dict(
        dense_peak=float(max(cat(runs, "peak"))),
        positive=count(cat(runs, "delta") > 0),
        strong=count(cat(runs, "delta") > 5),
        jaw=categories(cat(runs, "intent")),
        step1_out=count(cat(runs, "at_anchor")[:, 0] > 0),
        width14_peak=float(max(cat(runs, "small"))),
        width20_peak=float(max(cat(runs, "mid"))),
        repeated_peak=float(max(cat(runs, "still"))),
        max_batch_error=max(r["batch_error"] for r in runs),
    )
    e["locked"][g] = results
    e["epochs"][g] = []
    for r in scores[g]:
        v = np.array(r["field"])
        assert len(v) == bounds[-1]
        idx = np.flatnonzero(v > 5).tolist()
        entry = dict(epoch=r["epoch"], peak=max(r["field"]), strong=len(idx), sustained=[], jaw=[0] * 4)
        if idx:
            (s,) = [x for x in check[g] if x["epoch"] == r["epoch"]]
            assert idx == s["ix"] and np.max(np.abs(v[idx] - s["d"])) < 0.001
            entry["jaw"] = categories(s["jaw"])
            for j, b in enumerate(np.split(v, bounds[1:-1])):
                if ((b[1:] > 5) & (b[:-1] > 5)).any():
                    entry["sustained"].append(e["order"][j])
        e["epochs"][g].append(entry)
for key, rows in c["late"].items():
    e["late"][key] = [
        {k: r[k] for k in ("tag", "actual", "first_joints", "first_wrist", "first_width", "closed")}
        for r in rows
        if r["tag"] in ("185250", "213027")
    ]
print(json.dumps(e, ensure_ascii=False, sort_keys=True, allow_nan=False))
