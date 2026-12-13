from assets import *

"""Frozen recorded-window intervention for J35. File inputs only, no execution API."""
import torch, cv2
from types import SimpleNamespace
import train5 as tr
from score5 import predict

cv2.setNumThreads(1)
torch.set_num_threads(2)
p, e = list(runs())[-1]
s, t0, wall, t, saved, data, pl, q, m, r, f = events_data(p, e)
assert p.name[9:15] == "191340"
g = "J"
vr = root / "variants" / g
pre = read(vr / "preflight.json")
meta = read(old / "cache/metadata.json")
ckpt = vr / "weights/ema_035.pt"
assert sha(ckpt) == e[0]["policy"]["sha256"]
ds = SimpleNamespace(metadata=meta, group=g, motion=pre["protocol"]["observation_contract"])
model = tr.load_ema(ds, ckpt, pre)


def infer(rgb, states, width):
    z = np.array(states, dtype=float)
    if width is not None:
        z[-1, 6] = width
    x = tr.normalize(z[None], "current_width", meta["state_center"], meta["state_scale"], None, tr.geom)
    xyz, R, c = predict(model, rgb[None], z[-1:], x)
    pos, Q = poses(z[-1])
    return (xyz[0] - pos) @ P, rot(R[0], Q), "".join("OCHR"[k] for k in c[0])


def rgbwin(folder, source):
    a = []
    for frame in source["window"]:
        im = cv2.cvtColor(cv2.imread(str(folder / frame["images"]["model"])), cv2.COLOR_BGR2RGB)
        a.append(np.stack(np.split(im, 2, axis=1)).transpose(0, 3, 1, 2))
    return np.array(a)


def result(rgb, states, width):
    dp, angle, classes = infer(rgb, states, width)
    return dict(d8=brief(dp[-1]), d1=brief(dp[0]), angle=round(float(angle[-1]), 3), plan=classes)


field = []
for i in range(80, len(s), 8):
    assert pl[i]["recomputed"]
    src = data[s[i]["stamp"]]
    rgb = rgbwin(p.with_suffix(""), src)
    states = pl[i]["state_rows"]
    assert np.array_equal(np.asarray(q[i], np.float32), np.asarray(states[-1], np.float32))
    variants = {}
    for width in [None, 14, 20, 25, 30, 40, 55]:
        variants["original" if width is None else str(width)] = result(rgb, states, width)
    real = variants["original"]
    assert real["plan"] == "".join(k[0] for k in pl[i]["jaw_plan"])
    n = min(8, len(s) - i)
    dx, angle, cl = infer(rgb, states, None)
    a, b = poses(r[i : i + n])
    diff = np.max(np.abs((a - poses(q[i])[0]) @ P - dx[:n]))
    assert diff < 0.001
    field.append(
        dict(
            index=i,
            t=round(float(t[i]), 4),
            width=round(float(q[i, 6]), 3),
            max_abs_mm=float(diff),
            n=n,
            variants=variants,
        )
    )
# Cross-check successful demonstration images (test split only).
images = np.load(old / "cache/images.npy", mmap_mode="r")
targets = []
for z in read(vr / "phase_marks.json"):
    if z["split"] != "test":
        continue
    i = z["pull10"]
    assert not np.load(old / "cache/gap_after.npy", mmap_mode="r")[i - 7 : i].any()
    w = np.asarray(images[i - 7 : i + 1]).copy()
    states = state[i - 7 : i + 1]
    variants = {}
    for width in [None, 14, 30]:
        variants["original" if width is None else str(width)] = result(w, states, width)
    targets.append(dict(rank=z["rank"], width=round(float(states[-1, 6]), 2), variants=variants))
# Test which camera changes the action for a fixed real anchor and observed width.
swaps = []
gaps = np.load(old / "cache/gap_after.npy", mmap_mode="r")
for i in [152, 160, 168, 176, 184]:
    rgb = rgbwin(p.with_suffix(""), data[s[i]["stamp"]])
    states = pl[i]["state_rows"]
    for z in read(vr / "phase_marks.json"):
        if z["split"] != "test":
            continue
        for phase in ["hold", "pull10"]:
            j = z[phase]
            if gaps[j - 7 : j].any():
                continue
            demo = images[j - 7 : j + 1].copy()
            line = dict(index=i, rank=z["rank"], phase=phase)
            for condition, views in [("wrist", [1]), ("overhead", [0]), ("both", [0, 1])]:
                x = rgb.copy()
                x[:, views] = demo[:, views]
                d, ang, cls = infer(x, states, None)
                line[condition] = [round(float(d[-1, 0]), 3), round(float(d[-1, 1]), 3), cls]
            swaps.append(line)
# Evaluate L/K on the identical observations, without calling the live controller.
counter = {}
for v in ["L", "K"]:
    dr = root / "variants" / v
    protocol = read(dr / "preflight.json")
    spec = SimpleNamespace(metadata=meta, group=v, motion=protocol["protocol"]["observation_contract"])
    w = dr / "weights/ema_015.pt"
    assert sha(w) == read(root / "locked.json")[v]["weight"]
    mdl = tr.load_ema(spec, w, protocol)
    sub = []
    for i in range(80, len(s), 8):
        src = data[s[i]["stamp"]]
        rgb = rgbwin(p.with_suffix(""), src)
        hs = np.array(pl[i]["state_rows"], float)
        x = tr.normalize(
            hs[None],
            spec.motion["features"],
            meta["state_center"],
            meta["state_scale"],
            spec.motion["delta_scale"],
            tr.geom,
        )
        xyz, R, c = predict(mdl, rgb[None], hs[-1:], x)
        pos, Q = poses(hs[-1])
        sub.append([i, brief((xyz[0, -1] - pos) @ P), "".join("OCHR"[k] for k in c[0])])
    counter[v] = sub
print(json.dumps(dict(field=field, test=targets, model=sha(ckpt), swaps=swaps, counter=counter)))
