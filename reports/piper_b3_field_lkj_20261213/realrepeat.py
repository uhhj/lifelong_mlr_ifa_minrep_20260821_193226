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


out = []
for i in range(136, 185, 8):
    rgb = rgbwin(p.with_suffix(""), data[s[i]["stamp"]])
    states = pl[i]["state_rows"]
    row = dict(i=i)
    for k, w in [
        ("real_last", rgb[-1:, 1]),
        ("real_first", rgb[:1, 1]),
        ("reversed_prefix", rgb[[6, 5, 4, 3, 2, 1, 0, 7], 1]),
    ]:
        x = rgb.copy()
        x[:, 1] = w
        d, a, cls = infer(x, states, None)
        row[k] = [round(float(d[-1, 0]), 3), round(float(d[-1, 1]), 3), cls]
    out.append(row)
print(json.dumps(out))
