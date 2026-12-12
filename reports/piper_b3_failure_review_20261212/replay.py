"""Recompute complete C10 blocks and exchange observations with held-out demonstration windows."""

import json

import cv2
import numpy as np
import torch
from field import (
    bound,
    cache,
    fk,
    meta,
    nearest,
    pull,
    read_run,
    ref,
    rows,
    state,
    times,
    vals,
    work,
    xyz,
)
# Importing field first adds the archived station code to sys.path.
from b3_drawer_policy import load as load_model
from b3_drawer_policy import local_actions
from catalog import catalog
from i1_eef_ik import compose

cv2.setNumThreads(1)
torch.set_num_threads(2)
profile = catalog()["B3-Drawer-C10-20261210"]
net = load_model(profile, torch.device("cuda"), work)[0]
imgs = np.load(cache / "images.npy", mmap_mode="r")
gap = np.load(cache / "gap_after.npy", mmap_mode="r")


@torch.inference_mode()
def compute(view, q):
    st = np.array(q, dtype=np.float32)
    raw = local_actions(net, np.ascontiguousarray(view[None]), st[None], use_state=True)[0]
    xyzp = compose(st[:6].astype(float), raw[:, :6])[0]
    return raw[:, 6], xyzp, pull(xyzp - fk(st[:6].astype(float))[0])


def main():
    controls = []
    for ep in [e for e in meta if e["split"] == "test"]:
        c, r = [bound(ep, k) for k in ("closing", "release")]
        where = pull(fk(state[c : r + 1, :6].astype(float))[0] - fk(state[c, :6].astype(float))[0])
        k = c + int(np.flatnonzero(where >= 10)[0])
        if gap[k - 7 : k].any():
            continue
        view = imgs[k - 7 : k + 1]
        q = state[k]
        controls.append((view, q, float(compute(view, q)[2][-1])))
    out = dict(held_out_at_10mm=vals([k for _, _, k in controls]), runs={})
    for ts in ("213027", "214114"):
        p, e, s, a = read_run(ts)
        t = times(a, s)
        x = xyz(a, "measured_at_send")
        j = nearest(x, ref)
        u = {z["stamp"]: z for z in rows(p.with_suffix("") / "inputs.jsonl")}
        ph = xyz(a, "p")
        blocks = []
        prior = None
        err = wj = 0.0
        for i, r in enumerate(a):
            plan = u[r["stamp"]]["plan"]
            g = plan["chunk_stamp"]
            if prior != g:
                aq = u[g]
                win = aq["window"]
                prior = g
                assert len(win) == 8 and all(
                    0 < y["stamp"] - z["stamp"] <= 50000000
                    and all(
                        y["cameras"][cam]["sequence"] - z["cameras"][cam]["sequence"] == 1
                        for cam in ["wrist", "external"]
                    )
                    for z, y in zip(win, win[1:])
                )
                frames = []
                for h in win:
                    im = cv2.cvtColor(
                        cv2.imread(str(p.with_suffix("") / h["images"]["model"])), cv2.COLOR_BGR2RGB
                    )
                    frames.append(np.stack(np.split(im, 2, axis=1)).transpose(0, 3, 1, 2))
                frames = np.stack(frames)
                q = np.array(aq["q"])
                jaw, tip, delta = compute(frames, q)
                b = dict(
                    i=i,
                    t=vals(t[i]),
                    projection8=vals(delta[-1]),
                    max_step_projection=vals(delta.max()),
                    q_width=vals(q[6]),
                    jaw8=vals(jaw[-1]),
                    post=i >= j,
                )
                if i >= j:
                    closed = q.copy()
                    closed[6] = 14.5
                    b["width14_5"] = vals(compute(frames, closed)[2][-1])
                    if ts == "214114":
                        effects = []
                        for view, ctrl, _ in controls:
                            wrist = frames.copy()
                            wrist[:, 1] = view[:, 1]
                            top = frames.copy()
                            top[:, 0] = view[:, 0]
                            mix = q.copy()
                            mix[6] = ctrl[6]
                            effects.append(
                                [
                                    compute(wrist, q)[2][-1],
                                    compute(top, q)[2][-1],
                                    compute(wrist, mix)[2][-1],
                                    compute(frames, ctrl)[2][-1],
                                    compute(view, q)[2][-1],
                                ]
                            )
                        b["swaps"] = vals(effects)
                blocks.append(b)
            offset = plan["offset"]
            err = max(err, float(np.linalg.norm(tip[offset] - ph[i])))
            wj = max(wj, abs(float(jaw[offset] - r["p"][6])))
        assert err < 0.001 and wj < 0.001, (err, wj)
        out["runs"][ts] = dict(blocks=blocks, max_error_mm=err, max_width_error_mm=wj)
    return out


if __name__ == "__main__":
    print(json.dumps(main()))
