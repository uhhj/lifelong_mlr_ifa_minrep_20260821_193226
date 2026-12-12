"""Measure early closure and closure retention under eight different offsets into an eight-action block."""

import json

import numpy as np
from field import bound, cache, fk, meta, ns, pull, state, vals
from replay import compute, gap, imgs

cmd = np.load(cache / "command.npy", mmap_mode="r")
valid = np.load(cache / "gripper_valid.npy", mmap_mode="r")


def check():
    out = {}
    for ep in [e for e in meta if e["split"] == "test"]:
        start = ep["start"]
        c = bound(ep, "closing")
        r = bound(ep, "release")
        past = np.flatnonzero(gap[start:c])
        first = start + (past[-1] + 1 if len(past) else 0) + 7
        dist = pull(fk(state[c:r, :6].astype(float))[0] - fk(state[c, :6].astype(float))[0])
        k = c + int(np.flatnonzero(dist >= 10)[0])
        l = c + int(np.flatnonzero(dist >= 50)[0])
        assert first < c < k <= l < r and not gap[first - 7 : l].any()
        pred = {i: compute(imgs[i - 7 : i + 1], state[i])[0] for i in range(first, l + 1)}
        w = state[first : l + 1, 6].astype(float)
        ok = valid[first : l + 1].astype(bool)
        approach = (ns[first : l + 1] < ns[c] - 500000000) & ok
        at = np.arange(first, l + 1)
        holding = (at >= k) & ok
        closing = (at >= c) & (at <= k) & ok

        def score(v):
            metrics = {}
            for label, ll in [("dual", (v < 50) & (v < w)), ("threshold", v < 50)]:
                metrics[label] = dict(
                    early=int(ll[approach].any()) if approach.any() else None,
                    at_pull=int(ll[k - first]) if ok[k - first] else None,
                    trigger=int(ll[closing].any()),
                    hold_all=int(ll[holding].all()),
                    hold_fraction=vals(ll[holding].mean()),
                    switches=int(np.sum(np.diff(ll.astype(int)) != 0)),
                )
            return metrics

        y = []
        for off in range(8):
            anchors = [first, *range(first + 8 - off, l + 1, 8)]
            v = np.concatenate([pred[i][: j - i] for i, j in zip(anchors, anchors[1:] + [l + 1])])
            assert len(v) == len(w)
            y.append(score(v))
        out[ep["episode_id"]] = dict(
            approach_frames=int(approach.sum()),
            hold_frames=int(holding.sum()),
            by10_time=vals((ns[k] - ns[c]) / 1e9),
            actual_at_10=vals(w[k - first]),
            expert=score(cmd[first : l + 1, 6]),
            model=y,
        )
    return out


print(json.dumps(check()))
