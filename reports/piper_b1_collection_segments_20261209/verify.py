"""Recompute segment summaries and inspect sensitivity of the boundaries."""
import json
from pathlib import Path
import numpy as np

rows = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
assert [r["reverse_rank"] for r in rows] == list(range(1, 109))
assert all(r["start_detections"] >= 1 for r in rows)
times = [r["start_time"] for r in rows]
assert times == sorted(set(times), reverse=True)
xy = np.array([r["start_xy_px"] for r in rows])
when = np.array([r["close_s"] for r in rows])
travel = np.array([r["preclose_extra_xy_mm"] for r in rows])
for a, b in [(0, 29), (29, 49), (49, 108), (29, 40), (40, 49)]:
    print(a+1, b, np.ptp(xy[a:b], axis=0).round(2), round(float(np.median(when[a:b])), 2),
          round(float(np.median(travel[a:b])), 2))

def boundaries(features):
    cost = {}
    n = len(features)
    for i in range(n):
        for j in range(i+6, n+1):
            var = features[i:j].var(axis=0)
            cost[i,j] = (j-i)*np.log(np.maximum(1e-6, var)).sum()
    return min((cost[0,a]+cost[a,b]+cost[b,n], a, b)
               for a in range(6,n-11) for b in range(a+6,n-5))[1:]

assert boundaries(xy) == (29, 56)
assert boundaries(np.c_[xy, np.log(when), np.log1p(travel)]) == (29, 40)
