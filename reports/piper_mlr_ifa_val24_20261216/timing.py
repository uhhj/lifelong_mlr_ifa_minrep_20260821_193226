"""Two-state gripper scoring on the frozen validation rows; no device access."""
from functools import lru_cache
import numpy as np


def crossings(values, valid, rows, ns):
    # A gap, a masked target, or the first frame cannot create a crossing.
    close = np.asarray(values) < 50.
    pair = valid[1:] & valid[:-1] & (np.diff(rows) == 1)
    ix = np.flatnonzero(pair & (close[1:] != close[:-1]))+1
    return [dict(direction='close' if close[j] else 'open', row=int(rows[j]), ns=int(ns[j])) for j in ix]


def match(ref, predicted, limit_ms=500):
    """Maximize ordered matches, then minimize the sum of absolute timestamp errors."""
    @lru_cache(None)
    def solve(i, j):
        if i == len(ref) or j == len(predicted):
            return (0, 0, ())
        options = [solve(i+1, j), solve(i, j+1)]
        dt = predicted[j]['ns']-ref[i]['ns']
        if ref[i]['direction'] == predicted[j]['direction'] and abs(dt) <= limit_ms*1e6:
            missed, lag, pairs = solve(i+1,j+1)
            options.append((missed-1, lag+abs(dt), ((i,j),)+pairs))
        return min(options)
    matched = dict(solve(0,0)[2])
    out = []
    for i, ev in enumerate(ref):
        other = predicted[matched[i]] if i in matched else None
        out.append(dict(direction=ev['direction'], ref_row=ev['row'],
                        pred_row=other['row'] if other else None,
                        delta_ms=(other['ns']-ev['ns'])/1e6 if other else None))
    extra = [dict(row=x['row'],direction=x['direction']) for j,x in enumerate(predicted)
             if j not in matched.values()]
    return out, extra


def gripper(q, a, pred, v, rows, ns):
    reference = crossings(a,v,rows,ns)
    actual = crossings(pred,v,rows,ns)
    matches, extra = match(reference, actual)
    return dict(events=matches,extra=extra,valid=int(v.sum()),
                incorrect=int(np.count_nonzero((pred[v]<50) != (a[v]<50))),
                initial_match=bool((pred[v][0]<50)==(a[v][0]<50)),
                n_pred=len(actual), start_target_closed=bool(a[v][0]<50))


def timings(g):
    x = [a['delta_ms'] for a in g if a['delta_ms'] is not None]
    return dict(n=len(g),found=len(x),miss=len(g)-len(x),hit100=sum(abs(t)<=100 for t in x),
                hit200=sum(abs(t)<=200 for t in x),
                bias_ms=float(np.mean(x)) if x else None,
                mae_ms=float(np.mean(np.abs(x))) if x else None,
                median_ms=float(np.median(x)) if x else None,
                p90_abs_ms=float(np.percentile(np.abs(x),90)) if x else None,
                early=sum(t<0 for t in x),same=sum(t==0 for t in x),late=sum(t>0 for t in x))
