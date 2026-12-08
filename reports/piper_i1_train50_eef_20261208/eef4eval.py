"""Frozen-policy, single-window I1 evaluation. No controller or device access.

Every endpoint is compared in the nominal gripper-tip frame of the original
evaluation. The held-out and intervention reports use recorded observations.
They neither integrate a simulated robot nor estimate real success rates.
"""
from itertools import permutations
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
import torch


def _round(x):
    return round(float(x), 6)


def _median(seq):
    return _round(np.median(seq)) if len(seq) else None


def _infer(model, group, images, state, prev):
    # A CLI launched as eef4train.py initializes its training dependencies in
    # __main__. Reimporting the script would create an uninitialized module.
    main = sys.modules['__main__']
    if Path(getattr(main, '__file__', '') or '').name == 'eef4train.py' and hasattr(main, 'predict'):
        predict = main.predict
    else:
        from eef4train import predict
    n = len(images)
    assert 1 <= n <= 16
    x, r, jaw = (np.asarray(v, dtype=np.float64) for v in predict(
        model, group, np.ascontiguousarray(images), np.stack(state), np.stack(prev)))
    assert x.shape == (n, 8, 3) and r.shape == (n, 8, 3, 3) and jaw.shape == (n, 8)
    if not all(np.isfinite(v).all() for v in (x, r, jaw)):
        raise FloatingPointError("Non-finite offline prediction")
    return x, r, jaw


def _indexed(c, split, plans):
    ids = np.load(c.root / (split + '.npy'), allow_pickle=False)
    digest = hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
    assert digest == c.meta['index_sha256'][split] and len(np.unique(ids)) == len(ids)
    windows = []
    for p in plans:
        lo, hi = p['lo'], p['hi']
        a = np.sort(ids[(ids >= lo) & (ids < hi)])
        assert len(a) == c.meta['episodes'][p['row']]['windows']
        assert np.all(a >= lo + 7) and np.all(a + 7 < hi)
        assert not c.gap_after[a[:, None] + np.arange(-7, 7)].any()
        if p['n']:
            assert not c.gap_after[lo:lo+7].any()
            a = np.r_[lo, a]
        windows.append(a.astype(np.int64))
    assert sum(map(len, windows)) == len(ids) + sum(bool(p['n']) for p in plans)
    return windows


def _inputs(c, p, bases):
    lo = p['lo']
    h = np.stack([c.history(p, int(i)-lo) for i in bases])
    q = c.state[bases]
    a = np.stack([c.state[i] if i == lo else c.command[i-1] for i in bases])
    return h, q, a


def _episode(model, group, c, p, bases):
    from eef4geo import fk, rotation_deg
    from evaluate_v3 import timing
    lo, hi = p['lo'], p['hi']
    sl = slice(lo, hi)
    jaw = np.full(hi-lo, np.nan)
    errors, angles = [], []
    # For timing only, use the earliest remaining non-overlapping eligible block.
    # Never fill gaps with a repeated image, target or prediction.
    next_start = lo
    for j in range(0, len(bases), 16):
        ix = bases[j:j+16]
        x, r, widths = _infer(model, group, *_inputs(c, p, ix))
        ref, ref_r = fk(c.command[ix+7, :6].astype(float))
        errors.extend(np.linalg.norm(x[:, -1] - ref, axis=-1))
        angles.extend(rotation_deg(r[:, -1], ref_r))
        for i, w in zip(ix, widths):
            if i >= next_start:
                jaw[i-lo:i-lo+8] = w
                next_start = int(i)+8
    events = {str(n): timing(jaw, c.command[sl, 6], c.gripper_valid[sl],
                              c.gap_after[sl], c.stamps_ns[sl], n) for n in (1, 3)}
    close = events['3']['phases']['close']['expert_row']
    stop = 39 if close is None else int(close)
    approach = bases + 7 - lo <= stop
    err = np.asarray(errors)
    assert np.isfinite(err).all() and np.isfinite(angles).all()
    return dict(episode=p['id'], windows=len(bases), startup=bool(p['n']),
                timing_covered=int(np.isfinite(jaw).sum()), frames=hi-lo,
                approach_windows=int(approach.sum()), fallback_40=close is None,
                approach_mm=_round(err[approach].mean()) if approach.any() else None,
                endpoint_mm=_round(err.mean()), rotation_deg=_round(np.mean(angles)),
                endpoint_p95_mm=_round(np.percentile(err, 95)), events=events)


def _summary(outcomes):
    import evaluate as ev
    rows = [r for r in outcomes if r['approach_mm'] is not None]
    if not rows:
        raise ValueError("No masked pre-close endpoint observations")
    result = dict(episodes=len(outcomes), approach_episodes=len(rows),
                  fallback_40=sum(x['fallback_40'] for x in outcomes),
                  approach_mm=_median([r['approach_mm'] for r in rows]),
                  approach_worst_mm=max(r['approach_mm'] for r in rows), binary50={})
    for k in ('windows', 'startup', 'timing_covered', 'frames', 'approach_windows'):
        result[k] = sum(x[k] for x in outcomes)
    for k in ('endpoint_mm', 'rotation_deg', 'endpoint_p95_mm'):
        result[k] = _median([x[k] for x in outcomes])
    for n in ('1', '3'):
        rows = [x['events'][n] for x in outcomes]
        result['binary50'][n] = ev.summarize_timing(rows)
        result['binary50'][n]['carry_scored'] = sum(
            r['sustained_open_during_expert_carry'] is not None for r in rows)
    return result


def _wood(im):
    # Same region, color and finger-edge conventions as the earlier v3 audit.
    rgb = np.ascontiguousarray(im.transpose(1, 2, 0))
    m = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (7, 36, 42), (32, 244, 235))
    m[:44] = 0
    m[:, :20] = 0
    m[:, 172:] = 0
    n, _, s, ctr = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + s[1:, 4].argmax()
    if not (s[i, 4] >= 500 and 20 <= s[i, 2] <= 50 and 20 <= s[i, 3] <= 50):
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    l = np.flatnonzero(gray[115, :100] < 38)
    r = np.flatnonzero(gray[115, 110:] < 38)
    if not (len(l) and len(r)):
        return None
    return round(float(ctr[i, 0] - (l[-1] + r[0] + 110)/2), 3)


def _swap(model, group, camera, entries):
    from evaluate_v3 import wrist_left
    h, q, a = [np.stack(v) for v in zip(*entries)]
    n = len(h)
    axes = np.stack([wrist_left(v[:6].astype(float), camera) for v in q])
    u, v = np.array(list(permutations(range(n), 2))).T
    offsets = [_wood(x[-1, 1]) for x in h]
    base, _, orig_jaw = _infer(model, group, h, q, a)
    swapped, jaw = [], []
    # Keep the same batch size for both sides of an intervention.
    for k in range(0, len(u), n):
        i, j = u[k:k+n], v[k:k+n]
        h2 = h[i].copy()
        h2[:, :, 1] = h[j, :, 1]
        xyz, _, w = _infer(model, group, h2, q[i], a[i])
        swapped.append(xyz[:, -1])
        jaw.append(w)
    change = np.concatenate(swapped) - base[u, -1]
    jaw_change = np.mean(np.abs(np.concatenate(jaw) - orig_jaw[u]), axis=1)
    left = np.sum(change[:, :2] * axes[u], axis=-1)
    signed = [float(x if offsets[i] > offsets[j] else -x)
              for i, j, x in zip(u, v, left)
              if offsets[i] is not None and offsets[j] is not None
              and abs(offsets[i] - offsets[j]) >= 5]
    return offsets, left, np.linalg.norm(change, axis=-1), jaw_change, signed


def _direction(shift, distances, gaps):
    z = np.asarray(shift)
    correct, wrong = int((z > 1).sum()), int((z < -1).sum())
    return dict(pairs=len(distances), scored=len(z), toward_gt1=correct,
                away_gt1=wrong, within_1=len(z)-correct-wrong,
                toward_median_mm=_median(z), change_median_mm=_median(distances),
                jaw_mae_median_mm=_median(gaps))


def _test_swap(model, group, camera, c, plans):
    shift, distances, jaw, by_row = [], [], [], []
    for t in (0, 8, 16, 24, 32):
        entries = []
        for p in plans:
            assert p['n'] == 5 and not c.gap_after[p['lo']:p['lo']+t+7].any()
            i = p['lo'] + t
            entries.append((c.history(p, t), c.state[i], c.command[i-1] if t else c.state[i]))
        _, _, d, g, signed = _swap(model, group, camera, entries)
        shift.extend(signed)
        distances.extend(d)
        jaw.extend(g)
        by_row.append(dict(frame=t, **_direction(signed, d, g)))
    return dict(by_row=by_row, **_direction(shift, distances, jaw))


def _field_case(path):
    from eef4geo import fk
    def lines(p):
        return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
    path = Path(path)
    root = path.with_suffix('')
    inp = {x['stamp']: x for x in lines(root/'inputs.jsonl')}
    rec = [x for x in lines(path) if x.get('sent_ids')]
    times = np.array([x['stamp'] - rec[0]['stamp'] for x in rec])/1e9
    xyz, _ = fk(np.stack([x['q'][:6] for x in rec]).astype(float))
    indices = [int(np.argmin(abs(times-t/30))) for t in (0, 8, 16, 24)]
    indices.append(int(np.argmin(abs(xyz[:, 2]-5))))
    assert len(set(indices[:4])) == 4
    def frame(y):
        im = cv2.imread(str(root/y['images']['model']))
        if im is None or im.shape != (144, 384, 3):
            raise ValueError("Invalid archived paired frame")
        return np.stack(np.split(im[:, :, ::-1], 2, axis=1)).transpose(0, 3, 1, 2)
    entries = []
    for i in indices:
        stamp = rec[i]['stamp']
        x = inp[stamp]
        w = x['window']
        assert len(w) == 8 and w[-1]['stamp'] == stamp
        assert all(0 < b['stamp']-a['stamp'] <= 50000000 and
                   all(b['cameras'][cam]['sequence'] == a['cameras'][cam]['sequence']+1
                       for cam in ('external', 'wrist')) for a, b in zip(w, w[1:]))
        entries.append((np.stack([frame(y) for y in w]), np.array(x['q']), np.array(x['plan']['anchor'])))
    return entries, times[indices], indices[-1], _round(xyz[indices[-1], 2])


def _field(model, group, camera, files):
    assert len(files) == 2
    cases = [_field_case(f) for f in files]
    swaps, near = [], []
    for k in range(4):
        offsets, left, _, _, _ = _swap(model, group, camera, [x[0][k] for x in cases])
        # Use first wrist minus second wrist for *both* fixed recipient states.
        swaps.append(dict(elapsed_s=[_round(x[1][k]) for x in cases], offsets_px=offsets,
                          left_first_minus_second_mm=[_round(-left[0]), _round(left[1])]))
    for entries, times, idx, z in cases:
        _, _, w = _infer(model, group, *[x[None] for x in entries[-1]])
        closed = np.flatnonzero(w[0] < 50)
        near.append(dict(row=idx, elapsed_s=_round(times[-1]), nominal_z_mm=z,
                         min_width_mm=_round(w.min()),
                         first_close_slot=int(closed[0]) if len(closed) else None))
    return dict(early=swaps, near_5mm=near)


@torch.inference_mode()
def evaluate(model, group, run, station, split, field_files=None):
    """Return JSON-safe metrics. Only 'test' runs the held-out image interventions."""
    if split not in ('val', 'test'):
        raise ValueError(split)
    run = Path(run)
    if str(run/'code') not in sys.path:
        sys.path.insert(0, str(run/'code'))
    from evaluate_v3 import Cache
    c = Cache(run/'cache')
    plans = c.plan(split)
    windows = _indexed(c, split, plans)
    was_training = model.training
    model.eval()
    try:
        outcomes = [_episode(model, group, c, p, ids) for p, ids in zip(plans, windows)]
        result = dict(group=group, split=split, summary=_summary(outcomes), outcomes=outcomes)
        if split == 'test':
            camera = json.loads((Path(station)/'wrist_camera.json').read_bytes())
            result['wrist_swap'] = _test_swap(model, group, camera, c, plans)
            if field_files is not None:
                result['field'] = _field(model, group, camera, field_files)
        return json.loads(json.dumps(result, allow_nan=False, default=lambda x: x.item()))
    finally:
        model.train(was_training)
