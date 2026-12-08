"""Offline, exploratory estimate of lateral travel remaining to expert closure.

No control functions. Support and residual summaries describe historical data,
not physical margins or guaranteed bounds after a change of camera geometry.
"""
import json
from pathlib import Path

import cv2
import numpy as np


def _features(chw):
    rgb = np.ascontiguousarray(chw.transpose(1, 2, 0))
    assert rgb.shape == (144, 192, 3) and rgb.dtype == np.uint8
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (7, 36, 42), (32, 244, 235))
    mask[:44] = 0
    mask[:, :20] = mask[:, 172:] = 0
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + stats[1:, 4].argmax()
    x, y, w, h, area = stats[i]
    if not (area >= 500 and 20 <= w <= 50 and 20 <= h <= 50):
        return None
    if x <= 20 or x+w >= 172 or y <= 44 or y+h >= 144:
        return None
    row = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[115]
    l, r = np.flatnonzero(row[:100] < 38), np.flatnonzero(row[110:] < 38)
    if not len(l) or not len(r) or not 48 <= r[0]+110-l[-1] <= 95:
        return None
    dx = centers[i, 0] - (l[-1]+r[0]+110)/2
    return np.array([dx, float(w), centers[i, 1]])


def _design(x):
    dx, w, y = x.T
    return np.column_stack((np.ones(len(x)), -dx/20., -dx/w, (w-32.)/10., (y-90.)/30.))


def _fit(x, target, episode):
    # Give each demonstration equal total weight before robust reweighting.
    a = _design(x)
    _, inv, counts = np.unique(episode, return_inverse=True, return_counts=True)
    base = 1./counts[inv]
    weights = base
    for _ in range(12):
        b = np.linalg.solve(a.T @ (weights[:, None]*a) + np.diag([0., .01, .01, .01, .01]),
                            a.T @ (weights*target))
        error = np.abs(a @ b-target)
        weights = base*np.minimum(1., 5./np.maximum(error, 1e-10))
    return b


def _score(errors, groups):
    if not len(errors):
        return dict(windows=0, episodes=0, p90_abs_mm=None)
    a = np.abs(errors)
    med = np.median([a[groups == j].mean() for j in np.unique(groups)])
    return dict(windows=len(a), episodes=int(len(np.unique(groups))), median_episode_mae_mm=float(med),
                mae_mm=float(a.mean()), median_abs_mm=float(np.median(a)),
                p90_abs_mm=float(np.percentile(a, 90)), bias_mm=float(np.median(errors)))


def estimate(run, subset, station):
    """Call with original v3 code on sys.path. The predictor uses the wrist image only."""
    import evaluate as ev
    from evaluate_v3 import binary_events, wrist_left
    root = Path(run)/'cache'
    subset = Path(subset)
    cam = json.loads((Path(station)/'wrist_camera.json').read_bytes())
    splits = json.loads((subset/'selection.json').read_bytes())['splits']
    eps = json.loads((root/'metadata.json').read_bytes())['episodes']
    def arr(n):
        return np.load(root/(n+'.npy'), mmap_mode='r', allow_pickle=False)
    images, q, a, valid, gaps = map(arr, ('images', 'state', 'command', 'gripper_valid', 'gap_after'))
    assert len(splits['train']['ids']) == 50 and len(splits['test']['ids']) == 8
    assert set(splits['train']['ids']).isdisjoint(splits['test']['ids'])
    def data(split):
        ids = np.union1d(np.load(subset/(split+'.npy'), allow_pickle=False),
                         np.load(subset/(split+'_first.npy'), allow_pickle=False))
        xx, yy, jj = [], [], []
        for j, name in zip(splits[split]['rows'], splits[split]['ids']):
            ep = eps[j]
            assert name == ep['episode_id'] and ep['split'] == split
            lo, hi = ep['start'], ep['stop']
            s = slice(lo, hi)
            close = binary_events(a[s, 6], valid[s], gaps[s], 3)['close']
            if close is None:
                continue
            end = lo+int(close)
            goal = ev.pose_mm(a[end, :6].astype(float))
            for i in ids[(ids >= lo) & (ids < end)]:
                if q[i, 6] < 60 or gaps[i:end].any():
                    continue
                x = _features(images[i, 1])
                if x is None:
                    continue
                joint = q[i, :6].astype(float)
                axis = wrist_left(joint, cam)
                target = (goal-ev.pose_mm(joint))[:2] @ axis
                xx.append(x)
                yy.append(float(target))
                jj.append(j)
        return np.array(xx).reshape(-1, 3), np.asarray(yy), np.asarray(jj)
    x, target, episode = data('train')
    assert len(np.unique(episode)) >= 3 and np.isfinite(target).all()
    b = _fit(x, target, episode)
    lo, hi = x.min(0), x.max(0)
    def support(z):
        # A descriptive coverage flag only. Never change, clip, or reject a robot command.
        near = (np.abs(x-z) <= [6., 5., 12.]).all(1)
        count = int(len(np.unique(episode[near])))
        return count, bool(count >= 3 and (z >= lo).all() and (z <= hi).all())
    def model(image, q):
        z = _features(image)
        if z is None:
            return None
        n, ok = support(z)
        return dict(dx=float(z[0]), width=float(z[1]), y=float(z[2]),
                    left=float((_design(z[None]) @ b)[0]), neighbors=n,
                    supported=bool(ok and q[6] >= 60))
    # No fitting, model selection, or support calibration on the test split.
    xt, yt, jt = data('test')
    errs = _design(xt) @ b - yt
    ok = np.array([support(z)[1] for z in xt], dtype=bool)
    quality = dict(train_windows=len(x), train_episodes=int(len(np.unique(episode))),
                   bounds_dx_w_y_px=[lo.tolist(), hi.tolist()],
                   test=_score(errs, jt), test_supported=_score(errs[ok], jt[ok]),
                   test_unsupported=_score(errs[~ok], jt[~ok]),
                   test_zero_baseline=_score(-yt, jt),
                   test_per_episode={str(j): _score(errs[jt == j], jt[jt == j]) for j in np.unique(jt)},
                   target='Expert first sustained sub-50 mm command endpoint minus measured current nominal tip, projected onto wrist left.',
                   caveat='Image-only fit; old geometry, masked visible windows. Check support and held-out residuals. Not a physical overtravel bound.')
    return model, quality
