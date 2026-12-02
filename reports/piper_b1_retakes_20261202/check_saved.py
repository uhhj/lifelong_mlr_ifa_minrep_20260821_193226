"""Check the four saved streams and signed CAN targets against the alignment index."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import cv2
import numpy as np


def audit(ep):
    rows = [json.loads(line) for line in (ep / 'alignment.jsonl').read_bytes().splitlines()]
    ts = np.array([row['sample_monotonic_ns'] for row in rows])
    assert (np.diff(ts) > 0).all()
    source = ep / 'episode0'
    index = None
    skips = {}
    negatives = []
    identical = Counter()
    for k, path in [('overhead', 'camera/color/overhead'), ('wrist', 'camera/color/wrist'),
                    ('feedback', 'array/float32/follower_feedback'), ('target', 'array/float32/follower_target')]:
        files = sorted((f for f in (source / path).iterdir() if f.stem.replace('.', '').isdecimal()),
                       key=lambda f: float(f.stem))
        keys = [f.stem for f in files]
        if index is None:
            index = keys
            assert len(keys) == len(set(keys)) == len(rows)
            assert np.max(np.abs(np.array(keys, dtype=float) - ts/1e9)) < 0.000000502
        assert keys == index
        previous = None
        if k in ('overhead', 'wrist'):
            sequence = np.array([row['cameras'][k]['sequence'] for row in rows])
            assert (np.diff(sequence) > 0).all()
            skips[k] = (np.flatnonzero(np.diff(sequence) > 1) + 1).tolist()
        for i, (f, row) in enumerate(zip(files, rows)):
            if k in ('overhead', 'wrist'):
                im = cv2.imread(str(f))
                assert im is not None and im.shape == (480, 640, 3)
                identical[k] += int(previous is not None and np.array_equal(previous, im))
                previous = im
                continue
            signal = row[k]
            expected = [] if signal is None else [*signal['joints_rad'], signal['gripper_mm']]
            array = np.load(f, allow_pickle=False)
            data = array['data'].ravel()
            if hasattr(array, 'close'):
                array.close()
            assert data.shape == (len(expected),) and np.allclose(data, expected, rtol=1e-7, atol=1e-9)
            if k == 'target' and signal is not None:
                frames = [bytes.fromhex(h) for h in signal['frame_hex']]
                width = struct.unpack_from('>i', frames[3])[0] / 1000
                angles = [v for raw in frames[:3] for v in struct.unpack('>ii', raw)]
                assert np.allclose(np.deg2rad(np.array(angles)/1000), expected[:6])
                assert np.isclose(width, expected[6])
                if width < 0:
                    negatives.append([i, width, row['feedback']['gripper_mm']])
    first = next(i for i, row in enumerate(rows) if row['target'] is not None)
    summary = json.loads((ep / 'episode_summary.json').read_bytes())
    assert all(r['target'] is not None for r in rows[first:])
    assert all(r['feedback'] is not None for r in rows)
    assert (len(rows), len(rows), len(rows)-first) == tuple(summary[k] for k in ('pairs', 'valid_feedback', 'valid_targets'))
    skew = [abs(r['cameras']['overhead']['monotonic_ns'] - r['cameras']['wrist']['monotonic_ns'])/1e6 for r in rows]
    return dict(id=ep.name, first=first, frames=len(rows), skew_ms_max=round(max(skew),3),
                max_frame_interval_ms=round(max(np.diff(ts))/1e6,3), sequence_skips=skips,
                identical=dict(identical), negative_targets=negatives)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('recordings', type=Path)
    p.add_argument('ids', nargs='+')
    args = p.parse_args()
    print(json.dumps([audit(args.recordings / name) for name in args.ids], indent=2))
