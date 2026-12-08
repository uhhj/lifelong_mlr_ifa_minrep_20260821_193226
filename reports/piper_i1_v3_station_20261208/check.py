"""Compare the console with the reference EMA on held-out real camera histories, offline."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

here, live, run = map(Path, sys.argv[1:4])
sys.path[:0] = [str(here), str(live), str(run / 'code')]
torch.set_num_threads(4)
cv2.setNumThreads(1)
import runner
from train import load_model
from model import predict_raw

cache = run / 'cache'
meta = json.loads((cache / 'metadata.json').read_bytes())
starts = json.loads((cache / 'startup.json').read_bytes())
im, prefix, q, ts = [np.load(cache / (name + '.npy'), mmap_mode='r')
                     for name in ('images', 'prefix', 'state', 'stamps_ns')]
reports = {}
for key, profile in runner.PROFILES.items():
    if profile['task'] != 'I1':
        continue
    g = profile['group']
    m = runner.load_policy(profile)
    ref = load_model(run / g / 'ema_015.pt', meta)
    windows = []
    for j, ep in enumerate(meta['episodes']):
        if ep['split'] != 'test':
            continue
        start = starts[j]
        assert start['episode_id'] == ep['episode_id'] and start['status'] == 'eligible'
        c = start['start_source_row']
        lo = ep['start']
        steps = 8 * min(5, start['max_continuous_blocks_capped_at_5'])
        assert c >= 7 and lo + steps <= ep['stop'] and steps >= 8
        frames = np.concatenate([prefix[j], im[lo:lo+steps]])
        raw = live.parent / 'recordings' / ep['episode_id'] / 'alignment.jsonl'
        rows = [json.loads(l) for l in raw.read_bytes().splitlines()[c-7:c+steps]]
        stamps = [int(r['sample_monotonic_ns']) for r in rows]
        seq = [tuple(int(r['cameras'][v]['sequence']) for v in ('overhead','wrist')) for r in rows]
        assert stamps[7:] == ts[lo:lo+steps].tolist()
        pixels = np.ascontiguousarray(frames.transpose(0,1,3,4,2))
        m.reset_history()
        obtained, expected = [], []
        for k in range(steps):
            prev = obtained[-1] if k else q[lo].tolist()
            if k % 8 == 0:
                expected.extend(predict_raw(ref, frames[k:k+8][None], q[lo+k:lo+k+1].copy(),
                                            np.array(prev, np.float32)[None])[0])
            query = dict(mode_at_query='execute', execution=j+1, q=q[lo+k].tolist(),
                         previous_sent=prev, previous_stamp=stamps[k+6] if k else None)
            obtained.append(m.predict_window(pixels[k:k+8], query, stamps[k:k+8], seq[k:k+8]))
            assert m.trace['offset'] == k % 8 and m.trace['recomputed'] == (k % 8 == 0)
        diff = np.abs(np.array(obtained)-np.array(expected))
        assert np.isfinite(diff).all() and diff[:,:6].max() <= 1e-6 and diff[:,6].max() <= 1e-4
        windows.append(dict(episode_id=ep['episode_id'], start_source_row=c, history_frames=8,
                            rollout_steps=steps, max_joint_rad=float(diff[:,:6].max()),
                            max_width_mm=float(diff[:,6].max())))
    assert len(windows) == 8
    reports[key] = dict(profile=key, group=g, sha256=profile['sha256'], epoch=profile['epoch'],
                        optimizer_steps=profile['updates'], windows=windows, device=str(next(m.model.parameters()).device))
    del m, ref
assert {r['group'] for r in reports.values()} == {'C','B'}
print(json.dumps(reports))
