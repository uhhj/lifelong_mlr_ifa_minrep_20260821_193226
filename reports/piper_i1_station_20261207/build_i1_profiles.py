"""Derive matched profiles from the checked I1 run and training-only start poses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


GROUPS = {'clean': '干净状态', 'noise': '状态加噪', 'zero': '随机置零'}


def load(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('live', type=Path)
    parser.add_argument('stage', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run, work = args.run, args.live.parent
    launch, suite = [load(run / name) for name in ('launch.json', 'suite_status.json')]
    if suite['phase'] != 'complete':
        raise ValueError('I1 suite has not completed')
    cache = run / 'cache'
    metadata = load(cache / 'metadata.json')
    metadata_sha = sha256((cache / 'metadata.json').read_bytes()).hexdigest()
    model_sha = sha256((run / 'code/model.py').read_bytes()).hexdigest()
    if model_sha != launch['source']['model.py']:
        raise ValueError('I1 training model source changed')
    train = [ep for ep in metadata['episodes'] if ep['split'] == 'train']
    if len(train) != 61:
        raise ValueError('Unexpected I1 training split')
    state = np.load(cache / 'state.npy', mmap_mode='r', allow_pickle=False)
    stamp = np.load(cache / 'stamps_ns.npy', mmap_mode='r', allow_pickle=False)
    starts = state[np.array([ep['start'] for ep in train])].astype(float)
    starts[:, :6] = np.rad2deg(starts[:, :6])
    limits = np.column_stack((np.min(starts, axis=0), np.max(starts, axis=0))).tolist()
    duration = float(np.median([int(stamp[p['stop']-1])-int(stamp[p['start']]) for p in train])/1e9)
    profiles = load(args.live / 'profiles.json')
    initial = len(profiles)
    for group, label in GROUPS.items():
        expected = suite['completed'][group]
        if expected['epochs'] != 50 or expected['steps'] != 16050:
            raise ValueError('Unexpected I1 optimization budget')
        name = f'I1-ode50-{group}-20261207'
        if name in profiles:
            raise ValueError('An I1 deployment already exists')
        profiles[name] = dict(task='I1', label='木块放中间粉碟', family='ODE', version=f'EMA50 · {label}',
                              execution_mode='i1_native_can', end_mode='stop', group=group, epoch=50, updates=16050,
                              start_range=limits, duration=duration, fps=30,
                              dataset='expert_sets/I1_20261206_77_v2',
                              checkpoint=str(Path('..') / run.relative_to(work.parent) / group / 'ema_050.pt'),
                              sha256=expected['final_ema_sha256'], model_sha256=model_sha, metadata_sha256=metadata_sha,
                              manifest=metadata['dataset_manifest_sha256'], manifest_sha256=metadata['dataset_manifest_sha256'],
                              sampling_manifest_sha256=metadata['sampling_manifest_sha256'])
    with (args.stage / 'profiles.json').open('x', encoding='utf-8') as stream:
        json.dump(profiles, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(existing=initial, added=len(profiles)-initial, duration_s=duration,
                          start_range=limits, train_recordings=len(train)), ensure_ascii=False))


if __name__ == '__main__':
    main()
