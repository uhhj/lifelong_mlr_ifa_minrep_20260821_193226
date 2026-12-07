"""Compare target poses on original images at already-audited I1 jaw events."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def measurements(rows, phase):
    events = [row[phase] for row in rows if row[phase] is not None]
    fields = ('same_row_xyz_mm', 'trigger_xyz_mm', 'trigger_xy_mm', 'trigger_z_abs_mm')
    return {
        'scored': len(events),
        **{field: {'median': round(float(np.median([e[field] for e in events])), 3),
                   'max': max(e[field] for e in events)} for field in fields},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    sys.path.insert(0, str(run / 'code'))
    from evaluate import (GROUPS, HORIZON, compare_grip, infer, load_dataset_gaps,
                          matched_runs, pose_mm, replay_starts, sha)
    from train import load_model, predict_raw

    cache = run / 'cache'
    metadata = json.loads((cache / 'metadata.json').read_bytes())
    design_path = run / 'evaluation_design.json'
    design = json.loads(design_path.read_bytes())
    recorded = json.loads((run / 'offline_evaluation.json').read_bytes())
    if sha(design_path) != recorded['evaluation_design_sha256']:
        raise ValueError('Frozen evaluation design fingerprint differs')
    episodes = [ep for ep in metadata['episodes'] if ep['split'] == 'test']
    if len(episodes) != 8 or [ep['episode_id'] for ep in episodes] != design['held_out_episodes']:
        raise ValueError('Held-out recordings differ from the frozen design')
    images, state, command, stamps, valid, gap_after = [
        np.load(cache / f'{key}.npy', mmap_mode='r', allow_pickle=False)
        for key in ('images', 'state', 'command', 'stamps_ns', 'gripper_valid', 'gap_after')
    ]
    gaps = load_dataset_gaps(args.dataset, episodes)
    plans = []
    for ep in episodes:
        name, lo, hi = ep['episode_id'], ep['start'], ep['stop']
        if not np.array_equal(gaps[name], gap_after[lo:hi]):
            raise ValueError('Cached gap mask differs')
        plans.append((ep, replay_starts(gaps[name])))
    anchors = [ep['start'] + start for ep, starts in plans for start in starts]
    checkpoints = matched_runs(run, cache, 'ema_050.pt')
    groups = {}
    for group in GROUPS:
        saved = recorded['groups'][group]
        checkpoint = checkpoints[group]
        if checkpoint['checkpoint_sha256'] != saved['checkpoint_sha256']:
            raise ValueError('EMA fingerprint differs from the published replay')
        model = load_model(checkpoint['checkpoint'], metadata, args.device)
        action = infer(predict_raw, model, images, state, command, anchors, anchors, 16)
        del model
        rows, cursor = [], 0
        reference_events = {row['episode']: row for row in saved['gripper_outcomes']}
        for ep, starts in plans:
            name, lo, hi = ep['episode_id'], ep['start'], ep['stop']
            predicted = np.full((hi - lo, 7), np.nan, dtype=np.float32)
            for start in starts:
                predicted[start:start+HORIZON] = action[cursor]
                cursor += 1
            timing = compare_grip(ep, predicted[:, 6], command[lo:hi, 6], valid[lo:hi], stamps[lo:hi],
                                  gaps[name], design['references'][name])
            if timing != reference_events[name]:
                raise ValueError(f'Jaw-event replay did not reproduce the saved evidence: {group} {name}')
            row = {'episode': name}
            for phase, event in timing['phases'].items():
                row[phase] = None
                if event['status'] != 'timed':
                    continue
                expected, observed = event['expert_row'], event['predicted_row']
                ref = pose_mm(command[lo + expected, :6])
                same = pose_mm(predicted[expected, :6]) - ref
                trigger = pose_mm(predicted[observed, :6]) - ref
                row[phase] = dict(expert_row=expected, predicted_row=observed,
                                  same_row_xyz_mm=round(float(np.linalg.norm(same)), 3),
                                  trigger_xyz_mm=round(float(np.linalg.norm(trigger)), 3),
                                  trigger_xy_mm=round(float(np.linalg.norm(trigger[:2])), 3),
                                  trigger_z_abs_mm=round(float(abs(trigger[2])), 3))
            rows.append(row)
        if cursor != len(anchors):
            raise ValueError('Replay chunk coverage mismatch')
        groups[group] = dict(checkpoint_sha256=checkpoint['checkpoint_sha256'],
                             summary={phase: measurements(rows, phase) for phase in ('close', 'release')},
                             events=rows)
    result = dict(evaluation_design_sha256=recorded['evaluation_design_sha256'],
                  method='Original archived cameras, measured state and expert previous target at every chunk boundary.',
                  geometry='Nominal PiPER DH plus archived tip offset, applied to planned joint targets.',
                  reference='Expert joint target at the expert jaw event; trigger uses the predicted jaw-event row.',
                  recordings=len(episodes), reproduced_saved_jaw_events=True, groups=groups)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
