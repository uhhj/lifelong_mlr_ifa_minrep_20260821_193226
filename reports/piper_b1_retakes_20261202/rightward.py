"""Check pre-grasp corrections on the established eight-step B1 grid."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def classify_episode(episode, flange, tip, axes, all_directions=False):
    sidecar = (episode / 'alignment.jsonl').read_bytes()
    rows = [json.loads(line) for line in sidecar.splitlines()]
    summary = read(episode / 'episode_summary.json')
    first = next(i for i, row in enumerate(rows) if row['target'] is not None)
    assert summary['task'] == 'B1' and summary['outcome'] == 'success'
    assert len(rows) == summary['pairs'] == summary['valid_feedback']
    assert len(rows) - first == summary['valid_targets']
    stamps = np.array([row['sample_monotonic_ns'] for row in rows])
    relative = (stamps - stamps[0]) / 1e9
    observed = [row['feedback'] for row in rows]
    measured = np.array([row['gripper_mm'] for row in observed])
    goal = np.array([row['target']['gripper_mm'] if row['target'] else np.nan for row in rows])
    pose = flange(np.rad2deg([row['joints_rad'] for row in observed]))
    xyz = pose[:, :3, 3] + pose[:, :3, :3] @ tip
    target_pose = flange(np.rad2deg([row['target']['joints_rad'] for row in rows[first:]]))
    target_xyz = target_pose[:, :3, 3] + target_pose[:, :3, :3] @ tip
    close = np.flatnonzero((goal[:-1] > 55) & (goal[1:] <= 55)) + 1
    if not len(close):
        raise ValueError(f'{episode.name}: missing close transition')
    closing = int(close[0])
    contact = next(i for i in range(max(first, closing - 6), len(rows) - 2)
                   if np.all(measured[i:i + 3] <= 49))
    reference = xyz[contact, :2]
    offset = (reference - xyz[:, :2]) @ axes.T
    distances = np.linalg.norm(offset, axis=1)
    counts = Counter()
    sliding = Counter()
    rightward = []
    grid_windows = []
    for i in range(first + 7, min(closing - 7, len(rows) - 8)):
        gaps = np.diff(stamps[i - 7:i + 9])
        if min(goal[i:i + 8]) <= 55 or min(gaps) <= 0 or max(gaps) > 70_000_000:
            continue
        right, near = offset[i] - offset[i + 8]
        h = np.hypot(right, near)
        gain = distances[i] - distances[i + 8]
        cosine = offset[i] @ np.array([right, near]) / max(1e-9, distances[i] * h)
        if distances[i] > 60 or h < 3 or gain < 2 or cosine < .7:
            continue
        label = ('right' if right > 0 else 'left') if abs(right) >= abs(near) else ('near' if near > 0 else 'far')
        sliding[label] += 1
        if (closing - 8 - i) % 8:
            continue
        counts[label] += 1
        command = axes @ (target_xyz[i + 7 - first, :2] - xyz[i, :2])
        if all_directions:
            component = 0 if label in ('left', 'right') else 1
            sign = 1 if label in ('right', 'near') else -1
            grid_windows.append(dict(
                direction=label, frame=i, start_s=round(relative[i], 3), end_s=round(relative[i+8], 3),
                start_axis_error_mm=round(sign*offset[i, component], 2),
                end_axis_error_mm=round(sign*offset[i+8, component], 2),
                directed_move_mm=round(sign*(right, near)[component], 2), gain_mm=round(gain, 2),
                directed_command_mm=round(sign*command[component], 2),
                z_mm=round(xyz[i+8, 2]-xyz[i, 2], 2)))
        if label == 'right' and offset[i, 0] > 0:
            rightward.append(dict(frame=i, start_s=round(relative[i], 3), end_s=round(relative[i + 8], 3),
                                  right_mm=round(right, 2), gain_mm=round(gain, 2),
                                  left_offset_mm=round(offset[i, 0], 2),
                                  end_left_offset_mm=round(offset[i + 8, 0], 2),
                                  near_mm=round(near, 2), z_mm=round(xyz[i + 8, 2]-xyz[i, 2], 2),
                                  command_right_mm=round(command[0], 2)))
    result = dict(id=episode.name, hash=hashlib.sha256(sidecar).hexdigest(), frames=len(rows), first=first,
                close_frame=closing, close_s=round(relative[closing], 3), contact_frame=contact,
                first_left_offset_mm=round(offset[first, 0], 2), first_near_error_mm=round(offset[first, 1], 2),
                counts=dict(counts), sliding=dict(sliding), rightward=rightward,
                max_target_mm=round(float(np.nanmax(goal)), 2))
    if all_directions:
        result['grid_windows'] = grid_windows
        result['release_seen'] = bool(np.any(goal[contact + 1:] > 55))
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('ids', nargs='+')
    cli.add_argument('--all-directions', action='store_true')
    args = cli.parse_args()
    diagnostics = args.root / 'offline_diagnostics'
    geom = read(diagnostics / 'b1_vision_contrasts_20261124/final.json')['geometry']
    right, near = np.array(geom['table_map'])[:2]
    right /= np.linalg.norm(right)
    near -= near @ right * right
    near /= np.linalg.norm(near)
    path = diagnostics / 'b1_spatial_ablation_20261121_2034/fit_gripper.py'
    cfg = read(args.root / 'piper_test_console_pika_b1_full_v1/profiles.json')['B1-ode50-spatial-20261201']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg['alignment']['spatial_envelope']['geometry_sha256']
    fk = runpy.run_path(str(path))['flange']
    results = [classify_episode(args.root / 'recordings' / name, fk, geom['tip_mm'], np.stack([right, near]), args.all_directions)
               for name in args.ids]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
