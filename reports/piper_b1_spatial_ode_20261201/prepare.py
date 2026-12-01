"""Build masked supervision from the original B1 training archive only."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np


MANIFEST = "130b51e723fe9839ed6986f0d9bcc7b8035e49ffe103cd8847b837607e1227b9"
TRAINER = "31fc393c546c2f67156c139c75cc295e9abca5fddbd175d4a075dfb66ab65285"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    checksum = sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def model_pixels(uv):
    # Cache conversion pads 80 px above and below the 640x480 native image.
    return (np.asarray(uv) + [0., 80.] + .5) / 5. - .5


def phase_axes(feedback_tcp, command_tcp, stamps, goal, closing):
    axis = np.zeros((len(feedback_tcp), 3), np.float32)
    if closing is None:
        return axis
    for frame in range(7, min(closing - 7, len(feedback_tcp) - 8)):
        clock = np.diff(stamps[frame - 7:frame + 9])
        if np.any((clock <= 0) | (clock > 70_000_000)):
            continue
        origin = feedback_tcp[frame]
        actual = feedback_tcp[frame + 8] - origin
        target = command_tcp[frame + 7] - origin
        to_goal = goal[:2] - origin[:2]
        distance = np.linalg.norm(to_goal)
        move = np.linalg.norm(actual[:2])
        if 0 < distance <= 60 and move >= 3 and distance - np.linalg.norm(to_goal - actual[:2]) >= 2:
            toward = to_goal / distance
            if (actual[:2] @ toward) >= .7 * move and (target[:2] @ toward) > 0:
                axis[frame, :2] = toward
        if distance <= 10 and actual[2] <= -3 and move <= abs(actual[2]) * .6 and target[2] < 0:
            axis[frame] = [0., 0., -1.]
    return axis


def prepare(work, out):
    cv2.setNumThreads(1)
    diag = work / 'offline_diagnostics'
    base = diag / 'b1_ode_lerobot_20261123'
    cache = base / 'ode_cache'
    spatial = diag / 'b1_spatial_ablation_20261121_2034'
    points = diag / 'b1_vision_contrasts_20261124'
    marks = diag / 'b1_coordinate_probe_20261125'
    assert digest(base / 'selection.json') == MANIFEST
    assert digest(base / 'code/train_task.py') == TRAINER

    # Only use geometry readers. None opens an attached device.
    sys.path[:0] = [str(spatial), str(points), str(work / 'piper_test_console_pika_b1_full_v1')]
    from annotate import images, vectors
    from block_track import detect
    from fit_gripper import flange
    from b1_alignment_gate import wrist_block

    metadata = read(cache / 'metadata.json')
    selection = read(base / 'selection.json')
    train = set(selection['selected_ids'])
    episodes = metadata['episodes']
    assert metadata['manifest_sha256'] == MANIFEST and len(train) == len(episodes) == 50
    assert train == {item['id'] for item in episodes}
    source = {item['id']: item for item in selection['ranking'] if item['id'] in train}
    annotations = read(points / 'annotations.json')
    overhead = {label['episode']: {**label, **annotations.get(str(label['index']), {})}
                for label in read(points / 'points.json') if label['episode'] in train}
    tips = read(marks / 'labels.json')['jaw']
    jaw_frames = {frame['episode']: (frame['j'], tips[frame['key']])
                  for frame in read(marks / 'frames.json') if frame['episode'] in train
                  and frame['phase'] == 'approach' and frame['key'] in tips}

    tip = np.asarray(read(points / 'geometry.json')['tip_mm'])
    states, commands, stamps = [np.load(cache / (key + '.npy')) for key in ('state', 'command', 'stamps_ns')]
    rows = len(states)
    assert rows == len(commands) == len(stamps) == 9731
    joints = flange(np.rad2deg(states[:, :6].astype(np.float64)))
    feedback_tcp = joints[:, :3, 3] + joints[:, :3, :3] @ tip
    targets = flange(np.rad2deg(commands[:, :6].astype(np.float64)))
    command_tcp = targets[:, :3, 3] + targets[:, :3, :3] @ tip
    uv = np.zeros((rows, 2, 2), np.float32)
    uv_valid = np.zeros((rows, 2), bool)
    wrist_gap = np.zeros(rows, np.float32)
    wrist_valid = np.zeros(rows, bool)
    wrist_reviewed = np.zeros(rows, bool)
    critical = np.zeros((rows, 3), np.float32)
    evidence = {}
    for episode in episodes:
        name, start, stop = (episode[k] for k in ('id', 'start', 'stop'))
        original = source[name]
        record = overhead[name]
        folder = work / 'batches/B1_20261123' / original['source']
        assert digest(folder / 'alignment.jsonl') == original['alignment_sha256']
        count = stop - start
        raw = [json.loads(line) for line in (folder / 'alignment.jsonl').read_bytes().splitlines()]
        first = original['first']
        kept = raw[first:first + count]
        assert np.array_equal(stamps[start:stop], [row['sample_monotonic_ns'] for row in kept]), name
        assert np.array_equal(states[start:stop], vectors(kept, 'feedback')), name
        assert np.array_equal(commands[start:stop], vectors(kept, 'target')), name
        close, contact = record['close'], record['contact']
        if name in jaw_frames:
            frame, point = jaw_frames[name]
            assert 0 <= frame < count
            uv[start + frame, 1] = model_pixels(np.mean(point, axis=0))
            uv_valid[start + frame, 1] = True
        if close is not None and contact is not None and 0 <= contact < count:
            goal = feedback_tcp[start + contact]
            critical[start:stop] = phase_axes(feedback_tcp[start:stop], command_tcp[start:stop],
                                              stamps[start:stop], goal, close)
            distance = np.linalg.norm(feedback_tcp[start:stop, :2] - goal[:2], axis=1)
            gap = feedback_tcp[start:stop, 2] - goal[2]
            wrist_gap[start:stop] = gap
            overhead_images = images(folder, 'overhead')[first:first + count]
            wrist_images = images(folder, 'wrist')[first:first + count]
            assert len(overhead_images) == len(wrist_images) == count
            if record['uv'] is not None:
                known = np.asarray(record['uv'])
                for j in range(min(close, count)):
                    image = cv2.imread(str(overhead_images[j]))
                    candidate = detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    if j == record['frame']:
                        candidate = known
                    if candidate is not None and np.linalg.norm(candidate - known) <= 8:
                        uv[start + j, 0] = model_pixels(candidate)
                        uv_valid[start + j, 0] = True
            eligible = np.flatnonzero((np.arange(count) < close) & (distance <= 65.) & (gap >= -5.) & (gap <= 60.))
            wrist_reviewed[start + eligible] = True
            detected = np.zeros(count, bool)
            for j in eligible:
                found = wrist_block(cv2.imread(str(wrist_images[j])))
                detected[j] = found is not None
            near_hits = np.convolve(detected, np.ones(3), mode='same') >= 2
            wrist_valid[start:stop] = detected & near_hits
        stats = Counter(wood=int(uv_valid[start:stop, 0].sum()), jaws=int(uv_valid[start:stop, 1].sum()),
                        wrist=int(wrist_valid[start:stop].sum()), wrist_reviewed=int(wrist_reviewed[start:stop].sum()),
                        horizontal=int(np.count_nonzero(np.linalg.norm(critical[start:stop, :2], axis=1))),
                        descent=int(np.count_nonzero(critical[start:stop, 2])))
        evidence[name] = dict(stats)

    counts = sum((Counter(item) for item in evidence.values()), Counter())
    assert counts['wood'] and counts['jaws'] and counts['wrist'] and counts['horizontal'] and counts['descent']
    archive = out / 'supervision.npz'
    np.savez(archive, overhead_uv=uv, overhead_valid=uv_valid, wrist_gap=wrist_gap, wrist_valid=wrist_valid,
             wrist_reviewed=wrist_reviewed, critical_axis=critical)
    coverage = dict(manifest_sha256=MANIFEST, trainer_sha256=TRAINER, supervision_sha256=digest(archive),
                    rows=rows, flange_tip_mm=tip.tolist(), counts=dict(counts), episodes=evidence,
                    label_inputs={str(path.relative_to(diag)): digest(path) for path in (
                        points/'annotations.json', points/'points.json', points/'geometry.json',
                        marks/'frames.json', marks/'labels.json')})
    write(out / 'coverage.json', coverage)
    print('SUPERVISION', json.dumps(dict(counts), sort_keys=True), flush=True)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(__file__).resolve().parent)
