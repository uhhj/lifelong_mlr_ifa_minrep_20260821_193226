"""Verify the new option with stored RGB/feedback and an isolated dispatch."""

import json
from contextlib import ExitStack
import math
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np


def forbid_hardware(event, args):
    if event == 'socket.__new__' and args[1] == socket.AF_CAN:
        raise AssertionError('Offline validation forbids CAN')
    if event == 'open' and isinstance(args[0], str) and args[0].startswith(('/dev/video', '/dev/tty', '/dev/serial')):
        raise AssertionError('Offline validation forbids camera or serial access')


sys.addaudithook(forbid_hardware)

import runner
from catalog import HERE, WORK, catalog, digest
from spatial_trial_guard import HeightLimit


def verify_inference():
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    key = runner.B1_SPATIAL_GRIP
    profile = catalog()[key]
    assert runner.uses_fixed_grip(key, profile) and profile['end_mode'] == 'stop'
    assert runner.FRESH_NS == 100_000_000 and runner.SAFETY_NS == 500_000_000
    from capture import FrameArchive

    with ExitStack() as stack:
        model = runner.load_policy(profile)
        stack.callback(model.close)
        temp = Path(stack.enter_context(TemporaryDirectory(prefix='b1-spatial-archive-', dir=HERE)))
        archive = stack.enter_context(FrameArchive(temp / 'images'))
        reports = verify_windows(profile, model, archive, torch, cv2)
    path = HERE / f'verified-{key}.json'
    path.write_text(json.dumps(dict(profile=key, sha256=profile['sha256'], windows=reports), indent=2) + '\n')
    print(json.dumps(reports), flush=True)


def verify_windows(profile, model, archive, torch, cv2):
    directory = WORK / profile['dataset']
    selection = json.loads((directory.parent / 'selection.json').read_bytes())
    sys.path.insert(0, str(directory.parent))
    from select_b1 import files

    source = {r['id']: r for r in selection['ranking']}
    metadata = json.loads((directory / 'metadata.json').read_bytes())
    maps = {n: np.load(directory / (n + '.npy'), mmap_mode='r')
            for n in ('state', 'head_camera', 'wrist_camera')}
    episodes = metadata['episodes']
    reports = []
    stamp = 1_000_000_000
    for index, frac in ((0, 0.), (6, .22), (20, .31), (31, .36), (49, .12)):
        episode = episodes[index]
        record = source[episode['id']]
        original = WORK / 'batches/B1_20261123' / record['source']
        assert digest(original / 'alignment.jsonl') == record['alignment_sha256']
        image_files = [files(original, name)[record['first']:] for name in ('overhead', 'wrist')]
        anchor = episode['start'] + round((episode['stop'] - episode['start']) * frac)
        elapsed = []
        first = anchor
        stamp += 1_000_000_000
        for current in range(first, first + 17):
            offset = current - episode['start']
            pictures = [cv2.imread(str(paths[offset])) for paths in image_files]
            q = np.array(maps['state'][current], dtype=np.float32)
            stamp += 33_333_333
            query = dict(q=q.tolist(), execution=0, mode_at_query='preview', previous_sent=None,
                         gripper_phase='approach', feedback_ns=dict(joints_ns=stamp, gripper_ns=stamp))
            pair = [dict(image=image, sequence=current, host_monotonic_ns=stamp,
                         read_started_monotonic_ns=stamp-1_000_000) for image in pictures]
            model.chunk = None
            t0 = time.monotonic_ns()
            pixels = model.prepare_views(pictures)
            value, paths = archive.predict(model, pair, pixels, query, stamp)
            interval = (time.monotonic_ns() - t0) / 1e6
            assert (archive.root / paths['model']).is_file() and paths['model'] == paths['scene']
            if current >= first + 7:
                elapsed.append(interval)
                assert model.trace['ready'] and model.trace['alignment']['applied'] is False
                np.testing.assert_array_equal(model.chunk[0], np.asarray(value, np.float32))
        obs = {role: torch.as_tensor(np.array(maps[col][current-7:current+1]), device='cuda')[None].float() / 255.
               for role, col in (('overhead', 'head_camera'), ('wrist', 'wrist_camera'))}
        obs['agent_pos'] = torch.as_tensor(np.array(maps['state'][current-7:current+1]), device='cuda')[None]
        previous = torch.as_tensor(q, device='cuda')[None]
        with torch.inference_mode():
            expected = model.model.predict_action(obs, a0=previous, eps=torch.zeros_like(previous))['action'][0].cpu().numpy()
        errors = np.abs(model.chunk - expected)
        joint_degrees = float(np.degrees(errors[:, :6]).max())
        width_mm = float(errors[:, 6].max())
        # Same physical tolerances as the console's command acknowledgement.
        assert joint_degrees <= .001 and width_mm <= .001, (joint_degrees, width_mm)
        reports.append(dict(episode=episode['id'], shape=list(expected.shape),
                            max_abs=float(errors.max()), joint_error_deg=joint_degrees, grip_error_mm=width_mm,
                            policy_ms_p50=float(np.median(elapsed)), policy_ms_max=max(elapsed), includes_image_archive=True))
    return reports


def verify_guard():
    profile = catalog()[runner.B1_RELATIVE_GRIP]
    base = catalog()[runner.B1_WRIST_GRIP]
    assert profile['start_range'] == base['start_range'] and profile['duration'] == base['duration']
    assert profile['end_mode'] == 'stop' and runner.uses_fixed_grip(runner.B1_RELATIVE_GRIP, profile)
    assert runner.FRESH_NS == 100_000_000 and runner.SAFETY_NS == 500_000_000
    envelope = HeightLimit(profile)
    dataset = WORK / catalog()[runner.B1_SPATIAL_GRIP]['dataset']
    joints = np.load(dataset / 'state.npy', mmap_mode='r').astype(np.float64)
    poses = envelope.flange(np.rad2deg(joints[:, :6]))
    z = poses[:, 2, 3] + poses[:, 2, :3] @ envelope.tip
    nearest = joints[int(np.argmin(z))].tolist()
    assert abs(envelope.check(nearest) - envelope.floor) < 1e-8
    lower = np.tile(nearest, (12, 1))
    lower[:, :6] += np.vstack((np.eye(6), -np.eye(6))) * math.radians(.1)
    offset = np.stack([envelope.flange(np.rad2deg(p[:6])) for p in lower])
    low = lower[(offset[:, 2, 3] + offset[:, 2, :3] @ envelope.tip).argmin()].tolist()
    try:
        envelope.check(low)
    except ValueError as exc:
        assert '低于示教下限' in str(exc)
    else:
        raise AssertionError('Unsafe lower target escaped')
    output, requests = [], []
    clock = time.monotonic_ns()
    state = SimpleNamespace(active=False, ready=lambda when: None, observation_sample=lambda when: (nearest, when))
    arm = SimpleNamespace(command=lambda target, _: requests.append(target))
    session = runner.Session(state, arm, output.append, clock, b3_tracking=True, profile=profile)
    session.gripper = SimpleNamespace(verify_feedback=lambda current: None, trace=None)
    session.previous = nearest
    session.started = session.last_sent = clock - 30_000_000
    for test in ('preview', 'valid', 'below_floor'):
        sample = clock + {'preview': 1, 'valid': 2, 'below_floor': 3}[test]
        session.requested = sample
        proposal = low if test == 'below_floor' else nearest
        msg = dict(p=proposal, q=nearest, stamp=sample, full=True, gate_execution=session.started,
                   close_intent=True, tip_xyz_mm=[0., 0., 0.], grasp_alignment=dict(stamp=sample, aligned=False))
        state.active = test != 'preview'
        if test == 'below_floor':
            session.last_sent -= 30_000_000
        try:
            session.prediction(msg, sample)
        except ValueError as exc:
            assert test == 'below_floor' and '低于示教下限' in str(exc)
        else:
            assert test != 'below_floor'
        assert len(requests) == int(test != 'preview')
    assert session.placement.aligned_ticks == 0
    result = dict(single_mock_send=len(requests), preview_sends=0, low_target_sends=0,
                  gripper_intent_blocked=True, watchdog_ms=500, freshness_ms=100, floor_mm=envelope.floor)
    (HERE / 'relative_guard_check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    {'infer': verify_inference, 'guard': verify_guard}[sys.argv[1]]()
