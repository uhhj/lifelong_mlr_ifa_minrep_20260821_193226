"""Recompute the spatial ODE run's failure timeline from the saved inputs and feedback."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
STAMP_KEYS = (4606048896368760, 4606049963795562, 4606050697986714, 4606051098151490, 4606051132758003)


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute(folder):
    sources = {key: folder / (key + '_private.jsonl') for key in ('policy', 'inputs', 'pika')}
    main, inputs, usb = (read_lines(p) for p in sources.values())
    start = next(r for r in main if r['event'] == 'gripper_stable')
    header = main[0]
    profile = header['policy']
    stop = next(r for r in usb if r['event'] == 'stop_requested')
    stop_text = main[-1]['detail']
    assert stop_text == stop['detail'] and main[-1]['event'] == 'end' and main[-1]['outcome'] == 'aborted'
    cut = re.search(r'目标高度 ([-\d.]+) mm 低于示教下限 ([-\d.]+) mm', stop_text)
    threshold = profile['alignment']['spatial_envelope']
    assert cut and float(cut[2]) == round(threshold['minimum_tcp_z_mm'], 2)
    sent = [r for r in main if 'sent' in r]
    assert [r['stamp'] for r in sent] == sorted({r['stamp'] for r in sent})
    confirmed = [r for r in usb if r['event'] == 'arm_target_sent']
    assert Counter(r['prediction_ns'] for r in confirmed) == Counter({r['stamp']: 3 for r in sent})
    rejected = [r for r in inputs if r.get('mode_at_query') == 'execute' and r['stamp'] > sent[-1]['stamp']]
    assert len(rejected) == 1
    missed = rejected[0]
    assert not any(r['prediction_ns'] == missed['stamp'] for r in confirmed)

    geometry = folder / 'kinematics_private.py'
    assert sha(geometry) == threshold['geometry_sha256']
    flange = runpy.run_path(str(geometry))['flange']
    calibration = folder / 'calibration_private.json'
    matrix = np.array(read(calibration)['overhead_matrix'])

    def tcp(q):
        p = flange(np.rad2deg(q[:6]))
        return p[:3, 3] + p[:3, :3] @ threshold['flange_tip_mm']

    def xy_error(uv, xyz):
        target = np.r_[uv, 1.] @ matrix
        return float(np.linalg.norm(target - xyz[:2]))

    def wall(stamp):
        result = (header['wall_ns'] + stamp - header['mono_ns']) / 1e9
        return datetime.fromtimestamp(result, timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')

    accepted = []
    for r in sent:
        xyz = tcp(r['measured_at_send'])
        vision = r['grasp_alignment']
        raw_z = float(tcp(r['p'])[2])
        sent_z = float(tcp(r['sent'])[2])
        assert abs(sent_z - r['spatial_target_height_mm']) < 1e-9
        accepted.append(dict(stamp=r['stamp'], time_ms=(r['stamp'] - start['mono_ns']) / 1e6, measured_z_mm=float(xyz[2]),
                             raw_z_mm=raw_z, sent_z_mm=sent_z, xy_error_mm=xy_error(vision['block_uv'], xyz),
                             prediction_seen_ms=(r['mono_ns'] - r['stamp']) / 1e6,
                             aligned=vision['aligned'], wrist_box_detected=vision['wrist_box'] is not None,
                             close_intent=r['close_intent'], gripper_goal_mm=r['pika_event_goal_mm'], phase=r['gripper_phase']))

    reads = [r for r in usb if r['event'] == 'pika_usb_read']
    trace_end = next(r for r in usb if r['event'] == 'pika_trace_end')
    assert trace_end['complete'] and trace_end['recorded_reads'] == len(reads) and not trace_end['dropped_reads']
    frames = [f for r in reads for f in r['frames'] if start['mono_ns'] <= f['rx_ns'] < stop['mono_ns']]
    trace_stats = dict(total_reads=len(reads), pre_stop_decoded_frames=len(frames),
                       width_min_mm=min(f['width_mm'] for f in frames), width_max_mm=max(f['width_mm'] for f in frames),
                       states=sorted({f['status'] for f in frames}), dropped_reads=trace_end['dropped_reads'],
                       gripper_target_writes=sum(r['event'] == 'pika_target_sent' for r in usb))
    assert all(r['event'] in {'pika_trace_start', 'pika_usb_read', 'arm_target_sent', 'stop_requested', 'pika_trace_end'}
               for r in usb)
    return dict(profile=header['task'], bundle_sha256=profile['sha256'], weight_sha256=profile['alignment']['base_sha256'],
                source_sha256={**{k: sha(v) for k, v in sources.items()}, 'calibration': sha(calibration)},
                stable_local=wall(start['mono_ns']), stop_local=wall(stop['mono_ns']),
                active_seconds=(stop['mono_ns']-start['mono_ns'])/1e9,
                stop=dict(detail=stop_text, can_sent=stop['can_sent'], arm_ack=stop['arm_ack'], pika_disabled=stop['pika_disabled']),
                starting_z_mm=float(tcp(start['initial'])[2]), can_target_frames=len(confirmed), accepted=accepted,
                rejected=dict(stamp=missed['stamp'], prediction_ms=(missed['predicted_ns']-missed['stamp'])/1e6,
                              raw_z_mm=float(tcp(missed['p'])[2]), bounded_z_mm_from_error=float(cut[1]),
                              configured_floor_z_mm=threshold['minimum_tcp_z_mm']),
                pika=trace_stats, image_evidence={str(k): sha(folder / f'{k}.bmp') for k in STAMP_KEYS})


def verify(evidence):
    install = read(HERE.parent / 'piper_b1_spatial_trial_20261201/installation.json')
    assert evidence['bundle_sha256'] == install['bundle_sha256'] and evidence['weight_sha256'] == install['weights_sha256']
    rows = evidence['accepted']
    assert len(rows) == 66 and evidence['can_target_frames'] == len(rows) * 3
    assert all(r['phase'] == 'approach' and not r['aligned'] and not r['close_intent'] for r in rows)
    assert all(r['gripper_goal_mm'] is None and not r['wrist_box_detected'] for r in rows)
    rejection = evidence['rejected']
    assert rows[-1]['sent_z_mm'] > rejection['configured_floor_z_mm'] > rejection['bounded_z_mm_from_error']
    assert rows[-1]['stamp'] < rejection['stamp'] and evidence['stop']['arm_ack'] and evidence['stop']['pika_disabled']
    assert evidence['pika']['states'] == [64] and evidence['pika']['width_min_mm'] > 0
    assert not evidence['pika']['dropped_reads'] and not evidence['pika']['gripper_target_writes']
    min_distance = min(r['xy_error_mm'] for r in rows)
    max_latency = max(r['prediction_seen_ms'] for r in rows)
    print(f'PASS: {len(rows)} accepted targets, nearest XY {min_distance:.2f} mm, '
          f'last XY {rows[-1]["xy_error_mm"]:.2f} mm, worst accepted latency {max_latency:.2f} ms')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        evidence = compute(Path(sys.argv[1]))
        verify(evidence)
        (HERE / 'evidence.json').write_bytes((json.dumps(evidence, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    else:
        verify(read(HERE / 'evidence.json'))
