"""Verify deployment evidence and recompute the preview decision from aggregate observations."""
import hashlib
import json
from pathlib import Path


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def source_digest(file):
    return hashlib.sha256(file.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def audit(directory):
    install = read(directory, 'relative_installation.json')
    key = install['profile']
    evidence = 'verified-' + key + '.json'
    inference = read(directory, evidence)
    assert install['bundle_sha256'] == inference['sha256']
    assert len(inference['windows']) == 6 and install['existing_choices'] == 12
    for name in (evidence, 'relative_ode_trial.py', 'relative_station_ik.py'):
        assert source_digest(directory / name) == install['installed'][name]
    policy = directory.parent / 'piper_b1_relative_action74_20261202' / 'relative_policy.py'
    assert source_digest(policy) == install['installed'][policy.name]
    for row in inference['windows']:
        assert row['shape'] == [8, 7] and row['includes_image_archive']
        assert row['joint_error_deg'] <= .001 and row['grip_error_mm'] <= .001
        assert 0 < row['policy_ms_p50'] <= row['policy_ms_max'] < 100
    guard = read(directory, 'relative_guard_check.json')
    assert guard['single_mock_send'] == 1 and guard['preview_sends'] == guard['low_target_sends'] == 0
    assert guard['gripper_intent_blocked'] and (guard['watchdog_ms'], guard['freshness_ms']) == (500, 100)
    ik = read(directory, 'ik_check.json')
    assert ik['fractions_equal'] and ik['gripper_equal'] and ik['max_joint_error_deg'] <= .001
    assert sum(ik['counts'].values()) == ik['targets'] and 0 < ik['counts']['0.5'] < ik['targets']
    live = read(directory, 'live_snapshot.json')
    assert live['profile'] == key and live['bundle_sha256'] == install['bundle_sha256']
    assert live['installed_files_match_receipt'] and live['end_mode'] == 'stop'
    assert live['observed_sends'] == 0 and live['events'].get('preview') == 1
    count = live['recent_plans']
    if count:
        assert count <= live['distinct_preview_plans'] <= live['archived_frames']
        assert live['recent']['all_images_present']
        for name in ('far_offset_mm', 'eighth_step_far_mm', 'eighth_step_distance_reduction_mm'):
            metric = live['recent'][name]
            assert 0 <= metric['positive'] <= count and metric['min'] <= metric['median'] <= metric['max']
    second = read(directory, 'second_snapshot.json')
    for item in (live, second):
        assert item['bundle_sha256'] == install['bundle_sha256'] and item['installed_files_match_receipt']
        assert item['observed_sends'] == 0 and item['recent_plans'] == 20
        assert item['recent']['all_images_present'] and item['events'].get('prediction', 0) > 20
        assert all(item['recent'][field]['positive'] == 20 for field in (
            'far_offset_mm', 'eighth_step_far_mm', 'eighth_step_distance_reduction_mm'))
    assert live['session'] != second['session']
    field = read(directory, 'field_end.json')
    assert field['session'] == second['session'] and field['confirmed'] == 1
    assert field['gripper_phase_counts'] == {'approach': field['actual_dispatches']}
    assert 0 < field['close_intent_frames'] < field['actual_dispatches'] and 'STOP' in field['detail']
    assert field['pika_event_goals'] == field['intent_frames_with_alignment'] == 0
    print(f"{key}: 6 archived windows, {ik['targets']} solver targets, 20 recent plans per preview in 2 sessions")


if __name__ == '__main__':
    audit(Path(__file__).resolve().parent)
