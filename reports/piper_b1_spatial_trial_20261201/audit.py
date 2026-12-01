"""Read-only recomputation of the published spatial ODE installation evidence."""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


installation = read('installation.json')
timing = read('inference_check.json')
guard = read('guard_check.json')
training = json.loads((HERE.parent / 'piper_b1_spatial_ode_20261201/metrics.json').read_bytes())
assert installation['weights_sha256'] == training['identity']['candidate_sha256']
assert installation['profile'] == timing['profile'] and installation['bundle_sha256'] == timing['sha256']
assert installation['former_options_preserved'] == 11 and installation['installation_hardware_access'] is False
for local in ('spatial_ode_trial.py', 'spatial_trial_guard.py'):
    assert hashlib.sha256((HERE / local).read_bytes()).hexdigest() == installation['installed_sha256'][local]
assert hashlib.sha256((HERE / 'inference_check.json').read_bytes()).hexdigest() == installation['installed_sha256'][
    f'verified-{timing["profile"]}.json']
assert len(timing['windows']) == 5 and all(row['includes_image_archive'] and row['shape'] == [8, 7] for row in timing['windows'])
ms = max(row['policy_ms_max'] for row in timing['windows'])
assert ms < guard['freshness_ms'] == 100 and guard['watchdog_ms'] == 500
assert max(row['joint_error_deg'] for row in timing['windows']) <= .001
assert max(row['grip_error_mm'] for row in timing['windows']) <= .001
assert guard['gripper_intent_blocked'] and guard['preview_sends'] == guard['low_target_sends'] == 0
assert guard['single_mock_send'] == 1
print(f'PASS installed weight, 5 replay windows, worst elapsed {ms:.2f} ms, preview and height protection')
