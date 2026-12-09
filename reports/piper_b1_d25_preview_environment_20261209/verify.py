"""Verify the field evidence against the deployed runner revision and the replay."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_bytes())
e=load(root/'现场核对.json')
v=load(root/'regression_receipt.json')
prior=load(root.parent/'piper_b1_d25_station_20261209/policy_receipt.json')
assert e['install']['installed']==e['dependencies']['candidate']==v['replay']['sha256_runner']
assert e['dependencies']['original']==prior['formal_station_files']['runner.py']
assert e['dependencies']['other_paths_preserved'] and e['dependencies']['other_profiles_env_preserved']
records=e['attempts']
assert [r['run'].split('_')[1] for r in records]==['163800','163841','163859']
assert all(r['events']==['preview','end'] and r['inputs_bytes']==0 and r['preview_bytes']>0 for r in records)
assert all(r['error']==v['failure_control']['errors'] for r in records)
assert all(r['dim']==[640,240] and min(r['side_std'])>1 for r in e['decode_using_corrected_worker']['decoded'])
assert v['failure_control']['predictions']==0 and v['failure_control']['preview_image']
assert v['guard']['actual_control_flow'] and v['guard']['fixed_worker_pythonpath'] is None
assert v['guard']['parent_had_distro_pythonpath'] and v['guard']['old_i1_worker_env_unchanged']
new=v['replay']
assert new['predictions']==8 and new['view_bytes_match'] and new['preview_image']
assert new['hardware_handles_opened']==0 and new['max_position_delta_mm']<1e-9 and new['max_rotation_delta_deg']<1e-9
assert new['max_gripper_delta_mm']==0
print('Verified three failures, installed runner digest and eight recorded predictions.')
