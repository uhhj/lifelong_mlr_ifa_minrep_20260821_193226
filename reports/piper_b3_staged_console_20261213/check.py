"""Validate the exported evidence without importing the robot SDK or loading weights."""
from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
for name,expected in d['code'].items():
    raw=(root/'code'/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected
    compile(raw,name,'exec')
a=d['setup']
assert d['code']['b3_state5_policy.py']==a['adapter']
assert d['installed']['unchanged']==15 and d['installed']['total']==17 and d['installed']['runner_unchanged']
assert d['ui']['shown'] and d['ui']['mode']=='idle' and d['ui']['selected']==a['entries']['OBS']['key']
assert {opt['version'] for opt in d['ui']['options'] if opt['preview_enabled']}=={x['version'] for x in a['entries'].values()}
assert set(d['variants'])=={'OBS','splice'}
assert a['entries']['splice']['sha256']==a['base_post']!=a['entries']['OBS']['sha256']
total=0
for variant,data in d['variants'].items():
    v,l,m=data['offline'],data['live'],data['mock']
    assert v['profile']==l['profile']==a['entries'][variant]['key']
    assert v['sha256']==a['entries'][variant]['sha256']
    assert (v['front_sha256'],v['post_base_sha256'])==(a['front'],a['base_post'])
    assert v['predictor_sha256']==a['adapter'] and v['runner_sha256']==a['runner']
    assert v['branch_state_dicts_equal'] and v['reset_tests'] and v['old_models_checked']
    assert v['class_mismatches']==v['width_mismatches']==v['stage_mismatches']==0
    test=v['windows']
    runs=v['field']
    assert len(test)==8 and sum(x['windows'] for x in test)==1478
    assert len(runs)==4 and sum(x['steps'] for x in runs)==581
    assert (runs[0]['first'],runs[0]['transfer'],runs[0]['reopens'])==(93,96,0)
    assert all(r['first'] is None and r['transfer'] is None for r in runs[1:])
    assert sum(x['post'] for x in test)==117 and sum(x['post'] for x in runs)==12
    assert sum(x['front']+x['post'] for x in test)+sum(x['blocks'] for x in runs)==267
    assert sum(v['classes'])==8*267
    assert max(max(r['max_position_mm'],r['max_rotation_deg']) for r in test+runs)<.001
    assert v['intent_target_mm']==[70,30,30,70] and l['transport']['opcode']=='0x17'
    assert m['mock_switches']==[70,30,70] and m['preview_writes']==m['can_gripper_targets']==0
    assert l['closed_as_preview'] and l['live_prediction'] and l['rx']>0
    assert l['full_predictions']==l['prior_checked']==l['verified_windows']>0
    assert l['tx']==l['usb_position_writes']==l['exec_events']==l['missing_state_windows']==l['post_steps']==0
    assert l['slave_not_ready'] and l['last_status_code']=='0000010001000000'
    total+=l['verified_windows']
    print(variant,l['verified_windows'],'preview windows,',l['replans'],'replans')
assert total==710
print('Offline and read-only checks passed. No physical execution. Arm not ready at preview end.')
