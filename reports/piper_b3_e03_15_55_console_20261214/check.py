"""Local consistency of release, playback and on-site preview evidence."""
from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_bytes())
d=read('evidence.json')
for k,h in d['script_hashes'].items():
    b=(here/k).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(b).hexdigest()==h
    compile(b,k,'exec')
a=d['installed']
v=d['replay']
p=d['readonly']
u=d['opened']
old=read('../piper_b3_obs55_e03_console_20261214/evidence.json')
runs=read('../piper_b3_obs55_e03_field_20261214/evidence.json')['motion']['results']
assert a['sha256']==v['sha256']==old['install']['weights']
assert a['old_profiles_sha']==old['install']['installed']['profiles.json']
assert a['previous']==18 and a['total']==19 and a['source_unchanged']
assert a['changed_fields']==['version','gripper_close_mm']
assert a['profile']==u['selected']==p['profile']==v['profile']
assert u['shown'] and u['mode']=='idle' and u['options'][-1]['version']==a['version']
assert all(o['preview_enabled'] for o in u['options'])
assert '15 mm 收爪' in u['options'][-1]['detail'] and '30 mm 收爪' in u['options'][-2]['detail']
assert len(v['windows'])==8 and sum(x['windows'] for x in v['windows'])==1478
assert len(v['field'])==4 and sum(x['steps'] for x in v['field'])==581
assert v['native_can_offline_verified'] and v['reset_tests'] and v['old_models_checked']
assert v['class_mismatches']==v['width_mismatches']==v['stage_mismatches']==0
assert v['intent_target_mm']==[55,15,15,55]
r=d['latest_four']
assert len(r)==4
for x,y in zip(r,runs):
    assert x['log_sha']==y['log_sha256'] and x['identical_intents']
    assert x['max_arm_rad']==0 and x['steps']==y['steps']
    assert x['changes']==[[i,15 if width==30 else 55] for i,width in y['changes']]
assert [sum(x[k] for x in r) for k in ('steps','closed','opened','recovery')]==[596,136,460,1]
assert [p['binary'][k] for k in ('close_mm','open_mm','midpoint_mm')]==[15,55,50]
assert p['transport']['opcode']=='0x17' and p['closed_as_preview']
assert p['tx']==p['usb_position_writes']==p['exec_events']==p['missing_state_windows']==0
assert p['verified_windows']==354 and p['by_width']=={'15':0,'55':354} and p['replans']==48
print('PASS | E03 15/55 | 18 kept | 1478 + 581 + 596 replayed | 354 preview | no execution')
