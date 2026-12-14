"""Recompute counts and cross-check code and release digests, using only summaries."""
import json
import hashlib
from pathlib import Path

here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_bytes())
d=read('evidence.json')
old=read('../piper_b3_obs55_p0_20261214/evidence.json')
for f,h in d['script_hashes'].items():
    src=(here/f).read_bytes().replace(b'\r\n',b'\n')
    compile(src,f,'exec')
    assert hashlib.sha256(src).hexdigest()==h,f
ins=d['install']
ui=d['ui_at_open']
v=d['archive_check']
live=d['live_check']
assert ins['profile']==v['profile']==ui['selected']==live['profile']
assert ins['weights']==v['sha256']==old['fit_b']['scores']['lock']['weight']
for f in ['i1_policy.py','runner.py','p0_rgb.py','reacquire.py']:
    assert ins['installed'][f]==old['integration']['adapter_sha'][f]
assert ins['previous_unchanged']==17 and ins['total']==18
assert d['original_other_profiles_equal'] and d['only_new_uses_recovery'] and d['unchanged_usb_and_recording']
assert ui['mode']=='idle' and ui['shown'] and ui['options'][-1]['version']==ins['version']
assert all(k['preview_enabled'] and '30 mm' in k['detail'] and '55 mm' in k['detail'] for k in ui['options'])
assert sum(row['windows'] for row in v['windows'])==1478 and len(v['windows'])==8
assert sum(row['steps'] for row in v['field'])==581 and len(v['field'])==4
assert all(row['max_position_mm']<.001 and row['max_rotation_deg']<.001 for row in v['windows']+v['field'])
assert v['class_mismatches']==v['stage_mismatches']==v['width_mismatches']==0
assert v['native_can_offline_verified'] and v['intent_target_mm']==[55,30,30,55]
assert live['transport']['opcode']=='0x17' and live['exec_events']==live['tx']==live['usb_position_writes']==0
assert live['binary']['close_mm']==30 and live['binary']['open_mm']==55 and live['binary']['midpoint_mm']==50
assert live['verified_windows']==358 and live['replans']==46 and live['closed_as_preview']
assert [s['verified'] for s in d['readonly_logs']]==[359,358]
assert all(s['outcome']=='preview' and not s['missing'] and s['widths']=={'55.0':s['verified']} for s in d['readonly_logs'])
r=d['realrecovery']
assert r['mode']=='preview' and r['recomputed'] and r['offset']==0 and r['images']==8 and r['short_suffix']==7
assert all(g['max_device_counter_gap']==1 and g['max_interval_ms']>100 for g in r['gaps'].values())
print('PASS | 17 retained + 1 new | test 1478 | archived 581 | preview 359 + 358 | no execution')
