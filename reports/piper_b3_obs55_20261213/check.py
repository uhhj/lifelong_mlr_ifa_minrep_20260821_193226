"""Check published hashes, virtual serial results and aggregate recorded trial counts."""
import json,hashlib,struct
from pathlib import Path

here=Path(__file__).resolve().parent
d=json.loads((here/'evidence.json').read_bytes())
for name,h in d['code'].items():
    raw=(here/'code'/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    compile(raw,name,'exec')
s,i,v,l=d['setup'],d['installed'],d['offline'],d['live']
assert i['other_profiles_unchanged']==16 and i['manual_reopened'] and i['old_proxy_exited']
assert i['tx_manual_refresh']==0 and all(i['installed'][k]==h for k,h in s['changed'].items())
assert s['preserved']['runner.py']==v['runner_sha256']
assert s['preserved']['b3_state5_policy.py']==v['predictor_sha256']
assert d['ui']['mode']=='idle' and d['ui']['selected']==l['profile']==v['profile']
assert d['ui']['shown'] and '55 mm 张开' in d['ui']['options'][1]['detail']
assert v['intent_target_mm']==[55,30,30,55]
assert v['reset_tests'] and v['branch_state_dicts_equal']
assert v['class_mismatches']==v['width_mismatches']==v['stage_mismatches']==0
assert len(v['windows'])==8 and sum(x['windows'] for x in v['windows'])==1478
assert len(v['field'])==4 and sum(x['steps'] for x in v['field'])==581
assert sum(v['classes'])==2136
a=d['recent']
assert len(a)==5 and sum(x['steps'] for x in a)==998
assert sum(x['opened'] for x in a)==520 and sum(x['closed'] for x in a)==478
assert all(x['opened']+x['closed']==x['steps'] and x['max_arm_delta_rad']==0 for x in a)
assert d['mock']['mock_switches']==[55,30,55] and not d['mock']['preview_writes']
assert d['tty']['readonly_writes']==0
for k,r in d['tty']['packets'].items():
    opcode,angle,term=struct.unpack('<Bf2s',bytes.fromhex(r['hex']))
    assert opcode==0x17 and term==b'\r\n' and abs(r['width_mm']-int(k))<.02
    if k=='55':assert angle==s['rad']
assert l['binary']['open_mm']==55 and l['binary']['close_mm']==30 and l['binary']['midpoint_mm']==50
assert l['closed_as_preview'] and l['rx']>0 and l['transport']['opcode']=='0x17'
assert l['opened']==l['full_predictions']==l['verified_windows']==359
assert l['tx']==l['exec_events']==l['usb_position_writes']==l['missing_state_windows']==l['post']==0
assert l['slave_not_ready'] and l['status_code']=='0001010001000000'
print('Verified OBS35 only, 520 open and 478 closed on archive, 359 read-only live windows. Arm not ready.')
