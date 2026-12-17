import hashlib,json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'evidence.json').read_bytes())
for k,h in d['code'].items():
    data=(p/k).read_bytes()
    compile(data,k,'exec')
    assert hashlib.sha256(data).hexdigest()==h,k
a=d['stage']
assert d['installed']['i2_aligned_a0.py']==a['adapter_sha256']==d['code']['i2_aligned_a0.py']
assert a['memory_sha256']==d['profile']['sha256']
assert a['runner_sha256']==d['installed']['runner.py']
assert sum(t['steps'] for t in a['field'])==673
assert sum(t['blocks'] for t in a['windows'])==411
assert max(t['max_rad']for t in a['field']+a['windows'])<1e-6
assert a['gripper_transition_differences']==a['hardware_commands']==0
l=d['live']
assert l['tx']==l['exec_events']==l['usb_position_writes']==l['missing_state_windows']==0
assert l['verified_windows']==l['full_predictions']==l['stages']['A0']==359
assert l['transport']['opcode']=='0x17' and a['intent_target_mm']==[55,5,5,55]
assert d['desktop']==d['archived'] and d['desktop']['key']==l['profile']==a['profile']
assert all(d['same'].values()) and d['desktop']['count']==d['old_profiles']+1
assert sum(d[k]['frames']['status']['0001010001000000']for k in ['passive','latest'])==801
print('Verified I2 A0 parity, passive preview and non-ready arm status.')
