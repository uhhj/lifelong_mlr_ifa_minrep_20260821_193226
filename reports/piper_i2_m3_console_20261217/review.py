import hashlib,json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'evidence.json').read_bytes())
for k,h in d['code'].items():
    data=(p/k).read_bytes()
    compile(data,k,'exec')
    assert hashlib.sha256(data).hexdigest()==h,k
a=d['stage']
assert d['installed']['i2_cube_m3.py']==a['adapter_sha256']==d['code']['i2_cube_m3.py']
assert a['memory_sha256']==d['profile']['sha256']
assert a['runner_sha256']==d['installed']['runner.py']
assert sum(t['steps'] for t in a['field'])==1061
assert sum(t['blocks'] for t in a['windows'])==411
assert max(t['max_rad']for t in a['field']+a['windows'])<1e-6
assert a['gripper_transition_differences']==a['hardware_commands']==0
l=d['live']
assert l['tx']==l['exec_events']==l['usb_position_writes']==l['missing_state_windows']==0
assert l['verified_windows']==l['full_predictions']==l['stages']['M3']==361
assert l['transport']['opcode']=='0x17' and a['intent_target_mm']==[55,5,5,55]
assert d['desktop']==d['archived'] and d['desktop']['key']==l['profile']==a['profile']
assert all(d['same'].values()) and d['desktop']['count']==d['old_profiles']+1
assert d['passive']['frames']['status']=={'0001010001000000':401}
assert d['timer']=={'m3':23,'a0':18}
assert a['duration']==23 and d['live']['binary']['close_mm']==5 and d['live']['binary']['open_mm']==55
assert (p/'runner.diff').read_text().count('+        if')==1
print('Verified M3 deployment parity, 23 s, passive preview and non-ready status.')
