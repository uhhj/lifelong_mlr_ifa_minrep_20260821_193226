"""Check only aggregate evidence and published source hashes. No hardware access."""
from pathlib import Path
import json, hashlib
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
d=read(root/'evidence.json')
p=read(root.parent/'piper_i2_e15_approach_20261220'/'integrity.json')
assert d['family']=='MLR+IFA' and d['step']==p['step']==1440 and d['jaw_epoch']==13
assert d['model']==p['sha'] and d['previous_model']==p['frozen'] and d['a23']==p['jaw']
assert d['selected_head']==p['head'] and d['selected']==d['id'] and d['mode']=='idle'
assert d['mm']==[5,30,55] and d['duration']==30 and d['transport']=='pika_usb17'
assert d['window_visible'] and d['station_unchanged_python']==83
assert d['new_profile_fields']==['checkpoint','sha256','version']
r=d['changes']
assert r['backup']==r['old_registry'] and r['unchanged']==146 and r['count']==r['old_count']+1==44
assert set(r['changed'])=={'profiles.json','verified-'+d['id']+'.json'}
for f,h in d['code'].items():
    assert Path(f).name==f and f.endswith('.py')
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
a,b,l=[d[k]for k in ('offline','registered','live')]
assert a['native_can_offline_verified'] and len(a['windows'])==8 and a['n']==3408
for part in (a,b):
    assert part['profile']==d['id'] and part['step_file_sha']==p['jaw'] and part['sha256']==p['sha']
    assert part['source']==d['code']['validate.py'] and part['registry']==r['changed']['profiles.json']
    assert part['n']==sum(z['n']for z in part['windows'])
    assert all(sum(z['counts'])==z['n'] for z in part['windows'])
    assert part['execution']=='mock' and part['hardware_commands']==0 and part['duration']==30
    assert part['dispatch_mm']==[55,5,55,30,55] and len(part['decoded_mm'])==5
    assert all(abs(x-y)<.021 for x,y in zip(part['dispatch_mm'],part['decoded_mm']))
assert len(b['windows'])==3 and b['n']==994
for e,t in zip(b['windows'],p['observations']):
    assert e['same_arm_as_selected'] and e['same_logits_as_a23'] and e['n']==t['n']
    assert e['changes']==[v[2]for v in t['goals']]
assert l['model']==p['sha'] and l['head']==p['jaw'] and l['software']==d['code']['preview.py']
assert l['warmup_lengths']==[2,3,4,5,6,7] and l['n']==l['full_eight']==l['source_windows']-len(l['warmup_lengths'])==162
assert l['events']==dict(preview=1,prediction=162,end=1) and l['gaps']==dict(wrist=0,external=0)
assert l['state']=='preview' and l['closed'] and l['hardware_commands']==0 and l['targets']=={'55':162}
assert set(l['operations'])=={'beat','close'} and l['operations']['close']==1
assert l['ready']==0 and l['displays']==27 and not l['last_ready'] and l['arm_status'].startswith('0x0001')
assert abs((l['n']-1)/l['duration']-l['hz'])<.01 and l['age_ms']==sorted(l['age_ms'])
print('PASS',d['id'],a['n'],b['n'],l['n'],'predictions, no actuation, execution not ready')
