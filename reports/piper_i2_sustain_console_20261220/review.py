"""Recompute the public deployment checks from hashes and episode summaries only."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
d=read(root/'evidence.json')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert __debug__ and sha(root/'evidence.json')=='f8cede45ecb56abd21d20542706ef6069f5635a7f73f92a2301683958a75db56'
p=read(root.parent/'piper_i2_balance_20261220'/'provenance.json')
t=p['adapter']
b=read(root.parent/'piper_i2_steady_console_20261220'/'evidence.json')
assert d['step']==t['step']==p['locked']['step']==1560 and t['name']==p['locked']['choice']=='sustain'
assert d['model']==t['weight']==p['verification']['weight'] and d['previous_model']==b['model']
assert d['selected_head']==t['head'] and d['aligned_parent']==t['parent']
assert d['jaw_epoch']==13 and d['a23']==t['jaw']==b['a23']
assert d['mm']==[5,30,55] and d['duration']==30 and d['transport']=='pika_usb17'
assert d['selected']==d['id'] and d['mode']=='idle' and d['window_visible'] and d['preview_available']
assert d['normal_close'] and d['manual_window_unchanged'] and d['old_profiles_intact']
assert not d['live_preview'] and not d['physical_execution']
assert d['new_profile_fields']==['arm_adapter','checkpoint','sha256','version']
r=d['changes']
assert r['count']==r['old_count']+1==45 and r['old_count']==b['changes']['count']
assert r['backup']['profiles.json']==r['old_registry']==b['changes']['changed']['profiles.json']
assert set(r['changed'])=={'runner.py','sustain_predictor.py','profiles.json','verified-'+d['id']+'.json'}
assert d['before_files']==197 and d['after_files']==199 and r['unchanged']==195
for name,h in d['code'].items():
    assert name.endswith('.py') and Path(name).name==name and sha(root/name)==h
    compile((root/name).read_text(encoding='utf-8'),name,'exec')
assert d['code']['sustain_predictor.py']==r['changed']['sustain_predictor.py']
a,c,m=d['offline'],d['registered'],d['mock_dispatch']
assert a['native_can_offline_verified'] and a['targets']==b['offline']['targets']
assert len(a['windows'])==8 and a['n']==3408
for group in (a,c,m):
    assert group['profile']==d['id'] and group['hardware_commands']==0
    assert group['adapter']==d['code']['sustain_predictor.py'] and group['runner']==r['changed']['runner.py']
for group in (a,c):
    assert group['source']==d['code']['validate.py'] and group['sha256']==d['model']
    assert group['registry']==r['changed']['profiles.json'] and group['step_file_sha']==d['a23']
    assert group['execution']=='mock' and group['step']==1560 and group['duration']==30
    assert group['pipeline']['cameras']==2 and group['pipeline']['frames']==8
    assert group['n']==sum(x['n'] for x in group['windows'])
    assert all(sum(x['counts'])==x['n'] for x in group['windows'])
    assert group['dispatch_mm']==[55,5,55,30,55] and len(group['decoded_mm'])==5
    assert all(abs(x-y)<.021 for x,y in zip(group['dispatch_mm'],group['decoded_mm']))
    assert group['latency_ms']==sorted(group['latency_ms'])
assert m['source']==d['code']['dispatch.py'] and len(c['windows'])==len(m['rows'])==6
assert [x['n']for x in c['windows']]==[261,214,172,278,203,704] and c['n']==1832
prior=p['verification']['records']
assert len(prior)==6
for x,y,z in zip(c['windows'],prior,m['rows']):
    assert x['inputs']==y['inputs'] and x['n']==y['rows']==z['windows']
    assert x['component'] and x['embedding'] and x['phase'] and x['same_arm_as_selected']
    assert x['same_logits_as_a23'] and x['max_error_rad']<1.e-10 and z['same_as_projection']
    assert x['targets']==z['target_hash'] and x['changes']==z['goals']
    assert len(z['indices'])+1==len(z['goals']) and set(z['goals'])<=set(d['mm'])
assert c['windows'][-1]['changes']==[55,5,55,30,55,5]
print('PASS',d['selected'],a['n'],c['n'],max(x['max_error_rad']for x in c['windows']),'no actuation')
