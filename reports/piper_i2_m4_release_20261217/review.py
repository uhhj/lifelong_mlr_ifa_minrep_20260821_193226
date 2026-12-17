"""Digest and numerical crosschecks on lightweight reports only."""
from pathlib import Path
import ast,json,hashlib
root=Path(__file__).parent
r=json.loads((root/'evidence.json').read_bytes())
for k,sha in r['files'].items():
    assert Path(k).name==k and k.endswith('.py')
    data=(root/k).read_bytes()
    ast.parse(data)
    assert hashlib.sha256(data).hexdigest()==sha,k
assert len(r['station_unchanged'])==10
assert r['configuration']==dict(gripper_transport='pika_usb17',duration=23,gripper_close_mm=5,gripper_open_mm=55)
assert r['fit']['original']==r['context']['original']==20202
assert r['fit']['episodes']==50
trial=['150612','150738','150856']
assert sum(r['base'][k]['steps']for k in trial)==1598
assert all(r['base'][k]['max_error']==0 for k in trial)
for k,v in r['stream'].items():
    assert v['steps']==r['base'][k]['steps'] and v['grip_differences']==0 and v['max_rad']<1e-5
assert len(r['stream'])==11
f=r['field_m4']
for k in trial:
    assert all(x['fault'] is None and x['n_checked']==r['base'][k]['steps']-1 for x in f[k].values())
for k in trial[::2]:
    a=f[k]['M4']
    assert a['send_xyz_diff_mm']==0 and a['recloses']==a['closed_before']==0
    assert a['first']+a['open_steps']==r['base'][k]['steps']
    assert r['swaps'][k]['other_wrist'][1]==40
    assert r['swaps'][k]['demo_wrist'][1]==200
    assert all(s['M4']['open']==s['M4']['n'] for s in r['stress'][k] if not s['shift'])
assert f[trial[1]]['M3']['after_empty_closed']==60
assert f[trial[1]]['M4']['after_empty_closed']==0
assert f[trial[1]]['M4']['send135'][2]>f[trial[1]]['M4']['xyz_at_128'][2]
sel=r['m4_selection']
assert sel['table'][sel['name']]['cost']==min(d['cost'] for d in sel['table'].values())
for key in ('M3','M4'):
    d=r['m4_test']['summary'][key]
    assert d['blocks']==411 and d['early_drop']==0
    assert sum(q['release_open']for q in r['m4_test']['episodes'][key])==d['release_open']
    print(key,d['release_open'],d['release_n'],sum(map(abs,d['events']))/8)
s=r['segments']['phases']
assert sum(x['total'] for n,x in s.items()if n!='release')==2965
assert sum(x['changed'] for n,x in s.items()if n!='release')==0
assert s['release']['changed']==11
print('M4 file integrity, original guard replay, wrist interventions and split checks passed')
