"""Verify metadata and summary arithmetic without connecting to the robot."""
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_bytes())
doc=read('evidence.json')
m=doc['manifest']
for name,h in m['source_hashes'].items():
    b=(here/name).read_bytes().replace(b'\r\n',b'\n')
    compile(b,name,'exec')
    assert hashlib.sha256(b).hexdigest()==h,name
assert all(m['source_hashes'][name]==h for name,h in doc['fit']['source'].items())
assert m['residual']==doc['fit']['weight_sha']==doc['test']['weight_sha']
assert m['unchanged']==14
for mm in (12,15):
    assert m['base']==read('../piper_b3_e03_%d_55_console_20261214/evidence.json'%mm)['installed']['sha256']
    assert any(x['first_matches'] and x['mm']==mm for x in m['smoke'])
fit=doc['fit']
assert fit['training_episodes']==50 and fit['train']==3986 and fit['val']==600
assert fit['selected']==min(fit['choices'],key=lambda item:item[-1])
assert fit['val_before']['episodes']==fit['val_after']['episodes']==8
b=doc['test']['before'];a=doc['test']['after']
assert b['n']==a['n']==589 and a['episodes']==8
assert all(a['by_episode'][i][0]<b['by_episode'][i][0] for i in b['by_episode'])
assert b['outward']==a['outward']==[92,92] and a['lateral']>b['lateral']
assert all(a[k]<b[k] for k in ['height','depth','pull_height','pull_lateral','pull_rot','pull_axial','position','rotation'])
runs=doc['field']
base=read('../piper_b3_e03_grip12_field_20261214/evidence.json')['series']
assert len(runs)==len(base)==7 and sum(z['steps'] for z in runs)==1438
assert sum(bool(z['direct_fault']) for z in runs)==5
for z,y in zip(runs,base):
    assert z['sha']==y['log_sha256'] and z['steps']==y['steps']
    assert not z['adapt_fault'] and not z['pose_fault'] and z['original_steps_match']
    assert z['baseline_target_error']==z['first_approach_error']==0
    assert z['changes'][:2]==y['changes'][:2]
    if z['attempts']:
        assert z['inward'] and z['reanchored']>0
        assert z['attempts'][0]['step']>z['changes'][2][0]
    else:assert z['start']=='15:34:44'
assert [v['step'] for z in runs for v in z['attempts']]==[119,129,129,105,129,128]
assert [v['next_close'] for z in runs for v in z['attempts'] if v['next_close']]==[170,185]
assert runs[2]['carry']==[131] and runs[2]['changes']==base[2]['changes']
assert len(doc['complete'])==8 and sum(x['count'] for x in doc['complete'])==1478
assert not any(x['retries'] for x in doc['complete'])
assert len(doc['probe']['offsets'])==25 and all(row[2:]==[6,0] for row in doc['probe']['offsets'])
assert [x[:2] for x in doc['probe']['controls'] if x[4]]==[['recorded',129]]
print('PASS 50/8/8, 589 held-out pose windows, 1478 scheduler steps, 1438 field records')
