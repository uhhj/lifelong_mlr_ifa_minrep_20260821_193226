"""Recompute E100 release counts and verify evidence without any robot I/O."""
from pathlib import Path
import ast, json, hashlib

base=Path(__file__).resolve().parent
data=json.loads((base/'evidence.json').read_bytes())
for name,sha in data['code'].items():
    contents=(base/name).read_bytes().replace(b'\r\n',b'\n')
    ast.parse(contents)
    assert hashlib.sha256(contents).hexdigest()==sha
assert data['old_unchanged']==30 and data['installed']['deployed_profiles']==33
assert data['old_evidence_unchanged'] and data['modules_unchanged'] and data['backup_verified']
assert len(data['installed']['installed'])==4 and data['installed_verified']
assert data['checkpoint']['epochs']==100 and data['checkpoint']['updates']==269600
assert data['checkpoint']['final_epoch_index']==99
sel={v['profile']:v for v in data['selector']}
assert len(sel)==10
results=data['offline']['tasks']
assert data['offline']['total']==sum(v['inputs'] for v in results.values())==4392
for i,(task,n,lo,hi) in enumerate([('B1',1542,30,70),('I1',1436,30,70),('B3',1414,5,55)]):
    k=f'{task}-MLR-IFA-E100-20261216'
    v=results[k]
    assert v['task_id']==i and v['sha256']==data['checkpoint']['final_sha']
    assert v['sha256'][:12] in sel[k]['details'] and 'E100 ' in sel[k]['details']
    assert '0x17' in sel[k]['details'] and f'{lo} mm 收爪 / {hi} mm 张开' in sel[k]['details']
    assert v['unit_test_mm']==[lo,hi,hi] and v['threshold_mm']==50
    assert v['inputs']==v['close_predictions']+v['open_predictions']==n
    assert v['episodes']==8 and all(w['epoch']==100 and w['window_size']==8 for w in v['windows'])
    assert v['component_differences']==len(v['differing_components'])
    assert v['binary_differences']==len(v['differing_binary'])
previews=data['previews']
assert {v['profile'] for v in previews}==set(results)
assert all(v['commands']==['beat','close'] and not v['active'] for v in previews)
assert all(v.get('write_flags',0)==0 and 'start' not in v.get('events',[]) for v in previews)
print('E100',len(results),'new profiles, 4392 archived predictions,',
      sum(v['binary_differences']for v in results.values()),'binary differences')
for v in previews:
    print(v['profile'],v.get('reported'),v.get('archive_preview_steps'),v['tx_delta'])
