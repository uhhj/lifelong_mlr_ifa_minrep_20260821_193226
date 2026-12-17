"""Recheck the lightweight deployment receipt without loading private data."""
import hashlib,json
from pathlib import Path
from stage import KEYS,OLD,PIN,FILES,proof
base=Path(__file__).resolve().parent
data=json.loads((base/'evidence.json').read_bytes())
for name,h in data['code'].items():
    assert hashlib.sha256((base/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,name
panel=data['panel']
assert panel['count']==data['previous']+2 and data['prior_unchanged']
assert panel['key']==KEYS[1] and panel['mode']=='idle'
assert [x['key']for x in panel['selected']]==[OLD,KEYS[100],KEYS[1]]
assert all(x['verified'] and x['mode']=='idle'for x in panel['selected'])
assert data['live_readback'] and data['backup']=={k:PIN[k] for k in FILES[1:]}
assert data['code'][FILES[0]]==data['installed'][FILES[0]]
for epoch,key in KEYS.items():
    row=data['proofs'][str(epoch)]
    smoke=data['smoke'][str(epoch)]
    assert key==row['profile'] and row['epoch']==epoch==smoke['epoch']
    assert smoke['outputs']==7 and smoke['frames']==8 and smoke['cameras']==2
    assert row['hardware_commands']==smoke['hardware_commands']==0
    assert row['duration']==smoke['duration']==30 and row['native_can_offline_verified']
    assert row['dispatch_mm']==[55,5,55,30,55] and len(row['decoded_mm'])==5
    assert all(abs(x-y)<.021 for x,y in zip(row['decoded_mm'],row['dispatch_mm']))
    assert len(row['windows'])==8 and row['n']==sum(w['n']for w in row['windows'])==3408
    assert all(sum(w['counts'])==w['n'] and min(w['counts'])>0 for w in row['windows'])
    assert row['staged']=={k:data['installed'][k] for k in FILES}
    assert hashlib.sha256((json.dumps(row,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()==data['installed'][proof(key)]
    c=row['compare']
    assert not c['mode_changes'] and not c['jaw_changes'] and c['binary_differences']==0
    assert abs(c['jaw_agree']-c['audit_agree'])<1e-6
    assert abs(c['mae']-c['audit_mae'])<1e-4
    print(epoch,row['n'],c['mae'],c['jaw_agree'],c['arm_max_deg'],c['width_max_mm'])
print('Offline and idle GUI checks only. No robot execution.')
