"""Check counts and recompute comparisons without original images or checkpoints."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
for f in root.glob('*.py'):
    compile(f.read_bytes(),str(f),'exec')
d=json.loads((root/'evidence.json').read_bytes())
all_runs=d['sessions']
m4,m5=all_runs[:4],all_runs[4:]
assert len(m5)==4 and len(set(a['sha256']for a in all_runs))==8
assert d['verified_install'] and d['preview']['writes']==0
assert sum(a['n']for a in m5)==1862 and sum(a['blocks']for a in m5)==237
for a,r in zip(m5,d['replay']):
    assert a['stop'] and a['missing']==0 and r['n']==a['n'] and r['blocks']==a['blocks']
    assert max(r['max_raw'],r['max_error'])<1.e-5 and not r['grip_diff']
    assert not r['unreplayable']
    print(a['time'],a['n'],a['blocks'],a['cmd'],a['actual'])
for group in (m4,m5):
    pulls=[a for a in group if a['attempts'] and a['attempts'][0]['dy']>100]
    assert len(pulls)==2
    for a in pulls:
        assert a['attempts'][1]['peak']>130 and a['opens'][-1]['to50'] is None
        assert a['opens'][-1]['plus5'] is None
        assert a['opens'][-1]['write_count']==(2 if group is m5 else 1)
for a in [m5[1],m5[3]]:
    assert a['opens'][-1]['remaining']>5 and a['opens'][-1]['current'][2]==-1042
    assert a['writes'][-1][4]=='refresh' and a['writes'][-1][3]==55
assert m5[1]['opens'][-1]['first_motion_to_stop_ms']==22.95
assert m5[0]['opens'][-1]['retry_plus_5_ms']<201
a,b=m5[0]['attempts']
assert a['miss']==b['miss']==1 and b['memory']==a['rod'] and b['retry']==1
assert b['to_train']<a['to_train'] and b['rod'][1]==42
assert len(m5[2]['writes'])==1 and min(v['dy_min']for v in d['extra'])==-24.59
pts=d['replay'][2]['points']
assert len(pts)==4 and all(p['original'][0][1]>0 and p['final'][0][1]<0<p['coordinated'][0][1]for p in pts)
assert not d['ablation']['jaw_changes'] and d['ablation']['tip_delta_mm'][-1]==0
print('Verified eight field records, four matched M5 replays and one width ablation.')
