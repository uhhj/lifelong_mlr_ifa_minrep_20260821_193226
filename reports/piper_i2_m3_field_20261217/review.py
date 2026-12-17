"""Verify the offline measurements and ablation counts without device access."""
from pathlib import Path
import json,ast
root=Path(__file__).parent
for n in root.glob('*.py'):
    ast.parse(n.read_bytes())
d=json.loads((root/'evidence.json').read_bytes())
a,b,c=d['metrics']['sessions']
assert [v['steps']for v in (a,b,c)]==[689,222,687]
assert sum(v['steps'] for v in d['probe'])==1598
assert all(v['max_error']==0 for v in d['probe'])
assert all(v['missing']==v['outliers']==0 for v in (a,b,c))
assert a['cube_open_steps']==30 and len(a['cube_pulses'])==6
assert max(a['cube_pulses'])<.414<a['open_2mm_s']
assert b['first_min']==5.05 and c['cube_open_steps']==0
assert len(d['skips'][2])==2
for trial,expected in [(1,[26,26,1,130,191,165,172,25,29,19]),(3,[0,0,19,0,157,47,138,0,0,0])]:
    rows=[r for r in d['full'] if r['trial']==trial]
    assert len(rows)==5 and max(v['distance'] for v in rows)<3.4
    counts=[sum(r[k]for r in rows)for k in ('original','other_top','other_wrist')]
    counts+=[sum(sum(r[k])for r in rows) for k in ('demo_top','demo_wrist','demo_low','demo_high')]
    counts+=[sum(r['changes'][j]for r in rows)for j in range(3)]
    assert counts==expected
    print(trial,counts)
print('M3 field replay and release sensitivity verified.')
