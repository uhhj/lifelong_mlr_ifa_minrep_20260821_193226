"""Recompute the published tables with the standard library."""
from pathlib import Path
import json,hashlib,math
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
v=read(root/'verification.json')
for k,h in v['sources'].items():
    assert hashlib.sha256((root/k).read_text().encode()).hexdigest()==h
s=v['selection']
assert v['base']==s['base'] and v['model']==s['sha256']==v['files']['ternary.pt']
assert v['phase'] and v['station_unchanged'] and v['files']['selection.json']==v['field']['selection']
assert sum(s['protocol']['draws'])==30*81*256
assert len(s['curve'])==30 and max(s['curve'],key=lambda e:e['score'])==s['best']
assert s['best']['epoch']==3
for split,x in [(s['splits']['val'],s['best']),(v['test']['split'],v['test']['metrics'])]:
    assert list(map(sum,x['confusion']))==split['counts']
    assert x['expected']==split['events']
    assert math.isclose(x['event_f1'],2*x['matched']/(x['predicted']+x['expected']))
    assert math.isclose(x['score'],.5*x['event_f1']+.3*x['open_close_acc']+.2*x['macro_f1'])
logs=v['field']['rows']
assert len(logs)==8 and sum(x['n']for x in logs)==3913
assert sum(x['n']for x in logs if 'arm_tip_error_mm'in x)==1200
assert all(err==0 for x in logs for key,err in x.items()if 'error'in key)
old=root.parent/'piper_i2_e15_combo_20261218'
expected={
    'base':[6,46,10,[334,0,0,0,0,0,0],[480,0,0,0,0,0,0]],
    'full':[8,120,66,[331,3,2,3,2,1,0],[475,2,2,3,3,0,0]],
    'combo':[6,42,17,[331,3,1,3,3,0,0],[477,3,4,3,3,0,0]],
    'three':[6,79,6,[267,1,0,2,0,2,1],[90,0,0,1,0,1,4]]}
for m,truth in expected.items():
    rows=read(root/(m+'.json'))
    assert [x['total']for x in rows]==[x['n']for x in logs]
    assert sum(x['pre']for x in rows)==990
    if m!='three':
        for x,o in zip(rows,read(old/(m+'.json'))):
            assert all(x[k]==o[k]for k in ('total','first','early','switch','pre'))
            for k in ('handle','cube'):
                if k in x:
                    for a,b in x[k].items():
                        if a in ('fixed','real','until_next'):
                            assert all(o[k][a][j]==val for j,val in b.items())
                        elif a in o[k]:assert b==o[k][a]
    vals=[sum(x['early']>0 for x in rows),sum(x['early']for x in rows),sum(x['switch']for x in rows)]
    for tag,count in [('handle',334),('cube',480)]:
        seg=[x[tag]for x in rows[3:]]
        assert sum(x['hold']for x in seg)==count
        assert all(x['hold']==x['early']+x['wrong_target']+x['held_target']for x in seg)
        ok=[x for x in seg if not x['missed'] and x['held_target']==x['hold'] and x['fixed']['signal']]
        vals.append([sum(x['held_target']for x in seg),sum(x['lost']for x in seg),
            sum(x['next_frame_opens']for x in seg),len(ok),sum(x['real']['reclose']for x in ok),
            sum(not x['fixed']['reclose']for x in ok),sum(x['missed']for x in seg)])
    assert vals==truth,(m,vals)
    print(m,vals)
d=read(root/'decisions.json')
assert len(d)==8 and [x['changes'][0][2] if x['changes'] else None for x in d]==[x['first']for x in rows]
assert sum(any(e[1]==30 for e in a['changes'])for a in d[3:])==1
assert sum(x['cube']['wrong_target']for x in rows[3:])==95
assert sum(x['cube']['early']for x in rows[3:])==295
assert sum(x['handle']['valid_stable']and x['cube']['valid_stable']for x in rows[3:])==1
assert d[3]['changes']==[[525,5,13.476]] and d[3]['peaks'][2]['peak']==.0261
print('Verified')
