"""Recompute the comparisons in the field report from numeric audit records."""
import json
import hashlib
from pathlib import Path
from statistics import median

here=Path(__file__).resolve().parent
d=json.loads((here/'evidence.json').read_bytes())
code=(here/'audit.py').read_bytes()
assert hashlib.sha256(code).hexdigest()==d['audit_sha256']
compile(code,'audit.py','exec')
rs=d['runs']
assert [r['run'] for r in rs]==list(range(1,11))
assert [r['variant'] for r in rs]==['OBS35']*5+['JP010']*5
assert all(r['steps']==r['checked_steps'] and r['end']['stop'] for r in rs)
assert sum(r['steps'] for r in rs)==1819
def ids(cond):
    return [r['run'] for r in rs if cond(r)]
assert ids(lambda r:'first' not in r)==[1]
assert ids(lambda r:r['end']['last_history']==1)==[1,3,7,9]
assert ids(lambda r:r['end']['camera_delta']['external'][0]==2)==[3,7,9]
assert ids(lambda r:'开度超出' in r['end']['reason'])==[4,6,8,10]
assert ids(lambda r:r['end']['last_query_mm']<0)==[4,6]
assert ids(lambda r:'现场结束' in r['end']['reason'])==[2,5]
def sample(r,j):
    return next(row for row in r['sample'] if row[0]==j)
for r in rs[1:]:
    assert r['first']<r['post']
    assert r['switches'][1][0]==r['first'] and r['switches'][1][2:3]==[30] and r['switches'][1][-1]=='J35'
    assert sample(r,r['first']-10)[2]==r['pre10']
    assert 0.399<=sample(r,r['first']+12)[1]<=0.402
    assert sample(r,r['first']+12)[2:]==[r['plus12'],r['current12'],70 if r['run']==4 else 30]
assert rs[3]['switches'][-1][0:3]==[97,3.202,30]
assert rs[3]['end']['tail'][0][0]==236 and rs[3]['end']['tail'][0][2:]==[66.79,-1044,30]
stuck=[2,4,6,8,9,10]
assert ids(lambda r:r.get('plus12',0)>60)==stuck
assert ids(lambda r:'post' in r and sample(r,r['post'])[3]<-1000)==stuck
assert ids(lambda r:r.get('under60_s',None) is not None and r['under60_s']<0.25)==[3,5,7]
for key,values in d['training'].items():
    assert len(values)==50
    assert abs(median(values)-d['quantiles'][key][3])<.01
assert sum(w>=65 for w in d['training']['pre10'])==4
assert min(r['pre10'] for r in rs[1:])>max(d['training']['pre10'])
r3=rs[2]
assert d['onsite']['autonomous_reposition_confirmed']
path={x[0]:x for x in r3['path_since_close']}
assert [s[2] for s in r3['switches']]==[70,30,70,30,70,30,70,30]
assert abs(path[341][5][0]-path[319][5][0]-30.56)<.01
assert abs(path[439][5][0]-path[415][5][0]-.28)<.01
print('10 executions, 1819 sent steps, 9 handoffs, 6 wide-gap cases',stuck)
print('Pre-closure width medians in mm',median(d['training']['pre10']),median(r['pre10'] for r in rs[1:]))
print('Third trial nominal outward displacement, steps 319 to 341',round(path[341][5][0]-path[319][5][0],2))
