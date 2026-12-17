"""Recheck the shareable aggregate without access to the robot or images."""
from pathlib import Path
import math,json,hashlib
d=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
for name,h in d['code'].items():
    data=Path(__file__).with_name(name).read_bytes()
    compile(data,name,'exec')
    assert hashlib.sha256(data).hexdigest()==h
r=d['summary']['runs']
assert len(r)==4 and sum(t['n']for t in r)==1257
assert all(t['missing']==0 and 'STOP' in t['end'] for t in r)
assert all(t['events'].keys()=={'session_changed','reuse','horizon'} for t in r)
assert all(x['steps']==y['n'] and x['err']<1e-6 for x,y in zip(d['branches'],r))
assert [t['bad_samples']for t in r]==[0,0,1,0]
assert d['summary']['reference']['usb_word']==r[2]['end_motor'][-1][3]
assert r[2]['end_motor'][-1][0]>90 and max(u[6] for t in r for u in t['switches'])==55
assert d['sensitivity']['seconds_after_second'][0]>max(r[i]['remaining']for i in (1,3))
for x in r[1:]:
    assert abs(x['switches'][1][3][1]-x['first_release'][3][1]-x['out_y_mm'])<.02
    assert all(i%8==0 for i in x['reclose'])
def mean(x):return sum(x)/len(x)
for group in ('index','height'):
    for c in (0,1):
        if group=='index':
            arr=[math.dist(pts[-1][:2],alt[c][:2]) for tr in d['branches'] for _,pts,alt,_ in tr['rows'] if alt]
        else:
            arr=[math.dist(base[:2],alt[c][:2]) for tr in d['sensitivity']['trials']for _,_,_,base,alt in tr['same_height']]
        assert len(arr)==14
        print(group, c, round(mean(arr),3))
print('Four execution logs, telemetry anomaly, replays and timing checked')
