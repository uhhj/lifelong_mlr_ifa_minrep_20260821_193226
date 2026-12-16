"""Recheck report counts, source digests, same-horizon comparisons and archived baselines."""
import hashlib,json
from pathlib import Path
D=Path(__file__).parent
def read(k):
    return json.loads((D/k).read_bytes())
a=read('evidence.json')
c=read('comparison.json')
for name,sig in a['hashes'].items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==sig
    compile((D/name).read_bytes(),name,'exec')
assert len(a['hashes'])==9 and len(a['weights'])==5 and all(ok for _,ok in a['weights'])
r={t['id']:t for t in a['trials']}
assert list(r)==list(range(1,14))
assert sum(t['n'] for t in r.values())==1937
assert all(t['agreement']==t['n'] for t in r.values())
assert [i for i,t in r.items() if t['base']['early']]==[6,8,10,13]
assert all(r[i]['context']['early']==r[i]['aligned']['early']==0 for i in range(5,14))
assert all(r[i]['aligned']['first']==None for i in [6,8,10,13])
assert [r[i]['aligned']['first'] for i in range(1,5)]==[2.464,3.03,2.799,2.032]
assert [r[i]['classification']['switches'] for i in [7,9]]==[15,22]
assert [r[i]['context']['switches'] for i in [7,9]]==[3,2]
for i in (7,9,11,12):
    t=r[i]
    z=t['aligned']
    assert z['held']==z['n']==15
    for label,name in [('obs8','tool'),('joint8','absolute')]:
        x=z['directions'][label]
        y=t['same_posterior'][name]
        assert abs(x['out']-y['out'])<.011 and x['strong']==y['closed_out5']
assert [r[i]['aligned']['directions']['obs8']['count'] for i in (7,9,11,12)]==[15,15,15,12]
assert [r[i]['aligned']['directions']['obs8']['strong'] for i in (7,9,11,12)]==[15,11,10,8]
assert all(r[i]['time_only']['directions']['obs8']['strong']==15 for i in [7,9,11,12])
assert sum(r[i]['aligned']['directions']['cmd8']['strong'] for i in (7,9))==5
assert len(c)==6
for tag,v in c.items():
    test=v['matched_eight_step_test']
    assert v['matching_future']['arm']=='tool' and v['matching_future']['gain']==0
    assert abs(test['arm']['tool']['full_mm']-test['arm']['joint']['full_mm'])<.1
    assert all(t['same_posterior']==test['runs'][str(t['id'])] for t in r.values() if t['checkpoint']==tag)
print('PASS: 5 checkpoint digests, 6 task/checkpoint pairs, 1937 actions, 13 field runs, 8-step comparisons')
