from pathlib import Path
import json,hashlib
root=Path(__file__).parent
d=json.loads((root/'evidence.json').read_bytes())
for k,digest in d['hashes'].items():
    if k.endswith('.py'):
        code=(root/k).read_bytes()
        compile(code,k,'exec')
        assert hashlib.sha256(code).hexdigest()==digest,k
v=d['aligned_selection']
assert min(v['scores'],key=v['scores'].get)==v['best']
assert d['audit']['params']==v['params']
assert sum(d['audit']['stage_counts'])==d['audit']['train_windows']==20202
assert d['audit']['split']==dict(train=50,val=8,test=8)
for f in d['aligned_field']:
    assert f['old_error_rad']<1e-5 and len(f['rows'])==f['chunks']
    for seq in f['switches']:
        assert set(row[-1] for row in seq)<={5,55}
    r=[e for e in f['rows'] if 64<=e['i']<=104]
    assert len(r)==6
    for k in range(4):
        assert abs(sum(e['dist'][k]for e in r)/len(r)-f['approach']['mean_mm'][k])<=.0011
        if k:
            for field,label in [('z','down'),('dist','nearer')]:
                assert sum(e[field][k]<e[field][0]for e in r)==f['approach'][label][k-1]
assert sum(f['steps']for f in d['aligned_field'])==673
assert len(d['width55'])==8
for model,record in d['aligned_test'].items():
    assert len(record['times'])==8 and record['n']==411
    for (n,mae),events in zip(record['events'],zip(*record['times'])):
        errors=[abs(e) for e in events if e is not None]
        assert len(errors)==n and abs(sum(errors)/n-mae)<.001
print('Source hashes, split, 673 steps, directional results and timing checked')
assert all(len(t['switches'][1])==1 for t in d['aligned_field'])
assert all(t[0]['peak_rad']<1e-5 for t in d['command_test'])
assert sum(len(t[1]['faults']) for t in d['command_test'])==2
base=[j[2][-1] for t in d['tracking']for j in t[0]]
assert abs(sum(base)/len(base)-4.389)<.001
assert all(j[2][0]>j[2][1] and j[2][3]>j[2][4]for t in d['tracking']for j in t[1])
print('Short response check and recorded-feedback exceptions verified')
