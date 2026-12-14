"""Recalculate replan and geometric summaries without photographs or models."""
from pathlib import Path
from statistics import median
import json,hashlib

root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
prior=json.loads((root/'../piper_b3_obs55_e03_field_20261214/evidence.json').read_bytes())
assert prior['new_sha']==d['release_hash']
for f,h in d['files'].items():
    b=(root/f).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(b).hexdigest()==h
    compile(b,f,'exec')
g=d['geometry']
assert [z['log'] for z in g['field']]==[z['log_sha256'] for z in prior['motion']['results']]
s=g['demos']
assert len(s)==44 and sum(v['band'] is not None for v in s)==40
assert sum(v['target']==0 for v in s)==42 and sum(v['width']<15 for v in s)==28
assert round(median(v['width'] for v in s),2)==13.85
assert median(v['band'][2] for v in s if v['band'])==365.25
assert d['extra']['historical']['min_feedback']==29.48
p=d['paired']['paired']
assert len(p)==39
assert [median(q[i] for q in p) for i in [1,2,3]]==[393.5,369,365.5]
assert median(q[1]-q[3] for q in p)==20.5
assert median(q[5] for q in p)==14.5
assert [a[2] for a in d['paired']['field']]==[389,437.5,388,392]
assert g['reference']['interpolated']['15']==[336.9,376.8]
assert sum(len(r['blocks']) for r in d['predictions'])==17
for i,(x,gap) in enumerate(zip(d['predictions'],g['field'])):
    assert gap['sensitivity_n']==9 and gap['projection'][2]==d['paired']['field'][i][2]
    assert gap['more_right_than']>=39
    assert abs(gap['scenarios']['extended_middle']['first_under15_2']-.667)<.002
    expected=[103,None,103,107][i]
    for key in ('same_duration','extended_middle','same_average_speed'):
        seq=[(w['step']+w[key][2].index('R')) for w in x['blocks'] if 'R' in w[key][2]]
        assert (seq[0] if seq else None)==expected
    anchor=next(w for w in x['blocks'] if w['step']==81)
    if i!=1:
        assert anchor['actual'][0][0]>=7 and anchor['constant15'][0][0]>=7
        assert all(anchor[k][1][0]>=7 for k in ['same_duration','extended_middle','same_average_speed'])
    assert abs(anchor['extended_middle'][1][0]-[7.42,1.99,8.37,7.45][i])<.01
print('Verified | 4 runs | 44 demonstrations | 39 matched views | 17 solves x 3 speed assumptions')
