"""Check the public aggregates, no images or checkpoint files required."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'evidence.json').read_bytes())
for name,h in d['sources'].items():
    code=(p/name).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(code).hexdigest()==h
    compile(code,name,'exec')
prior=json.loads((p.parent/'piper_b3_obs55_e03_console_20261214/evidence.json').read_bytes())
assert d['new_sha']==prior['install']['weights']
r=d['motion']['results']
q=d['timing']['runs']
s=d['timing']['reference']
assert len(q)==len(r)==4 and sum(x['steps'] for x in r)==596
assert d['field_confirmation']['opened']==[False]*4
assert [x['steps'] for x in r]==[n for n,ok in d['rechecked'] if ok]
assert all(z['field_ended'] and z['stop_feedback'] and not z['missing'] for z in r)
assert all(z['changes'][1][1]==30 and 29.9<z['min_mm']<30.1 for z in r)
assert [x['step_h'] for x in r]==[82,78,82,83]
assert [x['tight_delta'][0] for x in r]==[9.66,6.66,9.55,19.01]
assert [x['reopen_measured'] for x in q]==[.7,None,.7,.867]
assert sum(len(z['recovery']) for z in r)==1
assert r[0]['release']<r[0]['camera']['wrist'][0][0]<r[0]['recovery'][0][1]
assert r[0]['recovery'][0][-2:]==['fresh_after_gap',0]
assert s['n']==44 and s['at_5']['q'][1][:2]==[.63,13.85] and s['at5_target_zero']==42
assert s['at5_lt_25']==42 and s['before_210ms']==1
assert s['reopen_measured']['q'][1]==2.43 and s['reopen_measured']['n']==43
assert [x['at_5'][0] for x in q]==[.2,.6,.2,.133]
assert sum(x['step_81_vs_30_ms']<0 for x in q)==3
assert sum(x['height']>s['tallest'] for x in q)==3
assert sum(len(v) for v in d['paired'])==29
for i,z in enumerate(r):
    blocks={v['step']:v for v in d['paired'][i]}
    if i!=1:
        assert blocks[81]['old'][0]<-5 and blocks[81]['actual'][0][0]>7 and blocks[81]['at_13_7'][0][0]>7
    for v in z['blocks']:
        if v[0] not in blocks:continue
        stats=blocks[v[0]]
        assert v[2]==stats['actual'][1][:len(v[2])]
        if v[1]-v[0]==7:assert v[3]==stats['actual'][0]
    if i!=1:
        trigger=97 if i in (0,2) else 105
        t=next(t for t in d['inputs'][i] if t['step']==trigger)
        assert trigger+t['actual'][1].index('R')==z['changes'][2][0]
        assert 'R' not in t['older_pair'][1]
        assert 'R' in t['older_memory'][1] and 'R' in t['at_13_7'][1]
print('Verified 4 runs, 596 steps, 44 matched demonstrations, 29 paired solves, 3 releases, 1 recovery')
