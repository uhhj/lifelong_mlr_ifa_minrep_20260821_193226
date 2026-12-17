"""Audit lightweight summaries, source hashes and baseline identities."""
from pathlib import Path
import json, hashlib
root=Path(__file__).resolve().parent
v=json.loads((root/'evidence.json').read_bytes())
for k,want in v['analysis'].items():
    src=(root/k).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(src).hexdigest()==want,k
    compile(src,k,'exec')
assert v['unchanged'] and len(v['weights'])==11
assert v['split']==[50,8,8] and (v['duration'],v['jaw'],v['opcode'])==(23,[5,55],'0x17')
old=root.parent/'piper_i2_m4_field_20261217/evidence.json'
if old.exists():
    hist=json.loads(old.read_bytes())
    assert [x['sha256'] for x in hist['sessions']]==[r['original']['sha256']for r in v['runs']]
    for name,sha in hist['station_sha256'].items():
        if name in v['station']:assert v['station'][name]==sha
assert len(v['runs'])==4
assert sum(x['original']['blocks'] for x in v['runs'])==253
assert sum(x['original']['n'] for x in v['runs'])==2006
for k,row in enumerate(v['runs'],1):
    before=row['original']
    a=row['methods']['M4']
    b=row['methods']['M5']
    assert row['chunk_replay']==[before['blocks'],b['dy']]
    assert a['n']==b['n']==before['n'] and not b['grip_diff']
    assert before['max_rad']<1.e-5 and before['max_sent']<1.e-6 and not before['jaw_diff']
    assert b['max_speed']<=24.00001 and b['max_gap_deg']<5
    assert [e[0] for e in row['events'] if e[2]=='edge']==before['writes']
    assert all(e[3] in v['jaw']for e in row['events'])
    assert b['dy']>0
    refresh=[e for e in row['events'] if e[2]=='refresh']
    if k in (1,4):
        assert b['max_delta']==0 and b['dy']==a['dy']
        assert len(refresh)==len(row['probe'])==1 and refresh[0][3]==55
        probe=row['probe'][0]
        assert probe['candidate_device_response'] is None and probe['wait']>=1.4
        assert probe['width'][-1]-probe['width'][0]<.1
        assert refresh[0][-1]==row['events'][0][-1]
    else:
        assert a['dy']<0 and not refresh
        for orig,current in zip(a['close'],b['close']):
            assert current['ref']<orig['ref'] and current['projection']<orig['projection']
    print(k,a['dy'],b['dy'],b['max_gap_deg'],len(refresh))
print('Validated replay summaries and identities, no physical outcome inferred.')
