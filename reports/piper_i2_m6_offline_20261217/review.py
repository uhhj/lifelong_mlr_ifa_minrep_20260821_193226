"""Run with standard Python and the adjacent aggregate evidence only."""
import json
from pathlib import Path
d=json.loads(Path(__file__).with_name('evidence.json').read_text(encoding='utf8'))
assert (d['duration'],d['jaw'],d['opcode'])==(23,[5,55],'0x17')
assert len(d['episodes'])==len(d['arm'])==len(d['timing']['runs'])==4
assert sum(r['n']for r in d['episodes'])==1862 and sum(r['queries']for r in d['episodes'])==237
assert max(r['error']for r in d['episodes'])==0
assert [r['changed']for r in d['episodes']]==[[],[],[],[77,253]]
for rec in d['arm']:
    assert rec['candidate']['speed']<=24.0001 and rec['candidate']['gap']<5
third=d['arm'][2]
assert max(third['base']['local'])<0<min(third['candidate']['local'])
assert third['base']['y1']<third['candidate']['y1']<0
assert all(d['arm'][i]['candidate']['late']==0 for i in [1,3])
assert len(d['registration_check'])==16
t=d['timing']
assert t['history']==[128,52]
h=t['examples'][:6]
assert abs(sum(abs(e[6]-e[7])for e in h)/len(h)-t['handle_mae'])<.00001
for i,run in enumerate(t['runs']):
    original=run['recorded']
    for name,r in run.items():
        if i in (0,2):
            assert r==original
            continue
        assert r['edges'][:-1]==original['edges'][:-1]
        assert abs(r['open']+r['ratio']*r['duration']-r['onset'][1])<.0001
        assert abs(r['open']+r['lead']-original['open'])<.0001
    if i in (1,3):
        assert run['current']['rad']<=t['r90']<run['early']['rad']
        assert original['usb'][1]<original['stop'] and original['status']==[64]
        assert run['current']['onset'][1]<original['onset'][1]
        print(i+1,original['open'],run['current']['open'],run['current']['onset'])
second=t['runs'][1]['recorded']
assert abs((second['stop']-second['first'])*1000-22.95)<.02
assert t['runs'][3]['recorded']['first'] is None
assert t['runs'][1]['current']['onset'][1]<23<t['runs'][3]['current']['onset'][1]
print("Verified offline aggregates. Physical release remains unresolved.")
