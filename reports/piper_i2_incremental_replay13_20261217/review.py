"""Check published aggregates and table with no model or private dataset."""
from pathlib import Path
import json,hashlib
base=Path(__file__).parent
def get(k):return json.loads((base/k).read_bytes())
data=get('scores.json')
evidence=get('verification.json')
for f,h in evidence['source'].items():
    assert hashlib.sha256((base/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
m=evidence['manifest']
assert len(data)==13 and sum(m['n'])==1200 and len(set(a['hash']for a in m['epochs'].values()))==13
assert sum(n for row in m['epochs'].values() for n,err,edges in row['checks'] if err==edges==0)==496
md=(base/'README.md').read_text(encoding='utf-8')
for e,row in data.items():
    assert evidence['sample'][e]==dict(n=25,max_mm=[0,0])
    w=evidence['width'][e]
    for key in ['210','474']:
        assert w[key]['match']==0 and w[key]['n']==45 and w[key]['peak']<50
    f=row['field'];g=row['reference'];t=evidence['timing'][e]
    assert sum(x['n'] for x in row['cases'])==245
    assert row['approach_open']==sum(x['approach_open'] for x in row['cases'])
    assert f['axial']==sum(x['pull']['axial']for x in row['cases'][:2])
    assert f['hold']==60 and g['pull']['hold']==60
    assert f['axial']<=f['held_out']<=f['hold']
    assert g['pull']['longest']<=g['pull']['axial']<=g['pull']['out']
    cells=['E'+e,row['approach_open'],t['first_s'],f['axial'],f['mean_side'],g['pull']['axial'],
           g['pull']['longest'],g['grip_cube'][0],g['carry'][0],t['cube'][1],g['push_closed']]
    assert '| '+' | '.join(map(str,cells))+' |' in md
assert max(data,key=lambda k:data[k]['field']['axial'])=='15'
assert max(data,key=lambda k:data[k]['reference']['push_closed'])=='5'
print('13 checkpoints, 15600 predictions, 325 independent checks, 496 logged matches, 2 release sensitivity tests per checkpoint')
