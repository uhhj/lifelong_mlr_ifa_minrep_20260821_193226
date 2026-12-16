"""Reconstruct the CSV and check the lightweight statistics without private inputs."""
import csv, io, json, sys, ast, hashlib
from pathlib import Path

folder=Path(__file__).resolve().parent
hashes={
  "replay.py": "dcc4ad29de9862ab23f7652800941b430960daec8491fe012145f29fbb27b6fd",
  "audit.py": "b661bb95e0fe16d7a9669ab04a7a3e3fee9f1acaa4ff11af4d27c725e570e687",
  "score.py": "495f99c9c6dfe3c3efc53b7fd818f4ba6f849735393c8a34148ec6b2a401fef4",
  "positive.py": "25542896023a89d9452b14277a37b0095666da1c75d74e51a3fa6183aeca6bdd"
}
for name,digest in hashes.items():
    src=(folder/name).read_bytes().replace(b'\r\n',b'\n')
    ast.parse(src)
    assert hashlib.sha256(src).hexdigest()==digest,name
d=json.loads((folder/'summary.json').read_bytes())
ms=d['results']
epochs=[4,7,10,13,16,19,22,28,31,40]
assert [m['meta']['epoch']for m in ms]==[m['epoch']for m in d['control']]==epochs
assert len({m['meta']['weights_sha256']for m in ms})==10
assert len({m['meta']['input_sha256']for m in ms})==1
assert ms[2]['meta']['max_diff']==ms[2]['meta']['switch_diff']==0
fields=['epoch','left_hits_118','right_hits_20','correct_138','opposite_138','side_balanced_pct',
        'blank_no_close_calls_6','block_close_to_E10_onset_2','block_close_before_below68_2',
        'B1_slowdown_pct','I1_slowdown_pct','B1_near_step_mm','I1_near_step_mm',
        'B1_near_peak_open_mm','I1_near_peak_open_mm','release_cases_2','drawer_close_before_below54p5_5',
        'drawer_pull_all_138','drawer_contact_pull_59','contact_outward_dominant_59',
        'B3_run3_streak_s','B3_run5_streak_s','val_release_16','val_pull_172']
rows=[]
for m,ctrl in zip(ms,d['control']):
    ep=m['meta']['epoch']
    assert m['meta']['steps']==[162,101,367,122,149,57,67,85,253,209,85,186,55]
    assert m['meta']['n']==1898
    r=m['rows']
    assert [u['id'] for u in r]==list(range(1,14))
    assert [u['task']for u in r]==['B3']*5+['B1']*5+['I1']*3
    sides=[v for x in r for v in x['side']]
    assert sum(v['n'] for v in sides if v['sign']==1)==118
    assert sum(v['n'] for v in sides if v['sign']==-1)==20
    left,right=[sum(z['correct'][1] for z in sides if z['sign']==s) for s in (1,-1)]
    reverse=sum(z['wrong'][1] for z in sides)
    blanks=[x['miss']for x in r if 'miss' in x]
    assert len(blanks)==6 and all(v['any']==0 for v in blanks)
    box=[r[8],r[11]]
    assert all(v['release']['max_held']<50 and v['release']['opens']==0 for v in box)
    assert all(v['release']['n']==18 for v in box)
    scores=[v['transport']for v in box]
    assert all(abs(t['drop_pct']-100*(1-t['near']/t['early']))<.03 for t in scores)
    drawer=[r[2]['pull'],r[4]['pull']]
    assert sum(x['pull']['n'] for x in r[:5])==138
    assert sum(x['n']for x in drawer)==59
    assert all(x['lost']==0 for x in drawer)
    c=ctrl['counts']
    assert [c[k][1] for k in ('B1','I1','B3')]==[8,8,172]
    row=[ep,left,right,left+right,reverse,round(50*(left/118+right/20),2),
         sum(int(v['any']>0)for v in blanks),
         sum(v['close']['before_hits']>0 for v in box),sum(v['close']['pre_hits']>0 for v in box),
         *[s['drop_pct']for s in scores],*[s['near']for s in scores],
         *[x['release']['max_raw']for x in box],sum(x['release']['opens']>0 for x in box),
         sum(x['grip_onset']['before_drop'] for x in r[:5]),
         sum(x['pull']['count'][2]for x in r[:5]),sum(x['count'][2]for x in drawer),
         sum(x['straight']for x in drawer),*[x['longest'][1]for x in drawer],
         c['B1'][0]+c['I1'][0],c['B3'][0]]
    assert len(row)==len(fields)
    rows.append(row)
assert [r[18]for r in rows]==[19,23,5,0,0,0,0,0,0,0]
assert [r[19]for r in rows]==[19,6,4,0,0,0,0,0,0,0]
assert [r[8] for r in rows]==[0,0,2,0,0,0,0,1,1,1]
buf=io.StringIO()
csv.writer(buf,lineterminator='\n').writerows([fields,*rows])
f=folder/'comparison.csv'
if '--write' in sys.argv:
    f.write_bytes(buf.getvalue().encode())
assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified 10 checkpoints, 13 field trials, 18980 windows, controls and comparison.csv')
