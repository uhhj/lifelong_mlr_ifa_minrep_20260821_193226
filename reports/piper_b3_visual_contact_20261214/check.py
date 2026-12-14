"""Check reviewed source hashes and recompute the event comparison from lightweight evidence."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
for n,h in d['complete']['code'].items():
    data=(root/n).read_bytes()
    compile(data,n,'exec')
    assert hashlib.sha256(data).hexdigest()==h,n
assert d['complete']['active_unchanged'] and d['complete']['staged_verified']
m=d['metrics']
assert m['train_episodes']==50 and m['train_n']==3211
assert m['sha']==d['candidate_hashes']['wrist_approach/wrist.npz']
assert m['grid'][0][0]<m['base_value']
for split in ['val','test']:
    r,w,p=[m[split+'_'+key]['close'] for key in ['base','new','permuted']]
    assert r['episodes']==w['episodes']==8
    assert w['end']<p['end']<r['end'] and w['forward']>r['forward']
runs=d['field']
assert len(runs)==7 and sum(x['n'] for x in runs)==1373 and sum(x['post'] for x in runs)==583
assert sum(x['n'] for x in runs[:3])==410
assert not any(x['recursive_error'] or x['post_max'] for x in runs)
assert all(goal in [15,55] for x in runs for _,goal in x['goals'])
assert runs[3]['retry']==[129] and runs[3]['goals']==[[1,55],[66,15],[113,55],[170,15],[237,55]]
blocks=[x for x in runs[2]['blocks'] if 89<=x['steps'][0]<=133]
assert len(blocks)==7 and blocks[-1]['steps'][1]==140
assert all(x['actual'][0]<0<x['new'][0] and x['new']==x['original'] for x in blocks)
s=d['scheduled']
assert len(s)==8 and sum(e['count'] for e in s)==1478
assert not any(x['jaw_differences'] or x['retries'] for x in s)
for i in range(3):
    a,b=[sum(x[name][i] for x in s)/len(s) for name in ('ref','wrist')]
    better=sum(x['ref'][i]>x['wrist'][i] for x in s)
    print(i,round(a,4),round(b,4),better)
    assert a>b and better==[8,7,8][i]
f=d['feedback']
t=f['terminal']
can=f['matching_can']
assert t['usb_mm']==f['synthetic']['preserved_mm']==-1.1172
assert t['written_mm']==[55,15] and t['decoded_mm']['15']==15
assert abs(can['nearest'][0]-t['input_ms'])<1 and can['nearest'][1]<0
assert can['n_negative']==13 and 64<can['first_nonnegative'][0]-can['first_negative'][0]<66
assert f['synthetic']['n']==158 and f['synthetic']['legacy_n']==128
assert '超出绝对范围' in f['synthetic']['stop']
print('PASS: train/val/test 50/8/8, 1478 scheduled windows and 1373 archived field steps.')
