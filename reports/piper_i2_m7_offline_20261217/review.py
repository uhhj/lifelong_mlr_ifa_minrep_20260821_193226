"""Recompute the published comparison without any robot files."""
import json,statistics
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'evidence.json').read_text())
cfg=json.loads((p/'candidate.json').read_text())
assert d['station_unchanged'] and d['smoke']['ok']
assert d['preflight']['episodes']==[50,8,8] and d['preflight']['anchors']==[6287,904,995]
assert cfg['duration']==30 and [cfg[k+'_mm']for k in ('handle','cube','open')]==[5,30,55]
assert cfg['prefix_hash']==d['preflight']['weights']
v=cfg['arm_after_release']
assert v['sha256']==d['held']['meas']['sha'] and v['reference_sha']==d['fit7']['sha']
assert d['selection']['updates']==3000 and d['selection']['selected']=='meas'
assert v['epoch']==d['selection']['meas']['epoch']==13
assert d['common']['M6']['n']==d['common']['flow']['n']==125
assert min(d['flow']['grid'],key=lambda x:x['joint_score'])==d['flow']['chosen']
assert all(v[k]==d['flow']['chosen'][k] for k in ('ratio','rate'))
for x in [d['flow']['test'],d['ablation'],*d['fit7']['test']]:
    assert len(x['errors'])==8 and abs(statistics.mean(x['errors'])-x['mean'])<.00006
runs=d['runs']
assert len(runs)==len(d['baseline'])==len({r['log_sha']for r in runs})==9
assert sum(r['steps']for r in runs)==5506
for r,b in zip(runs,d['baseline']):
    assert r['steps']==b['n'] and b['jaw']==0 and max(b['raw'],b['command'])<1e-5
    assert (r['release']==r['steps'])==(r['0.26']['flow'] is None)
loaded=[r for r in runs if r['inside']]
assert [r['k']for r in loaded]==[2,3,5,6,9]
assert runs[6]['visual']=='empty_grasp' and runs[6]['0.26']['flow']
for key in ['M6','flow']:
    for name in ['lift','align','push']:
        print(key,name,list(map(sum,zip(*(r['paired'][key][name]for r in loaded)))))
    for g in ['0.26','0.4']:
        y=[r[g][key][0]for r in loaded]
        print(key,g,y,statistics.median(y))
    seq=[r['continuous'][key]for r in loaded]
    assert all(x['travel']==r['0.26'][key][0]for x,r in zip(seq,loaded))
    print(key,'forward steps',sum(r['advance_steps'] for r in seq),sum(r['total']for r in seq))
assert all(r[g]['flow'][0]>r[g]['M6'][0]for r in loaded for g in ['0.26','0.4'])
print('OK',sum(r['release'] for r in runs),'prefix steps')
