"""Recompute matched-budget, selection, paired and gripper checks from reviewed outcomes."""
from pathlib import Path
from statistics import mean, median
import json, math

base = Path(__file__).resolve().parent
def read(name):
    return json.loads((base/name).read_bytes())
def near(a,b):
    assert math.isclose(a,b,abs_tol=.00003), (a,b)

d = read('evidence.json')
assert d['preservation']['stage']['stage']=='complete'
assert d['preservation']['stage']['original_models']==24
assert d['preservation']['raw_summary_and_alignment_hashes_rechecked']==77
assert d['preflight']['new_single_window_counts']==dict(train=10292,val=1436,test=1343)
assert d['smoke']['v3']['stage']=='passed'
assert d['smoke']['v3']['graph_max_abs_diff']==0
groups=d['groups']
history=[groups[k]['training'] for k in 'BC']
assert all(len(x)==50 for x in history)
for i,(b,c) in enumerate(zip(*history),1):
    for rec in (b,c):
        assert rec['epoch']==i and rec['steps']==321*i and rec['windows']==10243
    assert b['rows_sha']==c['rows_sha'] and b['carried']==0
    assert b['chain_transitions']==c['chain_transitions']
    near(c['probability'],min(.5,max(0.,(i-5)/30)))
    assert (c['carried']==0)==(i<=5)
paired={}
for group,v in groups.items():
    assert len(v['scores'])==(5 if group=='A' else 10)
    best=min(v['scores'],key=lambda x:x['rank'])
    assert best['epoch']==v['epoch'] and best['sha256']==v['selected_sha256']==v['p0_sha256']
    if group!='A':
        assert v['status']['ema_sha256']['ema_%03d.pt'%v['epoch']]==v['selected_sha256']
    else:
        assert v['selected_sha256']==d['preservation']['model_inventory_before']['clean']['ema_050.pt']
    assert len(v['failure_replay'])==5
    for k in ('queries','rollouts','steps_clipped'):
        assert sum(x[k] for x in v['failure_replay'])==v['totals'][k]
    assert v['totals']['queries']==542 and v['totals']['rollouts']==79
    for split in ('val','test'):
        rec=v[split]['episodes']
        s=v[split]['summary']
        assert len(rec)==8
        near(median(x['first_mm'] for x in rec if x['first_mm'] is not None),s['first']['median_mm'])
        for mode in ('reset','recursive','rate30'):
            samples={x['episode']:mean(x[mode][1:]) for x in rec if mode in x}
            assert len(samples)==(6 if split=='val' else 8)
            near(median(samples.values()),s['five'][mode]['median_mean_2_5_mm'])
            near(max(samples.values()),s['five'][mode]['worst_mean_2_5_mm'])
            if mode=='recursive':
                paired.setdefault(split,{})[group]=samples
                if split=='val':near(best['rank'][0],median(samples.values()))
        for phase in ('close','release'):
            events=[x['events']['phases'][phase] for x in rec]
            scored=[x for x in events if x['status'] in ('timed','missed')]
            timed=[x for x in scored if x['status']=='timed']
            summary=s['binary50']['3'][phase]
            assert len(scored)==summary['scored']
            assert sum(abs(x['offset_frames'])<=8 for x in timed)==summary['within_8_frames']
            near(round(median(x['offset_ms'] for x in timed),3),summary['signed_median_ms'])
result={}
for split,v in paired.items():
    result[split]={}
    for ref in 'AB':
        assert v[ref].keys()==v['C'].keys()
        diffs=[v[ref][k]-v['C'][k] for k in v['C']]
        result[split]['C_vs_'+ref]=dict(improved=sum(x>0 for x in diffs),episodes=len(diffs),
            median_paired_reduction_mm=round(median(diffs),3),
            relative_drop_percent=round(100*(1-median(v['C'].values())/median(v[ref].values())),2))
print(json.dumps(result,indent=2))
