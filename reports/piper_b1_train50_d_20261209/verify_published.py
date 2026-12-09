"""Recompute the B1 D split, aggregate sampling, validation selection and timing evidence."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

QUOTAS = {'train':(20,17,13),'val':(3,3,2),'test':(3,3,2)}
GROUPS = ('密集摆位','多摆位','纠偏')
root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root/name).read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_test_events(test):
    outcomes=test['outcomes']
    for frames in (1,3):
        summary=test['summary'][f'timing{frames}']
        timed_rows=[r['timing'][str(frames)] for r in outcomes]
        for phase in ('close','release'):
            events=[r['phases'][phase] for r in timed_rows]
            stats=summary[phase]
            assert dict(Counter(e['status'] for e in events))==stats['statuses']
            timed=[e for e in events if e['status']=='timed']
            covered=sum(e['status']=='no_predicted_event' for e in events)+len(timed)
            assert stats['scored']==covered and stats['expert']==sum(e['expert_row'] is not None for e in events)
            assert stats['hit_within8']==sum(abs(e['predicted_row']-e['expert_row'])<=8 for e in timed)
            offsets=[e['offset_ms'] for e in timed]
            for key,values in [('median_signed_ms',offsets),('median_abs_ms',list(map(abs,offsets)))]:
                expected=round(statistics.median(values),6) if values else None
                assert stats[key]==expected
        assert summary['early_carry_open']==sum(r['early_carry_open'] is True for r in timed_rows)
        assert summary['carry_scored']==sum(r['early_carry_open'] is not None for r in timed_rows)
    for group,summary in test['groups'].items():
        rows=[r for r in outcomes if r['group']==group]
        assert summary['episodes']==len(rows)
        for direction in ('recovery','visible_direction'):
            counts=summary[direction]
            for bin_name in ('n','toward_gt1','away_gt1','within_1'):
                assert counts[bin_name]==sum(r[direction][bin_name] for r in rows if direction in r)
            assert counts['n']==sum(counts[k] for k in ('toward_gt1','away_gt1','within_1'))
    swap=test['wrist_swap']
    assert swap['pairs']==sum(stage['pairs'] for stage in swap['per_stage'])
    for name in ('n','toward_gt1','away_gt1','within_1'):
        assert swap[name]==sum(stage[name] for stage in swap['per_stage'])
        assert swap[name]==sum(group[name] for group in swap['by_recipient_group'].values())

def check_preparation():
    selection = read('fixed_split.json')
    cache = read('cache_preflight.json')
    training = read('training_preflight.json')
    smoke = read('smoke_pass.json')
    groups={}
    assert cache['dataset_manifest_sha256']==sha(root/'fixed_split.json')
    assert cache['hashes']['normalization.json']==sha(root/'normalization.json')
    assert training['verified'] and smoke['passed'] and smoke['ema_reload']
    assert training['protocol']==smoke['protocol']
    assert smoke['feedback_max_change']==smoke['prior_max_change']==0
    assert smoke['batch']['n']==32 and min(smoke['batch']['vision'])>0
    for k in QUOTAS:
        items=selection['splits'][k]
        counted=Counter(x['group'] for x in items)
        assert tuple(counted[g] for g in GROUPS)==QUOTAS[k]
        assert training['splits'][k]['ordinary']==cache['splits'][k]['windows']
        assert cache['splits'][k]['episodes']==len(items)
        for x in items:
            assert x['id'] not in groups
            groups[x['id']]=(k,x['group'])
    assert len(groups)==66 and len(set(selection['reserve_ids'])-set(groups))==30
    assert all(0<=x<1e-8 for s in cache['geometry'].values() for x in s.values())
    assert training['protocol']['trainer']==sha(root/'b1train.py')
    assert training['protocol']['budget']['updates']==16050
    return groups

def check_results(groups):
    receipt=read('final_audit.json')
    totals=read('sampling_totals.json')
    hist=read('history.json')
    p=read('training_preflight.json')
    assert len(hist)==len(p['epoch_plan'])==50
    actual=[0]*3
    for i, (e,plan,observed) in enumerate(zip(hist,p['epoch_plan'],receipt['epochs']),1):
        assert i==e['epoch']==observed['epoch']
        assert e['steps']==321*i and e['rows']==plan['rows']
        assert observed['counts']==e['sample_counts']==plan['count'] and sum(e['sample_counts'])==10243
        assert observed['batch_file_sha256']==e['sampling_sha256']
        assert all(isinstance(x,(int,float)) and 0<=x<1e8 for x in e['losses'])
        for j,x in enumerate(e['sample_counts']):actual[j]+=x
    assert actual==totals['counts'] and sum(actual)==512150
    assert totals['categories']==list(GROUPS) and totals['updates']==16050
    vals=read('validation_scores.json')
    lock=read('selection.json');test=read('test_results.json')
    assert [r['epoch'] for r in vals]==list(range(5,51,5))
    best=min(vals,key=lambda r:tuple(r[k] for k in lock['rule']))
    assert best['epoch']==lock['epoch'] and best['weight']==lock['weight']==receipt['selected_sha256']
    assert lock['validation_sha256']==sha(root/'validation_scores.json')
    assert test['locked']==lock and test['split']=='test'
    assert {r['episode'] for r in test['outcomes']}=={eid for eid,v in groups.items() if v[0]=='test'}
    for k in ('endpoint_mm','rotation_deg','approach_mm'):
        values=[r[k] for r in test['outcomes'] if r[k] is not None]
        assert abs(statistics.median(values)-test['summary'][k])<1.01e-6
    check_test_events(test)
    assert receipt['unchanged_source_episodes']==119 and receipt['preserved_station_models']==6
    return {'selected_epoch':best['epoch'],'actual_counts':actual,'scores':{k:test['summary'][k] for k in ('approach_mm','endpoint_mm','rotation_deg')}}

if __name__=='__main__':
    groups=check_preparation()
    if (root/'final_audit.json').exists():
        print(json.dumps(check_results(groups),ensure_ascii=False))
    else:
        print('Data and smoke verification passed',len(groups))
