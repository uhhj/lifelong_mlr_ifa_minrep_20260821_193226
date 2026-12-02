"""Recompute frozen replay metrics and verify the paired outcomes and final checkpoint receipt."""
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'piper_b1_spatial_ode_20261201'
sys.path.insert(0, str(PRIOR))
from compare import summarize


def read(path):
    return json.loads(path.read_bytes())


def keyed(rows, fields):
    def key(row):
        return tuple(tuple(row[f]) if isinstance(row[f],list) else row[f] for f in fields)
    result = {key(row): row for row in rows}
    assert len(result) == len(rows)
    return result


def main():
    metrics, outcomes, receipt, paired = (read(ROOT / name) for name in (
        'metrics.json','episode_outcomes.json','training_receipt.json','paired_comparison.json'))
    coverage = read(ROOT / 'coverage.json')
    identity = metrics['identity']
    assert identity == outcomes['identity']
    assert identity['manifest_sha256'] == coverage['manifest_sha256'] == receipt['manifest_sha256']
    assert receipt['supervision_sha256'] == coverage['supervision_sha256']
    assert receipt['checkpoint_sha256'] == identity['candidate_sha256']
    expected = [(i, i*504, 16126) for i in range(1,51)]
    assert [(e['epoch'],e['global_step'],e['samples']) for e in receipt['epochs']] == expected
    for e in receipt['epochs']:
        assert all(math.isfinite(v) for v in [e['total'],e['path'],e['diversity'],*e['auxiliary'].values()])
    assert identity['optimizer_updates']==25200 and identity['complete_epochs']==50
    assert identity['original_sha256'] != identity['candidate_sha256']
    assert summarize(outcomes)==metrics
    prior = read(PRIOR / 'episode_outcomes.json')
    prior_metrics = read(PRIOR / 'metrics.json')
    assert summarize(prior)==prior_metrics
    assert prior['identity']['original_sha256']==identity['original_sha256']
    assert prior['episode_counts']==outcomes['episode_counts']==paired['evaluation_episodes']=={'all':52,'regression':32,'archive':20}
    for section, fields in [('windows',['episode','group','frame','phase','direction']),
                            ('swaps',['pair','recipient','donor','view','direction'])]:
        left, right = (keyed(v[section],fields) for v in (outcomes,prior))
        assert set(left)==set(right)
        if section=='windows':
            assert len(left)==212 and all(left[k]['expert']==right[k]['expert'] for k in left)
        else:
            assert len(left)==64
    train_ids=set(coverage['episodes'])
    assert all(r['episode'] not in train_ids for r in outcomes['windows'])
    assert all(train_ids.isdisjoint(r['pair']) for r in outcomes['swaps'])
    assert outcomes['checks']['original_frozen_replay_parity_max_mm'] < .02
    assert metrics['natural']['all']['correction']['windows']==183
    assert metrics['natural']['all']['descent']['windows']==29
    for key,m in [('prior_50',prior_metrics),('new_74',metrics)]:
        saved=paired[key]
        assert saved['acceptance']==m['acceptance']
        assert saved['wrist']==m['wrist_height_check']
        for view in ('overhead','both'):
            assert saved['swap'][view]==m['swaps'][view]['spatial']
        for g,n in m['natural'].items():
            assert all(saved['natural'][g][phase]==n[phase]['versions']['spatial'] for phase in ('correction','descent'))
            assert all(saved['natural'][g]['by_direction'][d]==dd['versions']['spatial'] for d,dd in n['by_direction'].items())
    assert paired['training_updates']==[15250,25200]
    print('PASS 50 epochs, 25200 updates, 212 paired windows, 64 swaps and full metric recomputation')


if __name__=='__main__':
    main()
