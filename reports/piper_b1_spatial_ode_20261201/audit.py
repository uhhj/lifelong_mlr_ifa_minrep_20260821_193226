"""Recompute the published B1 counts from scalar outcomes and training receipts."""

from collections import Counter
from pathlib import Path

from compare import summarize
from prepare import MANIFEST, TRAINER, read


def audit(path):
    coverage = read(path / 'coverage.json')
    summary = read(path / 'metrics.json')
    receipt = read(path / 'training_receipt.json')
    outcomes = read(path / 'episode_outcomes.json')
    preflight = read(path / 'preflight.json')
    history = receipt['epochs']
    assert coverage['manifest_sha256'] == outcomes['identity']['manifest_sha256'] == MANIFEST
    assert coverage['trainer_sha256'] == TRAINER
    assert receipt['supervision_sha256'] == coverage['supervision_sha256']
    assert preflight['geometry_init_preserves_cuda_rng'] and preflight['fk_max_abs_error_mm'] < .001
    assert len(preflight['action_loss_gradients']) == 6 and all(x > 0 for x in preflight['action_loss_gradients'].values())
    assert len(coverage['episodes']) == 50 and coverage['rows'] == 9731
    assert dict(sum((Counter(item) for item in coverage['episodes'].values()), Counter())) == coverage['counts']
    assert len(history) == 50
    assert [(e['epoch'], e['global_step'], e['samples']) for e in history] == [(i, i * 305, 9731) for i in range(1, 51)]
    training = set(coverage['episodes'])
    episode_counts = Counter((row['group'], row['episode']) for row in outcomes['windows'])
    assert not any(episode in training for _, episode in episode_counts)
    assert not any(row['recipient'] in training or row['donor'] in training for row in outcomes['swaps'])
    assert outcomes['episode_counts'] == dict(regression=32, archive=20, all=52)
    baseline = summary['natural']['all']
    assert baseline['correction']['windows'] == 183 and baseline['correction']['versions']['original']['reverse'] == 71
    assert baseline['descent']['windows'] == 29 and baseline['descent']['versions']['original']['level_or_up'] == 15
    assert outcomes['checks']['original_frozen_replay_parity_max_mm'] < .02
    assert outcomes['identity']['optimizer_updates'] == 15250
    assert outcomes['identity']['candidate_sha256'] != outcomes['identity']['original_sha256']
    assert summarize(outcomes) == summary
    print('PASS: training budget, dataset disjointness, baseline parity and summary recomputation')


if __name__ == '__main__':
    audit(Path(__file__).resolve().parent)
