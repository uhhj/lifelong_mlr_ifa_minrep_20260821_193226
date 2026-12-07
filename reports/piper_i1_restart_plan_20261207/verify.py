"""Rebuild the sidecar and aggregate metrics from the four private audit outputs."""
from pathlib import Path
import json
import sys
import numpy as np

here = Path(__file__).resolve().parent
private = Path(sys.argv[1])

def load(path):
    return json.loads(path.read_bytes())

rows, checks, replay, control = [load(private / (k + '.out')) for k in ('scan', 'detail', 'sim5', 'verify_zero')]
original = load(here.parent / 'piper_i1_training_set_v2_20261206/manifest.json')
assert len(rows) == len(checks) == len(original['episodes']) == 77
assert sum(x['prefix'] for x in rows) == 1565
index = []
for i, (row, ck, src) in enumerate(zip(rows, checks, sorted(original['episodes'], key=lambda x: x['episode_id']))):
    key = row['episode']
    assert key == ck['id'] == src['episode_id']
    assert row['split'] == ck['split'] == ('train' if i < 61 else 'val' if i < 69 else 'test')
    c = row['prefix']
    assert c == ck['length'] == src['source_rows_inclusive'][0] == row['missing_targets']
    assert row['missing_feedback'] == 0
    assert ck['hist'] == row['history_ok'] and ck['entire'] == row['first_ok'] == ck['pre_only']
    if c < 7:
        reason = 'short_history'
    elif not ck['hist']:
        reason = 'history_gap'
    elif not ck['entire']:
        reason = 'first_chunk_gap'
    else:
        reason = 'eligible'
    length = sum(ck['chain'])
    assert ck['chain'] == [True] * length + [False] * (5-length)
    assert (length > 0) == (reason == 'eligible')
    index.append(dict(episode_id=key, split=row['split'], start_source_row=c, status=reason,
                      obs_rows_inclusive=[c-7,c] if length else None,
                      target_rows_inclusive=[c,c+7] if length else None,
                      max_continuous_blocks_capped_at_5=length))
summary = {}
for split in ('train','val','test'):
    group = [x for x in index if x['split'] == split]
    ready = [x for x in rows if x['first_ok'] and x['split']==split]
    summary[split] = dict(original=len(group),prefix_rows=sum(x['start_source_row'] for x in group),
        support_by_blocks=[sum(x['max_continuous_blocks_capped_at_5']>=k for x in group) for k in range(1,6)],
        width_min_p10_median_p90_max=np.percentile([x['width'] for x in ready],[0,10,50,90,100]).round(3).tolist(),
        max_joints_span_deg=max(x['span_deg'] for x in ready), max_grip_span_mm=max(x['span_mm'] for x in ready))
    z = replay['zero'][split]
    expected = [z['reset_med'],z['recursive_med']]
    assert np.allclose(expected,control[split],atol=.01,rtol=0)
    for g in replay:
        v = replay[g][split]
        assert v['n'] == (1 if split == 'train' else summary[split]['support_by_blocks'][-1])
        assert v['reset_med'][0] == v['recursive_med'][0]
for g in replay:
    assert all(replay[g]['preset'][k] == v for k,v in replay[g].pop('train').items())
assert [summary[x]['support_by_blocks'][0] for x in ('train','val','test')] == [49,7,8]
result = dict(splits=summary, source_prefix_rows=1565,valid_prefix_feedback=1565,missing_prefix_targets=1565,
              camera_pairs_decoded_including_first=1565+len(rows),
              selected_for_replay=[x['episode_id'] for x in index if x['max_continuous_blocks_capped_at_5']==5 and
                                   (x['split']!='train' or '222617_' in x['episode_id'])],
              zero_max_recheck_difference_mm=round(float(max(np.max(abs(np.array(control[s])-np.array(
                  [replay['zero'][s if s!='train' else 'preset'][k] for k in ('reset_med','recursive_med')])))
                  for s in ('val','test','train'))),5), replay=replay)
print(json.dumps(dict(evidence=result, startup_index=index), allow_nan=False))
