"""Recheck scalar camera-intervention summaries."""
import json
from pathlib import Path
d = json.loads(Path(__file__).with_name('evidence.json').read_bytes())
assert sum(v['n'] for v in d.values()) == 1343
for phase, v in d.items():
    assert v['episodes'] == 8
    for k in ('swap_top','swap_wrist','initial_top','initial_wrist'):
        a = v[k]
        assert len(a['episode_delta']) == 8
        assert 0 <= a['flip'] <= v['n']
        assert 0 <= a['gt5'] <= a['gt1'] <= v['n']
        assert all(a[z] == sorted(a[z]) for z in ('shift','xy','rot','jaw','error'))
    b = v['initial_top']
    count = sum(x > 0 for x in b['episode_delta'])
    if phase in ('carry','release','after'):
        assert count == 8
    print(phase, v['n'], *(round(v[k]['shift'][0],2) for k in ('swap_top','swap_wrist')),
          round(b['mean_error_delta'],2), b['flip'], count)
assert d['release']['initial_top']['flip'] == 37
assert sum(v['swap_top']['flip'] for v in d.values()) == 16
