"""Recompute paired medians, event counts and visual checks using only published metadata."""
from pathlib import Path
from statistics import median
from math import dist
import json

root = Path(__file__).resolve().parent
d = json.loads((root / 'evidence.json').read_bytes())
p = json.loads((root / 'visual_p0/measurements.json').read_bytes())
assert len(p) == 16 and max(d['start_max_deg']) < .08
assert d['images']['exact_training_views'] == 16
assert [x['frames'] for x in d['images']['field']] == [53, 65]
assert max(max(x['mean_rgb_abs']) for x in d['images']['field']) < .60
assert [d['images']['reference'][-1][0],d['day7'][0][0]] == [474,393]
assert [x['first_marker'][0][0] for x in d['images']['field']] == [312,313]
for k in ('field1','field2'):
    assert dist(p[k]['overhead']['centroid'],p['51']['overhead']['centroid']) < .23
for k in ('tray_corner','plate','handle','clamp'):
    assert max(abs(z) for a in d['overhead_dx_dy_corr'][k] for z in a[:2]) <= 1
for g in 'BC':
    for n, row in zip([53,65], d['field'][g]):
        if g == 'C':
            assert max(row['field']['max_abs_delta']) < 1e-5
            assert row['field']['bounded']['n'] == n
        for mode in ('field','open70','demo_open','demo_trace'):
            x = row[mode]['recursive']
            assert x['n'] == n and x['min_jaw'] >= 50 and not x['close_idx']
        y = row['smooth_both']
        assert y['arm_invariance'] == y['grip_max_delta'] == 0
        assert all(y[k]['n'] == n and y[k]['closes'] == 0 for k in ('own','bounded'))
        print(g,n,'minimum aperture',row['field']['recursive']['min_jaw'],
              'first 40 mean',*[row[k]['bounded']['mean40'] for k in ('smooth_base','smooth_anchor','smooth_both')])
    h = d['history'][g]
    assert h['selection']['chosen'] == 'visual_lag'
    for split in ('val','test'):
        src = h[split]
        def check(k):
            v = src[k]
            rows = [i['five'] for i in v['episodes'] if i['five'] is not None]
            assert abs(median(rows)-v['five']) < 2e-6 and len(rows) == v['n5']
            assert abs(median(i['seam'] for i in v['episodes'])-v['seam']) < 2e-6
            assert [i['grip'] for i in v['episodes']] == [i['grip'] for i in src['original']['episodes']]
            return rows
        a,b = check('original'),check('both')
        check('anchor')
        wins = sum(x>y for x,y in zip(a,b))
        assert (wins,len(a)) == ((5,6) if split=='val' else (8,8))
        print(g,split,median(a),median(b),wins,len(a))
assert d['field']['B'][1]['field']['bounded']['n'] == 41
print('OK')
