"""Independently check published counts and hashes, using only the Python standard library."""
import hashlib
import json
from pathlib import Path
from statistics import median

P = Path(__file__).resolve().parent
data = json.loads((P / 'evidence.json').read_bytes())
audit = data['audit']
assert audit['verified'] and audit['matches_all_epoch_plans'] and data['smoke']['passed']
assert audit['optimizer_updates'] == 16050 and sum(audit['counts']) == 512150
assert [audit['episodes'][k]['episodes'] for k in ['train', 'val', 'test']] == [50, 8, 8]
for name, sha in {**audit['code'], 'posthoc.py': data['posthoc']['code']}.items():
    source = (P / 'code' / name).read_bytes().replace(b'\r\n', b'\n')
    compile(source, name, 'exec')
    assert hashlib.sha256(source).hexdigest() == sha
s = data['summary']
for x in [*s['val'], *s['test'].values(), data['posthoc']['test10']]:
    m = x['summary']
    def rate(k):
        return m[k][0] / m[k][1]
    score = (4 * rate('early') + 2 * rate('reopen') + m['approach_mm']/15 + m['endpoint_mm']/30
             + sum(w * (1-rate(k)) for k, w in [('close', 2), ('release', 2), ('init', 2), ('pair', 3)]))
    assert abs(score - x['risk']) < 1e-7
    if not x['base']:
        assert x['weight'] == audit['weight_hashes']["ema_%03d.pt" % x['epoch']]
assert min(s['val'], key=lambda v: v['risk'])['weight'] == s['selected']['weight']
assert s['selected']['epoch'] == 10 and len(s['val']) == 10
for name, x in s['test'].items():
    assert x['at'] >= s['selected']['at']
    key = 'test_' + ('original' if x['base'] else 'p0') + '_%03d' % x['epoch']
    rows = data['test_by_episode'][key]
    assert len(rows) == 8
    for k in ['init', 'pair', 'release', 'close']:
        assert [sum(r[k][i] for r in rows) for i in [0,1]] == x['summary'][k]
    for k in ['hold', 'reopen', 'early']:
        assert [sum(r[k] for r in rows), 64] == x['summary'][k]
    result = data['field']['results'][name]
    assert result['weight'] == x['weight']
    p = result['primary']
    for t in [p, result['no_history'], data['posthoc']['baseline10']]:
        if t is None:
            continue
        assert sum(b < 184 for a,b in t['close_runs']) == t['total_reopens']
        assert sum(b-a+1 for a,b in t['close_runs']) == t['close_steps']
    for key, first in [('after_first', 93), ('late_full', 145)]:
        rows = [b for b in p['diagnostics'] if b['start'] >= first]
        m = p[key]
        assert len(rows) == m['n']
        flags = []
        for b in rows:
            closed = any(a <= b['start'] and b['start'] + 7 <= z for a,z in p['close_runs'])
            flags.append(closed and b['out'] > 5)
            assert flags[-1] == b['hit']
        assert sum(flags) == m['hits']
        assert sum(a and b for a,b in zip(flags, flags[1:])) == m['pairs']
        assert max(map(len, ''.join('1' if t else '0' for t in flags).split('0'))) == m['longest']
        for axis, col in [('out','median_d8'), ('side_abs','median_side_abs'), ('z','median_z')]:
            assert abs(median(b[axis] for b in rows) - m[col]) < 1e-5
    print(name, p['total_reopens'], p['after_first']['pairs'], p['late_full']['median_d8'])
selected = data['field']['results']['selected']
assert all(r['total_reopens'] == 0 and r['late_full']['pairs'] > 0
           for r in [selected['primary'], *selected['offsets']])
assert selected['no_history']['total_reopens'] == 5
assert data['posthoc']['baseline10']['total_reopens'] == 7
print('OK: hashes, validation selection, held-out counts, closure, direction, consecutive blocks')
