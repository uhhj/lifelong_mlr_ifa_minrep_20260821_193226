"""Recompute the public aggregates from episode summaries without checkpoints."""
from pathlib import Path
import hashlib
import json
import statistics

root = Path(__file__).resolve().parent
d = json.loads((root / 'evidence.json').read_bytes())
assert d['immutable_sources'] and d['recheck_same_selected_checkpoint']
for name, digest in d['scripts'].items():
    source = (root / name).read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(source).hexdigest() == digest, name
    compile(source, name, 'exec')
a, b = d['fit_a'], d['fit_b']
for candidate, train, select, steps, epoch in [
    (a, 'tune.py', 'score.py', 16050, 10),
    (b, 'delay.py', 'score_delay.py', 6420, 3),
]:
    smoke = candidate['smoke']
    assert (smoke['anchors'], smoke['batch'], smoke['smoke_updates']) == (5904, 32, 3)
    assert smoke['train_only'] and smoke['episodes'] == 50
    assert candidate['fitted']['updates'] == steps
    assert smoke['code'] == d['scripts'][train]
    assert candidate['scores']['split_counts'] == [50, 8, 8]
    lock = candidate['scores']['lock']
    assert lock['code'] == d['scripts'][select]
    assert min(candidate['val'][1:], key=lambda v: (v[1], v[0])) == [epoch, lock['objective']]
    assert lock['epoch'] == epoch and lock['objective'] < lock['baseline']
    old, new = candidate['scores']['observed']
    assert new['sha'] == lock['weight'] and old['sha'] == smoke['label_source']
    for scope in ['recorded', 'width30']:
        for k in ['close', 'release', 'hold', 'reopen', 'early']:
            assert old[scope][k] == new[scope][k]
assert a['smoke']['grid'] == b['smoke']['grid']
assert b['scores']['identical_front_and_jaw']
assert len(b['scores']['changed_post_before_demo_close']) == 4
assert old['recorded']['pair'] == [166, 172] and new['recorded']['pair'] == [167, 172]
assert old['width30']['pair'] == [166, 172] and new['width30']['pair'] == [172, 172]
assert new['recorded']['drift32'] > old['recorded']['drift32']
rows = b['field']
assert len(rows) == 6 and [v['steps'] for v in rows] == [448, 96, 63, 118, 9, 95]
assert [sum(r[k] for r in rows) for k in ['steps', 'opened', 'closed', 'post']] == [829, 368, 461, 492]
for i, row in enumerate(rows):
    for k in ['steps', 'log_sha', 'inputs_sha', 'opened', 'closed', 'first', 'post']:
        assert a['field'][i][k] == row[k]
    assert row['opened'] + row['closed'] == row['steps']
    assert row['front_max_rad'] < 1.e-5 and row['base_error'] < 1.e-5
    assert len(row['bounded']) == len(row['after_narrow']) + int(row['tail'] is not None)
    assert [z['step'] for z in row['bounded'] if z['n'] == 8] == [z['step'] for z in row['after_narrow']]
blocks = [z for r in rows for z in r['bounded'] if z['n'] == 8]
assert len(blocks) == 46
assert [sum(z[k][0] > 5 for z in blocks) for k in ['old', 'new']] == [0, 45]
assert min(z['new'][0] for z in blocks) > 0
assert abs(statistics.median(z['new'][0] for z in rows[0]['bounded'] if z['n'] == 8) - 14.5615) < 1.e-6
assert [z['new'][0] for z in rows[3]['bounded'] if z['n'] == 8] == [3.729, 8.328, 10.441]
assert rows[5]['tail']['n'] == 7 and rows[5]['bounded'][0]['new'][0] == 3.942
gaps = [r['cut'] for r in rows if r['cut']]
assert [g['missing'][0] for g in gaps] == ['wrist', 'external', 'wrist', 'wrist']
for g in gaps:
    assert g['missing'][2] - g['missing'][1] == 2 and g['real_suffix'] == 1
    assert max(g['subsequent']) <= 1 and not g['recovery_observed'] and not g['outputs_after_break']
events = [e for row in rows for e in row['injections']]
assert len(events) == 12 and sum(e['side'] for e in events) == 6
assert all(e['return_step'] == e['drop'] + 8 for e in events)
assert [min(e['gap_ms'] for e in events), max(e['gap_ms'] for e in events)] == [300.02, 300.42]
s = d['integration']
assert s['watchdog_ms'] == 500 and s['targets'] == [30, 55] and s['short_refused']
assert [v['recovered'] for v in s['scenarios']] == [[17], [17], [22], [], [], []]
assert s['scenarios'][3]['outputs'] == 1
print('PASS | 6 archives, 829 targets, 46 full blocks, 4 terminal gaps, 12 injected recoveries, 6 runner cases')
