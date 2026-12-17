from pathlib import Path
import json
root = Path(__file__).parent
for script in ('audit.py', 'probe.py'):
    compile((root / script).read_text(encoding='utf-8'), script, 'exec')
data = json.loads((root / 'evidence.json').read_text(encoding='utf-8'))
audit = data['audit']
a, b = audit['trials']
assert audit['train'] == 50
assert [a['n'], b['n']] == [394, 279]
for t in (a, b):
    assert 'STOP' in t['stop']
    assert t['nearest'][0][2][2] > audit['close_xyz'][-1][2]
    assert t['send_interval_ms_first130'][-1] < 43
    assert sum(t['stages'].values()) == t['n']
assert [u[1] for u in a['usb']] == [55, 5, 55]
assert [u[1] for u in b['usb']] == [55]
assert a['usb'][1][0][1] > audit['close_elapsed_s'][-1]
assert a['closure'][1][3] < audit['held'][0]
assert b['post_start'] is None and b['plans'][5][-1]['RELEASE'] == 2
for trial in data['probe']:
    assert [r[0] for r in trial] == list(range(48, 129, 8))
    for _, baseline, widths, n, swaps in trial[:10]:
        assert baseline[0] == 0 and all(y[0] == 0 for y in widths)
        assert n == 50 and swaps == [50, 0, 50]
assert [t[-1][1][0] for t in data['probe']] == [8, 0]
print('Verified field summary, stage changes and 20 matched pre-close anchors.')
