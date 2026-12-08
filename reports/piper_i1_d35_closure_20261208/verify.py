"""Recompute aggregate findings from the published scalar diagnostics."""
import json
import statistics
from pathlib import Path

d = json.loads(Path(__file__).with_name('evidence.json').read_bytes())
assert min(d['all_min']) > 64
ref = d['reference']['pre']
assert ref['row'] == 40 and ref['actual'] > 78 and ref['first'] > 50
for f, swap in zip(d['near5'], ref['swaps']):
    assert abs(ref['z'] - f['z']) < 1
    assert swap['wrist'] < 16 and abs(swap['overhead'] - f['minimum']) < .01
    print('near 5 mm', f['minimum'], swap)
for split, key, n, hits in [('train','pre',49,49),('train','close',50,50),
                            ('test','-4',8,5),('test','0',7,5),('test','3',7,7)]:
    rows = [r for r in d[split][key] if r]
    assert len(rows) == n
    counts = [sum(r[i] < 50 for r in rows) for i in range(1, 6)]
    assert counts == [hits, hits, 0, hits, 0]
    print(split, key, n, counts)
print('train median closure time and nominal height',
      statistics.median(d['train_close_t']), statistics.median(d['train_close_z']))
