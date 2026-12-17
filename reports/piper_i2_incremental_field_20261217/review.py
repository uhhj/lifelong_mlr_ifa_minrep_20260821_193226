"""Recompute the key comparisons from the lightweight record."""
from pathlib import Path
import json
data=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
runs=data['runs']
assert [x['n']for x in runs[:5]]==[0,0,174,188,134]
a,b,c,m=runs[2:]
assert data['demo_45_out']==48
assert sum(x['n']for x in (a,b,c))==496
assert max(max(z)-min(z) for z in zip(*(r['initial_deg'] for r in [a,b,c,m])))<.1
for row,expected in zip([a,b,m],[0,25,30]):
    t=row['post_close']
    assert t['raw_out']==t['sent_out']==expected
    print(row['start'],expected,t['actual_delta'])
assert c['max_y_mm']<data['demo_close_xyz_p10_50_90'][0][1]
one,hundred=data['cross']
for idx,r in enumerate((a,b,c)):
    record=(one if idx<2 else hundred)[idx]
    assert record['same'] and record['max_replay_error']==0
    assert record['n']==r['n'] and record['first_close']==r['first_close']
assert one[2]['approach'][:2]==[66,0] and hundred[2]['approach'][:2]==[66,54]
print('All three archived sequences matched. Cross-replay is open loop.')
