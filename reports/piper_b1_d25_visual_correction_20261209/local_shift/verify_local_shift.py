"""Recompute the D25 local intervention counts solely from scalar episode records."""
import json
from pathlib import Path
from statistics import median

here=Path(__file__).resolve().parent
s=json.loads((here/'local_shift_results.json').read_bytes())
rows=s['per_window']
assert s['weight']=='1c23856e43d81f397027d5ffbd98da26eb33c95f31db0413a96ea8f0d494513c'
assert len(rows)==s['n_windows']
assert len({r['rank'] for r in rows})==s['episodes']
assert all(max(r['telea_zero_xyz_diff_mm'],r['ns_zero_xyz_diff_mm'])==0 for r in rows)
by_rank={q['rank']:q['selected'] for q in s['rank_counts']}
assert len(by_rank)==8
for rank,times in by_rank.items():
    assert times==[r['local_base'] for r in rows if r['rank']==rank]
    assert all(b-a>=8 for a,b in zip(times,times[1:]))
for method,summary in [('telea','telea'),('ns','second_inpaint_ns')]:
    for d in (4,8,12):
        v=s[summary][str(d)]
        for sign,kind in [(-1,'left'),(1,'right')]:
            x=[r[method][str(sign*d)] for r in rows]
            assert sum(w>1 for w in x)==v[kind]['toward_gt1']
            assert sum(w< -1 for w in x)==v[kind]['away_gt1']
            assert abs(median(x)-v[kind]['median_mm'])<=.000051
        assert sum(min(r[method][str(d)],r[method][str(-d)])>1 for r in rows)==v['both_toward_gt1']
print(f"Verified {len(rows)} nonoverlapping windows across {s['episodes']} episodes, both inpainting controls and zero-shift equality.")
