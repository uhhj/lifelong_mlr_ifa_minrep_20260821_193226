"""Reconstruct visibility of each reference transition under the same eight chunk offsets."""
from pathlib import Path
import json
import numpy as np
import train5 as tr
D=Path(__file__).resolve().parents[1]
ds=tr.Dataset('J')
base=json.loads((D/'evaluation.json').read_bytes())
out={}
for split in ('val','test'):
    out[split]=[]
    for k,m in enumerate(ds.markers):
        if m['split']!=split:continue
        a,b=m['start'],m['stop']
        ids=ds.starts[split]
        ids=np.sort(ids[(ds.owner[ids]==k)&(ids+8<b)])
        ids=ids[~ds.gap[ids[:,None]+np.arange(-7,8)].any(1)]
        record=next(r for r in base[split] if r['rank']==m['rank'])
        assert len(ids)==record['anchors']
        points=[m['close'],m['release'],m['second'][0],m['second'][4],m['push']]
        active=[]
        for t in points:
            seen=[]
            for offset in range(8):
                x=ids[ids%8==offset]
                ticks=(x[:,None]+np.arange(8)).ravel()
                h=ticks[ds.valid[ticks]]
                seen.append(int(t in h and t-1 in h))
            active.append(seen)
        gaps=np.flatnonzero(ds.gap[a:b-1])+a
        out[split].append(dict(rank=m['rank'],reference_coverage=active,
             nearest_gap=[int(np.min(np.abs(gaps-i))) if len(gaps) else None for i in points],
             times=len(gaps)))
print(json.dumps(out))
