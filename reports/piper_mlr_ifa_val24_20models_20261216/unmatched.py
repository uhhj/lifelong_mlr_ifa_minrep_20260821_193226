"""Diagnose unmatched gripper switches without exporting trajectories."""
from pathlib import Path
import sys
import json
import numpy as np
from timing import crossings

d=Path(sys.argv[1]).resolve()
ref=dict(np.load(d/'reference.npz',allow_pickle=False))
meta=json.loads((d/'inventory.json').read_bytes())
stats=json.loads((d/'scores.json').read_bytes())
q,a,rows,ep,m,t=[ref[k] for k in ('q','a','row','ep','mask','ns')]
pred={}
for x in sorted(d.glob('val_*.npz')):
    with np.load(x,allow_pickle=False) as z:
        pred[str(int(x.stem[-3:]))]=q[:,6]+z['point'][:,6].astype(float)*ref['units'][6]
assert len(pred)==20
notes=[]
for i,r in enumerate(stats['episode_scores']['70']):
    z=ep==i
    def switches(y):
        return crossings(y[z],m[z],rows[z],t[z])
    real=switches(q[:,6])
    gt=switches(a[:,6])
    assert len(gt)==len(r['events'])
    for j,ev in enumerate(gt):
        unmatched=[k for k in pred if stats['episode_scores'][k][i]['events'][j]['delta_ms'] is None]
        if not unmatched:
            continue
        def nearest(y):
            v=[a['ns']-ev['ns'] for a in y if a['direction']==ev['direction']]
            return round(min(v,key=abs)*1e-6,2) if v else None
        notes.append(dict(task=r['task'],clock=r['time'],direction=ev['direction'],ref_row=ev['row'],
                  end_of_valid_observations_ms=round((int(t[z&m][-1])-ev['ns'])*1e-6,2),
                  unmatched=unmatched,nearest_feedback_ms=nearest(real),
                  nearest_predicted_ms={k:nearest(switches(y)) for k,y in pred.items()}))
result=dict(unmatched_reference=notes,
            outside_zero_mm={k:int(((y<0)&m).sum())for k,y in pred.items()},
            within_three_rows={k:sum(e['pred_row'] is not None and abs(e['pred_row']-e['ref_row'])<=3
                                for r in rec for e in r['events']) for k,rec in stats['episode_scores'].items()})
(d/'switches.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
