"""Post-selection comparisons only. Baseline J at epoch 10 and per-demo initiation geometry."""
import json
import numpy as np
from field_p0 import D, T, tr, read, archive, replay, load, cv2, torch, geom
from evaluate_p0 import evaluate, common, OLD

cv2.setNumThreads(1)
torch.set_num_threads(2)
lock = read(D/'evaluation/locked.json')
assert lock['epoch'] == 10 and read(D/'done.json')['verified']
ds = tr.Dataset('J')
arc = archive(ds)
cmp = read(D/'evaluation/field.json')
assert arc['signature'] == cmp['record']
model, h = load(ds, lock['epoch'], base=True)
reference = replay(model, arc, True)
del model
heldout = evaluate(ds, common.Cache(OLD/'cache'), 'test', 10, base=True)
assert heldout['weight'] == h
heldout.pop('episodes')
stats = {}
for key in ['start', 'positive', 'first_pair']:
    rows = []
    n = 0
    for j,m in enumerate(ds.markers):
        if m['split'] != 'train':
            continue
        k = ds.starts['train']
        k = k[(k >= m['hold']) & (k < m['pull10'])]
        if not len(k):
            continue
        v = k[:,None]+np.arange(8)
        ok = ds.valid[v].all(1) & np.isin(ds.jaw[v], [1,2]).all(1)
        pos = geom.fk(ds.state[k,:6].astype(float))[0]
        target = geom.fk(ds.command[k+7,:6].astype(float))[0]
        delta = (target-pos) @ arc['P']
        if key == 'positive':
            ok &= delta[:,0] > 5
        if key == 'first_pair':
            ok &= delta[:,0] > 5
            grouped = set(k[ok])
            ok &= np.array([i+8 in grouped for i in k])
            if ok.any():
                ok[np.flatnonzero(ok)[0]+1:] = False
        vals = delta[ok]
        if not len(vals):
            continue
        n += len(vals)
        rows.append(np.median(np.column_stack([vals[:,0],abs(vals[:,1]),vals[:,2],abs(vals[:,2])]),axis=0))
    if rows:
        stats[key] = dict(episodes=len(rows), windows=n,
            cols=['out','abs_side','z','abs_z'], p25_p50_p75=np.percentile(rows,[25,50,75],axis=0).round(4).tolist())
assert stats['positive']['windows'] == 535
print(json.dumps(dict(at=T.stamp(),baseline10=reference,test10=heldout,expert=stats)))
