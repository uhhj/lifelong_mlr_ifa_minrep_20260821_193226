"""Inventory of repeated observed grasp attempts. Does not assign demonstrations to the training split."""
from pathlib import Path
import numpy as np,json,collections
D=Path(__file__).resolve().parent
WD=D.parent.parent
C=WD.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
splits={e['episode_id']:e['split']for e in json.loads((C/'metadata.json').read_bytes())['episodes']}
def find():
    data=[]
    for path in sorted((WD/'recordings').glob('202612*/episode_summary.json')):
        info=json.loads(path.read_bytes())
        if info.get('task')!='I2':continue
        episode=path.parent.name
        split=splits.get(episode,'unassigned')
        item=dict(id=episode,split=split,status=info['outcome'])
        data.append(item)
        if split in ('val','test'):continue
        rows=[json.loads(z)for z in (path.parent/'alignment.jsonl').open('rb') if z.strip()]
        m=np.array([((r.get('feedback')or{}).get('gripper_mm') or 0.)for r in rows])
        v=np.array([((r.get('target')or{}).get('gripper_mm') or 0.)for r in rows])
        edges=[];closed=False
        for j in range(len(rows)):
            if v[j]<1:continue
            if not closed and v[j]<37:
                edges.append([j,'c']);closed=True
            elif closed and v[j]>51:
                edges.append([j,'o']);closed=False
        changes=[]
        for a,b in zip(edges,edges[1:]+[[len(rows),'']]):
            w=m[a[0]:b[0]];w=w[w>0]
            if len(w):changes.append([a[1],a[0],round(float(w.min()),2),round(float(w.max()),2)])
        item['events']=changes
    count=collections.Counter((u['split'],u['status'])for u in data)
    return dict(count={k+'_'+v:n for (k,v),n in count.items()},items=data)
if __name__=='__main__':
    r=find();(D/'inventory_private.json').write_text(json.dumps(r))
    print(r['count'],flush=True)
