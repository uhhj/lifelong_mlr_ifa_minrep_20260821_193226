"""Collect frozen predictions on the official B3 anchors. No robot I/O."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import torch,cv2
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init(station):
    sys.path.insert(0,str(station))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    try:
        from b3_state5_policy import DrawerPredictor
    except Exception:
        raise
    p=read(station/'profiles.json')['B3-Drawer-J35-OBS55-P0-E03-15-20261214']
    assert (p['gripper_close_mm'],p['gripper_open_mm'])==(15,55)
    obj=DrawerPredictor(p)
    return obj
def arrays(station):
    diag=station.parents[1]/'offline_diagnostics'
    data=diag/'b3_drawer_state4_20261209/cache'
    marks=read(diag/'b3_drawer_state5_20261213/variants/J/phase_marks.json')
    axis=read(diag/'b3_drawer_staged_20261213/index.json')['data']['axis']
    return data,marks,axis
@torch.inference_mode()
def main(station,splits):
    data,marks,axis=arrays(station)
    obj=init(station)
    print('frozen J35 and E03 loaded',flush=True)
    imgs,q,valid,gap=[np.load(data/(n+'.npy'),mmap_mode='r') for n in ('images','state','gripper_valid','gap_after')]
    from i1_eef_ik import fk
    for split in splits:
        start=time.monotonic()
        ids=np.load(data/(split+'.npy'))
        records=[]
        for m in marks:
            if m['split']!=split:continue
            lo,hi=m['start'],m['stop']
            c,r=m['close'],m['release']
            use=ids[(ids>=max(lo+7,c-10))&(ids<min(r,hi-8))]
            for idx in use:
                i=int(idx)
                if gap[i-7:i+8].any() or not valid[i-7:i+9].all():continue
                future=q[i+1:i+9,:6].astype(float)
                states=q[i-7:i+1].copy()
                this=states[-1].astype(float)
                x=imgs[i-7:i+1].copy()[None]
                obj.reset_history()
                # Teacher forcing uses earlier intent labels only. The archived runs use model history.
                obj.handoff_pending=i>c
                obj.post.close_history.extend(c<=j<r for j in range(max(lo,i-48),i))
                obj.rows=states
                pred=obj._rollout(x,this,this)
                assert np.isfinite(pred).all()
                if i<=c:continue
                prior=[sum(list(obj.post.close_history)[-w:])/w for w in (1,8,24,48)]
                records.append((m['rank'],i,states.astype(float),pred[:,:6],future,prior,int(i>=m['pull10']),int(i>=m['pull50']),pred[:,6]))
            print(split,m['rank'],len(records),round(time.monotonic()-start,2))
        names='rank idx state pred future prior pulled late jaw'.split()
        table=dict(zip(names,map(np.asarray,zip(*records))))
        assert len(np.unique(table['rank']))=={'train':50,'val':8,'test':8}[split]
        np.savez(ROOT/(split+'.npz'),axis=axis,**table)
        print(split,'DONE',len(records),round(time.monotonic()-start,2))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2:])
