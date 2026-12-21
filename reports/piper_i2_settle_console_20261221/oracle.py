"""Regenerate the validation reference with the training loader, prior to installing the entry."""
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent
trained=HERE.parent/'i2_settle_20261221'
sys.path.insert(0,str(trained))
import verify_export as v
import numpy as np
import torch

def h(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

@torch.inference_mode()
def reference():
    v.seed(231)
    assert v.D==trained
    check=v.audit()
    assert check['station']==201 and check['shared_non_head']==76
    assert check==v.read(trained/'reload.json')['audit']
    report=v.read(trained/'held_chrono_val.json')
    model=v.Restored().eval()
    stats,z=v.demo_scores('val',model)
    b=v.frozen('val')
    assert stats['edges']==report['edges'] and stats['n']==3408
    axes=v.moves(b,z)
    w=v.WIDTH[v.arr(z['code'])].astype('<i8')
    ep=v.arr(b['ep'])
    phase=v.arr(z['route']).astype('<i8')
    path=HERE/'oracle_private.npz'
    if not path.exists():
        with path.open('xb')as f:np.savez(f,axes=axes,w=w,phase=phase,p=v.arr(z['prob']),logits=v.arr(z['raw']))
    a=np.load(path)
    assert np.array_equal(a['axes'],axes) and np.array_equal(a['w'],w)
    counts=[[int(np.sum(w[ep==i]==u))for u in (5,30,55)]for i in range(8)]
    info=dict(n=len(w),goals=h(w),axes=h(axes),stage=h(phase),episode_counts=counts,
              phase_diff=stats['phase_diff'],target_changes=stats['changes'],early_matches=stats['approach_equal'],
              source=v.sha(Path(__file__)),candidate=v.sha(trained/'candidate.json'),
              digest=v.sha(path),commands=0)
    p=HERE/'oracle.json'
    if not p.exists():
        with p.open('x')as f:json.dump(info,f,indent=2)
    assert v.read(p)==info
    print('PASS',len(w),counts,info['goals'])
if __name__=='__main__':reference()
