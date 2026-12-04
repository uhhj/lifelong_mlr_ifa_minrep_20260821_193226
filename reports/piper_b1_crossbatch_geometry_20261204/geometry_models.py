"""Test how well common TCP offsets or batch terms describe event-level archive geometry."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import least_squares
from geometry import data,read


def diagnose(work,geom,trial,private):
    data(work,geom,trial)
    from fit_gripper import flange
    rows=read(private)
    angle=np.array([r['contact']['q_deg'] for r in rows])
    T=flange(angle)
    uv=np.array([r['wood_uv'] for r in rows])
    uv=np.column_stack(((uv-np.array([247,342]))/30,np.ones(len(rows))))
    dec=np.array([r['id'].startswith('20261202') for r in rows])
    tip=read(work/'offline_diagnostics/b1_spatial74_20261202/coverage.json')['flange_tip_mm']
    xyz=np.array([r['contact']['xyz'] for r in rows])
    assert np.max(abs(T[:,:3,3]+T[:,:3,:3]@tip-xyz))<1e-6
    # Approximate the object's tabletop by an affine image-to-base relation;
    # successes need not have touched the same point or stopped at the same Z.
    def fit(mask,add_batch,free_tip):
        X=np.column_stack([uv,dec]) if add_batch else uv
        def unpack(v):
            off=v[-3:] if free_tip else np.zeros(3)
            m=v[:3*X.shape[1]].reshape(-1,3)
            return m,off
        def residual(v):
            m,off=unpack(v)
            return (xyz+T[:,:3,:3]@off-X@m)[mask].ravel()
        init=np.linalg.lstsq(X[mask],xyz[mask],rcond=None)[0].ravel()
        if free_tip:init=np.r_[init,[0.,0.,0.]]
        solution=least_squares(residual,init,loss='huber',f_scale=5)
        m,off=unpack(solution.x)
        return xyz+T[:,:3,:3]@off-X@m,off,m
    result={}
    for name,split,change in [('common_geometry',False,False),('batch_translation',True,False),
                              ('common_refit_tcp',False,True),('batch_and_refit_tcp',True,True)]:
        full=np.ones(len(rows),bool)
        _,off,m=fit(full,split,change)
        loo=[]
        for i in range(len(rows)):
            mask=full.copy();mask[i]=False
            error,_,_=fit(mask,split,change)
            loo.append(error[i])
        loo=np.array(loo)
        result[name]=dict(proposed_tip_change_mm=off.round(2).tolist(),batch_offset_mm=m[-1].round(2).tolist() if split else None,
                          loo_xy_mm_p50_p90=np.percentile(np.linalg.norm(loo[:,:2],axis=1),[50,90]).round(2).tolist())
    return result


if __name__=='__main__':
    w,g,t,p,o=map(Path,sys.argv[1:]);o.write_text(json.dumps(diagnose(w,read(g),t,p),indent=2))
