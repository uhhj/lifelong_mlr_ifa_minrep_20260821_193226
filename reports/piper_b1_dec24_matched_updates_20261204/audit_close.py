"""Compare actual synchronized wrist images and measured TCP at the early trigger."""
from decimal import Decimal
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from geometry import data, read


def quantiles(samples):
    return np.percentile(samples, [0, 25, 50, 75, 100]).round(3).tolist()


def tile(image, label, width=240):
    view=cv2.resize(image,(width,round(width*image.shape[0]/image.shape[1])),interpolation=cv2.INTER_AREA)
    view=cv2.copyMakeBorder(view,23,0,0,0,cv2.BORDER_CONSTANT)
    cv2.putText(view,label,(3,16),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
    return view


def audit(work, geo, trial, out):
    eps, labels, stamps, states, _, fk, paths=data(work,geo,trial)
    matrix=np.array(geo['contact_crosscheck']['December']['fitted_matrix'])
    rows=[]; experts=[]
    for e in eps:
        if not e['id'].startswith('20261202_'):
            continue
        a,b=e['start'],e['stop']
        info=labels[e['id']]
        c,k=info['close_index'],info['contact_index']
        points=fk(states[a:b]); xyz=points[c]
        uv=np.array(info['uv'])
        xy=np.r_[uv,1]@matrix
        rows.append(dict(id=e['id'],close_frame=c,close_time_s=float(stamps[a+c]-stamps[a])/1e9,
                         z_mm=float(xyz[2]),distance_dec_map_mm=float(np.linalg.norm(xyz[:2]-xy)),
                         distance_own_contact_mm=float(np.linalg.norm(xyz[:2]-points[k,:2])),
                         feedback_width_mm=float(states[a+c,6])))
        path=paths(work,e,stamps[a:b])[c]
        wrist=cv2.imread(str(path.parent.parent/'wrist'/path.name))
        experts.append(tile(wrist,e['id'][9:15]+' f'+str(c),160))
    assert len(rows)==24
    cv2.imwrite(str(out/'training_close_wrist.jpg'),np.vstack([np.hstack(experts[n:n+6]) for n in range(0,24,6)]))
    summary={k:quantiles([row[k] for row in rows]) for k in rows[0] if k!='id'}
    p=work/'recordings/20261202_163150_3201875'
    observed=[json.loads(line) for line in (p/'alignment.jsonl').open()]
    stamps2=np.array([row['sample_monotonic_ns'] for row in observed])
    points=fk([row['feedback']['joints_rad'] for row in observed])
    measured=np.array([row['feedback']['gripper_mm'] for row in observed])
    demand=np.array([row['target']['gripper_mm'] for row in observed])
    close=int(np.flatnonzero((demand[:-1]>55)&(demand[1:]<=55))[0])+1
    hits=np.flatnonzero((measured[:-2]<=49)&(measured[1:-1]<=49)&(measured[2:]<=49))
    contact=int(hits[hits>=close-6][0])
    files=sorted((p/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda f:Decimal(f.stem))
    assert len(files)==len(points) and max(abs(int(Decimal(f.stem)*10**9)-int(t)) for f,t in zip(files,stamps2))<=502
    # Center of top face in the initial overhead image, in native 640 x 480 coordinates.
    uv=[253,336]
    estimated_xy=np.r_[uv,1]@matrix
    frames={}; views=[]
    for i in (0,56,61,63,100,close-1,close,contact):
        xyz=points[i]
        frames[i]=dict(t_s=float(stamps2[i]-stamps2[0])/1e9,xyz_mm=xyz.tolist(),
                       distance_dec_map_mm=float(np.linalg.norm(xyz[:2]-estimated_xy)),
                       distance_own_contact_mm=float(np.linalg.norm(xyz[:2]-points[contact,:2])),
                       z_minus_own_close_mm=float(xyz[2]-points[close,2]),
                       feedback_width_mm=float(measured[i]),expert_target_mm=float(demand[i]))
        h=files[i]
        wrist=cv2.imread(str(h.parent.parent/'wrist'/h.name))
        views.append(np.vstack([tile(cv2.imread(str(h)),f'overhead f{i}'),tile(wrist,f'wrist f{i}')]))
    cv2.imwrite(str(out/'heldout_wrist.jpg'),np.vstack([np.hstack(views[i:i+4]) for i in (0,4)]))
    result=dict(episode=p.name,block_uv=uv,estimated_block_xy_mm=estimated_xy.tolist(),
                contact_proxy_loo_mm=geo['contact_crosscheck']['December']['own_loo_distance'],
                training=rows,training_quantiles=summary,close=close,contact=contact,heldout=frames)
    (out/'close_evidence.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    work,geo,trial,out=map(Path,sys.argv[1:])
    audit(work,read(geo),trial,out)
