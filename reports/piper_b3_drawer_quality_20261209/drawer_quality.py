"""Audit synchronized data and prepare private contact sheets for the B3 drawer batch."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
import base64
import json
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"piper_b1_108_training_audit_20261209"))
from tech import audit_episode, runs, vector


def camera_files(root, view):
    return sorted((root / f"episode0/camera/color/{view}").glob("*.jpg"),key=lambda p:Decimal(p.stem))


def audit(drawer, images=False):
    result=audit_episode(drawer)
    rows=[json.loads(x) for x in (drawer/"alignment.jsonl").read_bytes().splitlines()]
    t=np.array([r["sample_monotonic_ns"] for r in rows],dtype=np.int64)
    f=np.array([vector(r["feedback"]) for r in rows])
    q=np.array([vector(r["target"]) for r in rows])
    i=result["first_valid_target"]
    close=result["events"]["closing"]
    release=result["events"]["release"]
    if close is not None and release is not None and not (close < release < len(t)):
        release=None
    dt=np.diff(t)
    cut=np.arange(len(t)-1)
    valid=np.isfinite(q).all(1)&np.isfinite(f).all(1)
    notes=result["errors"]
    if "missing_gripper_event_or_target" in notes:
        notes.remove("missing_gripper_event_or_target")
    seq=[np.diff([r["cameras"][v]["sequence"] for r in rows]) for v in ("overhead","wrist")]
    gaps=(dt>50_000_000)|(seq[0]!=1)|(seq[1]!=1)
    critical=(cut>=max(close-6,0))&(cut<=min((release if release is not None else len(t)-1)+6,len(t)-2)) if close is not None else np.zeros(len(t)-1,bool)
    pa=np.flatnonzero(gaps & (cut>=i)) if i is not None else np.array([],dtype=int)
    pair_ms=(t-t[0])/1e6
    p=abs(np.rad2deg(q[valid,:6]-f[valid,:6]))
    result.update(duration_s=round((t[-1]-t[0])/1e9,3),after_target_gap_count=len(pa),grasp_to_release_gaps=int((gaps&critical).sum()),
        grasp_to_release_gt80=int(((dt>80_000_000)&critical).sum()),max_jump_in_active_deg=(round(float(np.max(np.abs(np.rad2deg(np.diff(f[i:,:6],axis=0))))),3) if i is not None and i+1<len(t) else None),
        seconds_to_first_target=None if i is None else round(pair_ms[i]/1000,3),
        negative_target_grip_rows=runs(np.isfinite(q[:,6])&(q[:,6]<0)),
        target_grip_range_mm=np.round(np.nanpercentile(q[:,6],[0,50,100]),3).tolist() if valid.any() else None,
        nominal_grip_after_closing_mm=float(np.nanmin(f[close:,6])) if close is not None else None,
        gripper_first_last_mm=np.round(f[[0,-1],6],3).tolist(),
        tracking_max_axis_p95_deg=round(float(np.percentile(np.max(p,axis=1),95)),3) if len(p) else None)
    if not images:
        return result, None
    marks=[0,close if close is not None else len(t)//3,release if release is not None else int(.78*(len(t)-1)),len(t)-1]
    frames=[]
    # Drawer is fixed around the centre-upper region of the overhead view.
    for view in ("overhead","wrist"):
        paths=camera_files(drawer,view)
        for idx in marks:
            frame=cv2.imread(str(paths[idx]))
            if view=="overhead":
                frame=frame[:320,95:505]
            frame=cv2.resize(frame,(202,149),interpolation=cv2.INTER_AREA)
            cv2.rectangle(frame,(0,0),(202,17),(250,250,250),-1)
            cv2.putText(frame,f"{idx}  {pair_ms[idx]/1000:.2f}s  {f[idx,6]:.0f}mm",(5,12),cv2.FONT_HERSHEY_SIMPLEX,.37,(15,15,15),1,cv2.LINE_AA)
            frames.append(frame)
    line=np.hstack(frames)
    head=np.full((22,line.shape[1],3),240,dtype=np.uint8)
    cv2.putText(head,f"{drawer.name[9:15]}  {result['outcome']}   overhead: start/grip/release/end      wrist: start/grip/release/end",(5,16),cv2.FONT_HERSHEY_SIMPLEX,.47,(5,5,5),1,cv2.LINE_AA)
    return result,np.vstack((head,line))


def main(folder, names, images=False):
    cv2.setNumThreads(1)
    dirs=[folder/name for name in names]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(lambda directory: audit(directory,images),dirs))
    sheets={}
    for start in range(0,len(records),6) if images else ():
        sheet=np.vstack([img for _,img in records[start:start+6]])
        sheets[f"sheet_{start//6+1:02d}"]=base64.b64encode(cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,89])[1]).decode()
    return dict(records=[item for item,_ in records],sheets=sheets)


if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1]),json.loads(sys.argv[2]),"--contact-sheets" in sys.argv[3:]),allow_nan=False))
