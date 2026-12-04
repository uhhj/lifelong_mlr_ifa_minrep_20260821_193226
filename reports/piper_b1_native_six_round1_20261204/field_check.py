"""Offline comparison of completed six-axis approach records with archived B1 expert grasps."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
work,private,trial=map(Path,sys.argv[1:])
station=work/"piper_test_console_pika_b1_full_v1"
sys.path[:0]=[str(station),str(work/"offline_diagnostics/b1_spatial_ablation_20261121_2034"),
              str(private/"piper_b1_pregrasp_before_opening_20261203")]
from fit_gripper import flange
from overhead_track import visible_square
from b1_height_vision import fingertip
import importlib.util
review_path=private/"piper_b1_pregrasp_before_opening_20261203/review.py"
spec=importlib.util.spec_from_file_location("archived_wrist_review",review_path)
review=importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
pad_edge=review.pad_edge
def read(p): return json.loads(p.read_bytes())
def rows(p):
    with p.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"): yield json.loads(line)
profile=read(station/"profiles.json")["B1-native-roi74-six-20261204"]
main=[x for x in rows(trial.with_suffix(".jsonl")) if x.get("mode")!="preview"]
active=[x for x in main if x.get("mode")=="execute" and x.get("event")=="prediction"]
start=next((x for x in main if x.get("event")=="start"),None)
end=next((x for x in main if x.get("event")=="end"),None)
assert start and end, "Run still in preview or active"
images=[x for x in rows(trial/"inputs.jsonl") if x["mode_at_query"]=="execute"]
data=dict(session=trial.name,end=end,executed_steps=len(active),execution_inputs=len(images),starts=sum(x.get("event")=="start" for x in main),pika_writes=sum(x.get("pika_write_sent") is True for x in active))
assert all(x.get("sent_ids")==[0x155,0x156,0x157] and x.get("pika_write_sent") is False for x in active)
if images:
    fk=flange(np.rad2deg(np.asarray([x["q"][:6] for x in images])))
    tip=fk[:,:3,3]+fk[:,:3,:3]@np.array(profile["safety_envelope"]["flange_tip_mm"])
    E=read(private/"rows.json")["expert"]
    zmin,zmax=min(e["z_mm"] for e in E),max(e["z_mm"] for e in E)
    data.update(min_measured_z_mm=float(tip[:,2].min()),expert_z_range_mm=[zmin,zmax],in_expert_z=sum(map(int,(tip[:,2]>=zmin)&(tip[:,2]<=zmax))))
    low=np.flatnonzero((tip[:,2]>=-12.7895)&(tip[:,2]<=18.5805))
    eR=Rotation.from_matrix(np.asarray([e["R"] for e in E]))
    anchor=[]; low_index=[]; edge=[]; closest=None; gap=[]
    for i in np.unique(np.r_[np.arange(0,len(images),5),low]):
        row=images[i]
        im=cv2.imread(str(trial/row["images"]["scene"]))
        uv=visible_square(im[:,:640],np.array([247.,342.]))
        if uv is not None: anchor.append(uv)
        if i in low:
            h=pad_edge(im[:,640:],fingertip)
            if h is not None: edge.append(h);low_index.append(i)
    data.update(low_height_frames=len(low),low_measurable_frames=len(edge),anchor_detections=len(anchor))
    if low_index:
        for i in low_index:
            r=eR.inv()*Rotation.from_matrix(fk[i,:3,:3])
            quat=r[int(np.argmin(r.magnitude()))].as_quat()
            gap.append((np.rad2deg(2*np.arctan2(quat[2],quat[3]))+180)%360-180)
        data.update(twist_deg=float(np.median(gap)),edge_median_px=float(np.median(edge)),within_expert_edge=int(sum(min(e["edge"] for e in E)<=h<=max(e["edge"] for e in E) for h in edge)))
    if len(anchor)>=3:
        uv=np.median(anchor,axis=0)
        spread=np.linalg.norm(np.asarray(anchor)-uv,axis=1)
        data.update(anchor_uv=uv.tolist(),anchor_spread_p90_px=float(np.percentile(spread,90)))
        if np.percentile(spread,90)<=7 and low_index:
            table=np.asarray(read(station/"b1_coupled_calibration.json")["overhead_matrix"])
            u=np.asarray(read(private/"evidence.json")["base_xy_radial_unit"])
            measured=(tip[low_index,:2]-np.r_[uv,1]@table)@u
            data["delta_radial_to_expert_median_mm"]=float(np.median(measured)-np.median([e["radial_mm"] for e in E if e["uv"] is not None]))
print(json.dumps(data,ensure_ascii=False))
