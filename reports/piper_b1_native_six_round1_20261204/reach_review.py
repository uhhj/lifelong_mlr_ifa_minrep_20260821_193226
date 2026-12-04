"""Offline radial and tool-angle comparison at the first descent and at matched expert heights."""
import json,hashlib
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
w,trial,archive=map(Path,sys.argv[1:])
st=w/"piper_test_console_pika_b1_full_v1"
geom=w/"offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py"
sys.path[:0]=[str(st),str(geom.parent)]
from fit_gripper import flange
from overhead_track import visible_square
def read(p): return json.loads(p.read_bytes())
def rows(p):
    with p.open("rb") as f:
        for row in f: yield json.loads(row)
records=list(rows(trial.with_suffix(".jsonl")))
h=records[0];env=h["policy"]["safety_envelope"]
assert hashlib.sha256(geom.read_bytes()).hexdigest()==env["geometry_sha256"]
offset=np.array(env["flange_tip_mm"]); table=np.array(read(st/"b1_coupled_calibration.json")["overhead_matrix"])
E=read(archive/"rows.json")["expert"];anch=[e for e in E if e["uv"] is not None]
basis=np.array(read(archive/"evidence.json")["base_xy_radial_unit"]);lat=np.array([-basis[1],basis[0]])
ref=np.array([[e["radial_mm"],e["lateral_mm"]] for e in anch]);er=Rotation.from_matrix([e["R"] for e in E])
start=next(r for r in records if r["event"]=="start")["mono_ns"]
cmd=[r for r in records if r.get("mode")=="execute" and r["event"]=="prediction"]
obs=[r for r in rows(trial/"inputs.jsonl") if r["mode_at_query"]=="execute"]
t=(np.asarray([r["stamp"] for r in obs])-start)/1e9
def pose(q):
    T=flange(np.rad2deg(np.asarray(q)[:,:6]));return T[:,:3,3]+T[:,:3,:3]@offset,T[:,:3,:3]
xyz,rot=pose([r["q"] for r in obs])
uv_samples=[]
cv2.setNumThreads(1)
for i,r in enumerate(obs):
    if i%3:continue
    im=cv2.imread(str(trial/r["images"]["scene"]))
    uv=visible_square(im[:,:640],np.array((247.,342.)))
    if uv is not None:uv_samples.append((i,uv))
ix,points=zip(*uv_samples)
uv=np.median(points,axis=0)
block=np.r_[uv,1.]@table
def offset2(x):
    return np.array([(x[:2]-block) @ basis,(x[:2]-block)@lat])-np.median(ref,axis=0)
def twist(r):
    d=er.inv()*Rotation.from_matrix(r)
    quat=d[int(np.argmin(d.magnitude()))].as_quat()
    return (np.rad2deg(2*np.arctan2(quat[2],quat[3]))+180)%360-180
closest3=sorted(anch,key=lambda e:np.linalg.norm(np.array(e["uv"])-uv))[:3]
ref3=np.median([[e["radial_mm"],e["lateral_mm"]] for e in closest3],axis=0)
lo,hi=min(e["z_mm"] for e in E),max(e["z_mm"] for e in E)
low=np.flatnonzero((xyz[:,2]>=lo)&(xyz[:,2]<=hi))
split=np.flatnonzero(np.diff(low)>1)
ilt=int(np.argmin(xyz[:,2])); first=int(low[0]); close=int(next(i for i,r in enumerate(obs) if r["p"][6]<=55))
raw,rr=pose([r["p"] for r in cmd]);sent,sr=pose([r["sent"] for r in cmd])
tx=np.array([r["send_finished_ns"] for r in cmd])
cut=np.array([min(r["cameras"]["wrist"]["host_monotonic_ns"],r["feedback_ns"]["joint_first_ns"]) for r in obs])
prev=np.searchsorted(tx,cut,side='right')-1
def phase(i):
    j=prev[i]; rp=[*offset2(xyz[i]),twist(rot[i])]
    return dict(sec=round(float(t[i]),3),z_mm=round(float(xyz[i,2]),2),feedback_radial_lateral_twist=np.round(rp,2).tolist(),
                raw_radial_lateral_twist=np.round([*offset2(raw[j]),twist(rr[j])],2).tolist() if j>=0 else None,
                sent_radial_lateral_twist=np.round([*offset2(sent[j]),twist(sr[j])],2).tolist() if j>=0 else None,
                nearest3_feedback_radial_lateral=np.round(np.array([(xyz[i,:2]-block)@basis,(xyz[i,:2]-block)@lat])-ref3,2).tolist())
groups=[g for g in np.split(low,split+1) if len(g)]
def med(g):
    return dict(n=len(g),span=np.round(t[g[[0,-1]]],3).tolist(),radial_mm=round(float(np.median([offset2(xyz[i])[0] for i in g])),2),twist_deg=round(float(np.median([twist(rot[i]) for i in g])),2))
print(json.dumps(dict(block_uv=uv.tolist(),detections=len(ix),spread90_px=round(float(np.percentile(np.linalg.norm(points-uv,axis=1),90)),2),anchor_medians_by_thirds=[np.median([p for i,p in uv_samples if a<=i<b],axis=0).round(2).tolist() for a,b in ((0,150),(150,300),(300,448)) if any(a<=i<b for i in ix)],block_center_delta_px=(uv-[247,342]).round(2).tolist(),
    reference_experts=len(E),anchored_experts=len(anch),expert_lateral_mm_min_median_max=np.percentile(ref[:,1],[0,50,100]).round(2).tolist(),closest3_uv_distances=np.round([np.linalg.norm(np.array(e["uv"])-uv) for e in closest3],2).tolist(),initial=phase(0),first_expert_height=phase(first),first_min=phase(ilt),first_predicted_under55=phase(close),low_segments=[med(g) for g in groups],reference_height_band_all=med(low)),indent=2))
