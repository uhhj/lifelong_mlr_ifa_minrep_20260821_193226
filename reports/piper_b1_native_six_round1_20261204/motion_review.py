"""Read a completed native-six trial, audit the command chain and recover photographic landmarks."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
parser=argparse.ArgumentParser()
parser.add_argument("work",type=Path)
parser.add_argument("trial",type=Path)
parser.add_argument("expert",type=Path)
parser.add_argument("--frames",type=Path)
arg=parser.parse_args()
cv2.setNumThreads(1)
work,trial=arg.work,arg.trial
station=work/"piper_test_console_pika_b1_full_v1"
fkpath=work/"offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py"
sys.path.insert(0,str(fkpath.parent))
from fit_gripper import flange
def load_rows(file): return (json.loads(row) for row in file.open("rb") if row.strip())
def quant(v):return np.round(np.percentile(v,[0,50,95,100]),3).tolist()
def joint(q):return np.rad2deg(np.asarray(q)[:,:6])
log=list(load_rows(trial.with_suffix(".jsonl")))
head=log[0]
assert hashlib.sha256(fkpath.read_bytes()).hexdigest()==head["policy"]["safety_envelope"]["geometry_sha256"]
start,=[x for x in log if x["event"]=="start"]
end,=[x for x in log if x["event"]=="end"]
cmd=[x for x in log if x.get("event")=="prediction" and x["mode"]=="execute"]
assert all(r.get("sent_ids")==[341,342,343] and r["pika_write_sent"] is False and r["pika_target_mm"] is None for r in cmd)
obs=[r for r in load_rows(trial/"inputs.jsonl") if r["mode_at_query"]=="execute"]
assert cmd and len({r["stamp"] for r in obs})==len(obs) and {r["stamp"] for r in cmd}<={r["stamp"] for r in obs}
tip=np.array(head["policy"]["safety_envelope"]["flange_tip_mm"])
def xyz(q):
    T=flange(joint(q))
    return T[:,:3,3]+T[:,:3,:3]@tip,T[:,:3,:3]
xy,rots=xyz([r["q"] for r in obs])
raw,_=xyz([r["ode_raw_target"] for r in cmd])
sent,_=xyz([r["sent"] for r in cmd])
fb,_=xyz([r["q"] for r in cmd])
t=(np.array([r["stamp"] for r in obs])-start["mono_ns"])/1e9
expert=json.loads((arg.expert/"rows.json").read_bytes())["expert"]
lo,hi=min(e["z_mm"] for e in expert),max(e["z_mm"] for e in expert)
ix=int(np.argmin(xy[:,2]))
ids=np.flatnonzero((xy[:,2]>=lo)&(xy[:,2]<=hi))
angles=Rotation.from_matrix(np.array([e["R"] for e in expert]))
def twist(i):
    r=angles.inv()*Rotation.from_matrix(rots[i])
    q=r[int(np.argmin(r.magnitude()))].as_quat()
    return float((np.rad2deg(2*np.arctan2(q[2],q[3]))+180)%360-180)
wall=lambda r:datetime.fromtimestamp((head["wall_ns"]+r["mono_ns"]-head["mono_ns"])/1e9,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")
base=dict(start=wall(start),end=wall(end),elapsed_s=round((end["mono_ns"]-start["mono_ns"])/1e9,3),reason=end["detail"],outcome=end["outcome"],inputs=len(obs),commands=len(cmd),pika_writes=0,grip_status=sorted(set(r["gripper_at_image"]["status"] for r in cmd)),grip_mm=quant([r["gripper_at_image"]["width_mm"] for r in cmd]),
    expert_z_range=[lo,hi],measured_z_start_min_end_mm=xy[[0,ix,-1],2].round(3).tolist(),min_time_s=round(t[ix],3),expert_height_frames=len(ids),measured_min_minus_expert_max_mm=round(float(xy[ix,2]-hi),3),raw_min_z_mm=round(float(min(raw[:,2])),3),sent_min_z_mm=round(float(min(sent[:,2])),3),twist_at_lowest_deg=round(twist(ix),3),camera_skew_ms=quant([r["skew_ns"]/1e6 for r in obs]),command_latency_ms=quant([(r["send_finished_ns"]-r["stamp"])/1e6 for r in cmd]),source_sha256=hashlib.sha256(trial.with_suffix(".jsonl").read_bytes()).hexdigest())
grip=np.array([r["p"][6] for r in obs])
base["raw_predicted_width_mm"]=quant(grip)
base["axis_delta_deg_first_to_last"]=(joint([obs[-1]["q"]])-joint([obs[0]["q"]])).round(3).tolist()[0]
base["phases"]=[]
keyframes=[]
for seconds in (0,1,2,3,4,5,6,7.5,9,11,13,t[ix],t[-1]):
    i=int(np.argmin(abs(t-seconds)))
    if i in keyframes:continue
    keyframes.append(i)
    base["phases"].append(dict(t=round(float(t[i]),2),tip_xyz_mm=xy[i].round(1).tolist(),twist_deg=round(twist(i),1),model_width_mm=round(float(grip[i]),1)))
if arg.frames:
    arg.frames.mkdir(exist_ok=True)
    sheets=[]
    for i in sorted(keyframes):
        im=cv2.imread(str(trial/obs[i]["images"]["scene"]))
        if im is None:raise RuntimeError("missing archived scene")
        out=cv2.resize(im,(640,240))
        cv2.rectangle(out,(0,0),(250,24),(0,0,0),-1)
        cv2.putText(out,f"{t[i]:.2f}s   tip Z {xy[i,2]:.1f} mm",(8,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        sheets.append(out)
        if i in (0,ix,len(obs)-1):cv2.imwrite(str(arg.frames/f"frame_{i}.jpg"),im)
    for j in range(0,len(sheets),4):
        cv2.imwrite(str(arg.frames/f"panel_{j//4}.jpg"),np.vstack(sheets[j:j+4]))
print(json.dumps(base,ensure_ascii=False,indent=2))
