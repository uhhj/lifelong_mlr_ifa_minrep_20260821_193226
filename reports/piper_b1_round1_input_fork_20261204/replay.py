"""Offline input parity, reference trajectories, modality swaps and fixed-observation scheduling."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch

work, trial, pose_dir, domain_dir, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
diag = work / "offline_diagnostics"
native = diag / "b1_native_roi_imagenet74_20261203"
cache = native / "ode_cache"
sys.path[:0] = [str(native), str(diag / "b1_reduced_proprio74_20261203"), str(diag / "b1_spatial_ablation_20261121_2034")]
from placement_replay import policy
from native_view import overhead_chw
from native_cache import episode_paths
from fit_gripper import flange

cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.set_grad_enabled(False)
read = lambda p: json.loads(p.read_bytes())
rows = lambda p: [json.loads(s) for s in p.open("rb")]
stream = rows(trial / "inputs.jsonl")
lookup = {r["stamp"]:r for r in stream}
obs = [r for r in stream if r["mode_at_query"] == "execute"]
log = rows(trial.with_suffix(".jsonl"))
cmd = [r for r in log if r.get("mode") == "execute" and r["event"] == "prediction"]
assert [r["stamp"] for r in cmd] == [r["stamp"] for r in obs]
start = next(r["mono_ns"] for r in log if r["event"] == "start")
t = np.array([(r["stamp"]-start)/1e9 for r in obs])
states = np.array([r["q"] for r in obs])
raw = np.array([r["ode_raw_target"] for r in cmd])
tip = np.array(log[0]["policy"]["safety_envelope"]["flange_tip_mm"])
def xyz(q):
    T = flange(np.rad2deg(np.atleast_2d(q).astype(np.float64)[:,:6]))
    return T[:,:3,3] + T[:,:3,:3] @ tip
def rounded(x, n=3):
    return np.asarray(x).round(n).tolist()
def save(name, value):
    (out/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")

model, _, weight = policy(native,"native_round1_replay")
assert weight == read(native/"results.json")["checkpoint_sha256"] == log[0]["policy"]["sha256"]
@lru_cache(maxsize=750)
def pixels(stamp, from_scene=False):
    r = lookup[stamp]
    if from_scene:
        im = cv2.imread(str(trial/r["images"]["scene"]))
        overhead = overhead_chw(im[:,:640])
        wr = cv2.resize(cv2.copyMakeBorder(im[:,640:],80,80,0,0,cv2.BORDER_CONSTANT),(128,128),interpolation=cv2.INTER_AREA)
        return overhead, wr[:,:,::-1].transpose(2,0,1)
    im = cv2.imread(str(trial/r["images"]["model"]))[:,:,::-1]
    return im[:,:288].transpose(2,0,1), im[:128,288:].transpose(2,0,1)
keys = ("overhead","wrist","agent_pos")
def field_input(stamp, from_scene=False):
    history = lookup[stamp]["history"]
    cams = [pixels(s,from_scene) for s in history]
    return dict(zip(keys,(np.stack([x[0] for x in cams]),np.stack([x[1] for x in cams]),
                          np.array([lookup[s]["q"] for s in history],np.float32))))
def predict(inputs):
    data = {k:torch.from_numpy(np.ascontiguousarray(a)).cuda()[None].float() for k,a in inputs.items()}
    for k in keys[:2]:
        data[k] /= 255
    anchor = data["agent_pos"][:,-1]
    return model.predict_action(data,a0=anchor,eps=torch.zeros_like(anchor))["action"][0].cpu().numpy()
@lru_cache(maxsize=600)
def plan(stamp):
    return predict(field_input(stamp))
def log_replay(i):
    p = obs[i]["plan"]
    return plan(p["chunk_stamp"])[p["offset"]]
print("Weights and archives loaded",flush=True)
par = np.stack([log_replay(i) for i in range(len(t))])
def errors(a,b):
    delta = a-b
    return dict(joints_deg=rounded(np.rad2deg(delta[:6]),7),width_mm=round(float(delta[6]),7),
                xyz_mm=rounded((xyz(a)-xyz(b))[0],6))
details=[]
for s in (0,.5,1,1.49,2.46,2.69):
    i=int(np.argmin(abs(t-s)))
    ch=obs[i]["plan"]; cs=ch["chunk_stamp"]; a=field_input(cs); b=field_input(cs,True)
    alt=predict(b)[ch["offset"]]
    details.append(dict(request_s=s,actual_s=t[i],index=i,chunk_offset=ch["offset"],png_delta=errors(par[i],raw[i]),
                        jpeg_delta=errors(alt,raw[i]),channel_mae_rgb_255={k:rounded(np.abs(a[k].astype(float)-b[k]).mean(axis=(0,2,3))) for k in keys[:2]}))
parity=dict(weight=weight,frames=len(t),points=details,max_abs_by_dim=rounded(np.max(np.abs(par-raw),axis=0),9),
            max_xyz_norm_mm=float(np.linalg.norm(xyz(par)-xyz(raw),axis=1).max()))
save("parity.json",parity)
print("Parity",parity["max_xyz_norm_mm"],flush=True)
geom=read(domain_dir/"geometry.json")
experts=read(pose_dir/"rows.json")["expert"]
basis=np.array(read(pose_dir/"evidence.json")["base_xy_radial_unit"])
lat=np.array([-basis[1],basis[0]])
table=np.array(read(work/"piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json")["overhead_matrix"])
uv=np.array([246.82,344.78])
base=lambda uv: np.r_[uv,1.] @ table
prior=sorted([e for e in experts if e["uv"]],key=lambda e:np.linalg.norm(e["uv"]-uv))[:3]
train=sorted(geom["train"],key=lambda e:np.linalg.norm(e["uv"]-uv))
groups={"nearest74":[e["id"] for e in train[:3]],"prior10":[e["id"] for e in prior]}
point={e["id"]:e for e in train}
uvprev={e["id"]:e["uv"] for e in prior}
meta=read(cache/"metadata.json")["episodes"]
meta_by={e["id"]:e for e in meta}
array=lambda s:np.load(cache/(s+".npy"),mmap_mode="r")
qs,sts,head,wr=array("state"),array("stamps_ns"),array("head_camera"),array("wrist_camera")
positions=xyz(states); fieldlat=(positions[:,:2]-base(uv)) @ lat
lowmax=max(e["z_mm"] for e in experts)
demos={}; expert_by={}; all_height=[]; all_close=[]; all_rate=[]; all_grip=[]
for e in meta:
    eid=e["id"]; a,b=e["start"],e["stop"]; q=qs[a:b]; ts=(sts[a:b]-sts[a])/1e9; pts=xyz(q)
    close=point[eid]["close_index"]
    ids=np.flatnonzero(pts[:close+1,2] <= lowmax)
    if len(ids):all_height.append(float(ts[ids[0]]))
    all_close.append(float(ts[close]));all_rate.append(float(1/np.median(np.diff(ts))))
    if len(ids):all_grip.append(q[ids[0],6])
    if eid not in set(groups["nearest74"]+groups["prior10"]):continue
    ix=np.abs(ts[:,None]-t[None,:]).argmin(0)
    demos[eid]=dict(a=a,ts=ts,q=q,pts=pts,ix=ix,close=close)
    expert_by[eid]=dict(uv=point[eid]["uv"],start_delta_live_minus_demo_deg=rounded(np.rad2deg(states[0,:6]-q[0,:6])),
        start_demo_mm=float(q[0,6]),first_height_s=float(ts[ids[0]]) if len(ids) else None,close_s=float(ts[close]),
        width_at_height_mm=float(q[ids[0],6]) if len(ids) else None)
def refcurves(group):
    result=[]
    for eid in groups[group]:
        d=demos[eid]; xy=d["pts"][d["ix"],:2]; loc=(uvprev if group=="prior10" else {eid:point[eid]["uv"]})[eid]
        result.append((xy-base(loc)) @ lat)
    return np.array(result)
curve={};forks={}
for group in groups:
    ref=refcurves(group);dif=fieldlat-np.median(ref,axis=0)
    growth=(fieldlat-fieldlat[0])-np.median(ref-ref[:,0:1],axis=0)
    forks[group]={}
    for key,y in (("absolute",dif),("since_start",growth)):
        ids=np.flatnonzero((abs(y)>5)&(t<2.72))
        forks[group][key]=dict(index=int(ids[0]),t_s=t[ids[0]],mm=y[ids[0]]) if len(ids) else None
    curve[group]=dict(reference=rounded(ref[:,:82]),gap=rounded(dif[:82]),relative_gap=rounded(growth[:82]))
save("curve.json",dict(t_s=rounded(t[:82],6),live_lateral=rounded(fieldlat[:82]),groups=groups,references=expert_by,series=curve,forks=forks))
def history_ix(j):return np.maximum(0,np.arange(j-7,j+1))
def donor_input(eid,j):
    d=demos[eid]; ii=d["a"]+history_ix(j)
    return dict(overhead=head[ii],wrist=wr[ii],agent_pos=qs[ii])
def signed_e(acts, ref, wood):
    return (xyz(acts)[-1,:2]-wood)@lat-ref
abl=[]
for group in groups:
    ref=refcurves(group)
    indices={0,int(np.argmin(abs(t-1.49))),int(np.argmin(abs(t-2.69)))}
    indices.update(x["index"] for x in forks[group].values() if x)
    for i in sorted(indices):
        field=field_input(obs[i]["stamp"]); pure=plan(obs[i]["stamp"])
        for eid in groups[group]:
            d=demos[eid];j=d["ix"][i]; donor=donor_input(eid,j)
            loc=(uvprev if group=="prior10" else {eid:point[eid]["uv"]})[eid]
            endpoint_expert=(d["pts"][min(j+7,len(d["q"])-1),:2]-base(loc))@lat
            baseline=signed_e(pure,endpoint_expert,base(uv))
            for k in ("overhead","wrist","agent_pos","gripper_only","both_images","all"):
                change=dict(field)
                if k=="gripper_only":
                    change["agent_pos"]=field["agent_pos"].copy();change["agent_pos"][:,6]=donor["agent_pos"][:,6]
                else:
                    for key in (keys if k=="all" else keys[:2] if k=="both_images" else [k]):change[key]=donor[key]
                pred=predict(change)
                # Absolute target changes include the starting pose when proprioception is replaced.
                shift=float((xyz(pred)[-1,:2]-xyz(pure)[-1,:2])@lat)
                start_shift=float((xyz(change["agent_pos"][-1])[0,:2]-xyz(field["agent_pos"][-1])[0,:2])@lat)
                abl.append(dict(group=group,index=i,t_s=t[i],donor=eid,kind=k,baseline_error_mm=baseline,
                    shift_mm=shift,change_in_predicted_displacement_mm=shift-start_shift,
                    endpoint_error_mm=baseline+shift,first_width_mm=float(pred[0,6])))
save("ablation.json",abl)
# Re-select block entries under the original observations; no simulated image or plant response.
schedules={}
for k in [1,2,4,8]:
    series=np.stack([plan(obs[i-i%k]["stamp"])[i%k] for i in range(len(t))])
    mask=np.flatnonzero(series[:,6]<=55)
    z=xyz(series); nearest=int(np.argmin(abs(t-2.69))); high=np.flatnonzero(z[:,2]<=lowmax)
    schedules[str(k)]=dict(first_width55_s=t[mask[0]] if len(mask) else None, first_height_s=t[high[0]] if len(high) else None,
        signed_lateral_shift_from_actual_at_2p69_mm=float((z[nearest,:2]-xyz(raw)[nearest,:2])@lat),
        lateral_shift_p95_first_2p7_mm=float(np.percentile(abs((z[t<=2.7,:2]-xyz(raw)[t<=2.7,:2])@lat),95)),
        lateral_shift_max_first_2p7_mm=float(np.max(abs((z[t<=2.7,:2]-xyz(raw)[t<=2.7,:2])@lat))))
chunks=[r["plan"]["chunk_stamp"] for r in obs]
offsets=[r["plan"]["offset"] for r in obs]
save("cadence.json",dict(count=len(t),hz=float((len(t)-1)/(t[-1]-t[0])),offset_counts=dict(Counter(offsets)),
               actual_chunk_lengths=dict(Counter(Counter(chunks).values())),actual_plan_count=len(set(chunks)),
               train_episode_hz_quantiles=rounded(np.percentile(all_rate,[0,50,100])),
               height_episodes=len(all_height),total_experts=len(meta),height_time_quartiles_s=rounded(np.percentile(all_height,[25,50,75])),
               height_width_quartiles_mm=rounded(np.percentile(all_grip,[25,50,75])),close_time_quartiles_s=rounded(np.percentile(all_close,[25,50,75])),
               schedules=schedules))
print("Schedules",schedules,flush=True)
in_band = [r for r in read(pose_dir/"rows.json")["expert"] if r.get("uv")]
ref_lateral = np.median([r["lateral_mm"] for r in in_band])
low = int(np.argmin(positions[:,2]))
cut = min(obs[low]["cameras"]["wrist"]["host_monotonic_ns"], obs[low]["feedback_ns"]["joint_first_ns"])
j = np.searchsorted([r["send_finished_ns"] for r in cmd], cut, side="right")-1
assert j >= 0
layers = {}
for name,row in (("offline",par[j]),("online",raw[j]),("sent",cmd[j]["sent"]),("feedback",states[low])):
    layers[name]=float((xyz(row)[0,:2]-base(uv))@lat-ref_lateral)
checks=[]
for i in (0,11,44,80):
    F=field_input(obs[i]["stamp"])
    source=plan(obs[i]["stamp"])
    for eid in groups["nearest74"]:
        de=demos[eid]; before=de["pts"][:de["close"]+1]
        j=int(np.argmin(abs(before[:,2]-positions[i,2])))
        D=donor_input(eid,j)
        for key in keys+("gripper_only",):
            modified=dict(F)
            if key=="gripper_only":
                modified["agent_pos"]=F["agent_pos"].copy()
                modified["agent_pos"][:,6]=D["agent_pos"][:,6]
            else:
                modified[key]=D[key]
            shift=(xyz(predict(modified))[-1,:2]-xyz(source)[-1,:2])@lat
            shift_start=(xyz(modified["agent_pos"][-1])[0,:2]-xyz(F["agent_pos"][-1])[0,:2])@lat
            checks.append(dict(frame=i,donor=eid,key=key,expert_index=j,height_gap_mm=float(before[j,2]-positions[i,2]),
                               endpoint_shift_mm=float(shift),displacement_shift_mm=float(shift-shift_start)))
save("height_controls.json",dict(low_frame=low,low_s=t[low],matched_sent_frame=int(np.searchsorted([r["send_finished_ns"] for r in cmd],cut,side="right")-1),
                                layers=layers,checks=checks))
