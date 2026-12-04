"""Replay the original B1 demonstration and the matched-start field observations."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

work, trial, geometry, pose, out = map(Path, sys.argv[1:])
native = work / "offline_diagnostics/b1_native_roi_imagenet74_20261203"
cache = native / "ode_cache"
sys.path[:0] = [str(native), str(native.parent / "b1_reduced_proprio74_20261203"),
                str(native.parent / "b1_spatial_ablation_20261121_2034")]
from fit_gripper import flange
from placement_replay import policy

def read(path):
    return json.loads(path.read_bytes())

def jsonlines(path):
    return [json.loads(line) for line in path.open("rb")]

def array(name):
    return np.load(cache / (name+".npy"), mmap_mode="r")

def rounded(data):
    return np.asarray(data).round(3).tolist()

cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.set_grad_enabled(False)
records = jsonlines(trial.with_suffix(".jsonl"))
observations = jsonlines(trial / "inputs.jsonl")
lookup = {r["stamp"]:r for r in observations}
field = [r for r in observations if r["mode_at_query"]=="execute"]
cmd = [r for r in records if r.get("mode")=="execute" and r["event"]=="prediction"]
assert [r["stamp"] for r in cmd] == [r["stamp"] for r in field]
t0 = next(r["mono_ns"] for r in records if r["event"]=="start")
tip = np.asarray(records[0]["policy"]["safety_envelope"]["flange_tip_mm"])
time = np.asarray([(r["stamp"]-t0)/1e9 for r in field])
lat = np.asarray(read(pose/"evidence.json")["base_xy_lateral_unit"])
geom = read(geometry)
labels = {r["id"]:r for r in geom["train"]}
matrix = np.asarray(geom["matrix"])
meta = read(cache / "metadata.json")["episodes"]
ev = next(e for e in meta if e["id"]=="20261123_222344_1410381")
a,b = ev["start"], ev["stop"]
label = labels[ev["id"]]
close, contact = label["close_index"], label["contact_index"]
states, commands, stamps, overhead, wrist = map(array, ("state","command","stamps_ns","head_camera","wrist_camera"))
dt = (stamps[a:b]-stamps[a])/1e9
q = states[a:b]; cq = commands[a:b]
qf=np.asarray([r["q"] for r in field]); raw=np.asarray([r["ode_raw_target"] for r in cmd])
sent=np.asarray([r["sent"] for r in cmd])
field_uv = np.asarray(read(out/"previous_trial.json")["block_uv"])
def wood(uv):
    return np.r_[uv,1.] @ matrix
wood_demo,wood_field = wood(label["uv"]),wood(field_uv)

def xyz(qs):
    qs=np.asarray(qs)
    ts = flange(np.rad2deg(qs.reshape(-1,7).astype(np.float64)[:,:6]))
    p = ts[:,:3,3]+ts[:,:3,:3] @ tip
    return p.reshape(qs.shape[:-1]+(3,))

def metrics(acts, center):
    points=xyz(acts)
    return np.stack(((points[...,:2]-center) @ lat,points[...,2],acts[...,6]),axis=-1)

def donor(ep,n):
    j=ep["start"] + np.maximum(0,np.arange(n-7,n+1))
    return dict(overhead=overhead[j],wrist=wrist[j],agent_pos=states[j])

def field_input(stamp):
    history=[lookup[s] for s in lookup[stamp]["history"]]
    images=np.asarray([cv2.imread(str(trial/r["images"]["model"]))[:,:,::-1] for r in history])
    return dict(overhead=images[:,:,:288].transpose(0,3,1,2),wrist=images[:,:128,288:].transpose(0,3,1,2),
                agent_pos=np.asarray([r["q"] for r in history],np.float32))

def batch(inputs, model):
    parts=[]
    for lo in range(0,len(inputs),4):
        samples=inputs[lo:lo+4]
        obs={k:torch.from_numpy(np.stack([r[k] for r in samples])).cuda().float() for k in samples[0]}
        for k in ("overhead","wrist"):
            obs[k].div_(255)
        anchor=obs["agent_pos"][:,-1]
        parts.extend(model.predict_action(obs,a0=anchor,eps=torch.zeros_like(anchor))["action"].cpu().numpy())
    return np.asarray(parts)

model,_,weight=policy(native,"matched_1123_replay")
assert weight == records[0]["policy"]["sha256"]
cp=sorted({r["plan"]["chunk_stamp"] for r in field})
act=dict(zip(cp,batch([field_input(s) for s in cp],model)))
parity=np.array([act[r["plan"]["chunk_stamp"]][r["plan"]["offset"]] for r in field])
diff=parity-raw
assert np.max(abs(diff[:,:6]))<0.0002 and np.max(abs(diff[:,6]))<0.01
demo=batch([donor(ev,j) for j in range(len(q))],model)
print("Finished field parity and original expert replay",flush=True)

fm,dm=metrics(qf,wood_field),metrics(q,wood_demo)
j_time=abs(time[:,None]-dt[None,:]).argmin(axis=1)
d_interp=np.column_stack([np.interp(time,dt,col) for col in dm.T])
delta=fm-d_interp
def sustained(v,threshold,count=3):
    for i in range(len(v)-count+1):
        section=v[i:i+count]
        if np.all(section>threshold) or np.all(section<-threshold):
            return i
    return None
side_i,z_i=[sustained(delta[:,k],5) for k in range(2)]
low=int(fm[:,1].argmin())
def point(i):
    return dict(frame=int(i),sec=round(float(time[i]),4),demo_index=int(j_time[i]),field=rounded(fm[i]),
                elapsed_demo=rounded(d_interp[i]),delta=rounded(delta[i]))
def stat(e):
    return dict(n=len(e),mae=rounded(np.abs(e).mean(axis=0)),median_abs=rounded(np.median(abs(e),axis=0)),
                signed_median=rounded(np.median(e,axis=0)),p95_abs=rounded(np.percentile(abs(e),95,axis=0)))
def hit(series,threshold):
    return next((i for i in range(len(series)-2) if np.all(series[i:i+3]<threshold)),None)
# Training labels start at the current sample, so model element 7 is compared with reference j+7.
demo_mask=slice(0,len(q)-7)
pred=metrics(demo[:-7,-1],wood_demo)
expert=metrics(cq[7:],wood_demo)
measured_future=dm[7:]
near=slice(max(0,close-18),close+1)
want_lowest=lambda m:round(float(np.min(m[:,1])),3)
close_pred=hit(pred[:,2],50)
close_cmd=hit(expert[:,2],50)
close_state=hit(measured_future[:,2],50)
first_errors={"elapsed_side":point(side_i) if side_i is not None else None,"elapsed_z":point(z_i) if z_i is not None else None}
same_table=np.asarray(read(work/"piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json")["overhead_matrix"])
contact_ref=np.median([r["lateral_mm"] for r in read(pose/"rows.json")["expert"] if r.get("uv")])
ref_wood=np.r_[field_uv,1.]@same_table
ref_at_low=lambda q:float((xyz(q)[:2]-ref_wood)@lat-contact_ref)
cut=min(field[low]["cameras"]["wrist"]["host_monotonic_ns"],field[low]["feedback_ns"]["joint_first_ns"])
aligned=int(np.searchsorted([r["send_finished_ns"] for r in cmd],cut,side="right")-1)
assert aligned>=0
report=dict(checkpoint_sha256=weight,field_count=len(field),chunk_count=len(cp),expert_count=len(q),
          field_uv=rounded(field_uv),expert_uv=label["uv"],expert_close_index=close,expert_contact_index=contact,
          field_start=point(0),field_lowest=point(low),first_differences=first_errors,
          field_online_offline_max_joint_deg=float(np.rad2deg(abs(diff[:,:6])).max()),
          field_online_offline_max_open_mm=float(abs(diff[:,6]).max()),
          expert_self=dict(all_command=stat(pred-expert),all_feedback=stat(pred-measured_future),
              before_command_close=stat((pred-expert)[:close]),near_close=stat((pred-expert)[near]),
              close_command_s=float(dt[close]),contact_s=float(dt[contact]),predicted_close_input_s=None if close_pred is None else float(dt[close_pred]),
              expert_first_sub50_same_horizon_s=None if close_cmd is None else float(dt[close_cmd]),
              feedback_first_sub50_same_horizon_s=None if close_state is None else float(dt[close_state]),
              approach_min_predicted_z_mm=want_lowest(pred[:close+1]),approach_min_command_z_mm=want_lowest(expert[:close+1]),
              approach_min_feedback_z_mm=want_lowest(measured_future[:close+1]),near_contact=rounded(pred[contact-7]-measured_future[contact-7])),
          field_raw_open_min_mm=float(raw[:,6].min()), same_previous_expert_reference=dict(
              aligned_sent_frame=aligned,raw_mm=ref_at_low(raw[aligned]),limited_mm=ref_at_low(sent[aligned]),
              feedback_mm=ref_at_low(qf[low]),expert_1123_z_at_close_contact_mm=rounded(dm[[close,contact],1]),
              expert_1123_min_z_before_contact_mm=float(dm[:contact+1,1].min())))
# Height matching uses the observed pre-contact descent only. It is independent of policy predictions.
measurements=[]
swaps=[]
copy_images=[]
for i in sorted({0,low,*[j for j in (side_i,z_i) if j is not None]}):
    how={"elapsed":int(j_time[i])}
    if i:
        how["same_z_precontact"]=int(abs(dm[:contact+1,1]-fm[i,1]).argmin())
    if i==low:
        how["expert_close"]=close
        how["expert_contact"]=contact
    baseline=field_input(field[i]["stamp"])
    batch_names=[]; batch_in=[]
    for match,j in how.items():
        ref=donor(ev,j)
        shifts=[]
        for mode in ("field","overhead","wrist","both_images","agent_pos","six_axes","jaw","all"):
            inp=dict(baseline)
            if mode in ("overhead","wrist","agent_pos"):
                inp[mode]=ref[mode]
            if mode in ("both_images","all"):
                for k in ("overhead","wrist"):
                    inp[k]=ref[k]
            if mode=="all":
                inp["agent_pos"]=ref["agent_pos"]
            if mode in ("six_axes","jaw"):
                dim=slice(0,6) if mode=="six_axes" else slice(6,7)
                inp["agent_pos"]=baseline["agent_pos"].copy()
                inp["agent_pos"][:,dim]=ref["agent_pos"][:,dim]
            batch_names.append((match,j,mode,inp["agent_pos"][-1]))
            batch_in.append(inp)
        if match=="elapsed" or (i==low and match in ("expert_close","same_z_precontact")):
            copy_images.append((f"{time[i]:.3f}s / {dt[j]:.3f}s",baseline,ref))
    calculated=batch(batch_in,model)
    base_pred=metrics(calculated[0],wood_field)
    base_start=metrics(baseline["agent_pos"][-1],wood_field)
    for (match,j,mode,entry),p in zip(batch_names,calculated):
        donor_end=metrics(cq[min(j+7,len(q)-1)],wood_demo)
        check=metrics(p,wood_demo if mode=="all" else wood_field)
        onset=metrics(entry,wood_demo if mode=="all" else wood_field)
        swaps.append(dict(frame=i,t_s=float(time[i]),match=match,demo_index=j,demo_s=float(dt[j]),mode=mode,
             field_demo_anchor_z_gap_mm=float(fm[i,1]-dm[j,1]),pred_final=rounded(check[-1]),
             pred_error_vs_expert_cmd=rounded(check[-1]-donor_end),shift_from_field=rounded(check[-1]-base_pred[-1]),
             change_in_relative_motion=rounded((check[-1]-onset)-(base_pred[-1]-base_start)),
             predicted_min_open_mm=round(float(p[:,6].min()),3),
             predicted_final_with_previous_side_reference_mm=round(ref_at_low(p[-1]),3)))
report["swaps"]=swaps
# Compare camera appearance at the selected start with both training batches.
# RGB differences are descriptive because camera contents and agent pose also change.
for group in ("20261123","20261202"):
    eps=[e for e in meta if e["id"].startswith(group)]
    measures=[]
    windows=[]
    f0=copy_images[0][1]
    for e in eps:
        d=donor(e,0)
        mae=[float(np.abs(f0[k][-1].astype(float)-d[k][-1]).mean()) for k in ("overhead","wrist")]
        degree=float(np.linalg.norm(np.rad2deg(qf[0,:6]-d["agent_pos"][-1,:6])))
        measures.append((degree,*mae))
        evt=labels[e["id"]]["close_index"]
        for label_phase,j in (("start",0),("approach",max(0,evt-26)),("before_close",max(0,evt-8)),("close",evt)):
            ix=e["start"]+j+7
            windows.append((label_phase,donor(e,j),commands[ix],states[ix]))
    nearest=min(measures)
    report.setdefault("batch_start_image_distance",{})[group]=dict(count=len(eps),
              RGB_mae_overhead_wrist_p50=rounded(np.median(np.asarray(measures)[:,1:],axis=0)),
              nearest_pose_deg_l2=float(nearest[0]),nearest_pose_RGB_mae=rounded(nearest[1:]))
    pred_by_group=batch([r[1] for r in windows],model)[:,-1]
    # Phase and targets are aligned within each episode so the wood reference cancels.
    goal_commands=np.asarray([r[2] for r in windows])
    prediction_error=metrics(pred_by_group,np.zeros(2))-metrics(goal_commands,np.zeros(2))
    report.setdefault("batch_teacher_replay",{})[group]={
       k:stat(prediction_error[np.asarray([r[0]==k for r in windows])])
       for k in ("start","approach","before_close","close")}
ref0=copy_images[0][2]
report["selected_reference_RGB_mae"]=rounded([np.abs(copy_images[0][1][k][-1].astype(float)-ref0[k][-1]).mean() for k in ("overhead","wrist")])

def tile(scene,label):
    caps=[]
    for k in ("overhead","wrist"):
        rgb=scene[k][-1].transpose(1,2,0)
        im=cv2.resize(rgb,(288,192))[:,:,::-1].copy()
        cv2.putText(im,f"{label} {k}",(6,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
        caps.append(im)
    return np.hstack(caps)
panels=[]
for stamp,f,d in copy_images:
    mix=dict(f)
    for k in ("overhead","wrist"):
        mix[k]=cv2.addWeighted(f[k][-1].transpose(1,2,0),.5,d[k][-1].transpose(1,2,0),.5,0).transpose(2,0,1)[None]
    panels.extend((np.hstack((tile(f,"Field "+stamp),tile(d,"Demo "+stamp))),np.hstack((tile(mix,"Overlay "+stamp),np.zeros((192,576,3),np.uint8)))))
cv2.imwrite(str(out/"private_views.jpg"),np.vstack(panels))
np.savez_compressed(out/"private_trace.npz",field_time=time,expert_time=dt,field=fm,expert=dm,
                    raw=metrics(raw,wood_field),sent=metrics(sent,wood_field),pred_expert=pred,expert_command=expert,
                    first_side=side_i if side_i is not None else -1,first_z=z_i if z_i is not None else -1)
(out/"replay.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print("Matched replay complete",flush=True)
