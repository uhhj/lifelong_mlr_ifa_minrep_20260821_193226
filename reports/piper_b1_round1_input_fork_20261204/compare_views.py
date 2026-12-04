"""Compare the archived field view with the three nearest training layouts and check phase alignment."""
from pathlib import Path
import json
import sys
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
work,trial,pose_dir,domain,out=map(Path,sys.argv[1:])
read=lambda f:json.loads(f.read_bytes())
diag=work/"offline_diagnostics";native=diag/"b1_native_roi_imagenet74_20261203"
sys.path[:0]=[str(native),str(diag/"b1_spatial_ablation_20261121_2034")]
from native_cache import episode_paths
from fit_gripper import flange
cv2.setNumThreads(1)
data=read(out/"curve.json"); group="nearest74"
train={r["id"]:r for r in read(domain/"geometry.json")["train"]}
cache=native/"ode_cache"
meta={e["id"]:e for e in read(cache/"metadata.json")["episodes"]}
arr=lambda s:np.load(cache/(s+".npy"),mmap_mode="r")
q,ts,head,wr=map(arr,("state","stamps_ns","head_camera","wrist_camera"))
obs=[r for r in map(json.loads,(trial/"inputs.jsonl").open()) if r["mode_at_query"]=="execute"]
log=list(map(json.loads,trial.with_suffix(".jsonl").open()))
cmd=[r for r in log if r["event"]=="prediction" and r.get("mode")=="execute"]
tip=np.array(log[0]["policy"]["safety_envelope"]["flange_tip_mm"])
def xyz(x):
    T=flange(np.rad2deg(np.atleast_2d(x)[:,:6]));return T[:,:3,3]+T[:,:3,:3]@tip
table=np.array(read(work/"piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json")["overhead_matrix"])
basis=np.array(read(pose_dir/"evidence.json")["base_xy_radial_unit"]);lat=np.array([-basis[1],basis[0]])
live=xyz([r["q"] for r in obs]); block=lambda uv:np.r_[uv,1.]@table
u=[246.82,344.78];t=np.array(data["t_s"]);cur=data["series"][group]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(2,1,figsize=(8,6.6),sharex=True,layout="constrained")
for e,y in zip(data["groups"][group],cur["reference"]):
    ax[0].plot(t,y,lw=1.4,label=e.split("_")[1])
ax[0].plot(t,data["live_lateral"],color="black",lw=2.6,label="Field feedback")
ax[0].set_ylabel("Lateral to block (mm)");ax[0].legend(ncol=2,fontsize=9);ax[0].set_title("Same elapsed time from recording start")
ax[1].plot(t,cur["gap"],label="Absolute gap",color="#a64918",lw=2)
ax[1].plot(t,cur["relative_gap"],label="Difference in travel since first sample",color="#007058",lw=2)
ax[1].axhspan(-5,5,alpha=.12,color="grey");ax[1].axvline(.394,ls=":",color="grey")
ax[1].set_ylabel("Field minus expert median (mm)");ax[1].set_xlabel("Seconds since start");ax[1].legend(fontsize=9)
for a in ax:a.grid(axis="y",alpha=.18);a.set_xlim(0,2.70)
fig.savefig(out/"lateral.png",dpi=170);plt.close(fig)
patches={"blue_tray_far_left":(34,160,85,200),"red_paper_lower_right":(300,375,342,410),"desk_hole":(475,149,532,196),"purple_lower_right":(470,439,515,466)}
registration=[];phases=[]; forks=data["forks"][group]
for i in (forks["absolute"]["index"],forks["since_start"]["index"]):
    r=obs[i]
    img=cv2.imread(str(trial/r["images"]["model"]))[:,:,::-1]
    scene=cv2.imread(str(trial/r["images"]["scene"]))[:,:640]
    field=[img[:,:288],img[:128,288:]]
    cols=[("Field",field)]
    expcols=[]
    for eid in data["groups"][group]:
        e=meta[eid];a,b=e["start"],e["stop"]; times=(ts[a:b]-ts[a])/1e9
        j=int(np.argmin(abs(times-t[i])))
        ref=[head[a+j].transpose(1,2,0),wr[a+j].transpose(1,2,0)]
        cols.append((eid.split("_")[1],ref));expcols.append(ref)
        expert_scene=cv2.imread(str(episode_paths(work,e,ts[a:b])[j]))
        if i==0:
            for name,(x,y,xx,yy) in patches.items():
                pad=24; sx,sy=max(0,x-pad),max(0,y-pad)
                template=expert_scene[y:yy,x:xx];area=scene[sy:yy+pad,sx:xx+pad]
                match=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
                _,score,_,loc=cv2.minMaxLoc(match)
                registration.append(dict(id=eid,name=name,dx=loc[0]+sx-x,dy=loc[1]+sy-y,score=round(score,3)))
    fig,axes=plt.subplots(4,4,figsize=(11,8.2),layout="constrained")
    for c,(name,views) in enumerate(cols):
        axes[0,c].set_title(name)
        for k,im in enumerate(views):
            axes[k,c].imshow(im);axes[k+2,c].imshow(cv2.addWeighted(im,.5,field[k],.5,0))
    for a in axes.flat:a.set_xticks([]);a.set_yticks([])
    for a,label in zip(axes[:,0],["Overhead ROI","Wrist","ROI overlay","Wrist overlay"]):a.set_ylabel(label)
    fig.suptitle(f"Stored RGB inputs at {t[i]:.3f} s; overlay = half field + half expert")
    fig.savefig(out/f"private_views_{i}.png",dpi=125);plt.close(fig)
for i in [0,11,44,73,80]:
    errs=[]
    for eid in data["groups"][group]:
        e=meta[eid];a,b=e["start"],e["stop"];close=train[eid]["close_index"]
        poses=xyz(q[a:a+close+1]);j=int(np.argmin(abs(poses[:,2]-live[i,2])))
        errs.append(dict(id=eid,matched_z_mismatch_mm=round(float(poses[j,2]-live[i,2]),3),
                         lateral_gap_mm=round(float(((live[i,:2]-block(u))-(poses[j,:2]-block(train[eid]["uv"])))@lat),3)))
    phases.append(dict(frame=i,time=t[i],by_nearest_preclose_z=errs))
resets=Counter()
for j in range(1,len(obs)):
    if obs[j]["plan"]["offset"]!=0 or obs[j-1]["plan"]["offset"]==7:continue
    dt=(obs[j]["stamp"]-obs[j-1]["stamp"])/1e6
    sent=np.array(obs[j]["plan"]["previous_sent"][:6]);raw=np.array(cmd[j-1]["ode_raw_target"][:6])
    resets["camera_gap_over50ms" if dt>50 else "axis_target_changed" if np.max(abs(np.rad2deg(sent-raw)))>.001 else "other"]+=1
(out/"visual_checks.json").write_text(json.dumps(dict(registration=registration,phase=phases,short_chunk_boundary_reasons=resets),indent=2)+"\n")
