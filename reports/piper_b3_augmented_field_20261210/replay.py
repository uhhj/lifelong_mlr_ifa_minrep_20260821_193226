"""Replay three trained models on identical archived observation windows and plan offsets."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def summarize(values, times, anchor):
    binary = values < 50
    changes = np.r_[True, binary[1:] != binary[:-1]]
    return dict(predicted_mm=np.round([values.min(),values.max()],3).tolist(),
                targets=[dict(t_s=round(float(t),3),target=30 if b else 70) for t,b in zip(times[changes],binary[changes])],
                pred_at_closest_mm=round(float(values[anchor]),3))


def audit(project):
    tools = project / "agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from b3_drawer_policy import load,local_actions
    from catalog import catalog
    from i1_eef_ik import solve,fk
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    cache=project/"offline_diagnostics/b3_drawer_state4_20261209/cache"
    eps=json.loads((cache/"metadata.json").read_bytes())["episodes"]
    j,ep=next((j,ep) for j,ep in enumerate(eps) if ep["episode_id"]=="20261209_203552_2572636")
    arrays={k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("images","state","command","stamps_ns","prefix","gap_after")}
    lo,hi=ep["start"],ep["stop"]
    audit_rows=json.loads((cache.parent/"audit/episode_audit.json").read_bytes())
    phase=next(r["visual_phase_rows"]["closing"] for r in audit_rows if r["episode"]==ep["episode_id"])
    ref=lo+phase-ep["source_rows_inclusive"][0]
    refpos=fk(arrays["state"][ref,:6].astype(float))[0]
    assert not arrays["gap_after"][lo:hi-1].any()
    dt=(arrays["stamps_ns"][lo:hi]-arrays["stamps_ns"][lo])*1e-9
    profiles=catalog()
    output={}
    model_demo={}
    for name,suffix in [("noise","Noise05"),("zero","Zero10"),("full","C10")]:
        key=f"B3-Drawer-{suffix}-20261210"
        model=load(profiles[key],torch.device("cuda"),tools)[0]
        demo=[]
        for i in range(lo,hi,8):
            h=np.concatenate((arrays["prefix"][j],arrays["images"][lo:lo+1])) if i==lo else arrays["images"][i-7:i+1]
            y=local_actions(model,h[None].copy(),arrays["state"][i:i+1].copy(),use_state=True)
            demo.extend(y[0,:hi-i,-1])
        model_demo[name]=summarize(np.array(demo),dt,ref-lo)
        for stamp in ("153204","153323"):
            path,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
            events=read(path)
            t0=next(e["mono_ns"] for e in events if e["event"]=="start")
            sent=[e for e in events if e.get("sent") and e.get("mode")=="execute"]
            qpos=fk(np.array([e["measured_at_send"][:6] for e in sent]))[0]
            anchor=int(np.argmin(np.linalg.norm(qpos-refpos,axis=1)))
            observations={q["stamp"]:q for q in read(path.with_suffix("")/"inputs.jsonl") if q.get("mode_at_query")=="execute"}
            plans={}
            predicted=[]
            joint_error=0.
            for row in sent:
                q=observations[row["stamp"]]
                plan=q["plan"]
                if plan["recomputed"]:
                    imgs=[]
                    for frame in q["window"]:
                        src=cv2.cvtColor(cv2.imread(str(path.with_suffix("")/frame["images"]["model"])),cv2.COLOR_BGR2RGB)
                        imgs.append(np.stack(np.split(src,2,axis=1)))
                    arr=np.stack(imgs).transpose(0,1,4,2,3)[None].copy()
                    feedback=np.array([q["q"]],dtype=np.float32)
                    pred=local_actions(model,arr,feedback,use_state=True)[0]
                    if name=="noise":
                        pred[:,:6]=solve(feedback[0,:6].astype(float),pred[:,:6])
                    plans[q["stamp"]]=pred
                y=plans[plan["chunk_stamp"]][plan["offset"]]
                predicted.append(y[-1])
                if name=="noise":
                    joint_error=max(joint_error,float(np.max(np.rad2deg(np.abs(y[:6]-row["p"][:6])))))
            y=np.array(predicted)
            times=np.array([(e["mono_ns"]-t0)*1e-9 for e in sent])
            summary=summarize(y,times,anchor)
            if name=="noise":
                width_error=float(np.max(np.abs(y-np.array([r["p"][-1] for r in sent]))))
                assert width_error<.001 and joint_error<.001
                summary["logged_max_abs_error_deg_mm"]=[joint_error,width_error]
            output.setdefault(stamp,{})[name]=summary
        del model
    return dict(failed_observation_replay=output,reference_training_episode=ep["episode_id"],reference_predictions=model_demo,
                reference_expert=summarize(arrays["command"][lo:hi,6],dt,ref-lo))

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]))))
