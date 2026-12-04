"""Run the frozen holdout and matched field readouts on baseline and augmented EMA."""
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

def read(path):
    return json.loads(path.read_bytes())

def field_replay(work, trial, reference, pose, variants, out):
    from placement_replay import policy
    from fit_gripper import flange
    from functools import lru_cache

    frames=[json.loads(line) for line in (trial/"inputs.jsonl").open("rb")]
    by={r["stamp"]:r for r in frames}
    obs=[r for r in frames if r["mode_at_query"]=="execute"]
    log=[json.loads(line) for line in trial.with_suffix(".jsonl").open("rb")]
    cmd=[r for r in log if r.get("mode")=="execute" and r["event"]=="prediction"]
    assert len(obs)==len(cmd)==149 and [r["stamp"] for r in obs]==[r["stamp"] for r in cmd]
    t0=next(r["mono_ns"] for r in log if r["event"]=="start")
    rel=np.array([(r["stamp"]-t0)/1e9 for r in obs])
    tip=np.asarray(log[0]["policy"]["safety_envelope"]["flange_tip_mm"])
    table=np.asarray(read(work/"piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json")["overhead_matrix"])
    wood=np.r_[reference["field_uv"],1.] @ table
    lat=np.asarray(read(pose/"evidence.json")["base_xy_lateral_unit"])
    center=np.median([r["lateral_mm"] for r in read(pose/"rows.json")["expert"] if r.get("uv")])
    # Use exact checkpoints at the two frozen frames; these were selected before training.
    focal=(15,117)
    assert abs(rel[15]-.545)<.002 and abs(rel[117]-4.112)<.002

    def measure(actions):
        transforms=flange(np.rad2deg(actions[:,:6].astype(float)))
        xyz=transforms[:,:3,3]+transforms[:,:3,:3] @ tip
        return np.column_stack(((xyz[:,:2]-wood) @ lat - center,xyz[:,2],actions[:,6]))

    @lru_cache(maxsize=180)
    def pack(stamp):
        r=by[stamp]
        im=cv2.imread(str(trial/r["images"]["model"]))[:,:,::-1]
        return im[:,:288].transpose(2,0,1),im[:128,288:].transpose(2,0,1),r["q"]

    def predict(model,stamp):
        h=list(zip(*(pack(s) for s in by[stamp]["history"])))
        data={key:torch.as_tensor(np.asarray(v),device="cuda").unsqueeze(0).float()
              for key,v in zip(("overhead","wrist","agent_pos"),h)}
        for k in ("overhead","wrist"):
            data[k].div_(255)
        q=data["agent_pos"][:,-1]
        return model.predict_action(data,a0=q,eps=torch.zeros_like(q))["action"][0].cpu().numpy()

    def first_three(mask):
        ix=next((i for i in range(len(mask)-2) if mask[i:i+3].all() and rel[i+2]-rel[i]<=.12),None)
        return None if ix is None else round(float(rel[ix+2]),4)

    result={}
    raw=np.asarray([r["ode_raw_target"] for r in cmd])
    for name,folder in variants.items():
        model,_,sha=policy(folder,name+"_robust")
        if name=="native":
            assert sha==log[0]["policy"]["sha256"]
        plans={stamp:predict(model,stamp) for stamp in sorted({r["plan"]["chunk_stamp"] for r in obs})}
        stream=np.asarray([plans[r["plan"]["chunk_stamp"]][r["plan"]["offset"]] for r in obs])
        if name=="native":
            assert np.max(abs(raw[:,:6]-stream[:,:6]))<2e-4 and np.max(abs(raw[:,6]-stream[:,6]))<.01
        xyz=measure(stream)
        cases={}
        for i in focal:
            q=measure(predict(model,obs[i]["stamp"]))
            cases[str(i)]=dict(sec=float(rel[i]),lateral_mm=float(q[-1,0]),z_mm=float(q[-1,1]),
                               opening_mm=float(q[-1,2]),lowest_target_z_mm=float(q[:,1].min()),
                               smallest_target_opening_mm=float(q[:,2].min()))
        low=abs(rel-4.112)<=.35
        outside=xyz[:,1]<log[0]["policy"]["safety_envelope"]["minimum_tcp_z_mm"]
        result[name]=dict(sha256=sha,cases=cases,stream_closes_s=first_three(xyz[:,2]<50),
              stream_near_low_closes_s=first_three(low & (xyz[:,2]<50)),
              stream_near_low_min_width_mm=float(xyz[low,2].min()),
              stream_near_low_median_abs_side_mm=float(np.median(abs(xyz[low,0]))),
              stream_min_z_mm=float(xyz[:,1].min()),num_raw_targets_below_safety_floor=int(outside.sum()))
        del model
        torch.cuda.empty_cache()
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def holdout(work,domain,out,aug):
    # Reuse the frozen reference windows and expected episode membership verbatim.
    source=(domain/"replay.py").read_text()
    modifications=(
       ("for name,folder in (('weak',weak),('native',native)):",
        "for name,folder in (('weak',weak),('native',native),('augmented',AUGMENTED)):"),
       ("        assert h==read(native/'results.json')","        if name!='augmented': assert h==read(native/'results.json')"),
       ("if name=='native':obs.update(orig)","if name!='weak':obs.update(orig)"),
    )
    for old,new in modifications:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    env=dict(__name__="heldout_23_replay",AUGMENTED=aug)
    exec(compile(source,str(domain/"replay.py"),"exec"),env)
    env["run"](work,out)
    observed=read(out/"replay.json")
    original=read(domain/"replay.json")
    prev=original["metrics"]["close_minus_18"]["all"]
    main=observed["metrics"]["close_minus_18"]["all"]
    assert main["episodes"]==prev["episodes"]==23
    for name in ("native","weak"):
        assert np.allclose(main[name]["feedback_error_mm"]["absolute"],prev[name]["feedback_error_mm"]["absolute"],atol=.05,rtol=0)
    return observed,main

def main(work,aug,domain,trial,reference_path,pose):
    native=work/"offline_diagnostics/b1_native_roi_imagenet74_20261203"
    sys.path[:0]=[str(native),str(native.parent/"b1_reduced_proprio74_20261203"),
                  str(native.parent/"b1_spatial_ablation_20261121_2034")]
    out=aug/"acceptance"
    out.mkdir(exist_ok=True)
    domain_geo=out/"geometry.json"
    domain_geo.write_bytes((domain/"geometry.json").read_bytes())
    field=field_replay(work,trial,read(reference_path),pose,dict(native=native,augmented=aug),out/"field.json")
    table,hold=holdout(work,domain,out,aug)
    before,after=(hold[k]["feedback_error_mm"]["absolute"] for k in ("native","augmented"))
    previous,new=(field[k] for k in ("native","augmented"))
    initial_prior,initial_new=(r["cases"]["15"] for r in (previous,new))
    low_prior,low_new=(r["cases"]["117"] for r in (previous,new))
    # Frozen thresholds are in physical units. Replays do not test contacting a block.
    checks=dict(heldout_forward_noninferior=after[0]<=before[0]+2.,
                heldout_lateral_noninferior=after[1]<=before[1]+1.,
                early_height_reduced=initial_new["z_mm"]<=initial_prior["z_mm"]-8.,
                low_side_error_reduced=abs(low_new["lateral_mm"])<=abs(low_prior["lateral_mm"])-5.,
                sustained_close_near_low=new["stream_near_low_closes_s"] is not None,
                no_more_raw_floor_violations=new["num_raw_targets_below_safety_floor"]<=previous["num_raw_targets_below_safety_floor"])
    result=dict(status="offline_acceptance",holdout=hold,field=field,checks=checks,
                proceed_to_supervised_rehearsal=all(checks.values()),
                domain_program_sha256=hashlib.sha256((domain/"replay.py").read_bytes()).hexdigest(),
                observation_wall_epoch_s=time.time())
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        main(*map(Path,sys.argv[1:]))
