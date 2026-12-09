"""Choose EMA checkpoints on B3 validation and score the locked held-out episodes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

import cv2
import numpy as np
import torch

import b1eval as common
import b1train as training
from b3state import MODE, TRAIN_GROUP


RULE=("approach_mm","endpoint_mm","rotation_deg","epoch")


def number(x):
    return round(float(x),6)


def camera_phase_scores(data, episode, model, phase):
    geom=training.E.G
    ep=episode["ep"]
    lo,hi=ep["start"],ep["stop"]
    source_lo=ep["source_rows_inclusive"][0]
    start=phase["closing"]-source_lo
    stop=phase["release"]-source_lo
    paths=[]
    rotations=[]
    jaw=np.full(hi-lo,np.nan)
    aperture=data.command[lo:hi,6]
    valid=data.gripper_valid[lo:hi].astype(bool)
    gaps=data.gap_after[lo:hi].astype(bool)
    allowed=lo
    bases=episode["bases"]
    for block in np.array_split(bases,(len(bases)+15)//16):
        h,q,prev=common.vectors(data,episode,block)
        xyz,r,width=training.E.predict(model,TRAIN_GROUP,h,q,prev)
        paths.append(xyz[:,-1])
        rotations.append(r[:,-1])
        for i,w in zip(block,width):
            if i>=allowed:
                jaw[i-lo:i-lo+8]=w
                allowed=i+8
    xy=np.concatenate(paths)
    r=np.concatenate(rotations)
    local=bases-lo
    goal,orn=geom.fk(data.command[bases+7,:6].astype(float))
    err=np.linalg.norm(xy-goal,axis=1)
    rotation=geom.rotation_deg(r,orn)
    assert np.isfinite(err).all() and np.isfinite(rotation).all()
    approach=local+7<=start
    pull=(local>=start)&(local+7<=stop)
    assert approach.any() and pull.any()
    current=geom.fk(data.state[bases,:6].astype(float))[0]
    hs,he=geom.fk(data.state[[lo+start,lo+stop],:6].astype(float))[0]
    axis=he-hs
    axis_norm=np.linalg.norm(axis)
    movement=(goal-current)@axis/axis_norm if axis_norm>1 else np.zeros(len(local))
    progress=(xy-current)@axis/axis_norm if axis_norm>1 else np.zeros(len(local))
    active=pull&(movement>1.)
    hold=slice(start+(stop-start)//4,stop-(stop-start)//4)
    held=aperture[hold][valid[hold]]
    reference={}
    if len(held):
        nominal=float(np.median(held))
        before=aperture[max(0,start-50):start+1]
        after=aperture[stop:min(stop+51,len(aperture))]
        if len(before) and len(after):
            high=min(float(np.percentile(before,80)),float(np.percentile(after,80)))
            if high-nominal>=7:
                threshold=(nominal+high)/2
                score_span=np.arange(len(aperture))>=max(0,start-55)
                measured=common.spans(valid&score_span&(aperture<threshold),gaps,3)
                close=next((c for c,e in measured if e>start-12 and c<=start+15),None)
                opens=common.spans(valid&(aperture>=threshold),gaps,3)
                release=next((c for c,e in opens if c>=max(start+8,stop-20)),None)
                model_valid=valid&score_span&np.isfinite(jaw)
                pred_closed=common.spans(model_valid&(jaw<threshold),gaps,3)
                pred_open=common.spans(model_valid&(jaw>=threshold),gaps,3)
                pc=pred_closed[0][0] if pred_closed else None
                po=next((a for a,b in pred_open if pc is not None and a>=pc+3),None)
                for k,a,b in (("close",close,pc),("release",release,po)):
                    certified=a is not None and model_valid[a:a+3].all()
                    reference[k]=dict(expert=a,predicted=b,covered=bool(certified),
                        hit=bool(abs(a-b)<=8) if certified and b is not None else False)
    return dict(rank=ep["reverse_rank"],batch=ep["group"],rows=hi-lo,windows=len(bases),
        approach_mm=number(err[approach].mean()),endpoint_mm=number(err.mean()),
        rotation_deg=number(rotation.mean()),pull_mm=number(err[pull].mean()),
        pull_direction_windows=int(active.sum()),pull_direction_toward=int((active&(progress>1)).sum()),
        expert_pull_segment_mm=number(axis_norm),gripper=reference)


def summary(scores):
    out={key:number(median(r[key] for r in scores)) for key in ("approach_mm","endpoint_mm","rotation_deg","pull_mm")}
    out.update(episodes=len(scores), pull_windows=sum(r["pull_direction_windows"] for r in scores),
               pull_toward=sum(r["pull_direction_toward"] for r in scores))
    for phase in ("close","release"):
        scored=[r["gripper"][phase] for r in scores if phase in r["gripper"] and r["gripper"][phase]["covered"]]
        out[phase]=dict(hits=sum(r["hit"] for r in scored),scored=len(scored),total=len(scores))
    return out


def evaluate(run, work, base, eef):
    training.initialize(base,eef)
    cv2.setNumThreads(1)
    ds=training.Dataset(work/"cache")
    cache=common.Cache(work/"cache")
    phases={r["episode"]:r["visual_phase_rows"] for r in common.read(work/"audit/episode_audit.json")}
    pre=common.read(run/"preflight.json")
    status=common.read(run/TRAIN_GROUP/"status.json")
    assert status["stage"]=="complete" and status["steps"]==16050
    out=run/"evaluation"
    out.mkdir(exist_ok=True)

    def evaluate_split(epoch,split):
        p=run/TRAIN_GROUP/f"ema_{epoch:03d}.pt"
        h=common.digest(p)
        assert h==status["sha"][p.name]
        path=out/f"{split}_{epoch:03d}.json"
        if path.exists():
            already=common.read(path)
            assert already["weight"]==h and already["mode"]==MODE
            return already
        model=training.load_ema(ds,p,pre)
        scores=[camera_phase_scores(cache,e,model,phases[e["ep"]["episode_id"]]) for e in cache.episodes(split)]
        result=dict(split=split,mode=MODE,weight=h,epoch=epoch,summary=summary(scores),episodes=scores)
        common.write_once(path,result)
        return result

    scores=[dict(epoch=r["epoch"],weight=r["weight"],**r["summary"]) for r in (evaluate_split(i,"val") for i in range(5,51,5))]
    common.write_once(out/"validation_scores.json",scores)
    best=min(scores,key=lambda r:tuple(r[k] for k in RULE))
    locked=dict(epoch=best["epoch"],weight=best["weight"],mode=MODE,rule=RULE,scores=[best[k] for k in RULE])
    common.write_once(out/"selection.json",locked)
    result=evaluate_split(best["epoch"],"test")
    common.write_once(out/"test_results.json",dict(locked=locked,**result))
    print(json.dumps(dict(selected=locked,test=result["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:5]))
