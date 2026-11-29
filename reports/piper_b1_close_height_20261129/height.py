"""Fit and replay a grasp-height band on archived B1 feedback without device interfaces."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
MAP_RUN=Path(sys.argv[9])
sys.path.insert(0,str(PRIVATE))
from train import archived_inputs, labels, read, sha


def write(path,doc):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def episode_height(q,t,width_cmd,close,xyz):
    if close is None or close<2:
        return None
    frames=slice(close-2,close+1)
    jaws=q[frames,6]
    dt=np.diff(t[frames])
    if not (np.isfinite(width_cmd[frames]).all() and np.isfinite(q[frames]).all()
            and (jaws>49).all() and np.all((dt>0)&(dt<=50_000_000))):
        return None
    zs=xyz[frames,2]
    return (float(min(zs)),float(zs[1]),float(max(zs)))


def verified_inputs():
    ip=archived_inputs()
    identity=read(MAP_RUN/"outcomes.json")["policy_identity"]
    assert all(sha(ip.live/name)==digest for name,digest in identity["guard"].items())
    assert sha(PRIVATE/"gripper_head.pt")==identity["head"]
    _,m,_=ip.init()
    return ip,m,identity


@torch.inference_mode()
def calibrate():
    ip,m,identity=verified_inputs()
    from basis import rows
    from train import MANIFEST
    baseline=read(MAP_RUN/"outcomes.json")
    eval_ids=set().union(*(set(v) for v in baseline["close"].values()))
    labels_23=read(PRIVATE/"training.json")["labels"]
    states=np.load(ip.cache/"state.npy")
    targets=np.load(ip.cache/"command.npy")[:,6]
    clock=np.load(ip.cache/"stamps_ns.npy")
    meta=read(ip.cache/"metadata.json")
    assert meta["manifest_sha256"]==MANIFEST
    assert set(labels_23)=={r["id"] for r in meta["episodes"]}
    tracks={"regression":{},"archive":{}}
    for d in meta["episodes"]:
        ep=d["id"]
        lo,hi=d["start"],d["stop"]
        q=states[lo:hi]
        close=labels_23[ep]["close"]
        tracks["regression"][ep]=episode_height(q,clock[lo:hi],targets[lo:hi],close,ip.xyz(m,q))
    for ep,rec in rows("train"):
        seq=rec["rows"]
        t=np.array([r["sample_monotonic_ns"] for r in seq],dtype=np.int64)
        w=np.array([ip.rp.at(r,"target")[6] if ip.rp.valid(r) else np.nan for r in seq],dtype=np.float32)
        q=np.array([ip.rp.at(r,"feedback") if ip.rp.valid(r) else np.full(7,np.nan) for r in seq])
        _,ref=labels(w,t)
        pose=ip.xyz(m,np.nan_to_num(q))
        tracks["archive"][ep]=episode_height(q,t,w,ref["close"],pose)
    assert not eval_ids.intersection(set(tracks["archive"])|set(tracks["regression"]))
    calibration={}
    for key,values in tracks.items():
        z=np.array([v for v in values.values() if v is not None])
        assert len(z)>=30, (key,len(z))
        lower,upper=[float(x) for x in (np.quantile(z[:,0],.05),np.quantile(z[:,2],.95))]
        calibration[key]=dict(source_episodes=len(values),usable=len(z),min_mm=lower,max_mm=upper,
            three_sample_coverage=int(np.sum((z[:,0]>=lower)&(z[:,2]<=upper))),
            min_full_mm=float(z[:,0].min()),max_full_mm=float(z[:,2].max()),
            median_mm=float(np.median(z[:,1])),
            calibration_ids=sorted(values),eligible_ids=sorted(k for k,v in values.items() if v is not None))
    write(HERE/"calibration.json",dict(
        rule="P05 of per-demo minimum and P95 of per-demo maximum across t-2,t-1,t0",
        t0="expert command ramp onset", require_open_feedback_mm_gt=49,
        fit_manifest=MANIFEST, fit_counts=calibration,policy_identity=identity,
        map_outcome_sha256=sha(MAP_RUN/"outcomes.json")))
    print({k:{a:v[a] for a in ("source_episodes","usable","min_mm","max_mm","three_sample_coverage")}
           for k,v in calibration.items()},flush=True)


def close_event(placement,rows,pose,band=None,missing=False,ignore=False):
    g=placement()
    for r in rows:
        i=r["frame"]
        z=float(pose[i,2])
        h=band is None or band[0]<=z<=band[1]
        wrist=r["wrist"] or (missing and r["wrist_missing"]) or ignore
        ok=bool(h and r["new_over"] and wrist)
        trigger=g.next_goal(r["stamp"],r["intent"],pose[i],r["width"],vision=dict(stamp=r["stamp"],aligned=ok))
        if trigger==35:
            return i
    return None


def type_for(frame,anchor):
    if frame is None:
        return "none"
    d=frame-anchor
    if d < -8:
        return "early"
    if d > 8:
        return "late"
    return "within8"


def totals(items):
    old=sum((Counter([v["original_category"]]) for v in items.values()),Counter())
    new=Counter(v["height_category"] for v in items.values())
    changes=Counter(v["original_category"]+"->"+v["height_category"] for v in items.values())
    residual=Counter(v["residual"] for v in items.values() if v["height_frame"] is None)
    return dict(old=dict(old),new=dict(new),changes=dict(changes),none_reasons=dict(residual),
                early_original_frame_blocked=sum(v["original_early_frame_blocked"] for v in items.values()),
                early_eliminated=sum(v["original_category"]=="early" and v["height_category"]!="early" for v in items.values()),
                recovered_within=sum(v["original_category"]!="within8" and v["height_category"]=="within8" for v in items.values()),
                lost_within=sum(v["original_category"]=="within8" and v["height_category"]!="within8" for v in items.values()),
                new_within_near_contact=sum(bool(v["within8_and_near_contact"]) for v in items.values()))


@torch.inference_mode()
def replay():
    ip,m,identity=verified_inputs()
    from b1_placement import B1Placement
    archive_frames=read(MAP_RUN/"frames_private.json")
    baseline=read(MAP_RUN/"outcomes.json")
    cfg=read(HERE/"calibration.json")
    assert cfg["policy_identity"]==identity
    assert cfg["map_outcome_sha256"]==sha(MAP_RUN/"outcomes.json")
    proof={}
    all_groups={}
    for group in ("archive","regression"):
        fit=cfg["fit_counts"][group]
        band=(fit["min_mm"],fit["max_mm"])
        label=read(PRIVATE/f"replay_{group}.json")
        result={}
        proof[group]={}
        for ep,rec in ip.subjects(group):
            data=archive_frames[group][ep]
            valid,stamps,feedback,_,pose,_,contact,_=ip.recorded(rec,m)
            for r in data:
                i=r["frame"]
                assert valid[i] and r["stamp"]==stamps[i]
                assert abs(r["width"]-feedback[i,6])<1e-4
            anchor=label[ep]["close"]
            old=close_event(B1Placement,data,pose)
            stored=baseline["close"][group][ep]["new"]
            assert old==(None if stored is None else stored["frame"]),ep
            adjusted=close_event(B1Placement,data,pose,band)
            fill=close_event(B1Placement,data,pose,band,missing=True)
            ignore=close_event(B1Placement,data,pose,band,ignore=True)
            old_ignore=close_event(B1Placement,data,pose,ignore=True)
            assert adjusted is None or (old is not None and adjusted>=old)
            reason=None
            if adjusted is None:
                if fill is not None:
                    reason="wrist_missing"
                elif ignore is not None:
                    reason="wrist_visible_rejected_or_mixed"
                elif old_ignore is not None:
                    reason="height_with_overhead_or_continuity"
                else:
                    reason="overhead_or_continuity"
            old_category=type_for(old,anchor)
            new_category=type_for(adjusted,anchor)
            original_height=None if old is None else float(pose[old,2])
            event_height=None if adjusted is None else float(pose[adjusted,2])
            result[ep]=dict(original_frame=old,height_frame=adjusted,
                without_missing_boxes_frame=fill,without_any_wrist_frame=ignore,original_without_wrist_frame=old_ignore,
                original_category=old_category,height_category=new_category,
                original_early_frame_blocked=bool(old_category=="early" and adjusted!=old),
                original_early_frame_height_outside=bool(old_category=="early" and
                    not band[0]<=original_height<=band[1]),
                original_z_mm=original_height,new_z_mm=event_height,
                new_relative_z_mm=None if adjusted is None else float(pose[adjusted,2]-pose[contact,2]),
                within8_and_near_contact=bool(new_category=="within8" and (
                    np.linalg.norm(pose[adjusted,:2]-pose[contact,:2])<=8
                    and abs(pose[adjusted,2]-pose[contact,2])<=8)),
                anchor=anchor,expert_contact=contact,residual=reason)
            proof[group][ep]=[dict(**r,z_mm=float(pose[r["frame"],2])) for r in data]
        all_groups[group]=result
    assert {k:len(v) for k,v in all_groups.items()}=={"archive":20,"regression":32}
    assert all(sha(ip.live/name)==digest for name,digest in identity["guard"].items())
    write(HERE/"outcomes.json",dict(groups=all_groups,stats={k:totals(v) for k,v in all_groups.items()},
        calibration_sha256=sha(HERE/"calibration.json")))
    write(HERE/"frames_private.json",proof)
    print("HEIGHT_REPLAY_COMPLETE",{k:totals(v) for k,v in all_groups.items()},flush=True)


if __name__=="__main__":
    if sys.argv[-1]=="calibrate":
        calibrate()
    else:
        assert sys.argv[-1]=="replay"
        replay()
