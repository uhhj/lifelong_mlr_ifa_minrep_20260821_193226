"""Replay solely a changed pixel-to-table map and the original placement gate on recorded inputs."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
TRACE=Path(sys.argv[9])
sys.path.insert(0,str(PRIVATE))
import grip_replay as replay
from train import GripHead, archived_inputs, read, sha


def write(name,doc):
    path=HERE/name
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def recorded_rows(ip,m,head,rec,placement,detector,prior):
    result=[]
    from b1_alignment_gate import wrist_centered
    real=replay.GateReplay.step
    def capture(self,i,t,qwidth,width,xyz,vision,plan,recorded_intent=None):
        out=real(self,i,t,qwidth,width,xyz,vision,plan,recorded_intent)
        if self.binary:
            uv=vision["block_uv"]
            box=vision["wrist_box"]
            result.append(dict(frame=i,stamp=t,box=box,wood_uv=uv,
                intent=self.close.detector.fired,aligned=vision["aligned"],
                wrist_ok=bool(wrist_centered(box,qwidth)),opening_mm=qwidth,
                estimated_gap_mm=vision["distance_mm"]))
        return out
    with patch.object(replay.GateReplay,"step",capture):
        checks=replay.demo_replay(ip,m,head,rec,placement,detector)
    assert checks==prior
    return result


def evaluate_close(rows,pose,expert,contact,maps,placement):
    from b1_alignment_gate import OVERHEAD_TOLERANCE_MM
    calibrated=[]
    for row in rows:
        i=row["frame"]
        uv=row["wood_uv"]
        old_distance=row["estimated_gap_mm"]
        if uv is None:
            d=None
        else:
            xy=np.r_[uv,1.]
            d=float(np.linalg.norm(xy@maps[1]-pose[i,:2]))
            assert abs(np.linalg.norm(xy@maps[0]-pose[i,:2])-old_distance)<1e-4
        calibrated.append(dict(frame=i,stamp=row["stamp"],intent=bool(row["intent"]),
            wrist=bool(row["wrist_ok"]),wrist_missing=row["box"] is None,open=row["opening_mm"]>49,
            old_over=bool(old_distance is not None and old_distance<=OVERHEAD_TOLERANCE_MM),
            new_over=bool(d is not None and d<=OVERHEAD_TOLERANCE_MM),
            near=bool(np.linalg.norm(pose[i,:2]-pose[contact,:2])<=8 and abs(pose[i,2]-pose[contact,2])<=8),
            width=row["opening_mm"]))
        assert (calibrated[-1]["old_over"] and calibrated[-1]["wrist"])==row["aligned"]

    def trigger(version, mode="normal", subset="full"):
        g=placement()
        for row in calibrated:
            i=row["frame"]
            within = (subset=="full" or (i<contact and row["open"] and row["near"]))
            w=(row["wrist"] or (mode=="fill_missing" and row["wrist_missing"]) or mode=="ignore_wrist")
            passes=row[version+"_over"] and w and within
            if g.next_goal(row["stamp"], row["intent"],pose[i],row["width"],
                           vision=dict(stamp=row["stamp"],aligned=passes))==35:
                return i
        return None

    old,new=trigger("old"),trigger("new")
    def result(i):
        if i is None:
            return None
        row=next(r for r in calibrated if r["frame"]==i)
        return dict(frame=i,offset=i-expert,before_contact=i<contact,near=row["near"],
            center_error_mm=round(float(np.linalg.norm(pose[i,:2]-pose[contact,:2])),4),
            z_delta_mm=round(float(pose[i,2]-pose[contact,2]),4))
    ignore=trigger("new","ignore_wrist")
    filled=trigger("new","fill_missing")
    def blocked(version,subset):
        if trigger(version,subset=subset) is not None:
            return "passed"
        if trigger(version,"fill_missing",subset) is not None:
            return "wrist_missing"
        if trigger(version,"ignore_wrist",subset) is not None:
            return "wrist_visible_rejected_or_mixed"
        return "overhead_or_continuity"
    evidence=dict(old=result(old),new=result(new),
        ignore_wrist=result(ignore),fill_missing=result(filled),
        reason_full=blocked("new","full"),reason_near=blocked("new","near"),
        old_near=result(trigger("old",subset="near")),new_near=result(trigger("new",subset="near")),
        old_over_count=sum(r["old_over"] for r in calibrated if r["intent"]),
        new_over_count=sum(r["new_over"] for r in calibrated if r["intent"]))
    return evidence,calibrated


def placement_replay(pose,feedback,stamps,rows,clip,placement,begin,contact):
    from b1_placement import PLACE_XYZ_MM, PLACE_RADIUS_MM, PLACE_HEIGHT_MM, PLACE_DWELL_NS
    first=clip["from_lift"]["frame"]
    expert=clip["release"]
    cx,cy,cz=PLACE_XYZ_MM
    def run(fixed_width):
        g=placement()
        g.phase="carrying"
        g.close_z=float(pose[contact,2])
        g.lifted=True
        first_allowed=None
        first_with_intent=None
        max_dwell=0
        first_flags=None
        for r in rows:
            i=r["frame"]
            if not begin<=i<expert:
                continue
            t=int(stamps[i])
            x,y,z=pose[i]
            w=35. if fixed_width else feedback[i,6]
            xy=float(np.hypot(x-cx,y-cy))
            dz=float(z-cz)
            flags=dict(xy=xy<=PLACE_RADIUS_MM,z=abs(dz)<=PLACE_HEIGHT_MM,
                       width=bool(33.5<=w<=39.0),desired=r["confirmed_open_from_lift"],
                       xy_mm=round(xy,4),z_delta_mm=round(dz,4),width_mm=round(float(w),4))
            result=g.next_goal(t,False,pose[i],w,vision={})
            dwell=0 if g.entered is None else t-g.entered
            max_dwell=max(max_dwell,dwell)
            if i==first:
                first_flags=dict(**flags,dwell_ms=round(dwell/1e6,4),place_gate=result==60)
            if result==60:
                assert flags["xy"] and flags["z"] and flags["width"] and dwell>=PLACE_DWELL_NS
                if first_allowed is None:first_allowed=i
                if flags["desired"] and first_with_intent is None:first_with_intent=i
                # Preserve the gate state up to its decision, then continue the shadow
                # replay on recorded feedback so later requests can be audited too.
                g.phase="carrying"
        assert first_flags and first_flags["desired"]
        return dict(first_flags=first_flags,first_gate_permitted=first_allowed,
            first_permitted_with_open_intent=first_with_intent,max_dwell_ms=round(max_dwell/1e6,4))
    return dict(first_open=first,lift=begin,expert_release=expert,
                measured=run(False),nominal_width_control=run(True))


def close_summary(cases):
    def category(result):
        if result is None:return "absent"
        if result["offset"] < -8:return "early"
        if result["offset"] > 8:return "late"
        return "within8"
    old,new=([r[name] for r in cases.values()] for name in ("old","new"))
    return dict(episodes=len(cases),old=dict(Counter(map(category,old))),new=dict(Counter(map(category,new))),
        recovered=sum(a is None and b is not None for a,b in zip(old,new)),
        regressed=sum(a is not None and b is None for a,b in zip(old,new)),
        old_near=sum(r["old_near"] is not None for r in cases.values()),
        new_near=sum(r["new_near"] is not None for r in cases.values()),
        residual=dict(Counter(r["reason_full"] for r in cases.values() if r["new"] is None)),
        residual_near=dict(Counter(r["reason_near"] for r in cases.values() if r["new_near"] is None)))


@torch.inference_mode()
def run():
    ip=archived_inputs()
    _,m,_=ip.init()
    from b1_placement import (B1Placement, PLACE_XYZ_MM, PLACE_RADIUS_MM, PLACE_HEIGHT_MM, PLACE_DWELL_NS)
    check=read(TRACE/"outcomes.json")
    assert all(sha(ip.live/f)==v for f,v in check["guard"].items())
    model=PRIVATE/"gripper_head.pt"
    assert sha(model)==check["head"]
    data=torch.load(model,map_location="cpu",weights_only=True)
    assert data["arm_checkpoint"]==check["arm"]
    head=GripHead(data["input_dim"]).cuda().eval()
    head.load_state_dict(data["head"],strict=True)
    detector=replay.legacy_intent(ip.live/"runner.py")
    early_path=ip.edge/"view_geometry.json"
    recent_path=ip.work/"offline_diagnostics/b1_vision_contrasts_20261124/final.json"
    current=np.asarray(m.aligner.par["matrix"])
    old_batch=np.asarray(read(early_path)["archive_matrix"])
    recent=read(recent_path)["geometry"]
    new_batch=np.asarray(recent["table_map"])
    pairs=recent["pairs"]
    assert len(pairs)==16 and len({x for a in pairs for x in a})==32
    archive_trace=read(TRACE/"frame_close_private.json")
    open_trace=read(TRACE/"frame_open_private.json")
    close_out={}
    release_out={}
    private={}
    for g,candidate in (("archive",old_batch),("regression",new_batch)):
        source=read(PRIVATE/f"replay_{g}.json")
        episodes={}
        private[g]={}
        for ep,rec in ip.subjects(g):
            record = source[ep]
            rows=archive_trace[ep] if g=="archive" else recorded_rows(ip,m,head,rec,B1Placement,detector,record)
            good,stamps,fb,_,pose,_,contact,_=ip.recorded(rec,m)
            if g=="archive":
                assert contact==rows[0]["contact"]
            brief,raw=evaluate_close(rows,pose,record["close"],contact,(current,candidate),B1Placement)
            assert (brief["old"]["frame"] if brief["old"] is not None else None)==record["binary"]["close"],(ep,brief["old"],record["binary"])
            episodes[ep]=brief
            private[g][ep]=raw
            if ep in open_trace:
                clip=check["releases"][ep]
                release_out[ep]=placement_replay(pose,fb,stamps,open_trace[ep],clip,B1Placement,clip["lift"],clip["contact"])
            if len(episodes)%4==0:
                print(g,len(episodes),close_summary(episodes),flush=True)
        close_out[g]=episodes
    assert set(close_out["regression"]) == {x for pair in pairs for x in pair}
    assert len(close_out["archive"])==20 and len(release_out)==10
    assert all(sha(ip.live/f)==v for f,v in check["guard"].items())
    summary={g:close_summary(v) for g,v in close_out.items()}
    write("outcomes.json",dict(close=close_out,release=release_out,summary=summary,
        policy_identity={k:check[k] for k in ("arm","head","guard")},
        map_hashes=dict(archive=sha(early_path),regression=sha(recent_path)),
        map_max_delta=dict(archive=float(abs(old_batch-current).max()),regression=float(abs(new_batch-current).max())),
        place_rule=dict(center=PLACE_XYZ_MM,radius=PLACE_RADIUS_MM,height=PLACE_HEIGHT_MM,dwell_ns=PLACE_DWELL_NS)))
    write("frames_private.json",private)
    print("CALIBRATION_REPLAY_FINISHED",summary,flush=True)


if __name__=="__main__":
    run()
