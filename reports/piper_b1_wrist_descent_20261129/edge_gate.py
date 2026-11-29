"""Freeze a relative-edge candidate on six diagnosed clips, then replay the other records."""
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from motion_clips import HERE, PRIVATE, MEMORY, archived_inputs, read, sha, save, observe, pure_functions

HEIGHT=MEMORY.parent/"b1_close_height_20261129"
TARGET="20261120_155916_4148710"


def critical(rows,observed,anchor,band):
    before=on_time=float("inf")
    able=[]
    previous=None
    for r in rows:
        stamp=r["stamp"]
        if previous is not None and stamp-previous>50_000_000:
            able=[]
        previous=stamp
        i=r["frame"]
        v=observed.get(i)
        if r["wrist"]:
            score=-float("inf")
        else:
            score=v["normalized_offset"] if r["supplement"] and v else None
        if score is None or not (r["new_over"] and band[0]<=r["z_mm"]<=band[1]):
            able=[]
            continue
        able.append(score)
        if len(able)<3 or not r["intent"]:
            continue
        s=max(able[-3:])
        if i<anchor-8:
            before=min(before,s)
        elif i<=anchor+8:
            on_time=min(on_time,s)
    return before,on_time


def diagnostics(book):
    data={}
    for ep,d in book.items():
        lookup={r["frame"]:r for r in d["rows"]}
        t=d["trigger"]
        end=lookup[t]
        metrics={}
        for n in (3,5,8):
            start=lookup[t-n+1]
            elapsed=end["stamp"]-start["stamp"]
            changes=[lookup[i+1]["stamp"]-lookup[i]["stamp"] for i in range(t-n+1,t)]
            assert 0<min(changes)<=max(changes)<=50_000_000
            v0=start["obs"]
            v1=end["obs"]
            metrics[str(n)]=dict(down_mm=start["z_mm"]-end["z_mm"],elapsed_ms=elapsed/1e6,
                edge_relative_delta_px=None if v0 is None or v1 is None else v1["offset_px"]-v0["offset_px"])
        data[ep]=dict(expert_relative_mm=end["expert_rel_mm"],optical_offset_px=end["obs"]["offset_px"],
            optical_offset_normalized=end["obs"]["normalized_offset"],windows=metrics)
    pause=[r for r in book[TARGET]["rows"] if -39<=r["frame"]-book[TARGET]["expert"]<=-18]
    assert len(pause)==22 and all(r["obs"] is not None for r in pause)
    final=next(r for r in book[TARGET]["rows"] if r["frame"]==book[TARGET]["expert"])
    return dict(cases=data,pause=dict(frames=len(pause),elapsed_ms=(pause[-1]["stamp"]-pause[0]["stamp"])/1e6,
        relative_mm=[min(r["expert_rel_mm"] for r in pause),max(r["expert_rel_mm"] for r in pause)],
        z_mm=[min(r["z_mm"] for r in pause),max(r["z_mm"] for r in pause)],
        edge_delta_px=pause[-1]["obs"]["offset_px"]-pause[0]["obs"]["offset_px"],
        edge_range_px=[min(r["obs"]["offset_px"] for r in pause),max(r["obs"]["offset_px"] for r in pause)]),
        target_expert_close=dict(relative_mm=final["expert_rel_mm"],edge_relative_px=final["obs"]["offset_px"],
                                 edge_relative_normalized=final["obs"]["normalized_offset"]))


def calibrate():
    clips=read(HERE/"clips_private.json")
    prior=read(MEMORY/"outcomes.json")
    assert clips["prior_sha"]==sha(MEMORY/"outcomes.json")
    raw=read(MEMORY/"frame_private.json")["archive"]
    f=read(HEIGHT/"calibration.json")["fit_counts"]["archive"]
    band=f["min_mm"],f["max_mm"]
    params={}
    for e,c in clips["cases"].items():
        base=prior["cases"]["archive"][e]
        assert c["trigger"]==base["new_frame"] and c["expert"]==base["anchor"]
        observations={r["frame"]:r["obs"] for r in c["rows"]}
        pre,ok=critical(raw[e],observations,c["expert"],band)
        params[e]=dict(admit_early_at_or_above=pre if np.isfinite(pre) else None,
            admit_on_time_at_or_above=ok if np.isfinite(ok) else None)
    enough=max(v["admit_on_time_at_or_above"] for e,v in params.items() if e!=TARGET)
    prevent=params[TARGET]["admit_early_at_or_above"]
    assert enough<prevent,(enough,prevent)
    score=(enough+prevent)/2.
    out=dict(threshold=score,six_same_clip_calibration=params,required_to_preserve_five=enough,
             target_early_starts_at=prevent,assigned_groups_for_tuning=["archive"],diagnostics=diagnostics(clips["cases"]),
             original_wrist_outcomes_sha=clips["prior_sha"],frozen_height_sha=sha(HEIGHT/"calibration.json"),
             clip_measurements_sha=sha(HERE/"clips_private.json"))
    save("calibration.json",out)
    print("FROZEN_EDGE_THRESHOLD",score,enough,prevent,flush=True)


def first(placement,rows,xyz,band,level,new):
    gate=placement()
    for v in rows:
        o=v["optical"]
        above=(o is not None and o["normalized_offset"]<=level)
        wrist=v["wrist"] or (v["supplement"] and (not new or above))
        aligned=bool(band[0]<=v["z_mm"]<=band[1] and wrist and v["new_over"])
        if gate.next_goal(v["stamp"],v["intent"],xyz[v["frame"]],v["width"],
                          vision=dict(stamp=v["stamp"],aligned=aligned))==35:
            return v["frame"]
    return None


def tag(i,t):
    if i is None:return "absent"
    return "early" if i<t-8 else "late" if i>t+8 else "within8"


@torch.inference_mode()
def replay():
    cv2.setNumThreads(1)
    ip=archived_inputs()
    _,m,_=ip.init()
    from b1_alignment_gate import wrist_block
    from b1_placement import B1Placement
    params=read(HERE/"calibration.json")
    guards=read(MEMORY/"outcomes.json")["identity"]["guard"]
    assert all(sha(ip.live/f)==v for f,v in guards.items())
    assert params["original_wrist_outcomes_sha"]==sha(MEMORY/"outcomes.json")
    assert params["frozen_height_sha"]==sha(HEIGHT/"calibration.json")
    temporal=Path(sys.argv[4])/"temporal.py"
    lines=Path(sys.argv[5])/"wrist_lines.py"
    prev=read(MEMORY/"outcomes.json")
    assert sha(temporal)==prev["edge_inputs"]["temporal"] and sha(lines)==prev["edge_inputs"]["wrist_lines"]
    ed,box=pure_functions(temporal,("edge_data","supported_box"))
    face=pure_functions(lines,("segments","face_candidates","outline_candidates","visible_face"))[-1]
    before=read(MEMORY/"frame_private.json")
    heights=read(HEIGHT/"calibration.json")["fit_counts"]
    close={}
    filtered={}
    for g in ("archive","regression"):
        f=heights[g]
        band=f["min_mm"],f["max_mm"]
        results={}
        filtered[g]={}
        for ep,rec in ip.subjects(g):
            xyz=ip.recorded(rec,m)[4]
            seq=[]
            for r in before[g][ep]:
                i=r["frame"]
                optical=None
                if r["supplement"]:
                    im=ip.rp.imaging(rec,i,"wrist")
                    optical=observe(im,r.get("support"),face,ed,box,wrist_block)
                seq.append(dict(**r,optical=optical))
            filtered[g][ep]=seq
            orig=first(B1Placement,seq,xyz,band,params["threshold"],False)
            after=first(B1Placement,seq,xyz,band,params["threshold"],True)
            prev_case=prev["cases"][g][ep]
            assert orig==prev_case["new_frame"] and (after is None or orig is not None and after>=orig)
            t=prev_case["anchor"]
            results[ep]=dict(ref=t,original_frame=orig,edge_frame=after,
                original=tag(orig,t),edge=tag(after,t),
                relative_edge_checked_frames=sum(r["optical"] is not None for r in seq),
                dropped_wrist_frames=sum(r["supplement"] and
                  (r["optical"] is None or r["optical"]["normalized_offset"]>params["threshold"]) for r in seq))
        close[g]=results
    assert [len(close[g]) for g in ("archive","regression")]==[20,32]
    assert all(sha(ip.live/f)==v for f,v in guards.items())
    saved=dict(cases=close,
        changes={g:dict(Counter(v["original"]+"->"+v["edge"] for v in a.values())) for g,a in close.items()},
        calibration_sha=sha(HERE/"calibration.json"),guard_hashes=guards)
    save("edge_outcomes.json",saved)
    save("frames_private.json",filtered)
    print("EDGE_REPLAY_FINISHED",saved["changes"],flush=True)


if __name__=="__main__":
    if sys.argv[-1]=="calibrate":
        calibrate()
    else:
        assert sys.argv[-1]=="replay"
        replay()
