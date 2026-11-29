"""Recompute the three-frame timing and whether any clips outside the calibration set changed."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def first(frames,band,cut=None):
    streak=0
    prev=None
    for r in frames:
        t=r["stamp"]
        assert prev is None or t>prev
        if prev is not None and t-prev>50_000_000:
            streak=0
        prev=t
        obs=r["optical"]
        supplement=r["supplement"] and (cut is None or (
            obs is not None and obs["normalized_offset"]<=cut))
        good=r["new_over"] and band[0]<=r["z_mm"]<=band[1] and (r["wrist"] or supplement)
        streak=streak+1 if good else 0
        if streak>=3 and r["intent"]:
            return r["frame"]
    return None


def cat(frame,t):
    return "absent" if frame is None else "early" if frame<t-8 else "late" if frame>t+8 else "within8"


def verify(data,params,frames,old,prior,height):
    six=set(params["six_same_clip_calibration"])
    assert len(six)==6
    cases={}
    assert params["required_to_preserve_five"]<params["threshold"]<params["target_early_starts_at"]
    for g,rows in data["cases"].items():
        f=height["fit_counts"][g]
        band=f["min_mm"],f["max_mm"]
        changes=Counter()
        outside={}
        for e,r in rows.items():
            a=frames[g][e]
            b=old[g][e]
            assert len(a)==len(b)
            for x,y in zip(a,b):
                assert all(x[k]==v for k,v in y.items())
                if not y["supplement"]:
                    assert x["optical"] is None
            before,after=first(a,band),first(a,band,params["threshold"])
            assert before==r["original_frame"]==prior["cases"][g][e]["new_frame"]
            assert after==r["edge_frame"]
            classes=(cat(before,r["ref"]),cat(after,r["ref"]))
            assert classes==(r["original"],r["edge"])
            if e not in six:
                outside[e]=dict(changed=before!=after,
                                has_supplement=any(x["supplement"] for x in a))
            changes["->".join(classes)]+=1
        assert dict(changes)==data["changes"][g]
        cases[g]=dict(n=len(rows),changes=dict(changes),
            untouched_excluded_threshold_cases=len(outside),
            outside_with_supplement=sum(x["has_supplement"] for x in outside.values()),
            outside_changed=sum(x["changed"] for x in outside.values()))
    six_rows={e:data["cases"]["archive"][e] for e in six}
    return dict(recomputed=cases,selected_outcomes=six_rows)


if __name__=="__main__":
    old=Path(sys.argv[1])
    height=Path(sys.argv[2])
    data=read(HERE/"edge_outcomes.json")
    params=read(HERE/"calibration.json")
    assert data["calibration_sha"]==hashfile(HERE/"calibration.json")
    assert params["original_wrist_outcomes_sha"]==hashfile(old/"outcomes.json")
    assert params["frozen_height_sha"]==hashfile(height/"calibration.json")
    proof=verify(data,params,read(HERE/"frames_private.json"),read(old/"frame_private.json"),
                 read(old/"outcomes.json"),read(height/"calibration.json"))
    (HERE/"verification.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(proof,indent=2))
