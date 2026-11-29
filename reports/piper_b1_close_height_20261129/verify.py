"""Independent integer-frame reconstruction of the archived grasp gate."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def first(frames,lo,hi,mode):
    previous=None
    streak=0
    for r in frames:
        t=r["stamp"]
        assert previous is None or t>previous
        if previous is not None and t-previous>50_000_000:
            streak=0
        previous=t
        wrist=r["wrist"] or mode=="no_wrist" or (mode=="fill_missing" and r["wrist_missing"])
        ok=bool(r["new_over"] and wrist and lo<=r["z_mm"]<=hi)
        streak=streak+1 if ok else 0
        if streak>=3 and r["intent"]:
            return r["frame"]
    return None


def category(frame,t):
    if frame is None:
        return "none"
    d=frame-t
    return "early" if d < -8 else "late" if d>8 else "within8"


def audit(response,calibration,frames,references):
    infinity=float("inf")
    verdict={}
    for g,cases in response["groups"].items():
        c=calibration["fit_counts"][g]
        lo,hi=c["min_mm"],c["max_mm"]
        assert len(c["calibration_ids"])==c["source_episodes"]
        assert len(c["eligible_ids"])==c["usable"] and c["min_full_mm"]<=lo<hi<=c["max_full_mm"]
        assert not set(c["calibration_ids"]).intersection(set(cases))
        assert set(cases)==set(references["close"][g])==set(frames[g])
        result={}
        for ep,r in cases.items():
            data=frames[g][ep]
            orig=first(data,-infinity,infinity,"actual")
            new=first(data,lo,hi,"actual")
            fill=first(data,lo,hi,"fill_missing")
            ignore=first(data,lo,hi,"no_wrist")
            ungated_height=first(data,-infinity,infinity,"no_wrist")
            assert (orig,new,fill,ignore,ungated_height)==(
                r["original_frame"],r["height_frame"],r["without_missing_boxes_frame"],
                r["without_any_wrist_frame"],r["original_without_wrist_frame"])
            original_ref=references["close"][g][ep]["new"]
            assert orig==(original_ref["frame"] if original_ref else None)
            before=category(orig,r["anchor"])
            after=category(new,r["anchor"])
            assert (before,after)==(r["original_category"],r["height_category"])
            result[ep]=(before,after)
        changes=dict(Counter(x+"->"+y for x,y in result.values()))
        assert changes==response["stats"][g]["changes"]
        verdict[g]=dict(total=len(cases),recomputed=True,changes=changes)
    return verdict


if __name__=="__main__":
    archived=Path(sys.argv[1])
    base=read(archived)
    cal=read(HERE/"calibration.json")
    outcomes=read(HERE/"outcomes.json")
    assert hashlib.sha256(archived.read_bytes()).hexdigest()==cal["map_outcome_sha256"]
    assert hashlib.sha256((HERE/"calibration.json").read_bytes()).hexdigest()==outcomes["calibration_sha256"]
    v=audit(outcomes,cal,read(HERE/"frames_private.json"),base)
    (HERE/"verification.json").write_text(json.dumps(v,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(v,indent=2))
