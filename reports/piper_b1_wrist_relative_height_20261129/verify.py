"""Check that only short wrist support gains a relative-height condition."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def first(raw,limits,added):
    count=0
    latest=None
    for r in raw:
        t=r["stamp"]
        assert latest is None or t>latest
        if latest is None or t-latest>50_000_000:
            count=0
        latest=t
        wrist=r["wrist"] or (r["supplement"] and (not added or r["relative_ok"]))
        good=bool(r["new_over"] and wrist and limits[0]<=r["z_mm"]<=limits[1])
        count=count+1 if good else 0
        if count==3 and r["intent"]:
            return r["frame"]
        if count>3 and r["intent"]: # intent can appear after three aligned frames
            return r["frame"]
    return None


def audit(cases,frame_sets,prior_rows,prior_result,cal,fit):
    report={}
    for g,result in cases["groups"].items():
        assert set(result)==set(frame_sets[g])==set(prior_rows[g])==set(prior_result["cases"][g])
        f=cal["fit_counts"][g]
        band=(f["min_mm"],f["max_mm"])
        threshold=fit["counts"][g]["close_prediction_upper_mm"]
        counts=Counter()
        for e,r in result.items():
            old,new=prior_rows[g][e],frame_sets[g][e]
            assert len(old)==len(new)
            for x,y in zip(old,new):
                assert all(y[k]==v for k,v in x.items())
                if y["relative_ok"]:
                    assert x["supplement"] and y["relative_mm"]<=threshold and y["relative_reason"] is None
                if y["relative_reason"]=="too_high":
                    assert x["supplement"] and y["relative_mm"]>threshold
                if not x["supplement"]:
                    assert y["relative_mm"] is None and not y["relative_ok"]
            n,b=first(new,band,True),first(new,band,False)
            assert n==(None if r["new"] is None else r["new"]["frame"])
            assert b==prior_result["cases"][g][e]["new_frame"]
            counts[r["old_class"]+"->"+r["new_class"]]+=1
        assert dict(counts)==cases["changes"][g]
        report[g]=dict(n=len(result),changes=dict(counts))
    preserved={e:r["new_class"] for e,r in cases["groups"]["archive"].items()
       if prior_result["cases"]["archive"][e]["old_type"]=="absent" and r["old_class"]=="within8"}
    assert len(preserved)==5
    return dict(groups=report,prior_five=preserved,
                original_early_case=cases["groups"]["archive"]["20261120_155916_4148710"])


if __name__=="__main__":
    wrist=Path(sys.argv[1])
    height=Path(sys.argv[2])
    fit=read(HERE/"fit_receipt.json")
    results=read(HERE/"outcomes.json")
    assert results["fit_receipt_sha"]==sha(HERE/"fit_receipt.json")
    assert fit["wrist_outcome_sha"]==sha(wrist/"outcomes.json")
    assert results["calibration_sha"]==sha(height/"calibration.json")
    v=audit(results,read(HERE/"frames_private.json"),read(wrist/"frame_private.json"),
            read(wrist/"outcomes.json"),read(height/"calibration.json"),fit)
    (HERE/"verification.json").write_text(json.dumps(v,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(v,indent=2))
