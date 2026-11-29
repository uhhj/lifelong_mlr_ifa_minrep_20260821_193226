"""Confirm that the additional wrist evidence is causal and that gate timing matches."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
TARGET="20261120_155916_4148710"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def first(frames,condition):
    stamp=None
    ticks=0
    for r in frames:
        t=r["stamp"]
        assert stamp is None or t>stamp
        if stamp is not None and t-stamp>50_000_000:
            ticks=0
        stamp=t
        ticks=ticks+1 if condition(r) else 0
        if ticks>=3 and r["intent"]:
            return r["frame"]
    return None


def check_evidence(rows,band,threshold,settings):
    refs={r["frame"]:i for i,r in enumerate(rows)}
    n=settings["pause_frames"]
    for i,r in enumerate(rows):
        obs=r["optical"]
        stock=bool(r["wrist"] or (r["supplement"] and obs is not None
                                and obs["normalized_offset"]<=threshold))
        level=band[0]<=r["z_mm"]<=band[1]
        legacy=r["new_over"] and level and stock
        assert r["legacy_aligned"]==legacy and r["height_ok"]==level
        assert r["candidate_aligned"]==(legacy or r["qualified_after_pause"])
        if not r["qualified_after_pause"]:
            continue
        m=r["motion"]
        assert r["new_over"] and level and r["supplement"] and obs is not None and m["allow"]
        anchor=refs[m["anchor_frame"]]
        assert n-1<=anchor<i
        span=rows[anchor-n+1:anchor+1]
        assert all(x["supplement"] and x["optical"] is not None and x["new_over"] and
                   band[0]<=x["z_mm"]<=band[1] for x in span)
        run=rows[anchor-n+1:i+1]
        assert all(0<b["stamp"]-a["stamp"]<=50_000_000 for a,b in zip(run,run[1:]))
        assert all(x["new_over"] and band[0]<=x["z_mm"]<=band[1] and
                   (x["wrist"] or x["supplement"]) for x in run)
        zs=[x["z_mm"] for x in span]
        ys=[x["optical"]["normalized_offset"] for x in span]
        assert max(zs)-min(zs)<=settings["pause_z_span_mm"]
        assert max(ys)-min(ys)<=settings["pause_edge_span"]
        age=r["stamp"]-rows[anchor]["stamp"]
        assert 0<age<=settings["max_age_ns"] and m["anchor_age_ms"]==age/1e6
        assert abs(m["z_descent_mm"]-(m["anchor_z_mm"]-r["z_mm"]))<1e-9
        assert abs(m["edge_change"]-(obs["normalized_offset"]-m["anchor_edge"]))<1e-9
        assert m["z_descent_mm"]>=settings["min_descent_mm"] and m["edge_change"]>=settings["min_edge_change"]


def audit(root):
    data=read(HERE/"outcomes.json")
    frames=read(HERE/"frames_private.json")
    prior_path=root/"b1_wrist_descent/edge_outcomes.json"
    original=read(root/"b1_wrist_descent/frames_private.json")
    wrist=read(root/"b1_wrist_short_memory/outcomes.json")
    height=root/"b1_close_height/calibration.json"
    bands=read(height)["fit_counts"]
    assert sha(prior_path)==data["prior_sha"] and sha(height)==data["height_sha"]
    stages=read(prior_path)["cases"]
    checks={}
    for g,group in data["cases"].items():
        f=bands[g]
        band=(f["min_mm"],f["max_mm"])
        assert set(group)==set(original[g])==set(frames[g])
        for name,ev in group.items():
            q=frames[g][name]
            p=original[g][name]
            assert len(q)==len(p)
            assert all(all(x[k]==v for k,v in y.items()) for x,y in zip(q,p))
            check_evidence(q,band,data["legacy_optical_threshold"],data["settings"])
            assert first(q,lambda r:r["legacy_aligned"])==ev["stock_edge_frame"]==stages[g][name]["edge_frame"]
            assert first(q,lambda r:r["candidate_aligned"])==ev["resume_frame"]
        checked=dict(Counter(r["old_class"]+"->"+r["new_class"] for r in group.values()))
        assert checked==data["summary"][g]["changes"]
        checks[g]=dict(episodes=len(group),changes=checked,
             first_event_changed=sum(r["stock_edge_frame"]!=r["resume_frame"] for r in group.values()),
             cases_with_new_evidence=sum(r["new_evidence_frames"]>0 for r in group.values()))
    selected={
        e:data["cases"]["archive"][e]["resume_frame"] for e,r in wrist["cases"]["archive"].items()
        if r["old_type"]=="absent" and r["new_type"]=="within8"
    }
    assert len(selected)==5 and all(i==stages["archive"][e]["edge_frame"] for e,i in selected.items())
    target=data["cases"]["archive"][TARGET]
    assert target["new_class"]=="within8"
    indexed={r["frame"]:r for r in frames["archive"][TARGET]}
    older=wrist["cases"]["archive"][TARGET]["new_frame"]
    assert older==target["expert_frame"]-49 and not indexed[older]["candidate_aligned"]
    output=dict(groups=checks,prior_five=selected,target=dict(
        original_false_frame=older,old_edge_gate=None,new_frame=target["resume_frame"],
        expert_frame=target["expert_frame"],
        new_offset=target["resume_frame"]-target["expert_frame"],
        qualifying_after_pause=[r["frame"] for r in data["target"]["trigger_trace"] if r["post_pause"]]))
    (HERE/"verification.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
