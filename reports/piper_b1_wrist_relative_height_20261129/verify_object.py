"""Recompute both relative-height tests and diagnose feasible common thresholds."""
from collections import Counter
import json
from pathlib import Path
import sys

from verify import HERE,read,sha,first


def needs(rows,band,t,wrist_model):
    # For any candidate trigger, only its last three qualifying frames matter.
    # A direct stock detection never consumes the additional height condition.
    heights=[]
    stamps=[]
    min_early=min_on_time=float("inf")
    for r in rows:
        if stamps and r["stamp"]-stamps[-1]>50_000_000:
            heights.clear()
        stamps.append(r["stamp"])
        if not (r["new_over"] and band[0]<=r["z_mm"]<=band[1]):
            heights.clear()
            continue
        if r["wrist"]:
            height=-float("inf")
        elif r["supplement"] and not(wrist_model and r.get("relative_reason")=="outside_calibration"):
            height=r["relative_mm"]
        else:
            heights.clear()
            continue
        heights.append(height)
        if len(heights)>=3 and r["intent"]:
            value=max(heights[-3:])
            if r["frame"]<t-8:
                min_early=min(value,min_early)
            elif r["frame"]<=t+8:
                min_on_time=min(value,min_on_time)
    return min_early,min_on_time


def threshold_limits(frames,bands,result,prior,is_wrist):
    picked={ep for ep,r in prior["cases"]["archive"].items() if r["old_type"]=="absent" and r["new_type"]=="within8"}
    assert len(picked)==5
    target=next(e for e in result["groups"]["archive"] if e[9:15]=="155916")
    get={e:needs(frames["archive"][e],bands["archive"],result["groups"]["archive"][e]["anchor"],is_wrist)
         for e in set(picked)|{target}}
    avoid=get[target][0]
    options=sorted({n for values in get.values() for n in values if abs(n)<float("inf")})
    test=[z for z in [*options,-float("inf")] if z<avoid]
    def preserved(z):
        return sum(on<=z<early for e,(early,on) in get.items() if e in picked)
    def as_float(v):return float(v) if abs(v)<float("inf") else None
    return dict(target_early_threshold_mm=as_float(avoid),retains=max(map(preserved,test)),
                episode_bands={e:dict(early_at_or_above_mm=as_float(x),on_time_at_or_above_mm=as_float(y))
                             for e,(x,y) in get.items()})


def surface_audit(frames,source,bands,fit,results):
    summary={}
    for g,refs in results["groups"].items():
        cut=fit["groups"][g]["onset_bound_mm"]
        transitions=Counter()
        for ep,v in refs.items():
            fs=frames[g][ep]
            assert len(fs)==len(source[g][ep])
            for new,old in zip(fs,source[g][ep]):
                assert all(new[k]==x for k,x in old.items())
                assert new["relative_ok"]==(
                    new["supplement"] and new["relative_mm"] is not None and new["relative_mm"]<=cut)
            old,new=first(fs,bands[g],False),first(fs,bands[g],True)
            assert old==(None if v["old"] is None else v["old"]["frame"])
            assert new==(None if v["new"] is None else v["new"]["frame"])
            transitions[v["old_class"]+"->"+v["new_class"]]+=1
        assert dict(transitions)==results["changes"][g]
        summary[g]=dict(episodes=len(refs),recomputed=True,changes=dict(transitions))
    return summary


if __name__=="__main__":
    wdir=Path(sys.argv[1]);hdir=Path(sys.argv[2])
    prior=read(wdir/"outcomes.json")
    cal=read(hdir/"calibration.json")
    bands={g:(c["min_mm"],c["max_mm"]) for g,c in cal["fit_counts"].items()}
    old_rows=read(wdir/"frame_private.json")
    wrist=read(HERE/"outcomes.json"); wrist_fs=read(HERE/"frames_private.json")
    fit=read(HERE/"surface_fit.json")
    surface=read(HERE/"surface_outcomes.json"); surface_fs=read(HERE/"surface_frames_private.json")
    assert sha(HERE/"surface_fit.json")==surface["surface_fit_sha"]
    assert sha(wdir/"outcomes.json")==fit["frame_origin"]
    assert sha(hdir/"calibration.json")==surface["absolute_height_sha"]
    result=dict(surface_gate=surface_audit(surface_fs,old_rows,bands,fit,surface),
                wrist_threshold_diagnostic=threshold_limits(wrist_fs,bands,wrist,prior,True),
                surface_threshold_diagnostic=threshold_limits(surface_fs,bands,surface,prior,False))
    (HERE/"surface_verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(result,indent=2))
