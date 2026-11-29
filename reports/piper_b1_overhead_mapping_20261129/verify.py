"""Independently recompute the three-frame decisions from archived gate flags."""
import json
from collections import Counter
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_bytes())


def first(rows,version,contact=None,missing=False,ignore=False):
    streak=0
    t=None
    for r in rows:
        if t is not None and r["stamp"]-t>50_000_000:
            streak=0
        t=r["stamp"]
        wrist=ignore or r["wrist"] or (missing and r["wrist_missing"])
        valid=contact is None or (r["frame"]<contact and r["near"] and r["open"])
        streak=streak+1 if r[version+"_over"] and wrist and valid else 0
        if streak>=3 and r["intent"]:
            return r["frame"]
    return None


def reason(rows,contact=None):
    if first(rows,"new",contact) is not None:
        return "passed"
    if first(rows,"new",contact,missing=True) is not None:
        return "wrist_missing"
    if first(rows,"new",contact,ignore=True) is not None:
        return "wrist_visible_rejected_or_mixed"
    return "overhead_or_continuity"


def verify(outcomes,frames,earlier,pairs):
    assert len(pairs)==16 and len({e for p in pairs for e in p})==32
    assert {k:len(v) for k,v in outcomes["close"].items()}=={"archive":20,"regression":32}
    assert set(outcomes["close"]["regression"])=={e for p in pairs for e in p}
    assert set(outcomes["release"])==set(earlier["releases"])
    out={}
    for group,values in outcomes["close"].items():
        classifications={}
        for ep,result in values.items():
            rows=frames[group][ep]
            for version in ("old","new"):
                expected=result[version]
                assert first(rows,version)==(None if expected is None else expected["frame"])
            reference=(earlier["episodes"][ep]["expert_contact"] if group=="archive" else None)
            if reference is not None:
                for version in ("old","new"):
                    v=result[version+"_near"]
                    assert first(rows,version,reference)==(None if v is None else v["frame"])
                assert reason(rows,reference)==result["reason_near"]
            assert reason(rows)==result["reason_full"]
            if result["new"] is None:
                classifications[ep]=result["reason_full"]
        assert Counter(classifications.values())==outcomes["summary"][group]["residual"]
        pair={}
        if group=="regression":
            for version in ("old","new"):
                pair[version]=dict(Counter(str(sum(values[e][version] is not None for e in p)) for p in pairs))
        offsets=[r["new"]["offset"] for r in values.values() if r["new"] is not None]
        out[group]=dict(reasons=classifications, pairs_by_triggering_members=pair,
                    new_close_range=[min(offsets),max(offsets)] if offsets else [],
                    new_close_median=statistics.median(offsets) if offsets else None)
    rz={}
    for version in ("measured","nominal_width_control"):
        entries=[r[version] for r in outcomes["release"].values()]
        first_flags=[r["first_flags"] for r in entries]
        for ep,c in outcomes["release"].items():
            r=c[version]
            assert c["first_open"]==earlier["releases"][ep]["from_lift"]["frame"]
            for name in ("first_gate_permitted","first_permitted_with_open_intent"):
                assert r[name] is None or c["lift"]<=r[name]<c["expert_release"]
            f=r["first_flags"]
            assert f["place_gate"]==(
                f["xy"] and f["z"] and f["width"] and f["dwell_ms"]>=outcomes["place_rule"]["dwell_ns"]/1e6)
        rz[version]=dict(
            n=len(entries), blocked_at_first=sum(not r["place_gate"] for r in first_flags),
            first_flags_fail={k:sum(not f[k] for f in first_flags) for k in ("xy","z","width")},
            any_place_gate_before_expert=sum(r["first_gate_permitted"] is not None for r in entries),
            any_allowed_open_before_expert=sum(r["first_permitted_with_open_intent"] is not None for r in entries),
            max_dwell_ms=max(r["max_dwell_ms"] for r in entries))
    return dict(close=out,release=rz)


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    pre=read(Path(sys.argv[1])/"outcomes.json")
    pairs=read(Path(sys.argv[2]))["geometry"]["pairs"]
    result=verify(read(here/"outcomes.json"),read(here/"frames_private.json"),pre,pairs)
    (here/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(result,indent=2))
