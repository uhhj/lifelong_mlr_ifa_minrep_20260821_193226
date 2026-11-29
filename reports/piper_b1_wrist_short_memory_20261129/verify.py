"""Verify first-event decisions without importing the robot or vision stack."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def crc(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(rows, band, supplemental):
    time=None
    streak=0
    for r in rows:
        assert time is None or r["stamp"]>time
        if time is not None and r["stamp"]-time>50_000_000:
            streak=0
        time=r["stamp"]
        ok=r["new_over"] and band[0]<=r["z_mm"]<=band[1]
        ok=ok and (r["wrist"] or (supplemental and r["supplement"]))
        streak=streak+1 if ok else 0
        if streak>=3 and r["intent"]:
            return r["frame"]
    return None


def category(i,t):
    return "absent" if i is None else "early" if i<t-8 else "late" if i>t+8 else "within8"


def verify(base,frames,summary,cfg,height):
    totals={}
    for g,rs in summary["cases"].items():
        fit=cfg["fit_counts"][g]
        band=(fit["min_mm"],fit["max_mm"])
        assert set(rs)==set(frames[g])==set(base[g])==set(height["groups"][g])
        events={}
        for e,r in rs.items():
            s=frames[g][e]
            orig=base[g][e]
            assert len(s)==len(orig)
            for x,y in zip(s,orig):
                assert all(x[k]==v for k,v in y.items())
                if x["supplement"]:
                    assert x["wrist_missing"] and not x["wrist"] and x["new_over"]
                    assert band[0]<=x["z_mm"]<=band[1]
                    assert x["support"] is not None
                    assert x["source"] in ("current_three_edges","current_top_side_and_depth")
            a,b=first(s,band,False),first(s,band,True)
            assert (a,b)==(r["old_frame"],r["new_frame"])
            assert a==height["groups"][g][e]["height_frame"]
            classes=(category(a,r["anchor"]),category(b,r["anchor"]))
            assert classes==(r["old_type"],r["new_type"])
            events[e]=classes
        change=dict(Counter(a+"->"+b for a,b in events.values()))
        assert change==summary["summary"][g]["changes"]
        totals[g]=dict(n=len(rs),recomputed=True,transitions=change,
            changed_frames=sum(r["old_frame"]!=r["new_frame"] for r in rs.values()))
    chosen=[summary["cases"]["archive"][e] for e in summary["review_archive_ids"]]
    assert len(chosen)==8
    return dict(totals=totals,review_window_missing=sum(r["missed_in_window"] for r in chosen),
                chosen_transitions=dict(Counter(r["old_type"]+"->"+r["new_type"] for r in chosen)))


if __name__=="__main__":
    source=Path(sys.argv[1])
    summary=read(HERE/"outcomes.json")
    assert crc(source/"outcomes.json")==summary["prior_height_sha"]
    assert crc(source/"calibration.json")==summary["calibration_sha"]
    ans=verify(read(source/"frames_private.json"),read(HERE/"frame_private.json"),summary,
               read(source/"calibration.json"),read(source/"outcomes.json"))
    (HERE/"verification.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(ans,indent=2))
