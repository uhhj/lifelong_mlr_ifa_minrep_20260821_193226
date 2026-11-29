"""Compare the prior edge gate and the post-pause candidate on frozen frame records."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from descent_after_pause import DescentAfterPause

HERE=Path(__file__).resolve().parent
TARGET="20261120_155916_4148710"
SETTINGS=dict(pause_frames=9,pause_z_span_mm=.5,pause_edge_span=.035,
              max_age_ns=650_000_000,min_descent_mm=6.,min_edge_change=.09)


def read(p):
    return json.loads(p.read_bytes())


def write(name,doc):
    (HERE/name).write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tag(frame,t):
    if frame is None:return "absent"
    return "early" if frame<t-8 else "late" if frame>t+8 else "within8"


def load_gate(file,expected):
    assert sha(file)==expected
    spec=importlib.util.spec_from_file_location("snapshot_placement",file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.B1Placement


def first_event(frames,placement,bit):
    g=placement()
    for r in frames:
        # While the stock gate is still approaching, its position values
        # are only checked for finiteness. Stop immediately at virtual closure.
        stamp=r["stamp"]
        goal=g.next_goal(stamp,r["intent"],(0.,0.,r["z_mm"]),r["width"],
                         vision=dict(stamp=stamp,aligned=r[bit]))
        if goal==35:
            return r["frame"]
    return None


def threshold_report(sequence,case,clips):
    bound=case["ref"]
    earlier=case["original_frame"]
    lookup={r["frame"]:r for r in sequence}
    phases={}
    for name,lo,hi in (("first_descent",earlier-2,earlier),
                       ("middle_pause",bound-39,bound-18),
                       ("last_descent",bound-18,bound)):
        rows=[lookup[i] for i in range(lo,hi+1)]
        z=[r["z_mm"] for r in rows]
        o=[r["optical"]["normalized_offset"] for r in rows if r["optical"] is not None]
        p=[r["optical"]["offset_px"] for r in rows if r["optical"] is not None]
        phases[name]=dict(first=lo,last=hi,frames=len(rows),elapsed_ms=(rows[-1]["stamp"]-rows[0]["stamp"])/1e6,
            z_first_mm=z[0],z_last_mm=z[-1],z_span_mm=max(z)-min(z),down_mm=z[0]-z[-1],
            edge_first_px=p[0],edge_last_px=p[-1],edge_change_px=p[-1]-p[0],
            normalized_edge_first=o[0],normalized_edge_last=o[-1],normalized_edge_change=o[-1]-o[0],
            optical_frames=len(o))
    hist={a["frame"]:a for a in clips["cases"][TARGET]["rows"]}
    expert=lookup[bound]
    assert expert["supplement"] and expert["height_ok"] and expert["new_over"] and not expert["legacy_aligned"]
    assert case["edge_frame"] is None
    return dict(phases=phases,at_expert=dict(
        frame=bound, z_mm=expert["z_mm"], expert_relative_mm=hist[bound]["expert_rel_mm"],
        edge=expert["optical"]["normalized_offset"],wrist=expert["wrist"],
        supplement=expert["supplement"],overhead=expert["new_over"],height=expert["height_ok"]))


def replay(root):
    old=root/"b1_wrist_descent"
    height=root/"b1_close_height"
    params=read(old/"calibration.json")
    base=read(old/"edge_outcomes.json")
    original=read(old/"frames_private.json")
    clips=read(old/"clips_private.json")
    assert params["clip_measurements_sha"]==sha(old/"clips_private.json")
    assert base["calibration_sha"]==sha(old/"calibration.json")
    assert params["frozen_height_sha"]==sha(height/"calibration.json")
    bands=read(height/"calibration.json")["fit_counts"]
    placement=load_gate(root/"gate1127/candidate/b1_placement.py",base["guard_hashes"]["b1_placement.py"])
    threshold=params["threshold"]
    result={}
    traces={}
    for g,items in base["cases"].items():
        band=(bands[g]["min_mm"],bands[g]["max_mm"])
        result[g]={}
        traces[g]={}
        for episode,reference in items.items():
            tracker=DescentAfterPause(SETTINGS)
            sequence=[]
            for r in original[g][episode]:
                o=r["optical"]
                height_ok=band[0]<=r["z_mm"]<=band[1]
                stock_wrist=bool(r["wrist"] or (r["supplement"] and o is not None
                                                       and o["normalized_offset"]<=threshold))
                legacy=bool(r["new_over"] and height_ok and stock_wrist)
                motion=tracker.step(r,height_ok)
                added=bool(r["new_over"] and height_ok and r["supplement"] and motion and motion["allow"])
                sequence.append(dict(**r,height_ok=height_ok,motion=motion,qualified_after_pause=added,
                    legacy_aligned=legacy,candidate_aligned=legacy or added))
            old_frame=first_event(sequence,placement,"legacy_aligned")
            new_frame=first_event(sequence,placement,"candidate_aligned")
            assert old_frame==reference["edge_frame"]
            if old_frame is not None:
                assert new_frame is not None and new_frame<=old_frame
            t=reference["ref"]
            result[g][episode]=dict(
                expert_frame=t,stock_edge_frame=old_frame,resume_frame=new_frame,
                old_class=tag(old_frame,t),new_class=tag(new_frame,t),
                new_evidence_frames=sum(r["qualified_after_pause"] and not r["legacy_aligned"] for r in sequence),
                observed_pause=any(r["motion"] is not None for r in sequence))
            traces[g][episode]=sequence
    target=threshold_report(traces["archive"][TARGET],base["cases"]["archive"][TARGET],clips)
    by_frame={r["frame"]:r for r in traces["archive"][TARGET]}
    recovered=result["archive"][TARGET]["resume_frame"]
    if recovered is not None:
        target["trigger_trace"]=[dict(
            frame=i,relative_frame=i-target["at_expert"]["frame"],
            direct=bool(by_frame[i]["wrist"]),post_pause=by_frame[i]["qualified_after_pause"],
            motion=by_frame[i]["motion"],z_mm=by_frame[i]["z_mm"]
            ) for i in range(recovered-2,recovered+1)]
    assert {name:len(items) for name,items in result.items()}=={"archive":20,"regression":32}
    report={g:dict(
        before=dict(Counter(r["old_class"] for r in cases.values())),
        after=dict(Counter(r["new_class"] for r in cases.values())),
        changes=dict(Counter(r["old_class"]+"->"+r["new_class"] for r in cases.values())),
        shifted=sum(r["stock_edge_frame"]!=r["resume_frame"] for r in cases.values())) for g,cases in result.items()}
    write("outcomes.json",dict(settings=SETTINGS,summary=report,cases=result,target=target,
          prior_sha=sha(old/"edge_outcomes.json"),height_sha=sha(height/"calibration.json"),
          guard_hashes=base["guard_hashes"],legacy_optical_threshold=threshold))
    write("frames_private.json",traces)
    print(json.dumps(report,indent=2))
    print(json.dumps(result["archive"][TARGET],indent=2))
    print(json.dumps(target,indent=2))


if __name__=="__main__":
    replay(Path(sys.argv[1]))
