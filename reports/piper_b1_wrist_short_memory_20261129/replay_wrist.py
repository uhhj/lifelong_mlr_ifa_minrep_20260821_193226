"""Replay wrist-only fallback on frozen B1 height/overhead flags; generate private review strips."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
HEIGHT=Path(sys.argv[9])
sys.path.insert(0,str(PRIVATE))
from train import archived_inputs, read, sha
from wrist_memory import WristMemory


def write(name,doc):
    path=HERE/name
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def pure_functions(path,names):
    source=ast.parse(path.read_text())
    funcs=[v for v in source.body if isinstance(v,ast.FunctionDef) and v.name in names]
    assert {f.name for f in funcs}==set(names)
    scope={"cv2":cv2,"np":np}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),"exec"),scope)
    return [scope[n] for n in names]


def gate_first(placement,rows,pose,band,variant):
    gate=placement()
    for r in rows:
        i=r["frame"]
        height=band[0]<=r["z_mm"]<=band[1]
        wrist=r["wrist"]
        if variant=="new":
            wrist=wrist or r["supplement"]
        if variant=="oracle":
            wrist=wrist or r["wrist_missing"]
        aligned=bool(r["new_over"] and height and wrist)
        if gate.next_goal(r["stamp"],r["intent"],pose[i],r["width"],
            vision=dict(stamp=r["stamp"],aligned=aligned))==35:
            return i
    return None


def categories(frame,anchor):
    if frame is None:return "absent"
    offset=frame-anchor
    return "early" if offset< -8 else "late" if offset>8 else "within8"


def summarize(group):
    return dict(
        n=len(group), old=dict(Counter(r["old_type"] for r in group.values())),
        new=dict(Counter(r["new_type"] for r in group.values())),
        changes=dict(Counter(r["old_type"]+"->"+r["new_type"] for r in group.values())),
        newly_early=sum(r["old_type"]!="early" and r["new_type"]=="early" for r in group.values()),
        newly_on_time=sum(r["old_type"]!="within8" and r["new_type"]=="within8" for r in group.values()),
        lost_on_time=sum(r["old_type"]=="within8" and r["new_type"]!="within8" for r in group.values()))


def choose_window(rows,t,ghost,band):
    options=[]
    for j in range(2,len(rows)):
        triple=rows[j-2:j+1]
        if not (triple[-1]["intent"] and
            all(x["new_over"] and band[0]<=x["z_mm"]<=band[1] and (x["wrist"] or x["wrist_missing"])
                for x in triple) and max(np.diff([x["stamp"] for x in triple]))<=50_000_000):
            continue
        d=triple[-1]["frame"]-t
        if -8<=d<=8:
            options.append((abs(d),sum(x["wrist_missing"] for x in triple),j))
    nearest=[x["frame"] for x in rows[min(options)[2]-2:min(options)[2]+1]] if options else []
    j=next(i for i,r in enumerate(rows) if r["frame"]==ghost)
    return nearest,[x["frame"] for x in rows[j-2:j+1]]


def tile(image,stamp,note):
    small=cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
    cv2.putText(small,note,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(small,note,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    return small


@torch.inference_mode()
def run():
    ip=archived_inputs()
    _,m,_=ip.init()
    from b1_alignment_gate import wrist_centered,wrist_block
    from b1_placement import B1Placement
    fixed=read(HEIGHT/"calibration.json")
    baseline=read(HEIGHT/"outcomes.json")
    assert baseline["calibration_sha256"]==sha(HEIGHT/"calibration.json")
    before=read(HEIGHT/"frames_private.json")
    identities=fixed["policy_identity"]
    assert all(sha(ip.live/f)==h for f,h in identities["guard"].items())
    assert sha(PRIVATE/"gripper_head.pt")==identities["head"]
    temporal=Path(sys.argv[4])/"temporal.py"
    lines=Path(sys.argv[5])/"wrist_lines.py"
    edge,support=pure_functions(temporal,("edge_data","supported_box"))
    face_functions=pure_functions(lines,("segments","face_candidates","outline_candidates","visible_face"))
    names=("segments","face_candidates","outline_candidates","visible_face")
    face=face_functions[-1]
    face.__globals__.update(dict(zip(names,face_functions)))
    all_results={}
    full_trace={}
    selected={e for e,r in baseline["groups"]["archive"].items() if r["residual"]=="wrist_missing"}
    assert len(selected)==8
    for group in ("archive","regression"):
        fit=fixed["fit_counts"][group]
        band=(fit["min_mm"],fit["max_mm"])
        result={}
        full_trace[group]={}
        for ep,rec in ip.subjects(group):
            raw=before[group][ep]
            ref=baseline["groups"][group][ep]
            pose=ip.recorded(rec,m)[4]
            base=gate_first(B1Placement,raw,pose,band,"base")
            assert base==ref["height_frame"]
            needed={r["frame"] for r in raw if r["new_over"] and band[0]<=r["z_mm"]<=band[1]}
            inspect=set()
            latest=[r["frame"] for r in raw]
            for j,k in enumerate(latest):
                if k in needed:
                    inspect.update(latest[max(0,j-5):j+1])
            tracker=WristMemory(edge,support,face,wrist_centered)
            timing=[]
            for row in raw:
                r=dict(**row,supplement=False)
                i=r["frame"]
                if i in inspect:
                    im=ip.rp.imaging(rec,i,"wrist")
                    b=wrist_block(im)
                    if r["new_over"] or not r["wrist_missing"]:
                        assert (b is None)==r["wrist_missing"]
                        assert bool(wrist_centered(b,r["width"]))==r["wrist"]
                    r["supplement"],reason,seen,guess=tracker.update(r["stamp"],im,r["width"],b,i in needed)
                    r.update(source=reason,face_visible=bool(seen is not None),
                             support=None if guess is None else list(map(float,guess)))
                    if r["supplement"]:
                        assert i in needed and b is None and r["wrist_missing"]
                timing.append(r)
            candidate=gate_first(B1Placement,timing,pose,band,"new")
            ghost=gate_first(B1Placement,timing,pose,band,"oracle")
            assert ghost==ref["without_missing_boxes_frame"]
            if base is not None:
                assert candidate is not None and candidate<=base
            anchor=ref["anchor"]
            old=categories(base,anchor)
            new=categories(candidate,anchor)
            possible=[r for r in timing if -8<=r["frame"]-anchor<=8 and r["frame"] in needed and r["wrist_missing"]]
            tick=next((r for r in timing if r["frame"]==candidate),None)
            result[ep]=dict(
                anchor=anchor,old_frame=base,new_frame=candidate,oracle_frame=ghost,
                old_type=old,new_type=new,first_near=None if tick is None else tick["near"],
                fallback_frames=sum(r["supplement"] for r in timing),
                missed_in_window=len(possible),
                missing_sources=dict(Counter(r.get("source","none") for r in possible)),
                visible_edges_in_window=sum(r.get("face_visible",False) for r in possible))
            full_trace[group][ep]=timing
            if group=="archive" and ep in selected:
                near,first=choose_window(timing,anchor,ghost,band)
                d={x["frame"]:x for x in timing}
                result[ep]["review_triples"]=dict(near=near,first=first)
                strips=[]
                for what,ids in (("first possible",first),("closest to expert",near)):
                    if not ids: continue
                    tiles=[]
                    for i in ids:
                        r=d[i]
                        img=ip.rp.imaging(rec,i,"wrist")
                        note=f"{ep[9:15]} {i-anchor:+d} {what} {'M' if r['wrist_missing'] else 'B'}"
                        tiles.append(tile(img,r["stamp"],note))
                    strips.append(np.hstack(tiles))
                assert cv2.imwrite(str(HERE/f"review_{ep[9:15]}.jpg"),np.vstack(strips))
            if len(result)%4==0:
                print(group,len(result),summarize(result),flush=True)
        all_results[group]=result
    assert [len(all_results[g]) for g in ("archive","regression")]==[20,32]
    assert all(sha(ip.live/f)==h for f,h in identities["guard"].items())
    write("outcomes.json",dict(cases=all_results,
        summary={g:summarize(r) for g,r in all_results.items()},prior_height_sha=sha(HEIGHT/"outcomes.json"),
        calibration_sha=sha(HEIGHT/"calibration.json"),edge_inputs={"temporal":sha(temporal),"wrist_lines":sha(lines)},
        identity=identities,review_archive_ids=sorted(selected)))
    write("frame_private.json",full_trace)
    print("WRIST_REPLAY_FINISHED",flush=True)


if __name__=="__main__":
    run()
