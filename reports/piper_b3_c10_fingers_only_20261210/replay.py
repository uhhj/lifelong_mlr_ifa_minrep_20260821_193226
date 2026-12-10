"""Paired offline inference on B3 C10 using isolated wrist-finger transplants."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


RUNS = ("185124", "185250", "185443")
PROFILE = "B3-Drawer-C10-20261210"
REFERENCE = "20261209_203552_2572636"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def rounded(x):
    return np.asarray(x, dtype=float).round(5).tolist()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(project, selected):
    from fingers import HANDLE, load_bank, protect_handle, render
    cv2.setRNGSeed(6041)
    work = project / "agilex_data_tools"
    sys.path.insert(0, str(work / "piper_test_console_pika_b1_full_v1"))
    from catalog import catalog
    from b3_drawer_policy import load, local_actions
    from i1_eef_ik import compose, fk

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    profile = catalog()[PROFILE]
    model = load(profile, torch.device("cuda"), work)[0]
    root = project / "offline_diagnostics/b3_drawer_state4_20261209"
    cache = root / "cache"
    states, images, ns, gaps = [np.load(cache/(k+".npy"), mmap_mode="r") for k in ("state","images","stamps_ns","gap_after")]
    phases = {e["episode"]: e["visual_phase_rows"] for e in read(root/"audit/episode_audit.json")}
    demos = [e for e in read(cache/"metadata.json")["episodes"] if e["split"]=="train"]
    directions = []
    for ep in demos:
        marks = phases[ep["episode_id"]]
        c, r = [ep["start"] + marks[k] - ep["source_rows_inclusive"][0] for k in ("closing","release")]
        start_pos, end_pos = fk(states[[c,r],:6].astype(float))[0]
        move = (end_pos - start_pos)[:2]
        directions.append(move / np.linalg.norm(move))
        if ep["episode_id"] == REFERENCE:
            demo_close, demo_release, ref = c, r, start_pos
    assert len(directions)==50
    axis = np.median(directions, axis=0)
    axis /= np.linalg.norm(axis)
    relative_times = (ns[demo_close:demo_release+1]-ns[demo_close])*1e-9
    assert np.all(np.diff(relative_times)>0)
    def infer(frames, state, anchor):
        raw = local_actions(model, frames[None], state[None], use_state=True)[0]
        tip = compose(anchor[:6].astype(float),raw[:,:6])[0]
        return tip,raw[:,6]
    donor = images[demo_close+16,1].transpose(1,2,0).copy()
    donor_mm = float(states[demo_close+16,6])
    assert abs(donor_mm-14.5)<0.25
    trials={}
    for key in RUNS:
        path, = (work/"policy_runs").glob(f"20261210_{key}_*{PROFILE}.jsonl")
        query_path=path.with_suffix("")/"inputs.jsonl"
        events=rows(path)
        assert events[0]["policy"]["sha256"]==profile["sha256"]
        start=next(e for e in events if e["event"]=="start")
        sent=[e for e in events if e.get("mode")=="execute" and e.get("sent")]
        tips=fk(np.array([e["measured_at_send"][:6] for e in sent]))[0]
        near=int(np.argmin(np.linalg.norm(tips-ref,axis=1)))
        nq={e["stamp"]:e for e in rows(query_path) if e.get("mode_at_query")=="execute"}
        groups={}
        for i,e in enumerate(sent):
            plan=nq[e["stamp"]]["plan"]
            groups.setdefault(plan["chunk_stamp"],[]).append((i,plan["offset"]))
        blocks=[]
        for st,members in groups.items():
            post=st>=sent[near]["mono_ns"]
            nearest=any(i==near for i,o in members)
            if post or nearest:
                blocks.append(dict(st=st,post=post,nearest=nearest,q=float(nq[st]["q"][6]),key=key))
        assert len(blocks)==len(HANDLE[key])
        trials[key]=(path,query_path,start,sent,nq,groups,blocks)
    def field(path,w):
        image=cv2.imread(str(path.with_suffix("")/w["images"]["model"]))
        assert image is not None and image.shape==(144,384,3)
        return np.stack(np.split(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),2,axis=1))
    path2,_,_,_,nq2,_,b2=trials["185250"]
    reference=field(path2,nq2[b2[0]["st"]]["window"][-1])[1]
    key=selected
    path,query_path,start,sent,nq,groups,blocks=trials[key]
    anchors={b["st"]:field(path,nq[b["st"]]["window"][-1])[1] for b in blocks}
    bank=load_bank([dict(b,reference=reference) for b in blocks],anchors)
    phase={b["st"]:(j,b) for j,b in enumerate(blocks)}
    archives=fk(np.array([e["p"][:6] for e in sent]))[0]
    measured=fk(np.array([e["q"][:6] for e in sent]))[0]
    max_xyz=max_jaw=0.
    output=[]
    frame_digest=hashlib.sha256()
    mask_digest=hashlib.sha256()
    distinct=set()
    totals={}
    for st,members in groups.items():
        q=nq[st]
        window=q["window"]
        assert q["plan"]["recomputed"] and len(window)==8 and window[-1]["stamp"]==st
        assert all(0<b["stamp"]-a["stamp"]<=50_000_000 and all(b["cameras"][v]["sequence"]-a["cameras"][v]["sequence"]==1 for v in ("wrist","external")) for a,b in zip(window,window[1:]))
        pair=np.stack([field(path,w) for w in window])
        field0=pair.transpose(0,1,4,2,3).copy()
        anchor=np.array(q["q"],np.float32)
        zero=fk(anchor[:6].astype(float))[0]
        tip,jaw=infer(field0,anchor,anchor)
        for i,o in members:
            max_xyz=max(max_xyz,float(np.linalg.norm(tip[o]-archives[i])))
            max_jaw=max(max_jaw,float(abs(jaw[o]-sent[i]["p"][6])))
        if st not in phase:continue
        j,b=phase[st]
        edited=[field0.copy() for _ in range(7)]
        for t,(w,img) in enumerate(zip(window,pair[:,1])):
            handle,placement=protect_handle(anchors[st],img,HANDLE[key][j],margin=2,return_placement=True)
            handle=cv2.dilate(handle,np.ones((3,3),np.uint8))
            iw=nq.get(w["stamp"],{}).get("q",anchor)[6]
            variants,stats,masks=render(img,reference,donor,float(iw),handle,bank)
            aligned,aligned_stats,_=render(img,reference,donor,float(iw),handle,bank,placement=placement)
            variants=(*variants,aligned[0],aligned[1],aligned[2])
            for k,n in aligned_stats.items():totals["aligned_"+k]=totals.get("aligned_"+k,0)+n
            distinct.add(w["stamp"])
            for k,n in stats.items():totals[k]=totals.get(k,0)+n
            for k,im in enumerate(variants):edited[k][t,1]=im.transpose(2,0,1)
            frame_digest.update(variants[0].tobytes())
            frame_digest.update(aligned[0].tobytes())
            mask_digest.update(handle.tobytes())
        for a in edited:assert np.array_equal(a[:,0],field0[:,0])
        conditions={}
        for name,im in zip(("original","fingers","overlay","alternate","sham","aligned","aligned_overlay","aligned_alternate"),[field0,*edited]):
            for mode,mm in (("measured",anchor[6]),("14.5",14.5)):
                state=anchor.copy()
                state[6]=mm
                xyz=tip if name=="original" and mode=="measured" else infer(im,state,anchor)[0]
                projected=(xyz[:,:2]-zero[:2])@axis
                used=[float((xyz[o,:2]-measured[i,:2])@axis) for i,o in members]
                conditions[name+"_"+mode]=dict(endpoint=rounded(projected[-1]),first=rounded(projected[0]),used=rounded(used),trajectory=rounded(projected))
        output.append(dict(t=rounded((st-start["mono_ns"])*1e-9),post=b["post"],nearest=b["nearest"],width=rounded(anchor[6]),conditions=conditions))
    assert max_xyz<.001 and max_jaw<.001
    return dict(key=key, reference=REFERENCE, donor_width=donor_mm, axis=rounded(axis), block_count=len(groups),sent_count=len(sent),distinct_images=len(distinct),
                model_sha256=profile["sha256"],record_sha256=digest(path),inputs_sha256=digest(query_path),
                max_pose_error_mm=rounded(max_xyz),max_jaw_error_mm=rounded(max_jaw),edits_sha256=frame_digest.hexdigest(),handle_masks_sha256=mask_digest.hexdigest(),frame_totals=totals,blocks=output)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2])))
