"""Re-run the deployed B3 C10 on archived observations while substituting the aperture only."""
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


def run(project):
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
    output = {}
    for stamp in RUNS:
        path, = (work/"policy_runs").glob(f"20261210_{stamp}_*{PROFILE}.jsonl")
        query_path = path.with_suffix("")/"inputs.jsonl"
        events = rows(path)
        assert events[0]["policy"]["sha256"] == profile["sha256"]
        start = next(e for e in events if e["event"]=="start")
        sent = [e for e in events if e.get("mode")=="execute" and e.get("sent")]
        times = np.array([e["mono_ns"] for e in sent],dtype=np.int64)
        write_times = np.array([e["send_finished_ns"] for e in sent],dtype=np.int64)
        assert np.all(np.diff(write_times)>0) and np.all(np.diff(times)>0)
        tips = fk(np.array([e["measured_at_send"][:6] for e in sent]))[0]
        im_tips = fk(np.array([e["q"][:6] for e in sent]))[0]
        archived = fk(np.array([e["p"][:6] for e in sent]))[0]
        near = int(np.argmin(np.linalg.norm(tips-ref,axis=1)))
        queries = {q["stamp"]:q for q in rows(query_path) if q.get("mode_at_query")=="execute"}
        groups = {}
        for i,e in enumerate(sent):
            plan = queries[e["stamp"]]["plan"]
            groups.setdefault(plan["chunk_stamp"],[]).append((i,plan["offset"]))
        feedback_t = np.array([e['feedback_ns']['gripper_ns'] for e in sent], dtype=np.int64)
        feedback_w = np.array([e['q'][6] for e in sent])
        assert np.all(np.diff(feedback_t)>=0)
        blocks = []
        at_nearest = None
        pose_error, width_error = 0.,0.
        for stamp_block, members in groups.items():
            q = queries[stamp_block]
            assert q["plan"]["recomputed"]
            window = q["window"]
            assert len(window)==8 and window[-1]["stamp"]==stamp_block
            assert all(0 < b["stamp"]-a["stamp"] <= 50_000_000 and all(b["cameras"][v]["sequence"]-a["cameras"][v]["sequence"]==1 for v in ("wrist","external")) for a,b in zip(window,window[1:]))
            frames = []
            for w in window:
                rgb = cv2.cvtColor(cv2.imread(str(path.with_suffix("")/w["images"]["model"])), cv2.COLOR_BGR2RGB)
                frames.append(np.stack(np.split(rgb,2,axis=1)))
            field = np.stack(frames).transpose(0,1,4,2,3).copy()
            anchor = np.asarray(q["q"],dtype=np.float32)
            zero = fk(anchor[:6].astype(float))[0]
            tip,jaw = infer(field,anchor,anchor)
            for i,offset in members:
                pose_error=max(pose_error,float(np.linalg.norm(tip[offset]-archived[i])))
                width_error=max(width_error,float(abs(jaw[offset]-sent[i]["p"][6])))
            is_nearest = any(i == near for i,offset in members)
            if stamp_block < times[near] and not is_nearest:continue
            # Compare feedback and the last instruction already sent at its measurement time.
            fb_time=q["feedback_ns"]["gripper_ns"]
            prev=np.searchsorted(write_times,fb_time,side="right")-1
            assert prev>=0
            elapsed=(stamp_block-times[near])*1e-9
            d = demo_close + int(np.argmin(abs(relative_times-elapsed)))
            assert not np.any(gaps[d-7:d]) and d<=demo_release
            matched=images[d-7:d+1]
            demo_mm=float(states[d,6])
            original_mm=float(anchor[6])
            observed_terminal=float(((tip[-1]-zero)[:2]) @ axis)
            series=[]
            def append(name,x,mm):
                state=anchor.copy()
                state[6]=mm
                if name=="observed":
                    xyz=tip
                else:
                    xyz,_=infer(x,state,anchor)
                projected=(xyz[:,:2]-zero[:2])@axis
                used=[float((xyz[offset,:2]-im_tips[i,:2])@axis) for i,offset in members]
                series.append(dict(condition=name,width=rounded(mm),first=rounded(projected[0]),endpoint=rounded(projected[-1]),
                                   displacement_within_chunk=rounded(projected[-1]-projected[0]),
                                   used=rounded(used)))
            append("observed",field,original_mm)
            append("instant_command",field,float(sent[prev]["sent"][6]))
            append("instant_raw_demand",field,float(sent[prev]["p"][6]))
            for advance in (.25,.5):
                future = fb_time+round(advance*1e9)
                if future<=feedback_t[-1]:
                    index=int(np.searchsorted(feedback_t,future,side="right")-1)
                    if future-feedback_t[index]<=50_000_000:
                        append(f"advance_{advance:g}s",field,float(feedback_w[index]))
            for width in (30.,20.,14.5,10.):
                append(f"width_{width:g}",field,width)
            if 0 <= elapsed < relative_times[-1] and d < demo_release:
                append("demo_aperture",field,demo_mm)
                wrist_swap=field.copy()
                wrist_swap[:,1]=matched[:,1]
                append("demo_wrist",wrist_swap,original_mm)
                append("demo_wrist_and_aperture",wrist_swap,demo_mm)
            row=dict(t=rounded((stamp_block-start["mono_ns"])*1e-9),after_nearest=rounded(elapsed),reference_time_supported=bool(0 <= elapsed < relative_times[-1] and d < demo_release),
                               n_used=len(members),original_endpoint=rounded(observed_terminal),conditions=series)
            if is_nearest:at_nearest = row
            if stamp_block>=times[near]:blocks.append(row)
        assert at_nearest is not None and pose_error<.001 and width_error<.001
        output[stamp]=dict(n=len(sent),all_blocks=len(groups),nearest_s=rounded((times[near]-start["mono_ns"])*1e-9),
            pose_error_mm=rounded(pose_error),jaw_error_mm=rounded(width_error),blocks=blocks,at_nearest=at_nearest,events_sha256=digest(path),inputs_sha256=digest(query_path))
    return dict(axis_xy=rounded(axis),model_sha256=profile["sha256"],reference=REFERENCE,reference_closure_to_release_s=rounded(relative_times[-1]),window_comparison=output)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),ensure_ascii=False))
