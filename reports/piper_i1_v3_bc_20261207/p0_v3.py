"""Counterfactual I1 P0 field replay. Inputs are files only. No control process is loaded.

Usage: python -B p0_v3.py RUN STATION A|B|C EPOCH
"""
from bisect import bisect_right
from collections import Counter, deque
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import cv2
import numpy as np
import torch

PIN = {
    "replay.py": "c0d9989dd4d55a607bbc8f88fdcb5d4b4dbfde93a6cccffcf83004fdc7a62518",
    "i1_schedule.py": "86080ffba105861bc250a4f230908a0a8587eccb87976d43d00e74c277184914",
    "i1_policy.py": "f9d96e5559ef3e4474bff482be72821072633621c015fe55cb6d0479b213ec39",
    "bus.py": "29e99265d04d1fafe6b29e54bee46f299167e3d173697a7667ed39f2e3943fbe",
    "pika_limits.py": "7a800afa41f4905e2c3284eac6ef47ea46ab94f7edb9e758f45318b0e94d4586",
}
ARCHIVE_PIN = "9ab5555d9ea3f0f72d5b065f22fe240f9bebd68b20c6267cc8472458fd887022"
WRIST_PIN = "8cbcd89b7936c2aa0341528d140a4436bc48df11176411c3781ce8d0cff570fe"


def r(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


def check(ok, text):
    if not ok:
        raise ValueError(text)


def load_p0(run, station):
    code = run / "code"
    pinned = code / "p0"
    for name, expected in PIN.items():
        text = (pinned / name).read_text(encoding="utf-8-sig").strip()
        check(sha256(text.encode()).hexdigest() == expected, "P0 source differs: " + name)
    reference = json.loads((pinned/"replay.json").read_text(encoding="utf-8-sig"))
    check(sha256(json.dumps(reference,sort_keys=True,separators=(",",":")).encode()).hexdigest()
          == ARCHIVE_PIN, "Unrecognized field replay manifest")
    sys.path[:0] = [str(pinned), str(code)]
    catalog = ModuleType("catalog")
    catalog.WORK = station.parent
    sys.modules["catalog"] = catalog
    global replay, policy, sch, bounded_target, pose_mm, predict_raw, load_model
    import replay
    import i1_policy as policy
    import i1_schedule as sch
    from bus import bounded_target
    from train import load_model
    from model import predict_raw
    from evaluate import pose_mm
    for key in PIN:
        check(Path(sys.modules[key[:-3]].__file__).resolve() == pinned/key, "Unexpected module " + key)
    for key in ("model","train","evaluate"):
        check(Path(sys.modules[key].__file__).resolve() == code/(key+".py"), "Unexpected module " + key)
    replay.isolate()
    return reference["trials"]


def make_policy(model):
    # Use the original P0 history, ACK and solver methods with the selected offline EMA.
    class Offline(policy.I1Predictor):
        def __init__(self):
            self.model, self.predict_raw = model, predict_raw
            self.history = deque(maxlen=8)
            self.execution = 0
            self.reset_history()
    return Offline()


def wrist_left(q, cam):
    o = pose_mm(q, (0,0,0))
    rot = np.stack([pose_mm(q, tip)-o for tip in np.eye(3)], axis=-1)
    axes = rot @ np.asarray(cam["R"])
    ray = axes @ np.asarray([35/cam["f"],135/cam["f"],1.])
    x = axes[:2,0] - ray[:2]*(axes[2,0]/ray[2])
    return -x/np.linalg.norm(x)


def travel(a,b,cam):
    a,b = [np.asarray(x,dtype=float)[:6] for x in (a,b)]
    d = pose_mm(b)-pose_mm(a)
    return dict(delta_deg=r(np.degrees(b-a)), left_mm=r(d[:2]@wrist_left(a,cam)),
                down_mm=r(-d[2]), planar_mm=r(np.linalg.norm(d[:2])))


def clock_cost(pairs, sent):
    """Use archived work times, excluding waiting for new camera observations."""
    t = [x["send_started_ns"] for x in sent]
    rows = pairs[7:]
    first = t[0]-rows[0]["stamp"]
    costs = {True:[], False:[]}
    for i in range(1,len(t)):
        solve = rows[i]["plan"]["offset"] == 0
        costs[solve].append(t[i]-max(t[i-1],rows[i]["stamp"]))
    result = {k:int(median(v)) if v else first for k,v in costs.items()}
    check(min([first,*result.values()])>0,"Unexpected nonpositive archived service time")
    return first,result


def directional_summary(initial, original_rows, sends, raw, goals, offsets, first_plan, cam, start):
    issued = np.asarray(goals)[:,:6]
    observed = np.array([x["q"][:6] for x in original_rows])
    stamps = [x["stamp"] for x in original_rows]
    def at(t):
        k = bisect_right(sends,t)-1
        return issued[k] if k>=0 else initial
    def interval(a,b):
        if not (0<=a<b<len(stamps)):
            return None
        return dict(duration_s=r((stamps[b]-stamps[a])/1e9),
                    candidate_target=travel(at(stamps[a]),at(stamps[b]),cam),
                    historical_feedback=travel(observed[a],observed[b],cam))
    crossings = np.flatnonzero(pose_mm(issued)[:,2] <= 45.)
    z45 = None
    if len(crossings):
        i = int(crossings[0])
        end = sends[i]+round(20e9/30)
        z45 = dict(cross_s=r((sends[i]-start)/1e9), full_interval=end<=sends[-1],
                   elapsed_s=r((min(end,sends[-1])-sends[i])/1e9),
                   travel=travel(issued[i],at(end),cam))
    def j4(x):
        return r(np.rad2deg(x[3]))
    # Use the last selected target in the first block, not an unsent endpoint.
    last = next((i-1 for i in range(1,len(offsets)) if offsets[i]==0),len(offsets)-1)
    first_half = start + 500_000_000
    return dict(initial_j4_deg=j4(initial), first_plan_j4_end_deg=j4(first_plan[-1]),
                first_plan=travel(initial,first_plan[-1],cam),
                first_block_last_selected_offset=offsets[last],
                first_block_last_selected_j4_deg=j4(raw[last]),
                first_block_last_issued_j4_deg=j4(issued[last]),
                first_block_issued=travel(initial,issued[last],cam),
                half_second_j4_deg=j4(at(first_half)) if sends[-1]>=first_half else None,
                half_second=travel(initial,at(first_half),cam) if sends[-1]>=first_half else None,
                field_frames_50_70=interval(50,70), candidate_after_45mm=z45,
                min_nominal_z_mm=r(pose_mm(issued)[:,2].min()))


def simulate(predictor, case, item, cam):
    header,start,old,pairs,pixels,receipt = case
    check(receipt==item["source"], "Historical file or RGB ordering differs")
    check(len(old)==item["recorded"]["steps"], "Recorded count differs")
    first,cost = clock_cost(pairs,old)
    cost_ms = dict(first=round(first/1e6,3),rollout=round(cost[True]/1e6,3),reuse=round(cost[False]/1e6,3))
    check(cost_ms==item["clock_cost_ms"],"Unexpected clock calibration")
    predictor.execution=0
    predictor.reset_history()
    stamps = [x["stamp"] for x in pairs]
    current = stamps[7]
    last_time = start
    previous = pairs[7]["plan"]["previous_sent"].copy()
    initial = np.array(previous[:6])
    last_stamp, last_seq, last_idx = None, (0,0), 6
    goals,raw,sends,ages,chunk_ages,offsets,advances,changes = [],[],[],[],[],[],[],[]
    reasons=Counter()
    trace_hash=sha256()
    source_times=[[row["cameras"][v]["host_monotonic_ns"] for row in pairs] for v in replay.ROLES]
    while last_idx < len(pairs)-1:
        current = max(current, stamps[last_idx+1])
        idx = bisect_right(stamps,current)-1
        visible=[]
        for view,arrivals in zip(replay.ROLES,source_times):
            n=bisect_right(arrivals,current)
            visible.append([x["cameras"][view] for x in pairs[max(0,n-60):n]])
        window=sch.latest_window(visible,last_seq)
        ts=[sch.stamp_of(x) for x in window]
        seq=[sch.seq_of(x) for x in window]
        check(ts==stamps[idx-7:idx+1] and seq==[
            tuple(x["cameras"][v]["sequence"] for v in replay.ROLES)
            for x in pairs[idx-7:idx+1]], "Camera history mismatch")
        query=dict(mode_at_query="execute",execution=start,previous_stamp=last_stamp,
                   previous_sent=previous,q=pairs[idx]["q"],reset_history=False)
        y=predictor.predict_window(pixels[idx-7:idx+1],query,ts,seq)
        plan=predictor.trace
        offset=plan["offset"]
        solve=plan["recomputed"]
        advance=idx-last_idx
        check(solve==(offset==0) and plan["ready"],"Invalid planner state")
        if offsets:
            due=offsets[-1]+advance
            check(offset==(0 if due>=8 else due),"P0 advance mismatch")
        if solve:
            reasons[plan["solve_reason"]]+=1
            np.testing.assert_allclose(plan["anchor"],previous,rtol=1e-6,atol=1e-6)
        if not sends:
            first_plan=predictor.chunk.copy()
        check(plan["chunk_stamp"]==stamps[idx-offset],"P0 source stamp mismatch")
        current += first if not sends else cost[solve]
        dt=(current-last_time)/1e9
        # Same ideal-following assumption as the previous paced audit. Network q stays real.
        goal=bounded_target(y,previous,previous,dt,b3_tracking=True,arm_only=True,gripper_max_width_mm=100.)
        check(max(abs(np.degrees(np.subtract(goal,previous[:6]))))<=24*min(dt,.05)+1e-6,
              "Rate simulation mismatch")
        changes.append(np.abs(np.degrees(np.subtract(goal,y[:6]))))
        previous=goal+[30. if y[6]<50 else 70.]
        goals.append(previous)
        raw.append(y)
        sends.append(current)
        ages.append(current-ts[-1])
        chunk_ages.append(current-plan["chunk_stamp"])
        offsets.append(offset)
        advances.append(advance)
        trace_hash.update(f"{idx-7}:{offset}:{current-start}\n".encode())
        last_idx,last_time,last_stamp,last_seq=idx,current,ts[-1],seq[-1]
    original=item["candidate_open_loop"]
    stats=dict(queries=len(sends),rollouts=offsets.count(0),skipped_query_endpoints=len(old)-len(sends),
               multi_frame_advances=sum(x>1 for x in advances),max_sequence_advance=max(advances),
               frame_age_ms=replay.stats(ages), chunk_age_ms=replay.stats(chunk_ages))
    check(all(v==original[k] for k,v in stats.items()),"P0 fixed-clock reference differs")
    changes=np.asarray(changes)
    widths=np.array(raw)[:,6]
    closed=widths<50
    events=replay.event_summary(widths,sends,start)
    events.update(close_transitions=int((closed & ~np.r_[False,closed[:-1]]).sum()),
                  reopen_transitions=int((~closed & np.r_[False,closed[:-1]]).sum()),
                  last_binary_width_mm=goals[-1][-1])
    return dict(session=item["session"], historical_group=header["policy"]["group"],
                archive=receipt, recorded_queries=len(old), incomplete_archive=len(old)<8,
                clock_cost_ms=cost_ms, schedule_sha256=trace_hash.hexdigest(),
                solves=dict(reasons), repeated_windows_checked=len(sends),
                duration_s=r((sends[-1]-start)/1e9),last_send_minus_archive_end_ms=r((sends[-1]-stamps[-1])/1e6),
                steps_clipped=int((changes.max(axis=1)>.001).sum()),
                clipped_by_axis=(changes>.001).sum(axis=0).tolist(),
                max_arm_correction_deg=r(changes.max()), gripper=events,
                motion=directional_summary(initial,pairs[7:],sends,raw,goals,offsets,first_plan,cam,start),
                **stats)


def main(run,station,group,epoch):
    check(group in ("A","B","C") and 1<=epoch<=50,"Invalid selection")
    out=run/group
    check(not out.is_symlink() and not run.is_relative_to(station),"Output must be outside deployment")
    out.mkdir(exist_ok=True)
    ckpt=out/f"ema_{epoch:03d}.pt"
    if group=="A" and not ckpt.exists():
        ckpt=station.parent.parent/"offline_diagnostics/i1_ode_state_20261207/clean"/ckpt.name
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device=os.environ.get("I1_REPLAY_DEVICE","cuda" if torch.cuda.is_available() else "cpu")
    check(device in ("cuda","cpu"),"Expected cuda or cpu")
    ref=load_p0(run,station)
    cam_file=station/"wrist_camera.json"
    check(replay.digest(cam_file)==WRIST_PIN,"Wrist projection changed")
    cam=json.loads(cam_file.read_bytes())
    meta=run/"cache/metadata.json"
    model=make_policy(load_model(ckpt,meta,device))
    trials=[]
    for item in ref:
        (path,)=(station.parent/"policy_runs").glob(f"20261207_{item['session']}_*I1*.jsonl")
        trial=simulate(model,replay.open_case(path),item,cam)
        trials.append(trial)
    totals={key:sum(x[key] for x in trials) for key in
            ("recorded_queries","queries","rollouts","skipped_query_endpoints","steps_clipped")}
    check(totals["queries"]==542 and totals["rollouts"]==79,"Wrong historical coverage")
    result=dict(group=group,epoch=epoch,device=device,ema_sha256=replay.digest(ckpt),
                preflight_metadata_sha256=replay.digest(meta),p0_source_sha256_normalized=PIN,
                script_sha256=replay.digest(Path(__file__)),wrist_sha256=WRIST_PIN,
                method="Archived eight-pair RGB and measured q. P0 latest synchronized window, real sequence advances. First anchor from execution start, subsequent solves from recursively simulated issued targets. Ideal following for the limiter only. Fixed first age and per-session median solve/reuse service costs.",
                units="Positive left points toward wrist-image left at interval start. Positive down is descending. Approximate FK mm. Gripper crossings use simulated issue time and 50 mm threshold. No plant simulation, no closed-loop success inference.",
                totals=totals,trials=trials)
    blob=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    with TemporaryDirectory(dir=out,prefix=".p0-audit-") as tmp:
        file=Path(tmp)/"result.json"
        file.write_bytes(blob)
        saved=out/f"p0_{epoch:03d}_{sha256(blob).hexdigest()[:12]}.json"
        if not saved.exists():
            os.link(file,saved)
        check(saved.read_bytes()==blob,"Archived result differs")
        current=out/"p0.json"
        if current.exists() and current.read_bytes()!=blob:
            old=current.read_bytes()
            prev=out/f"p0_previous_{sha256(old).hexdigest()[:12]}.json"
            if not prev.exists():
                os.link(current,prev)
            check(prev.read_bytes()==old,"Previous result archive differs")
        file.replace(current)
    print(json.dumps(dict(group=group,epoch=epoch,totals=totals,
                          last_session=trials[-1]["session"],gripper=trials[-1]["gripper"],
                          motion=trials[-1]["motion"],sha256=sha256(blob).hexdigest()),allow_nan=False))


if __name__=="__main__":
    sys.dont_write_bytecode=True
    main(Path(sys.argv[1]).resolve(strict=True),Path(sys.argv[2]).resolve(strict=True),sys.argv[3],int(sys.argv[4]))
