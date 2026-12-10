"""Align B3 execute events with measured pose, USB commands, camera windows and successful demonstrations."""
import collections
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

STAMPS = ("151807", "152032", "152202", "161851", "162003", "162238")

def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]

def stats(value):
    return np.asarray(value).round(3).tolist()

def audit(project):
    tools = project / "agilex_data_tools"
    sys.path.insert(0, str(tools / "piper_test_console_pika_b1_full_v1"))
    from i1_eef_ik import fk
    data = project / "offline_diagnostics/b3_drawer_state4_20261209"
    cache = data / "cache"
    meta = json.loads((cache / "metadata.json").read_bytes())
    phases = {e["episode"]: e["visual_phase_rows"] for e in json.loads((data / "audit/episode_audit.json").read_bytes())}
    saved = {k: np.load(cache / (k+".npy"), mmap_mode="r") for k in ("state","stamps_ns")}
    demos = []
    reference = "20261209_203552_2572636"
    for ep in meta["episodes"]:
        if ep["split"] != "train": continue
        name = ep["episode_id"]
        first = ep["start"]
        close = first + phases[name]["closing"] - ep["source_rows_inclusive"][0]
        q = saved["state"][[first,close],:6].astype(float)
        xyz, rot = fk(q)
        demos.append((name,q[0],xyz[1],rot[1],(saved["stamps_ns"][close]-saved["stamps_ns"][first])*1e-9))
    assert len(demos) == 50
    ref = next(d for d in demos if d[0] == reference)
    result = {"reference": reference,"training_close_s_p10_median_p90":stats(np.percentile([d[-1] for d in demos],[10,50,90])),"runs":[]}
    for stamp in STAMPS:
        path, = (tools / "policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        events = rows(path)
        head,end = events[0],events[-1]
        start = next(e for e in events if e["event"]=="start")
        t0 = start["mono_ns"]
        seq = [e for e in events if e.get("sent") and e.get("mode")=="execute"]
        inputs = path.with_suffix("")/"inputs.jsonl"
        queries = {e["stamp"]: e for e in rows(inputs) if e.get("mode_at_query")=="execute"}
        pred = np.array([e["p"][-1] for e in seq])
        actual = np.array([e["measured_at_send"] for e in seq])
        elapsed = np.array([(e["mono_ns"]-t0)*1e-9 for e in seq])
        targ = np.array([e["pika_target_mm"] for e in seq])
        assert np.array_equal(targ,np.where(pred<50,head["gripper_control"]["close_mm"],70))
        assert all(e["sent_ids"]==[0x155,0x156,0x157] for e in seq)
        xyz,rot = fk(actual[:,:6])
        dist = np.linalg.norm(xyz-ref[2],axis=1)
        nearest = int(np.argmin(dist))
        model_sha=head["policy"]["sha256"]
        targetpos=fk(np.array([e["sent"][:6] for e in seq]))[0]
        rawpos=fk(np.array([e["p"][:6] for e in seq]))[0]
        goal_err=np.linalg.norm(targetpos-ref[2],axis=1)
        # Nearest predicted vs nearest actually commanded/measured, on the same reference.
        geom=dict(model_nearest=float(np.linalg.norm(rawpos-ref[2],axis=1).min()),
                  dispatch_nearest=float(goal_err.min()),at_nearest_pred_xyz_minus_ref=stats(rawpos[nearest]-ref[2]),
                  tracking_delta_at_nearest=stats(targetpos[nearest]-xyz[nearest]),
                  max_goal_limit_mm=float(np.linalg.norm(rawpos-targetpos,axis=1).max()))
        clip=np.linalg.norm(rawpos-targetpos,axis=1)
        geom["max_prediction_to_dispatch_before_nearest_mm"]=stats(clip[:nearest+1].max())
        geom["prediction_to_dispatch_at_nearest_mm"]=stats(clip[nearest])
        geom["end_minus_nearest_xyz_mm"]=stats(xyz[-1]-xyz[nearest])
        # Reclassify the recorded raw predictions for both settings on the same inputs.
        old_target=np.where(pred<50,30.,70.)
        new_target=np.where(pred<50,15.,70.)
        geom["frames_with_different_jaw_targets_15_vs_30"]=int(sum(old_target!=new_target))
        first_below=np.flatnonzero(pred<50)
        first_close_s=float(elapsed[first_below[0]]) if len(first_below) else None
        nearest_demos = sorted(demos,key=lambda d: np.linalg.norm(d[1]-actual[0,:6]))[:12]
        near12 = np.linalg.norm(xyz[:,None]-np.stack([d[2] for d in nearest_demos]),axis=-1)
        relative = rot @ ref[3].T
        rotation_deg = np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)))
        def point(i):
            return dict(t_s=stats(elapsed[i]),distance_ref_mm=stats(dist[i]),xyz_minus_reference_mm=stats(xyz[i]-ref[2]),
                        angle_to_ref_deg=stats(rotation_deg[i]),measured_mm=stats(actual[i,-1]),pred_mm=stats(pred[i]),target_mm=int(targ[i]))
        writes = []
        gaps = 0
        skew = []
        valid_blocks = 0
        for i,e in enumerate(seq):
            if e["pika_write_sent"]:
                assert e["pika_17_dispatch"]["sent_mm"]==targ[i]
                writes.append(dict(**point(i),usb_s=stats((e["pika_17_dispatch"]["usb_written_ns"]-t0)*1e-9)))
            query=queries[e["stamp"]]
            if query["plan"]["recomputed"]:
                w=query["window"]
                assert len(w)==8 and w[-1]["stamp"]==e["stamp"]
                valid_blocks+=1
                for a,b in zip(w,w[1:]):
                    gaps += int(b["stamp"]-a["stamp"]>50_000_000 or any(b["cameras"][v]["sequence"]-a["cameras"][v]["sequence"]!=1 for v in ("external","wrist")))
                skew.extend(abs(f["cameras"]["external"]["host_monotonic_ns"]-f["cameras"]["wrist"]["host_monotonic_ns"])*1e-6 for f in w)
        span=(np.diff([e["stamp"] for e in seq])*1e-6)
        result["runs"].append(dict(stamp=stamp,version=head["policy"]["version"],
            start=datetime.fromtimestamp((head["wall_ns"]+t0-head["mono_ns"])*1e-9,ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S"),
            end=end["detail"],duration_s=stats((end["mono_ns"]-t0)*1e-9),actions=len(seq),
            init_width=stats(start["initial"][-1]),start_max_joint_offset_deg=stats(np.max(abs(np.rad2deg(start["initial"][:6]-ref[1])))),
            pred_extent=stats([min(pred),max(pred)]),measured_extent=stats([min(actual[:,-1]),max(actual[:,-1])]),last=point(-1),closest_ref=point(nearest),
            first=point(0),writes=writes,sha=model_sha,close_mm=head["gripper_control"]["close_mm"],first_close_s=first_close_s,geometry=geom,closest_to_each_of_12_demo_closes_mm_percentiles=stats(np.percentile(near12.min(axis=0),[0,50,100])),
            commanded_measured_worst_joint_error_deg=stats(np.max(abs(np.rad2deg(np.array([e["sent"][:6] for e in seq])-actual[:,:6])))),
            n_blocks=valid_blocks,used_window_bad_intervals=gaps,max_camera_skew_ms=stats(max(skew)),over_50ms_send_image_intervals=int(sum(span>50)),max_send_image_interval_ms=stats(max(span)),
            seconds_first_measured_below_40=next((stats(t) for t,v in zip(elapsed,actual[:,-1]) if v<40),None),
            timeseries=[point(int(np.argmin(abs(elapsed-t)))) for t in (1.5,2.4,3.2,4.2,5.,5.5,7.) if t<elapsed[-1]],
            log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),inputs_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest()))
    return result

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False))
