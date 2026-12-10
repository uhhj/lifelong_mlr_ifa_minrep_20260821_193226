"""Audit the five B3 USB field runs. Counterfactual jaw feedback is used only in offline inference."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded(value):
    return np.asarray(value).round(3).tolist()


def extent(values):
    return rounded([min(values),max(values)])


def audit(project):
    tools = project / "agilex_data_tools"
    station = tools / "piper_test_console_pika_b1_full_v1"
    train = project / "offline_diagnostics/b3_drawer_state4_20261209"
    sys.path.insert(0, str(station))
    from catalog import catalog
    from b3_drawer_policy import load, local_actions
    from i1_eef_ik import fk, solve

    profile=catalog()["B3-Drawer-C10-20261210"]
    model=load(profile,torch.device("cuda"),tools)[0]
    home=np.array([-18.680,60.391,-41.037,37.631,70.,-36.318])
    audit_rows={a["episode"]:a for a in json.loads((train/"audit/episode_audit.json").read_bytes())}
    train_ids=json.loads((train/"cache/selection.json").read_bytes())["splits"]["train"]
    closes=[]
    for ep in train_ids:
        name=ep["id"]
        raw=rows(tools/"recordings"/name/"alignment.jsonl")
        a=audit_rows[name]
        first=a["training_rows_inclusive"][0]
        close=a["visual_phase_rows"]["closing"]
        closes.append((raw[close]["sample_monotonic_ns"]-raw[first]["sample_monotonic_ns"])/1e9)
        if name=="20261209_203552_2572636":
            contact=fk(raw[close]["feedback"]["joints_rad"])[0]
    summary={"selected_sha256":profile["sha256"],"training_time_to_visual_close_p10_median_p90_s":rounded(np.percentile(closes,[10,50,90])),"runs":[]}
    for session in ("145609","145756","150037","150120","150224"):
        path,=(tools/"policy_runs").glob(f"20261210_{session}_*B3*.jsonl")
        events=rows(path)
        header=events[0]
        assert header["policy"]["sha256"]==profile["sha256"] and header["gripper_transport"]["opcode"]=="0x17"
        end=events[-1]
        assert end["event"]=="end"
        start=next(r for r in events if r["event"]=="start")
        t0=start["mono_ns"]
        wall=header["wall_ns"]+t0-header["mono_ns"]
        sent=[r for r in events if r.get("sent") and r.get("mode")=="execute"]
        directory=path.with_suffix("")
        input_path=directory/"inputs.jsonl"
        by_stamp={r["stamp"]:r for r in rows(input_path) if r["mode_at_query"]=="execute"}
        use=[by_stamp[r["stamp"]] for r in sent]
        q=np.array([r["measured_at_send"] for r in sent])
        pos=fk(q[:,:6])[0]
        errors=np.linalg.norm(pos-contact,axis=1)
        nearest=int(np.argmin(errors))
        raw=np.array([r["p"][-1] for r in sent])
        writes=[{"time_s":rounded((r["pika_17_dispatch"]["usb_written_ns"]-t0)/1e9),
                 "target_mm":r["pika_17_dispatch"]["sent_mm"]} for r in sent if r["pika_write_sent"]]
        now=[r["mono_ns"] for r in sent]
        targets=np.array([r["pika_target_mm"] for r in sent])
        assert np.array_equal(targets,np.where(raw<50,30,70)) and all(r["sent_ids"]==[341,342,343] for r in sent)
        plans={}
        gap_count=0
        for r in use:
            if not r["plan"]["recomputed"]:continue
            images=[]
            window=r["window"]
            for prev,cur in zip(window,window[1:]):
                gap_count+=int(cur["stamp"]-prev["stamp"]>50_000_000 or any(cur["cameras"][v]["sequence"]-prev["cameras"][v]["sequence"]!=1 for v in ("external","wrist")))
            assert len(window)==8
            for w in window:
                im=cv2.cvtColor(cv2.imread(str(directory/w["images"]["model"])),cv2.COLOR_BGR2RGB)
                assert im.shape==(144,384,3)
                images.append(np.stack(np.split(im,2,axis=1)))
            x=np.stack(images).transpose(0,1,4,2,3)[None].copy()
            state=np.array(r["q"],dtype=np.float32)
            out={}
            for key,jaw in [("original",state[-1]),("30",30.),("50",50.),("70",70.)]:
                alt=state.copy()
                alt[-1]=jaw
                y=local_actions(model,x,alt[None],use_state=True)[0]
                out[key]=y[:,6].copy()
                if key=="original":out["joints"]=solve(state[:6].astype(float),y[:,:6])
            plans[r["stamp"]]=out
        def replay(key):
            return np.array([plans[r["plan"]["chunk_stamp"]][key][r["plan"]["offset"]] for r in use])
        replay_error=abs(replay("original")-raw)
        joint_error=np.rad2deg(abs(replay("joints")-np.array([r["p"][:6] for r in sent])))
        assert replay_error.max()<0.001 and joint_error.max()<0.001
        low,mid,high=replay("30"),replay("50"),replay("70")
        elapsed=(np.array(now)-t0)/1e9
        reached=np.abs(q[:,-1]-targets)<=1
        stable=next((i for i in range(len(reached)-2) if all(reached[i:i+3])),None)
        image_age=(np.diff([r["stamp"] for r in sent])/1e6)
        jaw_ages=np.array([(r["mono_ns"]-r["gripper_at_image"]["stamp_ns"])/1e6 for r in sent])
        summary["runs"].append({
          "session":path.stem,"start_cn":datetime.fromtimestamp(wall/1e9,ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S"),
          "elapsed_s":rounded((end["mono_ns"]-t0)/1e9),"sent_frames":len(sent),"blocks":len(plans),
          "initial_jaw_mm":rounded(start["initial"][-1]),"initial_max_joint_error_deg":rounded(max(abs(np.rad2deg(start["initial"][:6])-home))),
          "goal_pred_range_mm":extent(raw),"first_pred_mm":rounded(raw[0]),"measured_jaw_range_mm":extent(q[:,-1]),
          "last_jaw_mm":rounded(q[-1,-1]),"predictions_below_50":int((raw<50).sum()),"usb_writes":writes,
          "first_3_frames_within_1mm_s":rounded(elapsed[stable]) if stable is not None else None,
          "max_abs_post1s_jaw_target_delta_mm":rounded(max(abs(q[elapsed>=1,-1]-targets[elapsed>=1]))),
          "min_nominal_distance_to_demo_contact_mm":rounded(errors[nearest]),"nearest_time_s":rounded(elapsed[nearest]),
          "distance_at_first_write_mm":rounded(errors[0]),"final_distance_mm":rounded(errors[-1]),
          "max_commanded_joint_gap_deg":rounded(np.max(abs(np.rad2deg(np.array([r["sent"][:6] for r in sent])-q[:,:6])))),
          "noncontinuous_within_used_blocks":gap_count,"gaps_between_sends_over50ms":int((image_age>50).sum()),
          "max_between_send_images_ms":rounded(max(image_age)),"gripper_feedback_age_p95_ms":rounded(np.percentile(jaw_ages,95)),
          "ended":end["detail"],"counterfactual":{"at30_pred_range":extent(low),"at70_pred_range":extent(high),
          "at30_predict_closed":int((low<50).sum()),"at50_predict_closed":int((mid<50).sum()),
          "at70_predict_closed":int((high<50).sum()),"flipped_30_to_70":int(((low<50)&(high>=50)).sum()),
          "median_change_mm":rounded(np.median(high-low)),"source_replay_error_mm_deg":rounded([max(replay_error),joint_error.max()])},
          "source_sha256":{"events":digest(path),"inputs":digest(input_path)}})
    return summary


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False))
