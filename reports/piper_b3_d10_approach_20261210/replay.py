"""Compare D10 and C10 action blocks on the same archived images and feedback."""
import collections
import json
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def rounded(x):
    return np.asarray(x).round(3).tolist()


def analyze(project):
    tools = project / "agilex_data_tools"
    station = tools / "piper_test_console_pika_b1_full_v1"
    run = project / "offline_diagnostics/b3_drawer_state4_20261209"
    sys.path.insert(0, str(station))
    from b3_drawer_policy import load, local_actions
    from i1_eef_ik import fk, solve
    from catalog import catalog

    profiles = catalog()
    models = {g:load(profiles[f"B3-Drawer-{g}10-20261210"],torch.device("cuda"),tools)[0]
              for g in ("D","C")}
    selection = json.loads((run/"cache/selection.json").read_bytes())["splits"]["train"]
    audit = {e["episode"]:e for e in json.loads((run/"audit/episode_audit.json").read_bytes())}
    demo_id = "20261209_203552_2572636"
    other_contacts = []
    for ep in selection:
        index = audit[ep["id"]]["visual_phase_rows"]["closing"]
        frame = records(tools/"recordings"/ep["id"]/"alignment.jsonl")[index]
        xyz = fk(frame["feedback"]["joints_rad"])[0]
        other_contacts.append(xyz)
        if ep["id"] == demo_id:
            ref = xyz
    center = np.median(other_contacts,axis=0)
    o = {"reference_episode":demo_id,"reference_vs_training_median_mm":rounded(np.linalg.norm(ref-center)),
         "checkpoints":{g:profiles[f"B3-Drawer-{g}10-20261210"]["sha256"] for g in models},"runs":{}}
    for stamp in ("142853","143122","143210","143319","143524"):
        path, = (tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        directory = path.with_suffix("")
        events = records(path)
        start = next(r["mono_ns"] for r in events if r["event"]=="start")
        key = events[0]["policy"]["group"]
        sent = [r for r in events if r.get("sent") and r.get("mode")=="execute"]
        inputs = [r for r in records(directory/"inputs.jsonl") if r["mode_at_query"]=="execute"]
        blocks = [r for r in inputs if r["plan"]["recomputed"]]
        times = np.array([(r["mono_ns"]-start)/1e9 for r in sent])
        actual_tip = fk(np.array([r["measured_at_send"][:6] for r in sent]))[0]
        actual_error = np.linalg.norm(actual_tip-ref,axis=1)
        j5 = np.degrees([r["sent"][4] for r in sent])
        first_above = np.flatnonzero(j5>70.5)
        near = int(np.argmin(actual_error))
        per = {"reference_nearest_mm":rounded(actual_error[near]),"nearest_s":rounded(times[near]),
               "last_s":rounded(times[-1]),"last_distance_mm":rounded(actual_error[-1]),
               "end_minus_reference_xyz_mm":rounded(actual_tip[-1]-ref),"first_sent_J5_above_70p5_s":rounded(times[first_above[0]]) if first_above.size else None,
               "J5_peak_deg":rounded(np.max(j5)),"blocks":[],"kind":key,
               "log_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        matches = []
        image_digest=hashlib.sha256()
        q0 = np.array(inputs[0]["q"],dtype=np.float32)
        for r in blocks:
            pixels=[]
            for w in r["window"]:
                bgr=cv2.imread(str(directory/w["images"]["model"]))
                assert bgr.shape==(144,384,3)
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                pixels.append(np.stack(np.split(rgb,2,axis=1)))
            x=np.stack(pixels).transpose(0,1,4,2,3)[None].copy()
            image_digest.update(x.tobytes())
            q=np.array(r["q"],dtype=np.float32)
            origin=fk(q[:6])[0]
            row={"s":round((r["stamp"]-start)/1e9,3),"start_reference_mm":rounded(np.linalg.norm(origin-ref))}
            for name,group,state in [("D","D",q),("C","C",q),("C_fixed_start_state","C",q0)]:
                y=local_actions(models[group],x,state[None],use_state=group=="C")[0]
                joints=solve(q[:6].astype(float),y[:,:6])
                xyz=fk(joints)[0]
                row[name]={"reference_gain_mm":rounded(np.linalg.norm(origin-ref)-np.linalg.norm(xyz[-1]-ref)),
                           "median_contact_gain_mm":rounded(np.linalg.norm(origin-center)-np.linalg.norm(xyz[-1]-center)),
                           "endpoint_move_mm":rounded(xyz[-1]-origin),"endpoint_j5_deg":rounded(np.rad2deg(joints[-1,4]))}
                if name==key:
                    for u in inputs:
                        if u["plan"]["chunk_stamp"]!=r["stamp"]:continue
                        a=u["plan"]["offset"]
                        matches.append([np.max(np.abs(np.rad2deg(joints[a]-u["p"][:6]))),abs(y[a,6]-u["p"][6])])
            per["blocks"].append(row)
        per["input_sha256"]=image_digest.hexdigest()
        per["source_replay_max_errors_degrees_mm"]=rounded(np.max(matches,axis=0))
        per["source_replay_frames"]=len(matches)
        o["runs"][stamp]=per
    return o


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),ensure_ascii=False))
