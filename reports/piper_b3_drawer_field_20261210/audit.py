"""Read B3 executions and compare gripper closure with the frozen Train50 split."""
import struct
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rr(values):
    return np.asarray(values).round(3).tolist()


def extent(values):
    return rr([np.min(values), np.max(values)])


def audit(project):
    data = project / "agilex_data_tools"
    sys.path.insert(0, str(data / "piper_test_console_pika_b1_full_v1"))
    from i1_eef_ik import fk

    work = project / "offline_diagnostics/b3_drawer_state4_20261209"
    approved = json.loads((work / "cache/selection.json").read_bytes())["splits"]["train"]
    phases = {e["episode"]: e for e in json.loads((work / "audit/episode_audit.json").read_bytes())}
    demo = []
    home_id = "20261209_203552_2572636"
    demo_commands = []
    matched_effort_mode = 0
    verified_gripper_frames = 0
    for item in approved:
        episode = item["id"]
        path = data / "recordings" / episode / "alignment.jsonl"
        assert digest(path) == phases[episode]["source_hashes"]["alignment_sha256"]
        raw = rows(path)
        phase = phases[episode]["visual_phase_rows"]
        close, release = phase["closing"], phase["release"]
        start, stop = phases[episode]["training_rows_inclusive"]
        # The signed difference measures a closing command leading measured aperture.
        # Compare the previous recorded command to current feedback, in the same direction as the guard.
        valid = [i for i in range(max(close - 12, start + 1), min(close + 24, release, stop + 1))
                 if raw[i-1]["target"] and raw[i-1]["target"]["gripper_mm"] >= 0]
        lag = [raw[i]["feedback"]["gripper_mm"] - raw[i-1]["target"]["gripper_mm"] for i in valid]
        grab = [r["feedback"]["gripper_mm"] for r in raw[close:release]]
        for r in raw[close:release]:
            target = r.get("target")
            if target:
                width, effort, mode, zero = struct.unpack(">iHBB", bytes.fromhex(target["frame_hex"][3]))
                assert abs(width / 1000 - target["gripper_mm"]) < 0.001
                verified_gripper_frames += 1
                matched_effort_mode += (effort, mode, zero) == (1000, 1, 0)
        demo.append((max(lag), min(grab)))
        demo_commands.extend(np.degrees(r["target"]["joints_rad"][4]) for r in raw[start:stop+1] if r["target"])
        if episode == home_id:
            home = np.radians(np.array([-18.680, 60.391, -41.037, 37.631, 70, -36.318]))
            contact = fk(raw[close]["feedback"]["joints_rad"])[0]
            reference = {"episode": episode, "closing_time_s": round((raw[close]["sample_monotonic_ns"]-raw[start]["sample_monotonic_ns"])/1e9,3),
                         "close_feedback_mm":raw[close]["feedback"]["gripper_mm"],
                         "close_command_mm":raw[close]["target"]["gripper_mm"],
                         "lowest_feedback_during_grip_mm":min(grab),
                         "max_closing_lag_mm":max(lag)}
    demos = np.array(demo)
    result = {"comparison": {"training_n": len(demo), "reference": reference,
              "closing_windows_with_lag_above_12_mm": int((demos[:,0]>12).sum()),
              "max_lag_p10_median_p90_mm":rr(np.percentile(demos[:,0],[10,50,90])),
              "min_grasp_width_p10_median_p90_mm":rr(np.percentile(demos[:,1],[10,50,90])),
              "matched_effort_enable_zero_fields": matched_effort_mode,
              "training_grip_frames_checked": verified_gripper_frames,
              "max_demo_j5_command_deg":round(float(np.max(demo_commands)),3)}, "trials":[]}
    for path in sorted((data/"policy_runs").glob("20261210_14*B3*.jsonl")):
        if path.stem[9:15] not in {"142853","143122","143210","143319","143524"}:
            continue
        events = rows(path)
        event = {r["event"]:r for r in events if r["event"]!="prediction"}
        if "start" not in event:
            continue
        initial = event["start"]["initial"]
        start = event["start"]["mono_ns"]
        end = event["end"]
        wall = event["preview"]["wall_ns"] + start - event["preview"]["mono_ns"]
        samples = [r for r in events if r.get("mode")=="execute" and r.get("sent")]
        input_path = path.with_suffix("")/"inputs.jsonl"
        inputs = [r for r in rows(input_path) if r.get("mode_at_query")=="execute"]
        q = np.array([r["measured_at_send"] for r in samples])
        sent = np.array([r["sent"] for r in samples])
        pred = np.array([r["p"] for r in samples])
        stamps = np.array([r["stamp"] for r in samples])
        nominal_tip = fk(q[:,:6])[0]
        delta = nominal_tip - contact
        summaries = []
        for offset in [0,1,2,2.4,3,3.5,4,5,6]:
            if offset>(stamps[-1]-start)/1e9:continue
            j=int(np.argmin(np.abs((stamps-start)/1e9-offset)))
            summaries.append({"s":offset,"distance_to_demo_close_mm":round(float(np.linalg.norm(delta[j])),1),
                              "aperture_prediction_sent_measured_mm":rr([pred[j,-1],sent[j,-1],q[j,-1]])})
        fault=event.get("target_guard_fault",{})
        timings = [((w["stamp"]-v["stamp"])/1e6,
                     max(w["cameras"][k]["sequence"]-v["cameras"][k]["sequence"] for k in ("external","wrist")))
                     for v,w in zip(inputs,inputs[1:])]
        gaps=sum(ms>50 or n>1 for ms,n in timings)
        noncontinuous=sum(any(w["stamp"]-v["stamp"]>50_000_000 or any(w["cameras"][k]["sequence"]-v["cameras"][k]["sequence"]!=1 for k in ("wrist","external")) for v,w in zip(r["window"],r["window"][1:])) or len(r["window"])!=8 for r in inputs)
        result["trials"].append({
          "session":path.stem,"start_local":datetime.fromtimestamp(wall/1e9,ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S.%f")[:12],
          "duration_s":round((end["mono_ns"]-start)/1e9,3),"sent":len(samples),"input_count":len(inputs),
          "sends_with_gripper_id":sum(0x159 in r["sent_ids"] for r in samples),
          "enabled_gripper_feedback_rows":sum(r.get("gripper_at_image",{}).get("status")==64 for r in samples),
          "first_predicted_below_35mm_s":next((round((r["mono_ns"]-start)/1e9,3) for r in samples if r["p"][-1]<35),None),
          "max_replan_reopening_after_first_sub35_mm":max([round(pred[i,-1]-pred[i-1,-1],2) for i in range(1,len(samples)) if samples[i]["i1_plan"]["recomputed"] and pred[:i,-1].min()<35]+[0]),
          "input_gaps":gaps,"noncontinuous_input_windows":noncontinuous,
          "max_adjacent_input_ms":round(max(ms for ms,n in timings),2),
          "max_start_joint_error_vs_home_deg":round(float(np.max(np.abs(np.rad2deg(initial[:6]-home)))),3),
          "jaw_start_mm":initial[-1],"jaw_pred_range_mm":extent(pred[:,-1]),"jaw_sent_range_mm":extent(sent[:,-1]),
          "jaw_measured_range_mm":extent(q[:,-1]),"joint5_sent_deg":extent(np.rad2deg(sent[:,4])),
          "joint5_feedback_deg":extent(np.rad2deg(q[:,4])),"last_sent_jaw_mm":round(sent[-1,-1],3),
          "last_observed_jaw_mm":round(q[-1,-1],2),"end":end["detail"],"guard_axes":fault.get("axes",[]),
          "last_fk_distance_to_demo_close_mm":round(float(np.linalg.norm(delta[-1])),1),
          "min_fk_distance_to_demo_close_mm":round(float(np.min(np.linalg.norm(delta,axis=1))),1),
          "snapshot":summaries,"sha256":{"events":digest(path),"inputs":digest(input_path)}})
    assert len(result["trials"]) == 5 and len(demo) == 50
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,indent=2))
