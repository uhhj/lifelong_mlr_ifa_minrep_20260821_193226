"""Verify the B1 observation pose, current wrist evidence and the stop order."""

import base64
from collections import Counter
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def read(file):
    return json.loads(file.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unpack(record):
    payload = gzip.decompress(base64.b64decode(record["gzip_base64"], validate=True))
    assert sha(payload) == record["sha256"] and len(payload) == record["bytes"]
    return [json.loads(line) for line in payload.splitlines()]


def audit(root):
    envelope = read(root/"b1_wrist_reference_latest_field_private.json")
    cap = envelope["capture"]
    expect = read(Path(__file__).parents[1]/"piper_b1_wrist_reference_route_20261201/evidence.json")
    installed = expect["deployment"]["installed"]
    assert cap["predate"] and all(envelope["installed"][k] == v for k,v in installed.items())
    main, frames, trace = [unpack(cap["sources"][key]) for key in ("main","inputs","trace")]
    assert main[0]["b1_coupled_approach"]["motion"] == "wrist-reference-v1"
    commands = [row for row in main if "sent" in row]
    inputs = [r for r in frames if r["mode_at_query"] == "execute"]
    assert len(commands)==len(inputs)==189
    for action, frame in zip(commands,inputs):
        assert all(action[k]==frame[k] for k in ("stamp","q","p","images","feedback_ns"))
        assert action["sent"][:6]==action["p"][:6]
    receipts = [row for row in trace if row["event"]=="arm_target_sent"]
    assert [(r["prediction_ns"],r["can_id"]) for r in receipts] == [(cmd["stamp"], cid) for cmd in commands for cid in cmd["sent_ids"]]
    [start] = [row["mono_ns"] for row in main if row["event"]=="gripper_stable"]
    [stop] = [row for row in trace if row["event"]=="stop_requested"]
    clock = main[0]["wall_ns"] - main[0]["mono_ns"]

    def time(stamp):
        return datetime.fromtimestamp((stamp+clock)/1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")

    usb = [r for r in trace if r["event"] == "pika_usb_read"]
    assert trace[-1]["complete"] and trace[-1]["recorded_reads"]==len(usb) and not trace[-1]["dropped_reads"]
    anomalous = [(f["width_mm"],(f["rx_ns"]-stop["mono_ns"])/1e6) for r in usb for f in r["frames"]
                 if f["width_mm"] is not None and f["width_mm"]<=0]
    baseline = [(f["width_mm"],f["rx_ns"]) for r in usb for f in r["frames"]
                if f["width_mm"] is not None and f["rx_ns"]<stop["mono_ns"]]
    assert all(x>0 for x,_ in baseline) and len(anomalous)==1 and anomalous[0][0]==0 and anomalous[0][1]>0
    assert not any(r["event"].startswith("pika_review") or r["event"]=="pika_target_write_start" for r in trace)

    plans = [r["grasp_alignment"]["coupled_approach"] for r in commands]
    phases = Counter(r["phase"] for r in plans)
    first = next(r for r,p in zip(commands,plans) if p["phase"]=="wrist_reference")
    held = [r for r,p in zip(commands,plans) if p["phase"]=="hold_reference_wrist"]
    assert len(held)==25 and all(r["sent"]==held[0]["sent"] for r in held)
    assert not any(r["relative_height_mm"] is not None or r["geometric_ready"] for r in plans)
    assert not any(r["close_intent"] or r["pika_target_mm"] is not None for r in commands)
    assert not any(row["event"]=="b1_wrist_handoff_deadline" for row in main) and stop["arm_ack"]

    kinematics = root/"repeat_alignment_review/fit_gripper.py"
    [identity] = [v for k,v in main[0]["policy"]["alignment"]["files"].items() if k.endswith("/fit_gripper.py")]
    assert sha(kinematics.read_bytes())==identity
    spec=importlib.util.spec_from_file_location("observed_kinematics",kinematics)
    fk=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fk)
    origin = fk.flange(np.degrees(commands[0]["q"][:6]))
    tool = origin[:3,:3].T@(np.asarray(commands[0]["tip_xyz_mm"])-origin[:3,3])
    terminal = held[-1]
    commanded = fk.flange(np.degrees(terminal["sent"][:6]))
    observed = fk.flange(np.degrees(terminal["measured_at_send"][:6]))
    achieved = observed[:3,3]+observed[:3,:3]@tool
    destination = commanded[:3,3]+commanded[:3,:3]@tool
    config = root/"b1_wrist_reference_candidate_1201/b1_wrist_reference.json"
    assert sha(config.read_bytes()) == installed[config.name]
    references = read(config)["references"]
    reference = min(references, key=lambda r:np.linalg.norm(fk.flange(np.degrees(r["q"]))[:3,:3]-commanded[:3,:3]))
    angle_error = float(np.linalg.norm(fk.flange(np.degrees(reference["q"]))[:3,:3]-commanded[:3,:3]))
    assert angle_error < 1e-6 and abs(reference["xyz"][2]-destination[2])<1e-6
    q_bundle=read(root/"b1_wrist_reference_inputs_private.json")
    payload=gzip.decompress(base64.b64decode(q_bundle["gzip_base64"],validate=True))
    assert sha(payload)==expect["replay"]["source_feedback_sha256"]
    joints = json.loads(payload)["calibration_feedback"]
    [(episode, stamp)] = [(key,int(when)) for key,row in joints.items() for when,q in row["q"].items() if q==reference["q"]]
    features_path=root/"b1_shared_height_features_private.json"
    features=read(features_path)["calibration"]
    [wrist_example]=[row for group in features.values() if episode in group for row in group[episode]["rows"] if row["stamp"]==stamp]
    assert wrist_example["source"]=="direct" and wrist_example["pixels"] is not None
    raw = read(root/"b1_wrist_reference_latest_cue_private.json")[cap["run"]]
    assert raw["main_sha256"]==cap["sources"]["main"]["sha256"]
    cues, agreeing, streak, first_agreement = [], [], 0, None
    last = None
    for row in raw["frames"]:
        if row.get("cue"):
            cues.append(row)
        if row.get("vector") is not None and row.get("cue")=="bottom":
            projection=float((np.asarray(row["block"])-row["xyz"][:2])@row["vector"])
        else:
            projection=None
        if projection is not None and projection>=2.0:
            agreeing.append(projection)
            streak=streak+1 if last is not None and 0<row["stamp"]-last<=50_000_000 else 1
            last=row["stamp"]
            if streak>=3 and first_agreement is None:
                first_agreement=row["t"]
        else:
            streak,last=0,None
    assert first_agreement is not None and len(cues)==39 and all(r.get("cue")=="bottom" for r in cues)
    assert not any(r.get("stock") or r.get("face") or r.get("wrist_ok") for r in raw["frames"])
    return dict(run=cap["run"], release=main[0]["b1_coupled_approach"]["motion"], motion_started=time(start),
                stop_at=time(stop["mono_ns"]), stop_after_s=(stop["mono_ns"]-start)/1e9, stop_detail=stop["detail"],
                phases=phases, field_frames=len(commands), sdk_sent_receipts=len(receipts),
                reference_start_s=(first["stamp"]-start)/1e9, reference_hold_s=(held[0]["stamp"]-start)/1e9,
                terminal_target_feedback_gap_mm=float(np.linalg.norm(destination-achieved)),
                reference_world_z_mm=float(destination[2]),
                reference_qualified_box_top_px=wrist_example["pixels"][1], original_reference_pose_matched=True,
                archived_wrist_results=dict(raw["counts"]), direct_reproduced=0,
                one_sided_bottom_cues=len(cues), bottom_cues_agreeing_with_overhead_at_least_2mm=len(agreeing),
                first_three_contiguous_agreements_s=first_agreement,
                no_descent_or_close=True, followup_window_granted=False,
                pika=dict(reads=len(usb), max_accepted_width_mm=max(v for v,_ in baseline), min_accepted_width_mm=min(v for v,_ in baseline),
                          after_stop_zero_ms=anomalous[0][1]),
                archive_hashes={k:v["sha256"] for k,v in cap["sources"].items()},
                reviewed_image_hashes={view["index"]:view["image_sha256"] for view in cap["views"]}, hardware_started=False)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,indent=2,allow_nan=False))
