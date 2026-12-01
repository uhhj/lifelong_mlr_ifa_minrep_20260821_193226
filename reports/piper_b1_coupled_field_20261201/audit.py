"""Read the ended B1 coupled trial and align targets, feedback and capture history."""

import base64
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(record):
    data = base64.b64decode(record["base64"], validate=True)
    assert data.endswith(b"\n") and len(data) == record["bytes"] and sha(data) == record["sha256"]
    return [json.loads(line) for line in data.splitlines()]


def ms(delta):
    return round(delta / 1e6, 6)


def audit(bundle, stills, kinematics, table, released, prior):
    cap = bundle["capture"]
    allowed = released["unchanged"] | released["candidate"]
    assert cap["all_sources_predate_run"] and all(allowed[name] == hash_ for name, hash_ in cap["source_hashes"].items())
    assert cap["main"]["sha256"] == stills["main_sha256"] and cap["inputs"]["sha256"] == stills["inputs_sha256"]
    main, inputs, trace = [unpack(cap[k]) for k in ("main", "inputs", "trace")]
    header = main[0]
    assert header["b1_coupled_approach"] == dict(confirm_frames=3, calibration_sha256=allowed["b1_coupled_calibration.json"])
    selection = [r for r in main if r.get("sent") is not None]
    active = [r for r in inputs if r["mode_at_query"] == "execute"]
    assert [r["stamp"] for r in selection] == [r["stamp"] for r in active[:-1]]
    assert all(a["p"] == b["p"] and a["feedback_ns"] == b["feedback_ns"] and a["images"] == b["images"]
               and a["grasp_alignment"]["coupled_approach"] == b["plan"]["coupled_approach"]
               for a, b in zip(selection, active[:-1]))
    assert not [r for r in main if r["event"] in ("target_guard_fault", "send_interrupted")]
    [stop] = [r for r in trace if r["event"] == "stop_requested"]
    [t0] = [r["mono_ns"] for r in main if r["event"] == "gripper_stable"]
    ended = stop["mono_ns"]
    offset = header["wall_ns"] - header["mono_ns"]

    def at(t):
        return datetime.fromtimestamp((t + offset) / 1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")

    last, prev = active[-1], active[-2]
    gap = last["stamp"] - prev["stamp"]
    assert gap > 70_000_000 and 0 < ended - last["stamp"] < 100_000_000
    assert len(set(last["history"])) == 1 and not last["plan"]["ready"]
    assert prev["plan"]["ready"] and len(set(prev["history"])) == 8
    assert last["predicted_ns"] < ended and main[-1]["detail"] == stop["detail"]
    assert stop["arm_ack"] and stop["pika_disabled"]
    stop_timing = dict(sample_gap_ms=ms(gap), threshold_ms=70, prior_frame_inference_ms=ms(prev["predicted_ns"]-prev["stamp"]),
                       last_valid_dispatch_age_ms=ms(selection[-1]["send_started_ns"]-prev["stamp"]),
                       final_inference_age_ms=ms(last["predicted_ns"]-last["stamp"]),
                       final_frame_age_at_stop_ms=ms(ended-last["stamp"]),
                       final_inference_end_to_stop_ms=ms(ended-last["predicted_ns"]),
                       final_distinct_history=len(set(last["history"])), final_dispatched=False,
                       camera_sequence_advance={k: last["cameras"][k]["sequence"]-prev["cameras"][k]["sequence"] for k in last["cameras"]},
                       camera_sample_gap_ms={k: ms(last["cameras"][k]["host_monotonic_ns"]-prev["cameras"][k]["host_monotonic_ns"])
                                             for k in last["cameras"]})

    assert sha(kinematics.read_bytes()) == prior["kinematics_sha256"]
    spec = importlib.util.spec_from_file_location("b1_archived_fk", kinematics)
    fk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fk)
    origin = selection[0]
    matrix = fk.flange(np.degrees(origin["q"][:6]))
    tip = matrix[:3, :3].T @ (origin["tip_xyz_mm"] - matrix[:3, 3])

    def xyz(key):
        transform = fk.flange(np.degrees(np.asarray([r[key][:6] for r in selection])))
        return transform[:, :3, 3] + transform[:, :3, :3] @ tip

    measured, sent_xyz, at_send = [xyz(k) for k in ("q", "sent", "measured_at_send")]
    assert np.allclose(measured, [r["tip_xyz_mm"] for r in selection], rtol=0, atol=1e-7)
    visuals = [r["grasp_alignment"] for r in selection]
    choices = [v["coupled_approach"] for v in visuals]
    calibrated = np.c_[[v["block_uv"] for v in visuals], np.ones(len(visuals))] @ np.asarray(table["overhead_matrix"])
    estimated = np.linalg.norm(calibrated - measured[:, :2], axis=1)
    recorded = [v["distance_mm"] for v in visuals]
    assert np.array_equal([r["sent"][:6] for r in selection], [r["p"][:6] for r in selection])
    arm = [r for r in trace if r["event"] == "arm_target_sent"]
    assert len(arm) == 3 * len(selection)
    assert [(r["prediction_ns"], r["can_id"]) for r in arm] == [(r["stamp"], n) for r in selection for n in r["sent_ids"]]
    usb = [r for r in trace if r["event"] == "pika_usb_read"]
    frames = [f for r in usb for f in r["frames"]]
    widths = [f["width_mm"] for f in frames if f["width_mm"] is not None]
    assert trace[-1]["event"] == "pika_trace_end" and trace[-1]["complete"] and trace[-1]["recorded_reads"] == len(usb)
    assert [r["sequence"] for r in usb] == list(range(len(usb))) and not trace[-1]["dropped_reads"]
    assert table["profile_sha256"] == header["policy"]["sha256"]
    rates = dict(max_joint_tracking_deg=float(np.max(np.abs(np.degrees(np.asarray([r["sent"][:6] for r in selection]) -
                                     np.asarray([r["measured_at_send"][:6] for r in selection]))))),
                 median_xy_lead_mm=float(np.median(np.linalg.norm((sent_xyz-at_send)[:, :2], axis=1))),
                 median_observed_xy_step_mm=float(np.median(np.linalg.norm(np.diff(measured[:, :2], axis=0), axis=1))))
    return dict(run=cap["run"], run_started_beijing=at(t0), stop_at_beijing=at(ended), motion_seconds=(ended-t0)/1e9,
                archive_hashes={k: cap[k]["sha256"] for k in ("main", "inputs", "trace")}, samples=stills["records"],
                arm_targets=len(selection), arm_can_frames=len(arm), coupled_phases=Counter(r["phase"] for r in choices),
                wrist_boxes=sum(v["wrist_box"] is not None for v in visuals),
                numeric_wrist_evidence=sum(r["wrist_xy_mm"] is not None for r in choices),
                height_evidence=sum(r["relative_height_mm"] is not None for r in choices),
                close_intent_frames=sum(r["close_intent"] for r in selection),
                min_elapsed_overhead_distance_mm=float(np.min(estimated)), overhead_gate_mm=20,
                reported_overhead_start_to_end_mm=[recorded[0], recorded[-1]], calibrated_overhead_start_to_end_mm=[float(estimated[0]), float(estimated[-1])],
                measured_xy_progress_mm=float(np.linalg.norm(measured[-1, :2]-measured[0, :2])),
                observed_z_start_to_end_mm=[float(measured[0, 2]),float(measured[-1, 2])],
                target_z_start_to_end_mm=[float(sent_xyz[0, 2]),float(sent_xyz[-1, 2])],
                max_target_z_offset_from_current_image_mm=float(np.max(np.abs(sent_xyz[:, 2]-measured[:, 2]))),
                pika=dict(raw_complete=True, frames=len(frames), widths_mm=[min(widths), max(widths)],
                          negative=sum(w < 0 for w in widths), zero=sum(w == 0 for w in widths),
                          reviews=sum(r["event"] == "pika_review_start" for r in trace),
                          target_writes=sum(r["event"] == "pika_target_write_start" for r in trace)),
                ending=dict(outcome=main[-1]["outcome"], detail=stop["detail"], arm_stop_ack=stop["arm_ack"],
                            pika_disabled=stop["pika_disabled"]), stop_timing=stop_timing, **rates)


if __name__ == "__main__":
    bundle, views, kin, calib = map(Path, sys.argv[1:])
    reports = Path(__file__).parents[1]
    release = json.loads((reports/"piper_b1_coupled_deploy_20261201/evidence.json").read_bytes())
    prior = json.loads((reports/"piper_b1_approach_field_20261201/evidence.json").read_bytes())
    assert sha(calib.read_bytes()) == release["candidate"]["b1_coupled_calibration.json"]
    result = audit(json.loads(bundle.read_bytes()), json.loads(views.read_bytes()), kin,
                   json.loads(calib.read_bytes()), release, prior)
    print(json.dumps(result, indent=2, allow_nan=False))
