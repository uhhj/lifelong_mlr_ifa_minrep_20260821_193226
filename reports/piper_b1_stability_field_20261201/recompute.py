"""Align B1 commands, image-time feedback, dispatch feedback and Pika telemetry."""

import base64
from collections import Counter
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(record):
    raw = gzip.decompress(base64.b64decode(record["gzip_base64"], validate=True))
    assert len(raw) == record["bytes"] and digest(raw) == record["sha256"]
    return [json.loads(line) for line in raw.splitlines()]


def audit(root):
    bundle = read(root / "b1_stability_compact_trial_private.json")
    passive = read(root / "b1_stability_last_passive_private.json")
    assert passive["run"] == bundle["run"] and bundle["sources_predate_run"]
    reports = Path(__file__).resolve().parents[1]
    install = read(reports / "piper_b1_preview_pose_readout_20261201/evidence.json")
    approved = install["installed"] | install["unchanged_source_hashes"]
    assert all(approved[name] == sha for name, sha in bundle["source_hashes"].items())
    main, inputs, trace = [unpack(bundle["capture"][name]) for name in ("main", "inputs", "trace")]
    assert main[0]["b1_coupled_approach"]["motion"] == "fixed-z-bridge-v2"
    commands = [row for row in main if "sent" in row]
    active = [row for row in inputs if row["mode_at_query"] == "execute"]
    assert len(active) == len(commands)+1
    for cmd, archived in zip(commands, active):
        assert all(cmd[key] == archived[key] for key in ("stamp", "q", "p", "feedback_ns", "images"))
        assert cmd["sent"][:6] == cmd["p"][:6]
    tx = [row for row in trace if row["event"] == "arm_target_sent"]
    assert [(r["prediction_ns"], r["can_id"]) for r in tx] == [(cmd["stamp"], cid) for cmd in commands for cid in cmd["sent_ids"]]
    [start] = [row["mono_ns"] for row in main if row["event"] == "gripper_stable"]
    [stop] = [row for row in trace if row["event"] == "stop_requested"]
    offset = main[0]["wall_ns"] - main[0]["mono_ns"]
    at = datetime.fromtimestamp((start+offset)/1e9, timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")

    kin = root / "repeat_alignment_review/fit_gripper.py"
    [kin_sha] = [sha for name, sha in main[0]["policy"]["alignment"]["files"].items() if name.endswith("/fit_gripper.py")]
    assert digest(kin.read_bytes()) == kin_sha
    sys.path.insert(0, str(kin.parent))
    from fit_gripper import flange

    first = commands[0]
    transform = flange(np.degrees(first["q"][:6]))
    tool = transform[:3, :3].T @ (first["tip_xyz_mm"]-transform[:3, 3])

    def joints(key):
        return np.degrees([row[key][:6] for row in commands])

    def tip(key):
        fk = flange(joints(key))
        return fk[:, :3, 3] + fk[:, :3, :3] @ tool

    image_tip, goal_tip, feedback_tip = [tip(k) for k in ("q", "sent", "measured_at_send")]
    assert np.allclose(image_tip, [row["tip_xyz_mm"] for row in commands], rtol=0, atol=1e-7)
    visual = [row["grasp_alignment"] for row in commands]
    plans = [item["coupled_approach"] for item in visual]
    assert np.allclose(goal_tip-image_tip, [row["command_displacement_mm"] for row in plans], rtol=0, atol=1e-7)
    phase = np.array([row["phase"] for row in plans])
    target_shift = np.diff(goal_tip, axis=0)
    [fine] = np.flatnonzero((phase[:-1] == "align_coarse") & (phase[1:] == "align_overhead"))+1
    fine_moves = target_shift[phase[1:] == "align_overhead", 0]
    coarse_moves = target_shift[phase[1:] == "align_coarse", 0]
    reverse = ((target_shift[1:, 0]*target_shift[:-1, 0] < 0) &
               (np.abs(target_shift[1:, 0]) > .3) & (np.abs(target_shift[:-1, 0]) > .3) &
               (phase[2:] == "align_overhead") & (phase[1:-1] == "align_overhead"))
    example = int(np.flatnonzero(reverse)[np.argmin(np.sum(target_shift[1:]*target_shift[:-1], axis=1)[reverse])])+2
    t = (np.array([row["send_started_ns"] for row in commands])-start)/1e9
    stamps = np.array([row["stamp"] for row in commands])
    panel = np.array([row["block_uv"] for row in visual])
    cal_path = root / "b1_coupled_stability_candidate_1201/b1_coupled_calibration.json"
    assert digest(cal_path.read_bytes()) == bundle["source_hashes"][cal_path.name]
    block = np.c_[panel, np.ones(len(panel))] @ np.asarray(read(cal_path)["overhead_matrix"])
    jump = np.linalg.norm(np.diff(block, axis=0), axis=1)
    first_jump = int(np.argmax(jump))+1
    held = np.flatnonzero(np.any(np.abs(goal_tip-goal_tip[-1])>1e-7, axis=1))[-1]+1
    distance = np.array([row["overhead_distance_mm"] for row in plans])
    first_wait = np.flatnonzero(phase == "hold_wrist")[0]
    widths = [f["width_mm"] for row in trace if row["event"] == "pika_usb_read"
              for f in row["frames"] if f["width_mm"] is not None]
    counts = Counter(row["event"] for row in trace)
    assert trace[-1]["event"] == "pika_trace_end" and trace[-1]["complete"] and trace[-1]["dropped_reads"] == 0
    assert trace[-1]["recorded_reads"] == counts["pika_usb_read"]
    assert [row["sequence"] for row in trace if row["event"] == "pika_usb_read"] == list(range(counts["pika_usb_read"]))
    snapshots = read(root / "b1_stability_last_stills_private.json")
    wrists = read(root / "b1_stability_last_wrist_private.json")
    assert snapshots["main_sha256"] == wrists["main_sha256"] == bundle["capture"]["main"]["sha256"]
    assert wrists["frames"] == sum(row["wrist_processed"] for row in plans)
    sensor = passive["current_can"][0]["linkinfo"]

    return dict(run=bundle["run"], start_beijing=at, elapsed_to_stop_s=(stop["mono_ns"]-start)/1e9,
                archive_hashes={k: v["sha256"] for k, v in bundle["capture"].items()}, verified_source_hashes=bundle["source_hashes"],
                sent_frames=len(commands), confirmed_tx_records=len(tx), phases=Counter(phase),
                fast_and_fine_comparison=dict(fine_switch_s=t[fine], coarse_backward_steps_over_0_3_mm=int(sum(coarse_moves<-.3)),
                    fine_backward_steps_over_0_3_mm=int(sum(fine_moves<-.3)), adjacent_fine_reversals_over_0_3_mm=int(sum(reverse)),
                    example=dict(t_s=t[example-1:example+1].tolist(), x_target_step_mm=target_shift[example-2:example, 0].tolist(),
                                 x_positive_plan_mm=[p["planned_eight_step_mm"][0] for p in plans[example-1:example+1]],
                                 estimated_wood_xy_change_mm=float(jump[example-1]))),
                feedback=dict(x_net_mm=feedback_tip[-1, 0]-feedback_tip[0, 0],
                              max_joint_lead_deg=np.max(np.abs(joints("sent")-joints("measured_at_send")), axis=0).tolist(),
                              target_z_mm=[goal_tip[:,2].min(), goal_tip[:,2].max()],
                              measured_z_mm=[feedback_tip[:,2].min(), feedback_tip[:,2].max()],
                              constant_target_tail_s=[t[held], t[-1]],
                              tail_feedback_peak_to_peak_deg=np.ptp(joints("measured_at_send")[held:], axis=0).tolist()),
                vision=dict(start_end_distance_mm=distance[[0,-1]].tolist(), min_distance_mm=distance.min(),
                            max_block_jump_mm=jump[first_jump-1], jump_between_zero_based_frames=[first_jump-1, first_jump],
                            processed_wrist_frames=wrists["frames"], direct_boxes=wrists["direct_boxes"],
                            candidate_faces=wrists["candidate_faces"], wrist_evidence=wrists["evidence"],
                            wrist_reasons=wrists["reasons"], reviewed_archive_frames=snapshots["frames"],
                            near_phase_transitions=int(sum(phase[first_wait:]!=phase[first_wait-1:-1])),
                            numeric_height_frames=sum(row["relative_height_mm"] is not None for row in plans),
                            close_intents=sum(row["close_intent"] for row in commands)),
                timing=dict(max_input_gap_ms=np.max(np.diff(stamps))/1e6,
                            max_dispatch_prediction_age_ms=max(row["send_started_ns"]-row["stamp"] for row in commands)/1e6),
                pika=dict(complete=True, usb_reads=counts["pika_usb_read"], negative=sum(w<0 for w in widths),
                          zero=sum(w==0 for w in widths), width_mm=[min(widths), max(widths)],
                          review_starts=counts["pika_review_start"], target_writes=counts["pika_target_write_start"]),
                ending=stop["detail"], stop_ack=stop["arm_ack"], passive_archive_count=len(passive["sources"]),
                current_can=dict(state=sensor["info_data"]["state"], counters=sensor["info_xstats"]), hardware_started=False)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2, allow_nan=False))
