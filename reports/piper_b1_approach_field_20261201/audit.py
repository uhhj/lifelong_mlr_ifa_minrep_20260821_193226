"""Measure the B1 approach using saved six-axis targets and aligned feedback."""

import base64
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def summarize(bundle, archived_views, height_replay, kinematics, backend, wrist_gate):
    capture = bundle["capture"]
    source = base64.b64decode(capture["main"]["base64"], validate=True)
    digest = hashlib.sha256(source).hexdigest()
    assert digest == capture["main"]["sha256"] == archived_views["log_sha256"]
    rows = [json.loads(line) for line in source.splitlines()]
    sent = [row for row in rows if row.get("sent") is not None]
    [start] = [row["mono_ns"] for row in rows if row["event"] == "gripper_stable"]
    profile = rows[0]["policy"]
    assert not rows[0].get("b1_relative_height_preview_only")
    [(source_name, fingerprint)] = [(key, value) for key, value in profile["alignment"]["files"].items()
                                   if key.endswith("/fit_gripper.py")]
    assert hashlib.sha256(kinematics.read_bytes()).hexdigest() == fingerprint
    assert hashlib.sha256(backend.read_bytes()).hexdigest() == profile["alignment"]["backend_sha256"]
    guard_sha = hashlib.sha256(wrist_gate.read_bytes()).hexdigest()
    assert guard_sha == profile["alignment"]["station_files"]["b1_alignment_gate.py"]
    spec = importlib.util.spec_from_file_location("b1_field_kinematics", kinematics)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def joints(key):
        return np.degrees(np.array([row[key][:6] for row in sent]))

    q = module.flange(joints("q"))
    tips = np.array([row["tip_xyz_mm"] for row in sent])
    # Invert the logged TCP relation to recover the fixed flange-relative tip offset.
    local_tips = np.einsum("nji,nj->ni", q[:, :3, :3], tips - q[:, :3, 3])
    assert np.max(np.ptp(local_tips, axis=0)) < 1e-7
    tool = local_tips.mean(axis=0)

    def tcp(angles):
        transforms = module.flange(angles)
        return transforms[:, :3, 3] + transforms[:, :3, :3] @ tool

    times = np.array([(row["stamp"] - start) / 1e9 for row in sent])
    assert np.max(np.abs(tips - tcp(joints("q")))) < 1e-7
    goals = tcp(joints("sent"))
    feedback = tcp(joints("measured_at_send"))
    distances = np.array([row["grasp_alignment"]["distance_mm"] for row in sent])
    low = int(np.argmin(tips[:, 2]))
    nearest = int(np.argmin(distances))
    intent = [index for index, row in enumerate(sent) if row["close_intent"]]
    boxes = [row["grasp_alignment"]["wrist_box"] for row in sent if row["grasp_alignment"]["wrist_box"] is not None]

    def point(index):
        return dict(number=index+1, elapsed_s=round(float(times[index]), 6), z_feedback_mm=float(tips[index, 2]),
                    z_sent_mm=float(goals[index, 2]), overhead_estimate_mm=float(distances[index]),
                    wrist_side=sent[index]["grasp_alignment"]["confirmed_side"],
                    wrist_box=sent[index]["grasp_alignment"]["wrist_box"])

    checks = []
    for filename, token in ((backend, "xy.joint_commands(base,path"),
                            (wrist_gate, "276 <= top <= 372")):
        assert token in filename.read_text(encoding="utf-8")
        checks.append(filename.name)
    assert len(sent) == height_replay["frames"]
    assert all(abs(times[row["index"]] - row["relative_s"]) < 1e-8 for row in archived_views["references"])

    return dict(run=capture["run"], log_sha256=digest, profile_sha256=profile["sha256"],
                kinematics_sha256=fingerprint, backend_sha256=profile["alignment"]["backend_sha256"],
                wrist_gate_sha256=guard_sha, matched_source_checks=checks, dispatches=len(sent),
                close_goal_count=sum(row.get("pika_target_mm") is not None for row in sent),
                close_intent_count=len(intent), first_close_intent=point(intent[0]),
                measured_baseline_z_drop_mm=float(tips[0, 2] - tips[low, 2]),
                post_minimum_camera_feedback_z_span_mm=float(np.ptp(tips[low:, 2])),
                post_minimum_commanded_z_span_mm=float(np.ptp(goals[low:, 2])),
                lowest_commanded_z=point(int(np.argmin(goals[:, 2]))),
                start=point(0), minimum_camera_feedback_z=point(low), closest_overhead=point(nearest), end=point(len(sent)-1),
                measured_pose_delta_after_closest_xy_mm=float(np.linalg.norm(feedback[-1, :2] - feedback[nearest, :2])),
                maximum_joint_send_error_deg=float(np.max(np.abs(joints("sent") - joints("measured_at_send")))),
                maximum_cartesian_send_error_mm=float(np.max(np.linalg.norm(goals-feedback, axis=1))),
                maximum_joint_predicted_to_sent_deg=float(np.max(np.abs(joints("p") - joints("sent")))),
                aligned_frames=sum(row["grasp_alignment"]["aligned"] for row in sent),
                phase_counts=Counter(row["gripper_phase"] for row in sent),
                wrist_box_frames=len(boxes), wrist_box_top_range_px=[min(box[1] for box in boxes), max(box[1] for box in boxes)],
                confirmed_bottom_frames=sum(row["grasp_alignment"]["confirmed_side"] == "bottom" for row in sent),
                overhead_within_20mm=int(np.sum(distances <= 20)), relative_height_observer=height_replay,
                sampled_camera_hashes=archived_views["references"], end_detail=rows[-1]["detail"])


if __name__ == "__main__":
    bundle, frames, replay, kin, model, gate = map(Path, sys.argv[1:])
    result = summarize(read(bundle), read(frames), read(replay), kin, model, gate)
    print(json.dumps(result, indent=2, allow_nan=False))
