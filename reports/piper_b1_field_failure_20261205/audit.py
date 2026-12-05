"""Recompute the six-axis test from archived inputs and actual dispatches."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def report(work, trial, geometry, prior):
    station = work / "piper_test_console_pika_b1_full_v1"
    sys.path[:0] = [str(station), str(work / "offline_diagnostics/b1_spatial_ablation_20261121_2034")]
    from fit_gripper import flange
    from overhead_track import visible_square

    log_path = trial.with_suffix(".jsonl")
    rows = read_lines(log_path)
    input_path = trial / "inputs.jsonl"
    inputs = {r["stamp"]: r for r in read_lines(input_path)}
    header = rows[0]
    ended = next(r for r in rows if r["event"] == "end")
    started = next(r for r in rows if r["event"] == "start")
    executed = [r for r in rows if r.get("event") == "prediction" and r.get("mode") == "execute"]
    assert executed and all(inputs[r["stamp"]]["mode_at_query"] == "execute" for r in executed)
    assert all(r["sent_ids"] == [0x155, 0x156, 0x157] for r in executed)
    policies = [r for r in rows if r["event"] == "preview"]
    assert len(policies) == 1
    policy = header["policy"]
    tip = np.array(policy["safety_envelope"]["flange_tip_mm"])

    def xyz(values):
        transforms = flange(np.rad2deg(np.asarray(values, dtype=float)[:, :6]))
        return transforms[:, :3, 3] + transforms[:, :3, :3] @ tip

    view_state = np.array([r["q"] for r in executed])
    measured = np.array([r["measured_at_send"] for r in executed])
    sent = np.array([r["sent"] for r in executed])
    prediction = np.array([r["ode_raw_target"] for r in executed])
    efforts = np.array([r["gripper_at_image"]["current_ma"] for r in executed])
    seen_open = np.array([r["gripper_at_image"]["width_mm"] for r in executed])
    assert np.allclose(view_state[:, 6], seen_open)
    statuses = sorted({r["gripper_at_image"]["status"] for r in executed})
    seen_xyz, measured_xyz, sent_xyz, raw_xyz = map(xyz, (view_state, measured, sent, prediction))
    home_xyz = xyz([started["initial"]])[0]
    sends = np.array([r["send_finished_ns"] for r in executed], dtype=np.int64)
    seconds = (sends - started["mono_ns"]) / 1e9
    before = [r for r in rows if r.get("mode") == "preview" and r.get("event") == "prediction"]
    observed_uv = []
    for i in np.unique(np.r_[np.arange(0, len(executed), 3), len(executed)-1]):
        photo = cv2.imread(str(trial / executed[i]["images"]["scene"]))
        detected = visible_square(photo[:, :640], np.array(header["center_uv"], dtype=float))
        if detected is not None:
            observed_uv.append(detected)
    assert observed_uv
    uv = np.median(observed_uv, axis=0)
    geo = json.loads(geometry.read_bytes())
    fits = {k: geo["contact_crosscheck"][k] for k in ("November", "December")}
    refs = {}
    for name, fit in fits.items():
        xy = np.r_[uv, 1.0] @ np.asarray(fit["fitted_matrix"])
        distances = np.linalg.norm(measured_xyz[:, :2] - xy, axis=1)
        refs[name] = dict(block_proxy_xy_mm=xy.tolist(), leave_one_out_median_mm=fit["own_loo_distance"]["p50"],
                          first_distance_mm=float(np.linalg.norm(home_xyz[:2]-xy)),
                          last_distance_mm=distances[-1], nearest_distance_mm=distances.min(),
                          offset_xyz_at_last_xy_mm=(measured_xyz[-1, :2]-xy).tolist())
    expert_spec = policy["rehearsal_start_reference"]
    expert_q = np.array(expert_spec["joint_deg"])
    start_q = np.rad2deg(started["initial"][:6])

    def wall(mono):
        offset = header["wall_ns"] - header["mono_ns"]
        return datetime.datetime.fromtimestamp((mono + offset)/1e9).astimezone().isoformat(timespec="milliseconds")

    indices = sorted({0, len(executed)//3, 2*len(executed)//3, len(executed)-8,
                      len(executed)-4, len(executed)-2, len(executed)-1})
    evidence = dict(
        session=trial.name, weight=policy["sha256"], control=header["gripper_control"]["mode"],
        start=wall(started["mono_ns"]), end=wall(ended["mono_ns"]), reason=ended["detail"],
        outcome=ended["outcome"], duration_s=(ended["mono_ns"]-started["mono_ns"])/1e9,
        seconds_after_last_send=(ended["mono_ns"]-int(sends[-1]))/1e9,
        sent_steps=len(executed), execute_inputs=sum(r["mode_at_query"] == "execute" for r in inputs.values()),
        preview_predictions=len(before), physical_pika_writes=sum(r["pika_write_sent"] for r in executed),
        virtual_goals=[r["pika_17_preview"]["virtual_goal_mm"] for r in executed
                       if r["pika_17_preview"]["virtual_goal_mm"] is not None],
        predicted_open_mm=[float(prediction[:, 6].min()), float(prediction[:, 6].max())],
        measured_open_at_image_mm=[float(seen_open.min()), float(seen_open.max())],
        all_logged_drive_status=statuses, max_absolute_logged_current_ma=float(np.abs(efforts).max()),
        start_q_deg=start_q.tolist(), referenced_start_q_deg=expert_q.tolist(),
        start_l2_deg=float(np.linalg.norm(start_q - expert_q)), start_xyz_mm=home_xyz.tolist(),
        last_xyz_mm=measured_xyz[-1].tolist(), minimum_measured_z_mm=float(measured_xyz[:, 2].min()),
        last_sent_xyz_mm=sent_xyz[-1].tolist(), last_raw_xyz_mm=raw_xyz[-1].tolist(),
        measured_z_at_image_last_mm=float(seen_xyz[-1, 2]),
        max_raw_to_sent_deg=float(np.rad2deg(np.abs(prediction[:, :6]-sent[:, :6])).max()),
        clipped_steps=int(np.count_nonzero((np.abs(prediction[:, :6]-sent[:, :6])>1e-8).any(axis=1))),
        max_previous_goal_to_measured_deg=float(np.rad2deg(np.abs(sent[:-1,:6]-measured[1:,:6])).max()),
        last_raw_to_sent_deg=float(np.rad2deg(np.abs(prediction[-1, :6]-sent[-1, :6])).max()),
        max_measured_to_sent_deg=np.rad2deg(np.abs(sent[:, :6]-measured[:, :6])).max(axis=0).tolist(),
        terminal_planar_target_vs_feedback_mm=float(np.linalg.norm(sent_xyz[-1, :2]-measured_xyz[-1, :2])),
        uv=uv.tolist(), detected_views=len(observed_uv),
        uv_spread_p90_px=float(np.percentile(np.linalg.norm(np.asarray(observed_uv)-uv, axis=1),90)),
        position_proxies=refs,
        snapshots=[dict(frame=i,t_s=seconds[i],width_image_mm=seen_open[i],width_at_send_mm=measured[i,6],
                        width_prediction_mm=prediction[i,6],z_mm=measured_xyz[i,2],
                        target_z_mm=sent_xyz[i,2]) for i in indices],
        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (log_path,input_path)})
    earlier = read_lines(prior)
    evidence["earlier_preview"] = dict(reason=earlier[-1]["detail"], outcome=earlier[-1]["outcome"],
                                       executed=any(r.get("mode")=="execute" for r in earlier))
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("work", "trial", "geometry", "prior", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = report(args.work, args.trial, args.geometry, args.prior)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
