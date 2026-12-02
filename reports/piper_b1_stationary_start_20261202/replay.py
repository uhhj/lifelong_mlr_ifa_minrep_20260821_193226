"""Analyze two stationary field starts from archives. No device or actuator entry points."""
import collections
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import sys


def deny_devices(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise RuntimeError("Offline replay excludes CAN")
    if event == "open" and isinstance(args[0], str) and args[0].startswith(
        ("/dev/video", "/dev/tty", "/dev/serial", "/dev/bus/usb")
    ):
        raise RuntimeError("Offline replay excludes physical devices")


sys.addaudithook(deny_devices)
import cv2
import numpy as np
import torch
from small_face import SmallFaceTrack

station = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(station))
from runner import PROFILES, load_policy
from spatial_trial_guard import HeightLimit
from bus import bounded_target
from relative_station_ik import pose, solve
from b1_height_relative import BLOCK_WIDTH_MM
from b1_coupled_approach import EDGE_EIGHT_STEP_MM, XY_READY_MM
from b1_height_vision import visible_face
from b1_alignment_gate import wrist_block
from shared_approach import prepare_wrist_observation
from wrist_cue import table_direction

KEY = "B1-ode74-shared-wrist-20261202"
RUNS = station.parent / "policy_runs"


def rows(path):
    return [json.loads(line) for line in path.open()]


def image(directory, row):
    frame = cv2.imread(str(directory / row["images"]["model"]))
    assert frame.shape == (480, 1280, 3)
    return frame[:, :640], frame[:, 640:]


def max_degrees(values):
    return float(np.max(np.abs(np.degrees(values))))


def originals(directory, capture, first, model):
    previews = [r for r in capture if r["stamp"] < first["stamp"]][-19:]
    for row in previews + [first]:
        active = row is first
        query = dict(q=row["q"], mode_at_query="execute" if active else "preview",
                     execution=row["plan"].get("execution", 0) if active else 0,
                     gripper_phase="approach", previous_sent=row["plan"].get("previous_sent") if active else None,
                     feedback_ns=row["feedback_ns"], previous_stamp=None)
        model.predict_recorded(model.prepare_views(image(directory, row)), query, row["stamp"])
    assert model.trace["ready"] and model.route == ("hold",)
    q = np.asarray(first["q"])[:6]
    xyz, _ = pose(q[None], model.tip, model.dh)
    base_end, _ = pose(model.base_plan[-1:, :6].astype(float), model.tip, model.dh)
    return dict(base_max_joint_change_deg=max_degrees(model.base_plan[:, :6] - q),
                base_eighth_xyz_delta_mm=(base_end[0] - xyz[0]).tolist(),
                final_max_joint_change_deg=max_degrees(model.chunk[:, :6] - q))


def bounded_first_window(start, sent, candidate, model, height):
    row = sent[start]
    q = np.asarray(row["q"])
    tcp, rot = pose(q[None, :6], model.tip, model.dh)
    axis = table_direction(rot[0], model.camera, "right")
    signed_mm = np.sign(candidate) * min(abs(candidate), EDGE_EIGHT_STEP_MM)
    action, fraction = solve(np.tile(q, (8, 1)), np.arange(1, 9)[:, None] * signed_mm * axis / 8,
                             model.tip, model.dh)
    prev = sent[start-1]["sent"]
    tick = sent[start-1]["mono_ns"]
    for target, field in zip(action, sent[start:start+8]):
        target = bounded_target(target.tolist(), field["measured_at_send"], prev,
                                (field["mono_ns"] - tick) / 1e9, b3_tracking=True, arm_only=True)
        prev = target + [prev[6]]
        height.check(prev)
        tick = field["mono_ns"]
    delta = pose(np.array(prev)[None, :6], model.tip, model.dh)[0][0] - tcp[0]
    return dict(window_start_zero_based=start, projected_eighth_mm=float(delta[:2] @ axis),
                z_change_mm=float(delta[2]), minimum_ik_fraction=float(np.min(fraction)))


def examine(path):
    directory = path.with_suffix("")
    main = rows(path)
    inputs = rows(directory / "inputs.jsonl")
    traces = rows(directory / "pika.jsonl")
    sent = [r for r in main if "sent" in r and r.get("mode") == "execute"]
    capture = {r["stamp"]: r for r in inputs}
    first = sent[0]
    stop = next(r for r in traces if r["event"] == "stop_requested")
    stable = next(r["mono_ns"] for r in main if r["event"] == "gripper_stable")
    end = next(r["detail"] for r in main if r["event"] == "end")
    receipts = [r for r in traces if r["event"] == "arm_target_sent"]
    groups = collections.defaultdict(list)
    for rec in receipts:
        groups[rec["prediction_ns"]].append(rec)
    for r in sent:
        group = groups[r["stamp"]]
        assert sorted(x["can_id"] for x in group) == sorted(r["sent_ids"]) == [341,342,343]
        command = np.rint(np.degrees(r["sent"][:6]) * 1000).astype(int).tolist()
        assert all(x["joints_mdeg"] == command for x in group)
    assert set(groups) == {r["stamp"] for r in sent}
    assert all(r["grasp_alignment"]["source"] == "unknown" and not r["grasp_alignment"]["full_xy"]
               and r["grasp_alignment"]["overhead_state"] == "missing"
               and capture[r["stamp"]]["plan"]["alignment"]["arm_decision"] == "hold" for r in sent)
    assert all(r["pika_target_mm"] is None for r in sent)
    last = [r for r in inputs if r["mode_at_query"] == "execute"][-1]
    holds = [r for r in main if r.get("mode") == "preview" and r["grasp_alignment"]["source"] == "unknown"]
    model = load_policy(PROFILES[KEY])
    try:
        base = originals(directory, inputs, capture[first["stamp"]], model)
        valid, old_face, masked, reflected = [], 0, 0, 0
        last_stamp = 0
        history = collections.deque(maxlen=3)
        small_widths, first_window = [], None
        eligible = []
        tracker, mirror_tracker = SmallFaceTrack(), SmallFaceTrack()
        for j, r in enumerate(sent):
            _, wrist = image(directory, r)
            eligible.append(0)
            left, right, faces = prepare_wrist_observation(wrist)
            old_face += int(bool(faces) or visible_face(wrist) is not None or wrist_block(wrist) is not None)
            # The masked control starts from exactly the candidate's prior state.
            occluded_tracker = SmallFaceTrack()
            occluded_tracker.time, occluded_tracker.reference = tracker.time, tracker.reference
            tips_mirror = ([639-right[0],right[1]], [639-left[0],left[1]]) if left and right else (None,None)
            other = mirror_tracker.observe(r["stamp"], wrist[:, ::-1].copy(), tips_mirror)
            found = tracker.observe(r["stamp"], wrist, (left, right))
            if r["stamp"] - last_stamp > 70_000_000:
                history.clear()
            last_stamp = r["stamp"]
            if found is None:
                history.clear()
                continue
            center, width, _ = found
            jaw = np.mean([left, right], axis=0)
            delta = (center[0] - jaw[0]) * BLOCK_WIDTH_MM / width
            small_widths.append(width)
            valid.append(delta)
            if history and (np.sign(history[-1]) != np.sign(delta) or abs(history[-1] - delta) > 6):
                history.clear()
            history.append(delta)
            if len(history) == 3 and abs(np.median(history)) > XY_READY_MM:
                eligible[-1] = float(np.median(history))
            # Negative control: remove the entire identified face in the saved image.
            hidden = wrist.copy()
            u,v = np.rint(center).astype(int)
            radius = int(np.ceil(width * .77))
            hidden[v-radius:v+radius+1, u-radius:u+radius+1] = 0
            masked += int(occluded_tracker.observe(r["stamp"], hidden, (left,right)) is not None)
            if other is not None:
                displacement = other[0][0] - np.mean(tips_mirror,axis=0)[0]
                reflected += int(np.sign(displacement) == -np.sign(delta))
        for j in range(len(sent)-7):
            # A later hold would invalidate the proposed horizon. Count only uninterrupted support.
            if all(v > XY_READY_MM for v in eligible[j:j+8]) and all(
                sent[k]["stamp"] - sent[k-1]["stamp"] <= 70_000_000 for k in range(j+1,j+8)
            ):
                first_window = bounded_first_window(j, sent, eligible[j], model, HeightLimit(PROFILES[KEY]))
                break
        before = np.asarray(first["q"][:6])
        measured = np.array([r["measured_at_send"][:6] for r in sent])
        header = main[0]
        start = next(r["mono_ns"] for r in main if r["event"]=="start")
        wall = (header["wall_ns"] + start - header["mono_ns"]) / 1e9
        started = datetime.fromtimestamp(wall,timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")
        report = dict(session=path.name[:15], start_local=started, accepted=len(sent), receipts=len(receipts),
                      distinct_six_axis_commands=len({tuple(x["joints_mdeg"]) for x in receipts}),
                      max_measured_change_deg=max_degrees(measured-before),
                      predicted_max_six_axis_change_deg=max_degrees(np.array([r["p"][:6] for r in sent])-before),
                      preview_unknown=len(holds), preview_count=sum(r.get("mode")=="preview" for r in main),
                      grasp_targets=0, original_wrist_face_frames=old_face, original_start_horizon=base,
                      stable_to_stop_s=(stop["mono_ns"]-stable)/1e9, stop=end.split("；")[0],
                      arm_stop_ack=stop["arm_ack"], pika_disabled=stop["pika_disabled"],
                      last_archive_history=len(last["history"]), last_archive_ready=last["plan"]["ready"],
                      last_capture_to_inferred_ms=(last["predicted_ns"]-last["stamp"])/1e6,
                      last_capture_to_stop_ms=(stop["mono_ns"]-last["stamp"])/1e6,
                      archived_execute_queries=sum(r["mode_at_query"]=="execute" for r in inputs),
                      small_face_count=len(valid), small_face_median_span_px=float(np.median(small_widths)),
                      median_estimated_right_mm=float(np.median(valid)), covered_false_faces=masked,
                      mirror_correct=reflected, eligible_count=sum(bool(x) for x in eligible),
                      first_eligible_frame=next((i for i,value in enumerate(eligible) if value), None),
                      candidate_first_window=first_window)
        assert report["distinct_six_axis_commands"] == 1 and old_face == 0
        assert traces[-1]["complete"] and stop["arm_ack"] and stop["pika_disabled"]
        return report
    finally:
        model.close()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    reports = []
    for start in ("20261202_205126", "20261202_205421"):
        path, = RUNS.glob(f"{start}_*_{KEY}.jsonl")
        result = examine(path)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        reports.append(result)
    Path(sys.argv[2]).write_text(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
