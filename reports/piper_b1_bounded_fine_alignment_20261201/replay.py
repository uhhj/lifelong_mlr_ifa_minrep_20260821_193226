"""Compare the reviewed motion overlay on identical B1 observations and feedback."""

import base64
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive(record):
    data = gzip.decompress(base64.b64decode(record["gzip_base64"], validate=True))
    assert len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"]
    return [json.loads(line) for line in data.splitlines()]


def main(root, target):
    station = root / "b1_coupled_stability_candidate_1201"
    guard = root / "gate1127/original"
    published = read(HERE.parent / "piper_b1_stability_field_20261201/evidence.json")
    live = read(HERE.parent / "piper_b1_preview_pose_readout_20261201/evidence.json")
    runner = root / "b1_preview_pose_readout_staged_1201/runner.py"
    assert sha(runner) == live["installed"][runner.name]
    unchanged = live["unchanged_source_hashes"]
    for name in ("b1_coupled_approach.py", "b1_coupled_calibration.json", "b1_coupled_live.py", "b1_pairing.py", "b1_height_preview.py"):
        assert sha(station / name) == unchanged[name]
    b1_placement = root / "gate1127/candidate/b1_placement.py"
    assert sha(guard / "bus.py") == unchanged["bus.py"] and sha(b1_placement) == unchanged[b1_placement.name]
    old = station / "b1_approach_motion.py"
    assert sha(old) == unchanged[old.name]
    sys.path[:0] = [str(station), str(guard)]
    from b1_coupled_approach import plan, tcp
    from bus import bounded_target

    current = load(old, "installed_motion").ApproachMotion
    revised = load(HERE / old.name, "revised_motion").ApproachMotion
    cap = read(root / "b1_stability_compact_trial_private.json")["capture"]["main"]
    assert cap["sha256"] == published["archive_hashes"]["main"]
    main = archive(cap)
    moves = [row for row in main if "sent" in row]
    kinematics = root / "repeat_alignment_review/fit_gripper.py"
    [kin_hash] = [v for name, v in main[0]["policy"]["alignment"]["files"].items() if name.endswith("/fit_gripper.py")]
    assert sha(kinematics) == kin_hash
    flange = load(kinematics, "archive_kinematics").flange
    transform = flange(np.degrees(moves[0]["q"][:6]))
    tool = transform[:3,:3].T @ (moves[0]["tip_xyz_mm"]-transform[:3,3])
    matrix = np.asarray(read(station / "b1_coupled_calibration.json")["overhead_matrix"])
    points = np.c_[[r["grasp_alignment"]["block_uv"] for r in moves], np.ones(len(moves))] @ matrix
    q0 = moves[0]["q"]

    def compare(motion, *, follow_recomputed):
        previous = q0
        shifts, xy, mode, height, guard_clipped = [], [], [], [], 0
        old_stamp, old_dispatch = moves[0]["stamp"], moves[0]["send_started_ns"]
        for i, (r, point) in enumerate(zip(moves, points)):
            q = r["q"]
            measured = r["measured_at_send"]
            gap = point-tcp(q, flange, tool)[0][:2]
            diagnostic = r["grasp_alignment"]["coupled_approach"]
            assert diagnostic["wrist_xy_mm"] is None and diagnostic["wrist_source"] is None
            assert r["grasp_alignment"]["confirmed_side"] is None and not r["close_intent"]
            dt = (r["stamp"]-old_stamp)/1e9 if i else 1/30
            dispatch_dt = (r["send_started_ns"]-old_dispatch)/1e9 if i else 1/30
            old_stamp, old_dispatch = r["stamp"], r["send_started_ns"]
            choice = plan(overhead_xy=gap)
            proposal, phase = motion.predict(choice, q, previous, dt, gap, flange, tool)
            final = bounded_target(proposal, measured, previous, dispatch_dt, b3_tracking=True, arm_only=True)
            guard_clipped += not np.allclose(proposal[:6], final, atol=1e-8, rtol=0)
            final_pose = tcp(final, flange, tool)[0]
            previous_pose = tcp(previous, flange, tool)[0]
            xy.append(final_pose[:2])
            shifts.append(final_pose[0]-previous_pose[0])
            height.append(final_pose[2])
            mode.append(phase)
            if type(motion) is current:
                assert np.allclose(final, r["sent"][:6], atol=1e-8, rtol=0), i
                assert phase == diagnostic["phase"]
            previous = [*final, q[6]] if follow_recomputed else r["sent"]
        phases = np.asarray(mode)
        changes = np.array(shifts)
        window = (phases != "align_coarse")
        strong = changes[window & (abs(changes)>.3)]
        last_xy = np.asarray(xy)[-1]
        return dict(phases=Counter(mode), target_phase_changes=int(sum(phases[1:]!=phases[:-1])),
                    restart_overhead_after_first_wrist_wait=int(sum((phases[1:] == "align_overhead") & (phases[:-1] == "hold_wrist"))),
                    backward_x_steps_over_0_3_mm=int(sum(changes<-.3)),
                    strong_x_sign_changes_after_coarse=int(sum(strong[1:]*strong[:-1]<0)),
                    max_backward_x_mm=float(min(0.0, changes.min())), max_x_step_mm=float(abs(changes).max()),
                    net_x_advance_mm=float(last_xy[0]-tcp(q0, flange, tool)[0][0]),
                    last_target_gap_to_latest_block_mm=float(np.linalg.norm(last_xy-points[-1])),
                    locked_z_span_mm=float(np.ptp(height)), guard_clipped_steps=int(guard_clipped),
                    descent_frames=int(sum(phases=="descend")))

    before = compare(current(), follow_recomputed=True)
    same_previous = compare(revised(), follow_recomputed=False)
    sequential = compare(revised(), follow_recomputed=True)
    assert before["backward_x_steps_over_0_3_mm"] == published["fast_and_fine_comparison"]["fine_backward_steps_over_0_3_mm"]
    assert same_previous["backward_x_steps_over_0_3_mm"] == sequential["backward_x_steps_over_0_3_mm"] == 0
    assert sequential["restart_overhead_after_first_wrist_wait"] == 0 and sequential["locked_z_span_mm"] < 1e-3
    assert sequential["guard_clipped_steps"] == 0 and sequential["descent_frames"] == 0

    def known_pose(overhead):
        xy = np.array(overhead, dtype=float)
        return plan(overhead_xy=xy), xy

    fixture = revised()
    pose = moves[140]["q"]
    phases = []
    for gap in (7.7, 9.2, 11.9, 12.1):
        choice, xy = known_pose((gap, 0.0))
        _, phase = fixture.predict(choice, pose, pose, 1/30, xy, flange, tool)
        phases.append(phase)
    assert phases == ["hold_wrist", "hold_wrist", "hold_wrist", "align_overhead"]
    gate = load(b1_placement, "original_gate").B1Placement()
    ok = plan(wrist_xy=[2,0], overhead_near=True, height=4, wrist_height=4, height_ready=True)
    high = plan(wrist_xy=[2,0], overhead_near=True, height=11, wrist_height=10, height_ready=False)
    unconfirmed = plan(overhead_xy=[7.7,0])
    wrist = plan(wrist_xy=[11,0], overhead_near=True, height=4, wrist_height=4, height_ready=True)
    pose_xyz, _ = tcp(pose, flange, tool)
    next_q, next_phase = fixture.predict(high, pose, pose, 1/30, [2,0], flange, tool)
    assert next_phase == "descend" and abs(tcp(next_q, flange, tool)[0][2]-pose_xyz[2]+.5)<1e-5
    _, wrist_phase = fixture.predict(wrist, pose, pose, 1/30, [2,0], flange, tool)
    assert wrist_phase == "align_wrist"
    tick = 9_000_000_000
    goals = [gate.next_goal(tick+i*33_000_000, True, pose_xyz, pose[6],
                            vision=dict(stamp=tick+i*33_000_000, aligned=phase.ready))
             for i,phase in enumerate((ok, ok, unconfirmed, high, ok, ok, ok))]
    assert goals == [None, None, None, None, None, None, 35.0]

    layout = read(root / "b1_stability_wrist_layout_private.json")
    assert layout["main_sha256"] == cap["sha256"]
    supported = [row["support"] for row in layout["frames_detail"] if row["support"] is not None]
    misses = Counter()
    for x,y,w,h in supported:
        clearance = min(42., ((q0[6]-35.)/2-2.)*w/35.)
        misses[(abs(x+w/2-355)>clearance, not 276<=y<=372, y+h<405)] += 1
    assert misses == {(False, True, False): 22}
    fields = root / "b1_shared_height_features_private.json"
    feature_source = read(HERE.parent / "piper_b1_coupled_approach_20261201/evidence.json")["source_hashes"]["features"]
    assert sha(fields) == feature_source
    features = read(fields)
    calibration = features["calibration"]
    examples = [row for group in calibration.values() for trace in group.values() for row in trace["rows"] if row["pixels"]]
    assert examples
    held_z = float(tcp(q0, flange, tool)[0][2])
    usable = [row["xyz"][2] for row in examples]
    assert held_z > max(usable)

    target.mkdir(parents=True, exist_ok=True)
    (target / old.name).write_bytes((HERE / old.name).read_bytes())
    return dict(run=published["run"], archive_sha256=cap["sha256"], frames=len(moves),
                active_baseline_reproduced=True, before=before, same_original_anchor=same_previous,
                sequential_fixed_feedback=sequential, hysteresis_fixture=phases,
                original_descent_and_three_frame_close_pass=True,
                wrist=dict(edge_supported_frames=len(supported), all_rejected_only_by_upper_edge_row=True,
                           box_top_px=[min(row[1] for row in supported), max(row[1] for row in supported)],
                           layout_archive_sha256=sha(root / "b1_stability_wrist_layout_private.json"),
                           field_locked_tool_z_mm=held_z, height_calibration_episodes=sum(map(len,calibration.values())),
                           height_calibration_usable_frames=len(usable), calibration_max_usable_tool_z_mm=float(max(usable)),
                           calibration_frames_at_field_locked_z_or_higher=sum(z>=held_z for z in usable)),
                replaced_file=old.name, current_sha256=sha(old), candidate_sha256=sha(target / old.name),
                runner_unchanged_sha256=sha(runner), deployed=False, hardware_started=False)


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2, allow_nan=False))
