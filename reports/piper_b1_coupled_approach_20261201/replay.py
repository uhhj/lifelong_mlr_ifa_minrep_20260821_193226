"""Replay B1 approach plans and virtual closure on archived field and expert feedback."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from approach import joint_horizon, plan, step, tcp


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def summary(values):
    return (dict(count=len(values), median=float(np.median(values)), min=float(np.min(values)),
                 max=float(np.max(values))) if values else dict(count=0))


def fit_xy(relative, profiles):
    rows = [(name, row, np.asarray(episode["contact_xyz"])[:2] - row["xyz"][:2])
            for name, episode in profiles.items() for row in episode["rows"] if row["pixels"] is not None]
    ids = np.asarray([name for name, _, _ in rows])
    x = np.asarray([relative.features(row, "fused")[0] for _, row, _ in rows])
    y = np.asarray([value for _, _, value in rows])
    fits = [relative.fit(x, y[:, axis], ids, 5.0) for axis in range(2)]

    def predict(row):
        xm = np.asarray(relative.features(row, "fused")[0])
        return np.asarray([relative.vector(item, xm) for item in fits])

    return predict, len(set(ids)), len(rows)


def guarded_endpoint(horizon, q, flange, tool, bounded):
    previous = q
    for target in horizon:
        accepted = bounded(target, previous, previous, 1/30, b3_tracking=True, arm_only=True)
        previous = [*accepted, q[6]]
    return tcp(previous, flange, tool)[0]


def simulate_field(field, flange, tool, build_placement, bounded):
    seq = field["rows"]
    gate = build_placement()
    plans, closes, commands, phases = [], [], [], Counter()
    for row in seq:
        # No metric wrist/height evidence passed in the archived field sequence.
        assert not row["independent_wrist"] and row["height"] is None and not row["height_valid"]
        proposed = plan(overhead_xy=row["overhead_delta_mm"], edge_direction=row["direction"])
        listed, close = step(proposed, row["q"], row["stamp"], gate, flange=flange, tool=tool, intent=row["intent"])
        # Geometry counterfactual uses a single recorded starting frame and ideal feedback thereafter.
        # Reapply the exact previous joint bounds and rate per step, without producing device writes.
        endpoint = guarded_endpoint(listed, row["q"], flange, tool, bounded)
        start, _ = tcp(row["q"], flange, tool)
        assert np.linalg.norm(start - row["xyz"]) < 1e-6
        commands.append(endpoint - start)
        if close is not None:
            closes.append(row["frame"])
        phases[proposed.phase] += 1
        plans.append(proposed)
    wrist_delta, old_wrist_delta, disagreement, descent = [], [], [], []
    for index, (row, proposal, actual) in enumerate(zip(seq, plans, commands)):
        if row["direction"] is not None:
            axis = np.asarray(row["direction"])
            disagreement.append(float(np.dot(axis, row["overhead_delta_mm"])))
            wrist_delta.append(float(actual[:2] @ axis))
            if index + 7 < len(seq):
                original, _ = tcp(seq[index + 7]["baseline"], flange, tool)
                old_wrist_delta.append(float((original[:2] - row["xyz"][:2]) @ axis))
        if proposal.displacement[2] < 0:
            descent.append(row["frame"])
    actual = np.asarray(commands)
    return dict(frames=len(seq), plans=phases, closes=closes, descent_frames=descent,
                wrist_projected_correction_mm=summary(wrist_delta),
                original_eight_step_wrist_projection_mm=summary(old_wrist_delta),
                overhead_projection_along_wrist_mm=summary(disagreement),
                maximum_z_error_after_original_joint_guard_mm=float(np.max(np.abs(actual[:, 2]))))


def label(tick, expert):
    return "missed" if tick is None else "early" if tick < expert-8 else "late" if tick > expert+8 else "on_time"


def simulate_expert(features, old, truth, references, relative, placement, measured, flange, tool, bounded):
    aggregate = {}
    for group, evaluation in features["replay"].items():
        training = features["calibration"][group]
        assert not set(training) & set(evaluation)
        estimate_xy, fit_episodes, fit_frames = fit_xy(relative, training)
        trials = {}
        xy_validation, z_progress, failed_ik = [], [], Counter()
        for episode, observed in evaluation.items():
            expert = references[group][episode]["expert_frame"]
            geometries = {r["frame"]: r for r in observed}
            truth_by_frame = {r["frame"]: r for r in truth[group][episode]}
            measured_by_stamp = {r[0]: r[1:] for r in measured[group][episode]["rows"]}
            timestamps = [r["stamp"] for r in old[group][episode]]
            exact_q = [measured_by_stamp[t] for t in timestamps]
            positions = dict(zip(timestamps, tcp(exact_q, flange, tool)[0]))
            by_frame = {r["frame"]: r["stamp"] for r in old[group][episode]}
            contact_stamp = next(r["stamp"] for r in truth[group][episode] if abs(r["expert_relative_mm"]) < 1e-8)
            contact = positions[contact_stamp]
            assert all(abs(positions[r["stamp"]][2] - contact[2] - r["expert_relative_mm"]) < 1e-4
                       for r in truth[group][episode])
            phases, first, previous = Counter(), None, None
            after = placement()
            before = placement()
            for row in old[group][episode]:
                i, stamp = row["frame"], row["stamp"]
                if previous is None and before.next_goal(stamp, row["intent"], (0, 0, row["z_mm"]), row["width"],
                                                        vision=dict(stamp=stamp, aligned=row["shared"])) == 35.0:
                    previous = i
                if first is not None:
                    continue
                frame = geometries.get(i)
                wrist_xy = estimate_xy(frame) if frame and frame["pixels"] is not None and row["wrist_qualified"] else None
                height = row["estimated_height_mm"]
                if row["height_qualification"] == "settled_wrist":
                    height = row["wrist_height_mm"]
                candidate = plan(wrist_xy=wrist_xy, overhead_near=row["new_over"], height=height,
                                 wrist_height=row["wrist_height_mm"], height_ready=row["height_qualification"] is not None)
                phases[candidate.phase] += 1
                if i <= expert and candidate.phase in ("align_wrist", "descend"):
                    q = measured_by_stamp[stamp]
                    try:
                        joints = joint_horizon(q, candidate.displacement, flange, tool)
                        endpoint = guarded_endpoint(joints, q, flange, tool, bounded)
                    except ValueError:
                        failed_ik[candidate.phase] += 1
                    else:
                        if candidate.phase == "align_wrist":
                            baseline_gap = np.linalg.norm(contact[:2] - positions[stamp][:2])
                            improvement = baseline_gap - np.linalg.norm(contact[:2] - endpoint[:2])
                            xy_validation.append(float(improvement))
                        else:
                            height_truth = truth_by_frame[i]["expert_relative_mm"]
                            end_height = float(endpoint[2] - contact[2])
                            z_progress.append(dict(goal_mm=float(endpoint[2]-positions[stamp][2]),
                                                   proved_high=height_truth > 7.0,
                                                   reached_band=height_truth > 7.0 and -8.0 <= end_height <= 7.0,
                                                   below_band=end_height < -8.0))
                if after.next_goal(stamp, row["intent"], (0, 0, row["z_mm"]), row["width"],
                                   vision=dict(stamp=stamp, aligned=candidate.ready)) == 35.0:
                    first = i
            def geometric(tick):
                if tick is None:
                    return None
                xyz = positions[by_frame[tick]]
                return dict(xy_mm=float(np.linalg.norm(xyz[:2]-contact[:2])), z_mm=float(xyz[2]-contact[2]))

            trials[episode] = dict(old=label(previous, expert), candidate=label(first, expert),
                                   offset=first-expert if first is not None else None,
                                   geometry=geometric(first), legacy_geometry=geometric(previous), descents=phases["descend"])
        def unsafe(key):
            checked = [r[key] for r in trials.values() if r[key] is not None]
            return dict(off_xy=sum(r["xy_mm"] > 8 for r in checked), above_12=sum(r["z_mm"] > 12 for r in checked),
                        below_8=sum(r["z_mm"] < -8 for r in checked))

        aggregate[group] = dict(episodes=len(trials), calibrating_episodes=fit_episodes, calibrating_frames=fit_frames,
                                old=Counter(r["old"] for r in trials.values()), new=Counter(r["candidate"] for r in trials.values()),
                                proposed_descent_episodes=sum(r["descents"] > 0 for r in trials.values()),
                                certified_high_descent_windows=sum(r["proved_high"] for r in z_progress),
                                descent_from_high_into_band=sum(r["reached_band"] for r in z_progress),
                                descent_ending_below_band=sum(r["below_band"] for r in z_progress),
                                candidate_geometric_close=unsafe("geometry"), legacy_geometric_close=unsafe("legacy_geometry"),
                                ik_or_joint_guard_rejections=failed_ik,
                                descent_step_mm=summary([-r["goal_mm"] for r in z_progress]),
                                xy_wrong_direction_count=sum(value < 0 for value in xy_validation),
                                xy_correction_toward_demonstrated_grasp_mm=summary(xy_validation), trials=trials)
    return aggregate


def verify_guards(base, root):
    receipt = read(root / "piper_b1_pika_full_trace_deploy_20261201/evidence.json")
    names = ("runner.py", "manual_sdk.py", "b1_gripper.py", "b1_pika_trace.py")
    actual = {name: sha(base / "b1_pika_full_trace_installed_1201" / name) for name in names}
    assert actual == receipt["changed_files"]
    assert sha(base/"gate1127/original/bus.py") == receipt["unchanged"]["bus.py"]
    assert sha(base/"gate1127/candidate/b1_placement.py") == receipt["unchanged"]["b1_placement.py"]
    return actual


def verify_sequence(placement):
    ready = plan(wrist_xy=[2, 0], overhead_near=True, height=2, wrist_height=2, height_ready=True)
    far = plan(wrist_xy=[12, 0], overhead_near=True, height=2, wrist_height=2, height_ready=True)
    high = plan(wrist_xy=[2, 0], overhead_near=True, height=11, wrist_height=11)
    uncertain = plan(wrist_xy=[2, 0], overhead_near=True, height=11, wrist_height=4)
    clipped = plan(overhead_near=True, edge_direction=[-1, 0], height=2, height_ready=True)
    assert far.displacement[2] == clipped.displacement[2] == uncertain.displacement[2] == 0
    assert high.displacement.tolist() == [0, 0, -4] and not high.ready
    assert all(not state.ready for state in (far, high, uncertain, clipped)) and ready.ready

    def trace(ticks):
        gate = placement()
        return [gate.next_goal(1_000_000_000 + tick * 1_000_000, True, (0, 0, 0), 66.7,
                               vision=dict(stamp=1_000_000_000 + tick * 1_000_000, aligned=state.ready))
                for tick, state in ticks]

    clear = trace([(0, ready), (33, ready), (66, clipped), (99, ready), (132, ready), (165, ready)])
    gap = trace([(0, ready), (33, ready), (100, ready), (133, ready), (166, ready)])
    assert clear == [None, None, None, None, None, 35] and gap == [None, None, None, None, 35]
    return dict(alignment_precedes_descent=True, missing_wrist_resets=True, gap_resets=True, required_frames=3)


def main(base):
    root = Path(__file__).parents[1]
    paths = dict(field=base/"b1_coupled_field_private.json", features=base/"b1_shared_height_features_private.json",
                 old=base/"b1_shared_height_final_trace_private.json", truth=base/"b1_wrist_relative_height/surface_frames_private.json",
                 reference=base/"b1_wrist_resume_descent/outcomes.json", expert_feedback=base/"b1_coupled_expert_q_private.json")
    field, features, old, truth, reference, measured = (read(path) for path in paths.values())
    field_report = read(root/"piper_b1_approach_field_20261201/evidence.json")
    assert field["log_sha256"] == field_report["log_sha256"]
    station = verify_guards(base, root)
    relative = module(base/"b1_height_preview_1201/payload/b1_height_relative.py")
    kin = base/"repeat_alignment_review/fit_gripper.py"
    assert sha(kin) == field_report["kinematics_sha256"]
    flange = module(kin).flange
    current = field["rows"][0]
    arm = flange(np.rad2deg(current["q"][:6]))
    tool = arm[:3, :3].T @ (current["xyz"] - arm[:3, 3])
    placement = module(base/"gate1127/candidate/b1_placement.py").B1Placement
    sys.path.insert(0, str(base/"gate1127/original"))
    from bus import bounded_target

    return dict(field=simulate_field(field, flange, tool, placement, bounded_target),
                expert=simulate_expert(features, old, truth, reference["cases"], relative, placement,
                                       measured, flange, tool, bounded_target),
                source_hashes={name: sha(path) for name, path in paths.items()}, fixed_station_hashes=station,
                sequence_checks=verify_sequence(placement))


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
