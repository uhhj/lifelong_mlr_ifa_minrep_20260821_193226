"""Recheck the proposed handover, original close gate and two failed runs."""

from collections import Counter
import gzip
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from build import REPORTS, build, read


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(root, target):
    receipt = build(root, target)
    sys.path[:0] = [str(target), str(root / "b1_height_preview_1201/payload"),
                    str(root / "gate1127/original"), str(root / "gate1127/wrist_update")]
    from b1_coupled_approach import plan, tcp
    from b1_coupled_live import CoupledPredictor
    from b1_wrist_handover import WristHandover, conflicting_edge, observation_target, OBSERVATION_SPEED_MM_S
    from bus import bounded_target

    source = read(root / "b1_wrist_handover_field_private.json")
    early = read(REPORTS / "piper_b1_approach_field_20261201/evidence.json")["log_sha256"]
    recent = read(REPORTS / "piper_b1_stability_field_20261201/evidence.json")["archive_hashes"]["main"]
    assert {entry["main_sha256"] for entry in source.values()} == {early, recent}
    kin = root / "repeat_alignment_review/fit_gripper.py"
    assert {entry["kin_sha256"] for entry in source.values()} == {hashlib.sha256(kin.read_bytes()).hexdigest()}
    table = read(target / "b1_wrist_handover.json")
    flange = load(kin, "b1_handover_flange").flange
    gate_class = load(root / "gate1127/candidate/b1_placement.py", "original_placement").B1Placement
    failed = {}
    for run, archive in source.items():
        handover = WristHandover(table)
        results, good = Counter(), []
        for row in archive["frames"]:
            height, label = handover.observe(row["stamp"], xyz=np.asarray(row["xyz"]), up=row["up"], opening=row["q"][6],
                    block=np.asarray(row["block"]) if row["block"] is not None else None, face=row.get("face"),
                    supported=row["support"], wrist_ok=row["wrist_ok"])
            results[label] += 1
            if height is not None:
                good.append((row, height))
        older = archive["main_sha256"] == early
        conflict = sum(conflicting_edge(np.asarray(r["direction"]), np.asarray(r["overhead_delta_mm"]))
                       for r in read(root / "b1_coupled_field_private.json")["rows"] if r["direction"] is not None) if older else 0
        expected = 0 if older else 24
        assert len(good) == expected and not any(row["aligned"] for row in archive["frames"])
        failed[run] = dict(frames=len(archive["frames"]), status=results, qualified_observation_frames=len(good),
                           old_conflicting_signed_cues=conflict, source_hash=archive["main_sha256"])
        if good:
            latest = run
            first, floor = good[0]
            remaining = max(0, 6.3-first["t"])
            reachable = remaining*OBSERVATION_SPEED_MM_S
            failed[run].update(first_candidate_s=first["t"], observation_floor_mm=floor,
                               remaining_time_s=remaining, ideal_remaining_descent_upper_bound_mm=reachable,
                               measured_height_above_floor_mm=first["xyz"][2]-floor,
                               first_face_candidate_s=next(row["t"] for row in archive["frames"] if row.get("face") is not None),
                               first_edge_supported_face_s=next(row["t"] for row in archive["frames"] if row["support"] is not None),
                               ideal_latest_start_for_floor_s=6.3-(first["xyz"][2]-floor)/OBSERVATION_SPEED_MM_S,
                               qualified_final_grasp_frames=sum(row["aligned"] for row in archive["frames"]))
            assert reachable < first["xyz"][2]-floor

    raw = read(root / "b1_stability_compact_trial_private.json")["capture"]["main"]
    payload = gzip.decompress(base64.b64decode(raw["gzip_base64"], validate=True))
    assert hashlib.sha256(payload).hexdigest() == raw["sha256"] == recent
    rows = [json.loads(line) for line in payload.splitlines()]
    source_rows = [r for r in rows if "sent" in r]
    profile = rows[0]["policy"]
    firstrow = source_rows[0]
    frame = flange(np.degrees(firstrow["q"][:6]))
    tool = frame[:3, :3].T @ (firstrow["tip_xyz_mm"]-frame[:3, 3])

    def baseline(pixels, query, stamp):
        model.visual = dict(query["visual"], stamp=stamp)
        model.trace = {}
        return query["recorded_prediction"]

    model = SimpleNamespace(history=range(8), aligner=SimpleNamespace(flange=flange, par={"tip": tool}),
                            predict_recorded=baseline, last_result=None, chunk=None)
    worker = SimpleNamespace(submit=lambda *_: SimpleNamespace(result=lambda: None))
    adapter = CoupledPredictor(model, profile["sha256"], rows[0]["b1_coupled_approach"]["calibration_sha256"], worker)
    gate = gate_class()
    pixels = np.zeros((2,480,640,3), dtype=np.uint8)
    commands = Counter()
    previous = firstrow["q"]
    before_stamp = 0
    max_axis_error, max_one_step = 0.0, 0.0
    for observed, actual in zip(source[latest]["frames"], source_rows, strict=True):
        assert observed["stamp"] == actual["stamp"]

        def frozen(*args, **kwargs):
            return dict(observed_face=observed.get("face"), observation_support=observed["support"], geometry={"pixels": None},
                        wrist_ok=observed["wrist_ok"], overhead_ok=True, wrist_source=observed["source"], height_source=None)

        adapter.observer.update = frozen
        q = observed["q"]
        stamp = observed["stamp"]
        options = dict(q=q, execution=1, gripper_phase="approach", previous_sent=previous, previous_stamp=before_stamp,
                       visual=actual["grasp_alignment"], recorded_prediction=actual["p"])
        proposed = adapter.predict_recorded(pixels, options, stamp)
        goal = model.visual["coupled_approach"]
        phase = goal["phase"]
        dt = (stamp-before_stamp)/1e9 if before_stamp else 1/30
        dispatched = [*bounded_target(proposed, observed["at_send"], previous, dt, b3_tracking=True, arm_only=True), q[6]]
        assert np.allclose(dispatched[:6], proposed[:6], rtol=0, atol=1e-8)
        shift = tcp(dispatched, flange, tool)[0]-tcp(previous, flange, tool)[0]
        if phase == "observe_wrist":
            max_axis_error = max(max_axis_error, float(np.linalg.norm(shift[:2])))
            max_one_step = max(max_one_step, float(abs(shift[2])))
            assert -0.501 <= shift[2] < 0 and tcp(dispatched, flange, tool)[0][2] >= goal["observation_floor_mm"]-1e-6
        assert gate.next_goal(stamp, True, observed["xyz"], q[6], vision=model.visual) is None
        commands[phase] += 1
        previous, before_stamp = dispatched, stamp
    assert commands["observe_wrist"] > 0 and max_axis_error < 1e-5

    recorded = next(row for row in source[latest]["frames"]
                    if row["support"] is not None and row["stamp"] == first["stamp"])
    xyz = np.asarray(recorded["xyz"])
    params = dict(xyz=xyz, up=recorded["up"], opening=recorded["q"][6], block=np.asarray(recorded["block"]),
                  face=recorded["face"], supported=recorded["support"], wrist_ok=False)
    fixture = WristHandover(table)
    for n, overrides, accepted in (
        (0, {}, False), (1, {}, False), (2, {"face": None}, False),
        (3, {}, False), (4, {}, False), (5, {}, True),
        (9, {}, False), (10, {}, False), (11, {}, True),
        (12, {"block": xyz[:2]+[25., 0.]}, False),
        (13, {"xyz": np.r_[xyz[:2], floor+1.]}, False),
        (14, {"up": -np.asarray(recorded["up"])}, False),
        (15, {"wrist_ok": True}, False),
    ):
        v, _ = fixture.observe(9_000_000_000+n*33_000_000, **(params | overrides))
        assert (v is not None) == accepted
    q = recorded["q"]
    below_floor_q, moved = observation_target(q,q,1/30,xyz[2]+1,flange,tool)
    assert not moved and np.array_equal(below_floor_q, q)

    # Apply the saved, explicitly conflicting low-stage cue through the adapter.
    low_archive = next(v for v in source.values() if v["main_sha256"] == early)
    low = next(r for r in low_archive["frames"] if r["side"] == "bottom" and r["xyz"][2] < floor)
    low_visual = {"confirmed_side": "bottom", "block_uv":
                  ((np.asarray(low["block"])-adapter.table_map[2]) @ np.linalg.inv(adapter.table_map[:2])).tolist()}
    model.camera = read(root / "gate1127/round_1128/station/wrist_camera.json")
    adapter.observer.update = lambda *a, **kw: dict(geometry={"pixels":None}, wrist_ok=False)
    adapter.motion.locked_z = None
    low_q = low["q"]
    low_target = adapter.predict_recorded(pixels, dict(q=low_q, previous_sent=low_q, previous_stamp=0, execution=1,
        gripper_phase="approach", visual=low_visual, recorded_prediction=low_q), low["stamp"])
    assert model.visual["coupled_approach"]["phase"] == "hold_view_conflict" and low_target == low_q

    # The independent recorded expert feature windows retain their original
    # qualification; a positive freeze fixture validates the downstream gate.
    features = read(root / "b1_shared_height_features_private.json")
    original_wrist_frames = 0
    for subset in features["replay"].values():
        for episode in subset.values():
            handover = WristHandover(table)
            for row in episode:
                if row["pixels"] is None:
                    continue
                height, reason = handover.observe(row["stamp"], xyz=np.asarray(row["xyz"]), up=row["up"], opening=66.,
                    block=np.asarray(row["xyz"][:2]), face=row["pixels"][:4], supported=None, wrist_ok=True)
                assert height is None and reason == "use_original"
                original_wrist_frames += 1
    wrist = plan(wrist_xy=[2., 0.], overhead_near=True, height=3, wrist_height=3, height_ready=True)
    gate = gate_class()
    events = [gate.next_goal(9_000_000_000+j*33_000_000, True, [0,0,0], 66.,
                             vision=dict(stamp=9_000_000_000+j*33_000_000, aligned=allowed))
              for j, allowed in enumerate((True, True, False, wrist.ready, wrist.ready, wrist.ready))]
    assert events == [None, None, None, None, None, 35.0]

    return receipt | dict(field=failed, integrated_phase_counts=commands, fixed_feedback=True,
                          max_observation_step_mm=max_one_step, max_observation_xy_error_mm=max_axis_error,
                          existing_qualified_wrist_frames_untouched=original_wrist_frames,
                          regression_episodes={k: len(v) for k,v in features["replay"].items()},
                          rejected_missing_stale_far_low_wrong_pose=True, conflicting_low_cue_holds=True,
                          virtual_close_in_failed_runs=0, original_three_frame_fixture=events,
                          deployed=False, hardware_started=False)


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
