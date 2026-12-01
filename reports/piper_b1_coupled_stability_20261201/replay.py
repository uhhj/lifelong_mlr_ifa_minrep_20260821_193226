"""Offline B1 timing, trajectory and protection checks on the saved field run."""

import ast
import base64
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from build import assemble


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(record):
    data = base64.b64decode(record["base64"], validate=True)
    assert len(data) == record["bytes"] and sha(data) == record["sha256"]
    return [json.loads(line) for line in data.splitlines()]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pair_replay(rows, runner_source):
    from b1_pairing import select_pair, stamp

    penultimate, last = rows[-2:]
    after_last_dispatch = penultimate["stamp"] + 72_000_000
    old = penultimate["cameras"]
    fresh = last["cameras"]
    cameras = ("external", "wrist")
    # The middle images were not archived. Put test records at the midpoint of
    # the measured endpoint timestamps and keep their original sequence slots.
    middle = {k: dict(sequence=old[k]["sequence"]+1,
                      host_monotonic_ns=(old[k]["host_monotonic_ns"]+fresh[k]["host_monotonic_ns"])//2)
              for k in cameras}
    buffers = [[middle[k], fresh[k]] for k in cameras]
    latest_only = [[fresh[k]] for k in cameras]
    t = penultimate["stamp"]
    pick = select_pair(buffers, t, after_last_dispatch)
    second = select_pair(latest_only, stamp(pick), after_last_dispatch)
    without = select_pair(latest_only, t, after_last_dispatch)
    stale = select_pair(buffers, t, t+90_000_000)
    assert pick == tuple(middle[k] for k in cameras)
    assert second == without == stale == tuple(fresh[k] for k in cameras)
    assert 0 < stamp(pick)-t <= 70_000_000 and 0 < stamp(second)-stamp(pick) <= 70_000_000
    assert stamp(without)-t > 70_000_000
    tree = ast.parse(runner_source)
    infer = next(node for node in tree.body if getattr(node, "name", None) == "infer_loop")
    guards = ast.unparse(infer)
    assert "stamp - last > 70000000" in guards and "0 <= time.monotonic_ns() - stamp <= FRESH_NS" in guards
    return dict(historical_gap_ms=(stamp(without)-t)/1e6, synthetic_bridge_ms=[(stamp(pick)-t)/1e6,
                (stamp(second)-stamp(pick))/1e6], synthetic_bridge_age_ms=(after_last_dispatch-stamp(pick))/1e6,
                missing_keeps_reset=True, stale_keeps_reset=True, guards_preserved=True)


def servo_fit(sent):
    q = np.asarray([r["measured_at_send"][:6] for r in sent])
    p = np.asarray([r["sent"][:6] for r in sent])
    dt = np.diff(np.asarray([r["send_started_ns"] for r in sent], dtype=np.int64)) / 1e9
    lead = p[:-1] - q[:-1]
    velocity = np.diff(q, axis=0) / dt[:, None]
    train = len(dt) * 2 // 3
    active = np.flatnonzero(np.degrees(np.ptp(q, axis=0)) >= 0.2)
    gain, bias = np.full(6, 12.0), np.zeros(6)
    for axis in active:
        g, b = np.linalg.lstsq(np.c_[lead[:train, axis], np.ones(train)], velocity[:train, axis], rcond=None)[0]
        assert 0 < g < 40
        gain[axis], bias[axis] = g, b
    velocity_model = lead * gain + bias
    error = np.degrees(np.abs(velocity[train:,active] - velocity_model[train:,active]))
    return gain, bias, dict(fit_axes=(active+1).tolist(), fit_intervals=train, validation_intervals=len(dt)-train,
                            validation_velocity_mae_deg_s=float(np.mean(error)),
                            max_observed_lead_deg=float(np.max(np.abs(np.degrees(lead)))))


def geometry_replay(sent, table, flange, tool, bounded):
    from b1_approach_motion import ApproachMotion
    from b1_coupled_approach import plan, tcp

    motion = ApproachMotion()
    timestamps = [row["stamp"] for row in sent]
    matrix = np.asarray(table["overhead_matrix"])
    axes, error, observed_drift, candidate_leads, wrist_work = [], [], [], [], []
    for index, row in enumerate(sent):
        q = row["q"]
        measured, _ = tcp(q, flange, tool)
        dest = np.r_[row["grasp_alignment"]["block_uv"], 1.0] @ matrix
        overhead = dest-measured[:2]
        choice = plan(overhead_xy=overhead)
        # The previous dispatched trajectory belongs to the first field trial and
        # already drifted in Z. For a shadow lock test, use a candidate accepted
        # anchor and keep the real observation only for the shape of the drift.
        if index == 0:
            previous = q
            locked = measured[2]
        else:
            # Restart each independent XY window on the locked plane at the
            # current measured XY, so archived motion isn't accumulated as a prediction.
            from b1_coupled_approach import joint_horizon
            delta = np.array([0.0, 0.0, locked-measured[2]])
            previous = joint_horizon(q, 8*delta, flange, tool, steps=1)[0]
        dt = (row["stamp"] - timestamps[index-1])/1e9 if index else 1/30
        target, phase = motion.predict(choice, q, previous, dt, overhead, flange, tool)
        guarded = bounded(target, q, previous, dt, b3_tracking=True, arm_only=True)
        end, _ = tcp(guarded, flange, tool)
        error.append(abs(end[2]-locked))
        axes.append(phase)
        candidate_leads.append(float(np.linalg.norm(end[:2]-measured[:2])))
        observed_drift.append(float(measured[2]-locked))
        wrist_work.append(bool(np.linalg.norm(overhead) <= 20))
    assert max(error) <= 0.25 and not any(wrist_work)
    return dict(frames=len(sent), phases=Counter(axes), maximum_locked_z_error_mm=max(error),
                original_z_drift_mm=observed_drift[-1], median_xy_lead_mm=float(np.median(candidate_leads)),
                metric_wrist_invocations=sum(wrist_work))


def simulate(sent, table, flange, tool, bounded, duration, gain, bias, scale, improved, camera_age_s):
    from b1_approach_motion import ApproachMotion
    from b1_coupled_approach import joint_horizon, plan, tcp

    dt = 1/30
    q = np.array(sent[0]["q"])
    previous = q.copy()
    start, _ = tcp(q, flange, tool)
    dest = np.r_[sent[0]["grasp_alignment"]["block_uv"], 1.0] @ np.asarray(table["overhead_matrix"])
    motion, observed = ApproachMotion(), [q.copy()]
    gap, max_lead, max_z = float(np.linalg.norm(dest-start[:2])), 0.0, 0.0
    threshold_time = None
    for tick in range(int(duration / dt)):
        # Replay the delay on the feedback input, not on the guard's measured
        # posture. Interpolate between simulator ticks at the observation time.
        image_index = max(0.0, tick-camera_age_s/dt)
        lo = int(image_index)
        high = min(lo+1, tick)
        position = image_index-lo
        image_q = (1-position)*observed[lo] + position*observed[high]
        x, _ = tcp(image_q, flange, tool)
        remaining = dest - x[:2]
        intent = plan(overhead_xy=remaining)
        target, _ = (motion.predict(intent, image_q, previous, dt, remaining, flange, tool) if improved
                     else (joint_horizon(image_q, intent.displacement, flange, tool, steps=1)[0], "original"))
        issued = bounded(target, q, previous, dt, b3_tracking=True, arm_only=True)
        previous = np.r_[issued, q[6]]
        max_lead = max(max_lead, float(np.degrees(abs(previous[:6]-q[:6]).max())))
        q = np.r_[q[:6] + (1-np.exp(-gain*scale*dt))*(previous[:6]-q[:6])+(bias*dt), q[6]]
        observed.append(q.copy())
        pose, _ = tcp(q, flange, tool)
        max_z = max(max_z, abs(float(pose[2]-start[2])))
        gap = float(np.linalg.norm(dest - pose[:2]))
        if threshold_time is None and gap <= 20:
            threshold_time = (tick+1)*dt
            break
    return dict(reached_20mm_at_s=threshold_time, final_estimated_gap_mm=gap, max_observed_z_drift_mm=max_z,
                ending_z_mm=float(tcp(q, flange, tool)[0][2]), maximum_target_lead_deg=max_lead)


def adapter_checks(base, candidate, row, flange, tool, profile, placement):
    sys.path.insert(1, str(base/"b1_height_preview_1201/payload"))
    sys.path.insert(2, str(base/"gate1127/wrist_update"))
    from b1_coupled_approach import tcp
    from b1_coupled_live import CoupledPredictor

    model = SimpleNamespace(history=range(8), trace={}, aligner=SimpleNamespace(flange=flange, par={"tip": tool}),
                            chunk="prior", last_result=None)
    def archived(pixels, query, stamp):
        model.trace = {}
        model.visual = dict(query["visual"], stamp=stamp)
        return row["p"]

    model.predict_recorded = archived
    jobs = []

    def submit(fn, image):
        jobs.append(fn.__name__)
        return SimpleNamespace(result=lambda: None)

    key = sha((candidate/"b1_coupled_calibration.json").read_bytes())
    controller = CoupledPredictor(model, profile["sha256"], key, SimpleNamespace(submit=submit))
    pixels = np.zeros((2,480,640,3), dtype=np.uint8)
    q = row["q"]
    opts = dict(q=q, previous_sent=q, execution=1, gripper_phase="approach", previous_stamp=0,
                visual=row["grasp_alignment"])
    stamp = row["stamp"]
    command = controller.predict_recorded(pixels, opts, stamp)
    first = model.visual["coupled_approach"]
    assert not jobs and first["phase"] == "align_coarse" and not model.visual["aligned"]
    assert np.max(np.abs(model.last_result-command)) < 1e-7
    assert abs(tcp(command, flange, tool)[0][2]-first["locked_z_mm"]) < 1e-6

    # Exercise descent, recovery and the post-grasp route with synthetic wrist
    # evidence. No native SDK, worker or camera is constructed by this check.
    config = controller.calibration
    config["xy_fits"] = [dict(center=[0]*15,size=[1]*15,coef=[v]+[0]*15) for v in (2,0)]
    xyz, _ = tcp(q, flange, tool)
    table = controller.table_map
    uv = (xyz[:2] + [2,0] - table[2]) @ np.linalg.inv(table[:2])
    opts["visual"] = dict(opts["visual"], block_uv=uv.tolist(), confirmed_side=None)
    relative = 11.0
    def synthetic(stamp, wrist, q, transform, xyz, vision, prepared, *, include_geometry):
        geometry = dict(xyz=xyz, up=transform[2,:3].tolist(), source="direct",
                        pixels=[280,320,110,130,None,None])
        return dict(geometry=geometry,wrist_ok=True,overhead_ok=True,relative_height_mm=relative,
                    wrist_height_mm=relative,height_source=None if relative>7 else "primary",wrist_source="direct")

    controller.observer.update = synthetic
    closure = placement()
    events = []
    for frame in range(5):
        relative = 11.0 if frame < 2 else 3.0
        stamp += 33_000_000
        result = controller.predict_recorded(pixels, opts, stamp)
        current = model.visual["coupled_approach"]
        if frame < 2:
            assert current["phase"] == "descend" and abs(tcp(result,flange,tool)[0][2]-xyz[2]+.5) < 1e-5
        events.append(closure.next_goal(stamp, True, xyz, q[6], vision=model.visual))
    assert events == [None,None,None,None,35.0]
    opts["gripper_phase"] = "carrying"
    assert controller.predict_recorded(pixels, opts, stamp+33_000_000) == row["p"] and model.chunk is None
    return dict(far_wrist_jobs=0, actual_adapter_ack=True, synthetic_descent=True,
                synthetic_close_after_three_frames=True, original_post_grasp_route=True)


def main(base, candidate):
    info = assemble(base, candidate)
    sys.path[:0] = [str(candidate), str(base/"gate1127/original")]
    from bus import bounded_target
    bundle = read(base/"b1_coupled_latest_field_private.json")["capture"]
    published = read(Path(__file__).parents[1]/"piper_b1_coupled_field_20261201/evidence.json")
    assert published["archive_hashes"] == {k: bundle[k]["sha256"] for k in ("main", "trace", "inputs")}
    main = unpack(bundle["main"])
    sent = [row for row in main if row.get("sent") is not None]
    inputs = [row for row in unpack(bundle["inputs"]) if row["mode_at_query"] == "execute"]
    fit_source = base/"repeat_alignment_review/fit_gripper.py"
    [kin_hash] = [v for p,v in main[0]["policy"]["alignment"]["files"].items() if p.endswith("/fit_gripper.py")]
    assert sha(fit_source.read_bytes()) == kin_hash
    flange = load(fit_source, "b1_fit").flange
    stance = flange(np.degrees(sent[0]["q"][:6]))
    tool = stance[:3,:3].T @ (sent[0]["tip_xyz_mm"]-stance[:3,3])
    config = read(candidate/"b1_coupled_calibration.json")
    station = read(Path(__file__).parents[1]/"piper_b1_coupled_deploy_20261201/evidence.json")
    placement_source = base/"gate1127/candidate/b1_placement.py"
    guard_source = base/"gate1127/original/bus.py"
    assert sha(placement_source.read_bytes()) == station["unchanged"][placement_source.name]
    assert sha(guard_source.read_bytes()) == station["unchanged"][guard_source.name]
    placement = load(placement_source, "b1_frozen_placement").B1Placement
    g, b, fit = servo_fit(sent)
    limit = main[0]["policy"]["duration"]
    median = float(np.median([(r["send_started_ns"]-r["stamp"])/1e9 for r in sent]))
    delays = {"field_median": median, "two_frame_delay": 2/30}
    trials = {label: {str(scale):simulate(sent, config, flange, tool, bounded_target, limit, g, b, scale, True, age)
                      for scale in (0.5, 1.0, 1.5)} for label, age in delays.items()}
    before = simulate(sent, config, flange, tool, bounded_target, published["motion_seconds"], g, b, 1.0, False, median)
    return dict(hashes=info, original_protected_logic_identical=True, original_field_hashes=published["archive_hashes"],
                pairing=pair_replay(inputs, (candidate/"runner.py").read_bytes()),
                field_shadow=geometry_replay(sent, config, flange, tool, bounded_target),
                integration=adapter_checks(base, candidate, sent[0], flange, tool, main[0]["policy"], placement),
                servo_simulation=dict(fit=fit, original_at_real_stop=before, candidate_by_response_gain=trials,
                                      candidate_limit_s=limit, simulated_image_age_ms={k:1000*v for k,v in delays.items()}))


if __name__ == "__main__":
    print(json.dumps(main(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))
