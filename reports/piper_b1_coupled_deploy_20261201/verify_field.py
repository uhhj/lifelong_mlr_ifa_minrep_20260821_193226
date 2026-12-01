"""Test the staged inference adapter on saved images and simulated grasp evidence."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(work, station, run):
    sys.path.insert(0, str(station))
    from b1_coupled_approach import joint_horizon, tcp
    from b1_coupled_live import CoupledPredictor
    from b1_placement import B1Placement
    from bus import bounded_target

    log = work / "policy_runs" / (run + ".jsonl")
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    sent = [row for row in rows if row.get("sent") is not None]
    profile = rows[0]["policy"]
    directory = log.parent / rows[0]["capture_dir"]
    [fk] = [work / path for path, digest in profile["alignment"]["files"].items()
            if path.endswith("/fit_gripper.py") and sha(work / path) == digest]
    spec = importlib.util.spec_from_file_location("archived_fk", fk)
    geom = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geom)
    p = geom.flange(np.degrees(sent[0]["q"][:6]))
    tool = p[:3, :3].T @ (sent[0]["tip_xyz_mm"] - p[:3, 3])
    camera = json.loads((station / "wrist_camera.json").read_bytes())
    calibration = sha(station / "b1_coupled_calibration.json")
    constants = ast.parse((station / "runner.py").read_text(encoding="utf-8"))
    pinned = next(row.value for row in constants.body if isinstance(row, ast.Assign) and any(
                  isinstance(t, ast.Name) and t.id == "B1_COUPLED_CALIBRATION" for t in row.targets))
    assert ast.literal_eval(pinned) == calibration
    model = SimpleNamespace(aligner=SimpleNamespace(flange=geom.flange, par={"tip": tool}),
                            camera=camera, trace={}, history=range(8))

    def baseline(pixels, query, stamp):
        model.visual = query["archive_visual"]
        model.trace = {}
        return query["archive_prediction"]

    model.predict_recorded = baseline
    cv2.setNumThreads(1)
    phases, cost, derived_age, z_align, first_knot_error = Counter(), [], [], [], []
    gate = B1Placement()
    with ThreadPoolExecutor(max_workers=2) as workers:
        adapter = CoupledPredictor(model, profile["sha256"], calibration, workers)
        for row in sent:
            q, stamp = row["q"], row["stamp"]
            image = cv2.imread(str(directory / row["images"]["model"]))
            assert image is not None and image.shape == (480, 1280, 3)
            rgb = np.ascontiguousarray(np.stack((image[:, :640], image[:, 640:]))[..., ::-1])
            query = dict(q=q, execution=1, gripper_phase="approach", archive_visual=row["grasp_alignment"],
                         archive_prediction=row["p"])
            t0 = perf_counter_ns()
            prediction = adapter.predict_recorded(rgb, query, stamp)
            effective = (perf_counter_ns() - t0) / 1e6
            cost.append(effective)
            derived_age.append(effective + (row["send_started_ns"] - stamp) / 1e6)
            diag = model.trace["coupled_approach"]
            assert model.visual["coupled_approach"] == diag and model.visual["stamp"] == stamp
            phases[diag["phase"]] += 1
            assert prediction[6] == row["p"][6]
            expected = joint_horizon(q, diag["planned_eight_step_mm"], geom.flange, tool)[0]
            first_knot_error.append(float(np.max(np.abs(prediction[:6] - expected[:6]))))
            request = bounded_target(prediction, q, q, 1/30, b3_tracking=True, arm_only=True)
            before = tcp(q, geom.flange, tool)[0]
            after = tcp(request, geom.flange, tool)[0]
            if diag["phase"].startswith("align_"):
                z_align.append(abs(after[2] - before[2]))
            goal = gate.next_goal(stamp, row["close_intent"], before, q[6], vision=model.visual)
            assert goal is None
        assert phases == Counter(align_overhead=80, align_edge=108)
        assert max(z_align) < 0.05 and max(first_knot_error) < 1e-9

        # Inject qualified wrist readings into the actual adapter to exercise the
        # descent and closure paths that the failed real archive never reached.
        stub_pixel = [280, 320, 110, 130, None, None]
        adapter.calibration["xy_fits"] = [dict(center=[0]*15, size=[1]*15, coef=[2]+[0]*15),
                                           dict(center=[0]*15, size=[1]*15, coef=[0]*16)]
        relative = 11.0

        def observation(stamp, wrist, q, transform, xyz, visual, prepared, *, include_geometry):
            return dict(wrist_ok=True, geometry=dict(xyz=xyz, up=transform[2,:3].tolist(), source="direct", pixels=stub_pixel),
                        overhead_ok=True, relative_height_mm=relative, wrist_height_mm=relative,
                        height_source=None if relative > 7 else "primary", wrist_source="direct")

        adapter.observer.update = observation
        base_query = dict(query, archive_visual=dict(query["archive_visual"], confirmed_side=None))
        clean = B1Placement()
        outcomes = []
        for k in range(5):
            relative = 11.0 if k < 2 else 3.0
            stamp = row["stamp"] + (k + 1) * 33_000_000
            base_query["archive_visual"]["stamp"] = stamp
            prediction = adapter.predict_recorded(rgb, base_query, stamp)
            if k < 2:
                assert model.visual["coupled_approach"]["phase"] == "descend"
                assert abs(tcp(prediction, geom.flange, tool)[0][2] - before[2] + 0.5) < 1e-5
            else:
                assert model.visual["aligned"] and model.visual["coupled_approach"]["phase"] == "ready"
            outcomes.append(clean.next_goal(stamp, True, before, q[6], vision=model.visual))
        assert outcomes == [None, None, None, None, 35.0]
        follow = dict(base_query, gripper_phase="carrying")
        assert adapter.predict_recorded(rgb, follow, stamp+33_000_000) == base_query["archive_prediction"]

    return dict(archive_sha256=sha(log), frames=len(sent), phases=phases, virtual_closes=0,
                max_align_z_error_mm=max(z_align), first_knot_max_error_rad=max(first_knot_error),
                synthetic_descent_then_three_frames=True,
                synthetic_post_grasp_passthrough=True,
                additional_ms=dict(median=float(np.median(cost)), p95=float(np.percentile(cost, 95)), maximum=max(cost)),
                prior_sample_age_plus_additional_ms=dict(p95=float(np.percentile(derived_age,95)), maximum=max(derived_age),
                    over_100_ms=sum(v >= 100 for v in derived_age),
                    over_100_sample_indices=[i for i, value in enumerate(derived_age) if value >= 100]))


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]), indent=2, allow_nan=False))
