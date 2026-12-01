"""Generate B1 approach targets from current observations and acknowledged commands."""

import hashlib
import json
from pathlib import Path

import numpy as np

from b1_alignment_gate import OVERHEAD_TOLERANCE_MM
from b1_approach_motion import ApproachMotion
from b1_coupled_approach import plan, tcp
from b1_height_preview import HeightObserver
from b1_height_relative import features, vector
from wrist_cue import table_direction


class CoupledPredictor:
    def __init__(self, model, profile_sha256, calibration_sha256, workers):
        self.model = model
        self.baseline = model.predict_recorded
        self.profile_sha256 = profile_sha256
        self.workers = workers
        raw = Path(__file__).with_name("b1_coupled_calibration.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != calibration_sha256:
            raise ValueError("B1 联动标定文件校验失败")
        self.calibration = json.loads(raw)
        if self.calibration["profile_sha256"] != profile_sha256:
            raise ValueError("B1 联动标定与当前权重不匹配")
        self.table_map = np.asarray(self.calibration["overhead_matrix"])
        self.execution = None
        self.approaching = False
        self.reset_approach()

    def reset_approach(self):
        self.observer = HeightObserver(self.profile_sha256)
        self.motion = ApproachMotion()
        self.near_view = False

    def prepare_wrist(self, pixels):
        wrist = np.ascontiguousarray(pixels[1, :, :, ::-1])
        jobs = (self.workers.submit(self.observer.edge_data, wrist),
                self.workers.submit(self.observer.visible_face, wrist))
        return wrist, jobs

    def predict_recorded(self, pixels, query, stamp):
        if query["gripper_phase"] != "approach":
            if self.approaching:
                self.model.chunk = None
                self.approaching = False
            return self.baseline(pixels, query, stamp)
        self.approaching = True
        if query["execution"] != self.execution:
            if self.execution is not None:
                self.reset_approach()
            self.execution = query["execution"]
        pending = self.prepare_wrist(pixels) if self.near_view and len(self.model.history) >= 7 else None
        baseline = self.baseline(pixels, query, stamp)
        result = baseline
        if len(self.model.history) == 8:
            result = self.adapt(baseline, query, stamp, pixels, pending)
        if pending is not None:
            for job in pending[1]:
                job.result()
        if self.execution and len(self.model.history) == 8:
            # B1Predictor checks the next acknowledgement against last_result.
            # The guarded target now comes from this adapter, not the old plan.
            self.model.last_result = np.asarray(result, dtype=np.float32)
        return result

    def adapt(self, baseline, query, stamp, pixels, pending):
        q = query["q"]
        previous = query["previous_sent"] if query["execution"] else q
        last_stamp = query.get("previous_stamp")
        dt = (stamp-last_stamp)/1e9 if last_stamp else 1/30
        aligner = self.model.aligner
        flange, tool = aligner.flange, np.asarray(aligner.par["tip"], dtype=float)
        xyz, _ = tcp(q, flange, tool)
        transform = flange(np.degrees(q[:6]))
        original = self.model.visual
        visual = dict(original, aligned=False)
        uv = original.get("block_uv") if original.get("stamp") == stamp else None
        overhead = np.r_[uv, 1.0] @ self.table_map - xyz[:2] if uv is not None else None
        distance = float(np.linalg.norm(overhead)) if overhead is not None else None
        self.near_view = distance is not None and distance <= OVERHEAD_TOLERANCE_MM + 3
        height, wrist_xy, edge = {}, None, None
        if distance is not None:
            side = visual.get("confirmed_side")
            if side in ("bottom", "left", "right"):
                edge = table_direction(transform[:3, :3], self.model.camera, side)
            if distance <= OVERHEAD_TOLERANCE_MM:
                wrist, jobs = pending if pending is not None else self.prepare_wrist(pixels)
                observed = dict(original, distance_mm=distance)
                height = self.observer.update(stamp, wrist, q, transform, xyz.tolist(), observed,
                                              tuple(job.result() for job in jobs), include_geometry=True)
                frame = height["geometry"]
                if height["wrist_ok"] and frame["pixels"] is not None:
                    x, _ = features(frame, "fused")
                    wrist_xy = np.array([vector(fit, np.asarray(x)) for fit in self.calibration["xy_fits"]])
        selected_height = height.get("relative_height_mm")
        if height.get("height_source") == "settled_wrist":
            selected_height = height["wrist_height_mm"]
        goal = plan(wrist_xy=wrist_xy, overhead_xy=overhead, overhead_near=height.get("overhead_ok", False),
                    edge_direction=edge, height=selected_height, wrist_height=height.get("wrist_height_mm"),
                    height_ready=height.get("height_source") is not None)
        target, stage = self.motion.predict(goal, q, previous, dt, overhead, flange, tool)
        target_xyz, _ = tcp(target, flange, tool)
        diagnostic = dict(phase=stage, planned_eight_step_mm=goal.displacement.tolist(),
                          command_displacement_mm=(target_xyz-xyz).tolist(), locked_z_mm=self.motion.locked_z,
                          overhead_distance_mm=distance, wrist_processed=bool(height),
                          wrist_xy_mm=wrist_xy.tolist() if wrist_xy is not None else None,
                          relative_height_mm=selected_height, height_source=height.get("height_source"),
                          wrist_source=height.get("wrist_source"), geometric_ready=goal.ready)
        visual.update(stamp=stamp, aligned=goal.ready, coupled_approach=diagnostic)
        self.model.visual = visual
        self.model.trace["coupled_approach"] = diagnostic
        return [*target[:6].tolist(), baseline[6]]
