"""Adapt the existing B1 prediction before it reaches the unchanged command guard."""

import hashlib
import json
from pathlib import Path

import numpy as np

from b1_coupled_approach import joint_horizon, plan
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
        self.install_observer()

    def install_observer(self):
        self.observer = HeightObserver(self.profile_sha256)

    def predict_recorded(self, pixels, query, stamp):
        if query["gripper_phase"] != "approach":
            return self.baseline(pixels, query, stamp)
        if query["execution"] != self.execution:
            if self.execution is not None:
                self.install_observer()
            self.execution = query["execution"]
        wrist = np.ascontiguousarray(pixels[1, :, :, ::-1])
        jobs = (self.workers.submit(self.observer.edge_data, wrist),
                self.workers.submit(self.observer.visible_face, wrist))
        baseline = self.baseline(pixels, query, stamp)
        prepared = tuple(job.result() for job in jobs)
        if len(self.model.history) != 8:
            return baseline
        return self.adapt(baseline, query["q"], stamp, wrist, prepared)

    def adapt(self, baseline, q, stamp, wrist, prepared):
        aligner = self.model.aligner
        flange, tool = aligner.flange, np.asarray(aligner.par["tip"], dtype=float)
        transform = flange(np.degrees(q[:6]))
        xyz = transform[:3, 3] + transform[:3, :3] @ tool
        original = self.model.visual
        visual = dict(original, aligned=False)
        uv = original.get("block_uv") if original.get("stamp") == stamp else None
        overhead = None
        height = {}
        wrist_xy = None
        edge = None
        if uv is not None:
            overhead = np.r_[uv, 1.0] @ self.table_map - xyz[:2]
            observed = dict(original, distance_mm=float(np.linalg.norm(overhead)))
            height = self.observer.update(stamp, wrist, q, transform, xyz.tolist(), observed, prepared,
                                          include_geometry=True)
            frame = height["geometry"]
            if height["wrist_ok"] and frame["pixels"] is not None:
                x, _ = features(frame, "fused")
                wrist_xy = np.array([vector(fit, np.asarray(x)) for fit in self.calibration["xy_fits"]])
            side = visual.get("confirmed_side")
            if side in ("bottom", "left", "right"):
                edge = table_direction(transform[:3, :3], self.model.camera, side)
        selected_height = height.get("relative_height_mm")
        if height.get("height_source") == "settled_wrist":
            selected_height = height["wrist_height_mm"]
        goal = plan(wrist_xy=wrist_xy, overhead_xy=overhead, overhead_near=height.get("overhead_ok", False),
                    edge_direction=edge, height=selected_height, wrist_height=height.get("wrist_height_mm"),
                    height_ready=height.get("height_source") is not None)
        knots = joint_horizon(q, goal.displacement, flange, tool, steps=1)
        diagnostic = dict(phase=goal.phase, planned_eight_step_mm=goal.displacement.tolist(),
                          wrist_xy_mm=wrist_xy.tolist() if wrist_xy is not None else None,
                          relative_height_mm=selected_height, height_source=height.get("height_source"),
                          wrist_source=height.get("wrist_source"), geometric_ready=goal.ready)
        visual.update(stamp=stamp, aligned=goal.ready, coupled_approach=diagnostic)
        self.model.visual = visual
        self.model.trace["coupled_approach"] = diagnostic
        return [*knots[0, :6].tolist(), baseline[6]]
