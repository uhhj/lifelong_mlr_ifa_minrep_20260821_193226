"""Causal, shared relative-height check for direct and supplemented wrist frames."""

from collections import deque

import numpy as np


MAX_GAP_NS = 50_000_000
BLOCK_WIDTH_MM = 35.0
MOVING_UPPER_MM = 7.0
SETTLED_UPPER_MM = 8.0
LOWER_MM = -8.0
WINDOW = 3
SETTLED_SPAN_MM = .7
MAX_ESTIMATOR_DISAGREEMENT_MM = 5.0


def features(row, variant):
    """Build current-frame features relative to the observed wooden face."""
    x, y, w, h, left, right = row["pixels"]
    px, py, z = row["xyz"]
    ux, uy, uz = row["up"]
    scale = BLOCK_WIDTH_MM / w
    center = (x + w / 2 - 355) * scale
    top = (y - 350) * scale
    jaw_y = [(tip[1] - y) * scale if tip is not None else 0.0 for tip in (left, right)]
    visible = [float(tip is not None) for tip in (left, right)]
    pose = [(px - 350) / 25, (py - 80) / 25, 25 * ux, 25 * uy, 25 * uz]
    optical = [top, center, 100 * scale, *jaw_y, *visible, min(h / w, 1.6), float(row["source"] == "supplement")]
    if variant == "plane":
        return pose, z
    if variant == "wrist":
        return [*pose[2:], *optical], 0.0
    if variant == "fused":
        return [*pose, *optical, z], z
    raise ValueError(variant)


def fit(features, labels, where, penalty):
    center = features.mean(axis=0)
    size = np.maximum(features.std(axis=0), 0.15)
    design = np.c_[np.ones(len(features)), (features - center) / size]
    _, indices, counts = np.unique(where, return_inverse=True, return_counts=True)
    base_weights = len(where) / (len(counts) * counts[indices])
    shrink = np.diag([0.0] + [penalty] * (design.shape[1] - 1))
    weights = base_weights.copy()
    for _ in range(5):
        coef = np.linalg.solve(design.T @ (design * weights[:, None]) + shrink, design.T @ (labels * weights))
        residual = abs(design @ coef - labels)
        weights = base_weights * np.minimum(1.0, 4.0 / np.maximum(residual, 1e-6))
    return dict(center=center.tolist(), size=size.tolist(), coef=coef.tolist())


def vector(model, features):
    coef = np.asarray(model["coef"])
    return (features - model["center"]) / model["size"] @ coef[1:] + coef[0]


def estimate(model, row):
    if row is None or row["pixels"] is None or not row["source"]:
        return None
    x, reference = features(row, model["variant"])
    return float(reference + vector(model, np.asarray(x)))


class RelativeHeight:
    def __init__(self, moving_model, wrist_model):
        self.moving_model = moving_model
        self.wrist_model = wrist_model
        self.observations = deque(maxlen=WINDOW)
        self.last_stamp = None

    def update(self, stamp, row):
        if self.last_stamp is not None and not 0 < stamp - self.last_stamp <= MAX_GAP_NS:
            self.observations.clear()
        self.last_stamp = stamp
        moving = estimate(self.moving_model, row)
        wrist = estimate(self.wrist_model, row)
        if moving is None or wrist is None:
            self.observations.clear()
            return None, None, False, None
        z = row["xyz"][2]
        self.observations.append((row["xyz"], z - moving, z - wrist))
        # Convert older measurements to the current jaw Z before pooling.
        xyz, moving_reference, wrist_reference = zip(*self.observations)
        height = z - float(np.median(moving_reference))
        alternate = z - float(np.median(wrist_reference))
        settled = len(xyz) == WINDOW and float(np.ptp(xyz, axis=0).max()) <= SETTLED_SPAN_MM
        if LOWER_MM <= height <= MOVING_UPPER_MM:
            return height, alternate, settled, "primary"
        if (settled and LOWER_MM <= alternate <= SETTLED_UPPER_MM
                and abs(height - alternate) <= MAX_ESTIMATOR_DISAGREEMENT_MM):
            return height, alternate, settled, "settled_wrist"
        return height, alternate, settled, None
