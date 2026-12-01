"""Offline B1 approach adapter. Inputs are measured geometry and current camera evidence."""

from dataclasses import dataclass

import numpy as np


XY_READY_MM = 8.0
XY_EIGHT_STEP_MM = 6.88
EDGE_EIGHT_STEP_MM = 4.0
Z_EIGHT_STEP_MM = 4.0
LOWER_MM = -8.0
UPPER_MM = 7.0
HEIGHT_AGREEMENT_MM = 5.0


@dataclass(frozen=True)
class Approach:
    phase: str
    displacement: np.ndarray
    ready: bool = False


def capped(vector, limit):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length):
        raise ValueError("Invalid B1 alignment estimate")
    return vector * (limit / length) if length > limit else vector


def plan(*, wrist_xy=None, overhead_xy=None, overhead_near=False, edge_direction=None,
         height=None, wrist_height=None, height_ready=False):
    """Choose one axis group for a bounded, replannable eight-step horizon."""
    hold = np.zeros(3)
    if wrist_xy is not None:
        vector = np.asarray(wrist_xy, dtype=float)
        if vector.shape != (2,) or not np.isfinite(vector).all():
            raise ValueError("Invalid B1 metric wrist displacement")
        if np.linalg.norm(vector) > XY_READY_MM:
            return Approach("align_wrist", np.r_[capped(vector, XY_EIGHT_STEP_MM), 0.0])
        if not overhead_near:
            return Approach("hold_view_conflict", hold)
        if height_ready and height is not None and LOWER_MM <= height <= UPPER_MM:
            return Approach("ready", hold, True)
        if (height is not None and wrist_height is not None and height > UPPER_MM
                and abs(height - wrist_height) <= HEIGHT_AGREEMENT_MM):
            return Approach("descend", np.array([0.0, 0.0, -min(Z_EIGHT_STEP_MM, height - UPPER_MM)]))
        return Approach("hold_height", hold)
    if edge_direction is not None:
        direction = np.asarray(edge_direction, dtype=float)
        if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-5):
            raise ValueError("Invalid B1 wrist edge direction")
        return Approach("align_edge", np.r_[EDGE_EIGHT_STEP_MM * direction, 0.0])
    if overhead_xy is not None and np.linalg.norm(overhead_xy) > XY_READY_MM:
        return Approach("align_overhead", np.r_[capped(overhead_xy, XY_EIGHT_STEP_MM), 0.0])
    return Approach("hold_wrist", hold)


def tcp(q, flange, tool):
    pose = flange(np.rad2deg(np.asarray(q)[..., :6]))
    return pose[..., :3, 3] + pose[..., :3, :3] @ tool, pose[..., :3, :3]


def joint_horizon(q, displacement, flange, tool):
    """Retarget around measured six-axis posture with tool orientation held fixed."""
    q = np.asarray(q, dtype=float)
    start, rotation = tcp(q, flange, tool)
    knots = start + np.arange(1, 9)[:, None] * np.asarray(displacement) / 8
    targets = np.repeat(q[None, :], 8, axis=0)

    def residual(angles, goal):
        xyz, current = tcp(angles, flange, tool)
        delta = rotation.T @ current
        skew = np.stack((delta[...,2,1] - delta[...,1,2], delta[...,0,2] - delta[...,2,0],
                         delta[...,1,0] - delta[...,0,1]), axis=-1)
        return np.concatenate((xyz - goal, 50 * skew), axis=-1)

    step = 1e-6
    samples = np.eye(6) * step
    if np.linalg.norm(displacement) == 0:
        return targets
    for index, goal in enumerate(knots):
        angles = targets[index - 1, :6].copy() if index else q[:6].copy()
        for _ in range(12):
            error = residual(angles[None, :], goal)[0]
            if np.linalg.norm(error) < 1e-6:
                break
            jacobian = ((residual(angles + samples, goal) - error) / step).T
            update = np.linalg.solve(jacobian.T @ jacobian + 1e-5 * np.eye(6), jacobian.T @ error)
            angles -= capped(update, 0.08)
        _, solved_rotation = tcp(angles, flange, tool)
        if (np.linalg.norm(residual(angles[None, :], goal)) > 0.05
                or np.linalg.norm(rotation-solved_rotation) > 0.001):
            raise ValueError("B1 approach pose cannot be reconstructed")
        targets[index, :6] = angles
    return targets


def step(goal, q, stamp, placement, *, flange, tool, intent):
    """Generate the joint horizon and use the existing three-frame closure gate."""
    if placement.phase != "approach":
        raise ValueError("B1 approach adapter only accepts the pre-grasp phase")
    xyz, _ = tcp(q, flange, tool)
    joints = joint_horizon(q, goal.displacement, flange, tool)
    close = placement.next_goal(stamp, intent, xyz, q[6], vision=dict(stamp=stamp, aligned=goal.ready))
    return joints, close
