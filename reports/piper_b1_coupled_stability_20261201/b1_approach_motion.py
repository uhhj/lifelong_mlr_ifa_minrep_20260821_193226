"""Bounded horizontal progress and a fixed Cartesian Z for B1 alignment."""

import numpy as np

from b1_coupled_approach import capped, joint_horizon, tcp
from bus import bounded_target


COARSE_DISTANCE_MM = 28.0
COARSE_SPEED_MM_S = 18.0
MAX_CARTESIAN_LEAD_MM = 3.0
COARSE_CARTESIAN_LEAD_MM = 4.0
MAX_JOINT_LEAD_RAD = np.deg2rad(1.4)
MAX_PREFLIGHT_DT_S = 0.025
Z_TOLERANCE_MM = 0.25


class ApproachMotion:
    def __init__(self):
        self.locked_z = None

    def predict(self, goal, q, previous, dt, overhead, flange, tool):
        measured, _ = tcp(q, flange, tool)
        anchor, _ = tcp(previous, flange, tool)
        if goal.phase == "descend":
            self.locked_z = None
            return joint_horizon(q, goal.displacement, flange, tool, steps=1)[0], "descend"

        if self.locked_z is None:
            self.locked_z = float(anchor[2])
        requested = np.r_[measured[:2]+goal.displacement[:2]/8, self.locked_z]
        if not goal.phase.startswith("align_"):
            requested[:2] = anchor[:2]
        phase = goal.phase
        if goal.phase == "align_overhead" and np.linalg.norm(overhead) > COARSE_DISTANCE_MM:
            toward = measured[:2] + overhead - anchor[:2]
            requested[:2] = anchor[:2] + capped(toward, COARSE_SPEED_MM_S * min(max(dt, 0.0), 0.05))
            phase = "align_coarse"
        lead_cap = COARSE_CARTESIAN_LEAD_MM if phase == "align_coarse" else MAX_CARTESIAN_LEAD_MM
        requested[:2] = measured[:2] + capped(requested[:2]-measured[:2], lead_cap)
        dt_check = min(max(dt, 0.0), MAX_PREFLIGHT_DT_S)

        # Screen the same position/rate envelope used by the command guard. If a
        # lateral step would be split by the joint limiter, shrink it in Cartesian
        # coordinates to keep the horizontal plane instead of clipping axes here.
        travel = requested[:2]-anchor[:2]
        for scale in (1.0, 0.5, 0.25, 0.0):
            desired = np.r_[anchor[:2]+scale*travel, self.locked_z]
            proposal = joint_horizon(previous, (desired-anchor)*8, flange, tool, steps=1)[0]
            if np.max(np.abs(proposal[:6]-np.asarray(q[:6]))) > MAX_JOINT_LEAD_RAD:
                continue
            projected = bounded_target(proposal, q, previous, dt_check, b3_tracking=True, arm_only=True)
            if not np.allclose(projected, proposal[:6], rtol=0, atol=1e-10):
                continue
            return proposal, phase if scale else "hold_joint_limit"
        # Keep a previously accepted setpoint only if its locked height is still
        # credible. The existing command guard still owns dispatch and STOP.
        if abs(anchor[2]-self.locked_z) > Z_TOLERANCE_MM:
            raise ValueError("B1 横移无法保持已锁定高度")
        return np.asarray(previous, dtype=float), "hold_joint_limit"
