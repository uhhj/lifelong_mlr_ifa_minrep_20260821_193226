"""Advance B1 horizontal targets from the last accepted joint command."""

import numpy as np

from b1_coupled_approach import XY_READY_MM, capped, joint_horizon, tcp
from bus import bounded_target


COARSE_DISTANCE_MM = 28.0
COARSE_SPEED_MM_S = 18.0
MAX_CARTESIAN_LEAD_MM = 3.0
COARSE_CARTESIAN_LEAD_MM = 4.0
MAX_JOINT_LEAD_RAD = np.deg2rad(1.4)
MAX_PREFLIGHT_DT_S = 0.025
Z_TOLERANCE_MM = 0.25
WRIST_WAIT_EXIT_MM = 12.0


class ApproachMotion:
    def __init__(self):
        self.locked_z = None
        self.waiting_for_wrist = False

    def predict(self, goal, q, previous, dt, overhead, flange, tool):
        measured, _ = tcp(q, flange, tool)
        anchor, _ = tcp(previous, flange, tool)
        if goal.phase == "descend":
            self.locked_z = None
            return joint_horizon(q, goal.displacement, flange, tool, steps=1)[0], "descend"

        distance = float(np.linalg.norm(overhead)) if overhead is not None else None
        if distance is None or distance > WRIST_WAIT_EXIT_MM:
            self.waiting_for_wrist = False
        elif distance <= XY_READY_MM and goal.phase == "hold_wrist":
            self.waiting_for_wrist = True

        if self.locked_z is None:
            self.locked_z = float(anchor[2])
        phase = goal.phase
        if self.waiting_for_wrist and phase == "align_overhead":
            phase = "hold_wrist"
        if not phase.startswith("align_"):
            return self.hold(previous, anchor, phase)

        lead_cap = MAX_CARTESIAN_LEAD_MM
        travel = goal.displacement[:2]/8
        if phase == "align_overhead":
            # Convert the image measurement to one fixed table point before
            # measuring its error from the last accepted command.
            toward = measured[:2] + overhead - anchor[:2]
            limit = float(np.linalg.norm(travel))
            if distance > COARSE_DISTANCE_MM:
                phase = "align_coarse"
                lead_cap = COARSE_CARTESIAN_LEAD_MM
                limit = COARSE_SPEED_MM_S * min(max(dt, 0.0), 0.05)
            travel = capped(toward, limit)
        elif phase == "align_wrist":
            toward = measured[:2] + goal.displacement[:2] - anchor[:2]
            travel = capped(toward, float(np.linalg.norm(travel)))

        dt_check = min(max(dt, 0.0), MAX_PREFLIGHT_DT_S)
        for scale in (1.0, 0.5, 0.25):
            desired = np.r_[anchor[:2]+scale*travel, self.locked_z]
            # A measured pose outside the lead envelope can pause the target.
            # Projecting the target back onto that pose would reverse it.
            if np.linalg.norm(desired[:2]-measured[:2]) > lead_cap:
                continue
            proposal = joint_horizon(previous, (desired-anchor)*8, flange, tool, steps=1)[0]
            if np.max(np.abs(proposal[:6]-np.asarray(q[:6]))) > MAX_JOINT_LEAD_RAD:
                continue
            projected = bounded_target(proposal, q, previous, dt_check, b3_tracking=True, arm_only=True)
            if np.allclose(projected, proposal[:6], rtol=0, atol=1e-10):
                return proposal, phase
        return self.hold(previous, anchor, "hold_joint_limit")

    def hold(self, previous, anchor, phase):
        if abs(anchor[2]-self.locked_z) > Z_TOLERANCE_MM:
            raise ValueError("B1 横移无法保持已锁定高度")
        return np.asarray(previous, dtype=float), phase
