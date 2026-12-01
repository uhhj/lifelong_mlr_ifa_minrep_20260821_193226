"""Gate an above-contact observation move using current, clipped wrist edges."""

from collections import deque

import numpy as np

from b1_coupled_approach import joint_horizon, tcp
from bus import bounded_target


FRAME_GAP_NS = 50_000_000
MAX_OVERHEAD_GAP_MM = 14.0
NEIGHBOR_RADIUS_MM = 20.0
MIN_NEIGHBORS = 3
MIN_CONTACT_CLEARANCE_MM = 24.0
UP_AGREEMENT = np.cos(np.deg2rad(18.0))
OBSERVATION_SPEED_MM_S = 12.0
MAX_OBSERVATION_LEAD_MM = 2.5


def clipped_face(box, opening):
    if box is None or not np.isfinite(box).all() or not np.isfinite(opening):
        return None
    x, y, width, height = box
    center = x+width/2
    clearance = min(42., max(0., (opening-35.)/2-2.)*width/35.)
    if (not 90 <= width <= 200 or not 373 <= y <= 432 or y+height < 474
            or clearance <= 0 or abs(center-355) > clearance):
        return None
    return np.array([center, y, width])


class WristHandover:
    def __init__(self, references):
        self.contacts = np.asarray(references["contact_xy_z"], dtype=float)
        self.views = np.asarray(references["view_z_up"], dtype=float)
        self.minimum = float(references["highest_contact_z"]) + MIN_CONTACT_CLEARANCE_MM
        self.history = deque(maxlen=3)
        self.observing = False

    def view_height(self, block, up):
        gap = np.linalg.norm(self.contacts[:, :2]-block, axis=1)
        selected = (gap <= NEIGHBOR_RADIUS_MM) & (self.views[:, 1:] @ up >= UP_AGREEMENT)
        if selected.sum() < MIN_NEIGHBORS:
            return None
        return max(self.minimum, float(np.median(self.views[selected, 0])))

    def observe(self, stamp, *, xyz, up, opening, block, face, supported, wrist_ok):
        if wrist_ok or block is None or np.linalg.norm(block-xyz[:2]) > MAX_OVERHEAD_GAP_MM:
            self.history.clear()
            self.observing = False
            return None, "use_original"
        evidence = clipped_face(face, opening)
        if evidence is None:
            self.history.clear()
            return None, "missing_current_edges"
        height = self.view_height(block, up)
        if height is None or xyz[2] <= height + MAX_OBSERVATION_LEAD_MM:
            self.history.clear()
            return None, "outside_observation_height"
        if self.history and not 0 < stamp-self.history[-1][0] <= FRAME_GAP_NS:
            self.history.clear()
        self.history.append((stamp, evidence, np.asarray(block), clipped_face(supported, opening) is not None))
        if len(self.history) < 3 or not any(item[3] for item in self.history):
            return None, "awaiting_current_edges"
        observed = [item[1] for item in self.history]
        xy = [item[2] for item in self.history]
        if np.any(np.ptp(observed, axis=0) > [12., 30., 15.]) or np.linalg.norm(np.ptp(xy, axis=0)) > 3.0:
            return None, "unstable_observation"
        self.observing = True
        return height, "observe_wrist"


def conflicting_edge(edge, overhead):
    return edge is not None and overhead is not None and float(edge @ overhead) < -2.0


def observation_target(q, previous, dt, floor, flange, tool):
    """Hold the previous XY and tool orientation while approaching an observation height."""
    measured, _ = tcp(q, flange, tool)
    anchor, _ = tcp(previous, flange, tool)
    step = min(0.5, OBSERVATION_SPEED_MM_S*max(dt, 0.0), anchor[2]-floor)
    if (step <= 0 or np.linalg.norm(anchor[:2]-measured[:2]) > 3.0
            or abs(anchor[2]-measured[2]) > MAX_OBSERVATION_LEAD_MM):
        return np.asarray(previous), False
    for scale in (1.0, .5, .25):
        dz = -step*scale
        if abs(anchor[2]+dz-measured[2]) > MAX_OBSERVATION_LEAD_MM:
            continue
        new = joint_horizon(previous, [0., 0., 8*dz], flange, tool, steps=1)[0]
        if np.max(abs(new[:6]-q[:6])) > np.deg2rad(1.4):
            continue
        guarded = bounded_target(new, q, previous, min(dt, .025), b3_tracking=True, arm_only=True)
        if np.allclose(new[:6], guarded, atol=1e-10, rtol=0):
            return new, True
    return np.asarray(previous), False
