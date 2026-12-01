"""Select an above-contact approach pose from verified wrist views."""

from collections import deque

import cv2
import numpy as np

from b1_coupled_approach import joint_horizon, tcp
from bus import LIMITS, bounded_target


VIEW_SPEED_MM_S = 22.0
VIEW_RATE_RAD_S = np.deg2rad(20.0)


def visible_wood(rgb, estimate):
    """Independently check that the current overhead estimate overlaps visible wood."""
    crop = cv2.cvtColor(np.ascontiguousarray(rgb[250:453, 125:355]), cv2.COLOR_RGB2LAB)
    mask = cv2.inRange(crop, (55,123,134), (205,144,165))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    _, _, parts, centers = cv2.connectedComponentsWithStats(mask)
    matches = []
    for (_, _, width, height, area), center in zip(parts[1:], centers[1:]):
        if not (20 <= width <= 57 and 18 <= height <= 57 and 300 <= area <= 2100 and area >= .58*width*height):
            continue
        point = center + [125,250]
        if np.linalg.norm(point-estimate) <= 12.0:
            matches.append(point)
    return matches[0] if len(matches) == 1 else None


class WristReference:
    def __init__(self, config):
        self.refs = config["references"]
        self.floor = config["approach_floor_mm"]
        self.history = deque(maxlen=3)
        self.block = None
        self.goal = None
        self.completed = False

    def select(self, block, q, previous, flange, tool):
        anchor, _ = tcp(previous, flange, tool)
        if not self.floor+10 <= anchor[2] <= 105 or not 12 <= np.linalg.norm(anchor[:2]-block) <= 48:
            return None
        nearby = [(float(np.linalg.norm(block-np.asarray(ref["contact"][:2]))), ref) for ref in self.refs]
        nearby = [(d, ref) for d, ref in nearby if d <= 22]
        if len(nearby) < 3:
            return None
        limits = np.deg2rad(np.asarray(LIMITS))
        for error, ref in sorted(nearby, key=lambda item: item[0]+abs(item[1]["xyz"][2]-37.0)*.6):
            if error > 15:
                continue
            nominal = np.r_[ref["q"], q[6]]
            xy_shift = block-np.asarray(ref["contact"][:2])
            try:
                goal = joint_horizon(nominal, np.r_[8*xy_shift,0], flange, tool, steps=1)[0]
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.any(goal[:6] < limits[:,0]) or np.any(goal[:6] > limits[:,1]):
                continue
            points = tcp(np.linspace(previous, goal, num=16), flange, tool)[0]
            if (points[:,2].min() >= self.floor and np.max(np.linalg.norm(points[:,:2]-block,axis=1)) <= 52
                    and np.max(abs(goal[:6]-q[:6])) <= np.deg2rad(28)):
                return goal
        return None

    def observe(self, stamp, block, native, q, previous, flange, tool, wrist_ok):
        if wrist_ok:
            self.completed = self.completed or self.goal is not None
            self.goal = self.block = None
            self.history.clear()
            return None, "use_wrist"
        if self.completed:
            return None, "use_wrist"
        if self.goal is not None:
            if block is None or np.linalg.norm(block-self.block) > 10:
                return self.goal, "hold_reference_conflict"
            return self.goal, "wrist_reference"
        if block is None or not native:
            self.history.clear()
            return None, "awaiting_overhead_color"
        if self.history and not 0 < stamp-self.history[-1][0] <= 50_000_000:
            self.history.clear()
        self.history.append((stamp, block))
        if len(self.history) < 3:
            return None, "awaiting_overhead_color"
        points = np.asarray([item[1] for item in self.history])
        if np.linalg.norm(np.ptp(points, axis=0)) > 3:
            return None, "overhead_unstable"
        location = np.median(points,axis=0)
        goal = self.select(location, q, previous, flange, tool)
        if goal is None:
            return None, "reference_outside_coverage"
        self.block, self.goal = location, goal
        return goal, "wrist_reference"

    def step(self, q, previous, dt, flange, tool):
        target = np.asarray(previous, dtype=float)
        delta = self.goal-target
        delta[6] = 0
        seconds = min(max(dt, 0.0), .04)
        delta *= min(1, VIEW_RATE_RAD_S*seconds/max(np.max(abs(delta)), 1e-10))
        start, _ = tcp(target, flange, tool)
        actual, _ = tcp(q, flange, tool)
        if np.linalg.norm(start-actual) > 3.5 or np.max(abs(target[:6]-q[:6])) > np.deg2rad(1.4):
            return target, "hold_reference_lead"
        if np.linalg.norm(delta[:6]) < 1e-8:
            return target, "hold_reference_wrist"
        for scale in (1.,.5,.25):
            proposal = target + scale*delta
            pose, _ = tcp(proposal, flange, tool)
            if (pose[2] < self.floor-1e-6 or np.linalg.norm(pose-start) > VIEW_SPEED_MM_S*seconds
                    or np.linalg.norm(pose-actual) > 3.5 or np.max(abs(proposal[:6]-q[:6])) > np.deg2rad(1.4)):
                continue
            regular = bounded_target(proposal, q, target, min(seconds,.025), b3_tracking=True, arm_only=True)
            if np.allclose(regular, proposal[:6], rtol=0, atol=1e-10):
                return proposal, "wrist_reference"
        return target, "hold_reference_lead"
