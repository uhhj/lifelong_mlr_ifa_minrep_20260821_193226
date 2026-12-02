"""Additional wrist-only lateral observation for the shared B1 approach."""
from collections import deque

import numpy as np

from b1_height_relative import BLOCK_WIDTH_MM
from shared_approach import SharedLocator, Target, XY_READY_MM
from shared_station import SharedTrial, build_policy
from small_face import SmallFaceTrack
from wrist_cue import table_direction


class SmallFaceLocator(SharedLocator):
    def clear_small(self):
        self.small_track = SmallFaceTrack()
        self.small_offsets = deque(maxlen=3)

    def reset(self):
        super().reset()
        self.clear_small()

    def observe(self, stamp, overhead, wrist, proposal, stock, face, rotation, xyz, opening, prepared):
        original = super().observe(stamp, overhead, wrist, proposal, stock, face,
                                   rotation, xyz, opening, prepared)
        if original.source != 'unknown':
            self.clear_small()
            return original
        tips = prepared[:2]
        observation = self.small_track.observe(stamp, wrist, tips)
        axis = table_direction(rotation, self.camera, 'right')
        if observation is None or axis is None:
            self.small_offsets.clear()
            return original
        center, width, _ = observation
        jaw_u = (tips[0][0] + tips[1][0]) / 2
        delta = float((center[0] - jaw_u) * BLOCK_WIDTH_MM / width)
        if self.small_offsets and (np.sign(delta) != np.sign(self.small_offsets[-1])
                                   or abs(delta - self.small_offsets[-1]) > 6):
            self.small_offsets.clear()
        self.small_offsets.append(delta)
        if len(self.small_offsets) < 3:
            return original
        residual = float(np.median(self.small_offsets))
        if abs(residual) <= XY_READY_MM:
            return original
        # This evidence supplies one lateral component. The existing edge-only route
        # caps the eight-step displacement at 4 mm and cannot authorize closure.
        return Target(np.asarray(xyz[:2]) + residual * axis, False, 'small_wrist_lateral', axis,
                      residual, original.overhead_state, None, True)


class SmallFaceTrial(SharedTrial):
    def __init__(self, profile):
        super().__init__(profile)
        self.locator = SmallFaceLocator(self.table_map, self.camera)

    def predict_recorded(self, pixels, query, stamp):
        if self.execution != int(query['execution']):
            self.locator.clear_small()
        return super().predict_recorded(pixels, query, stamp)

    def route_for(self, target):
        route = super().route_for(target)
        if target.source == 'small_wrist_lateral':
            return (*route, 'small_face')
        return route
