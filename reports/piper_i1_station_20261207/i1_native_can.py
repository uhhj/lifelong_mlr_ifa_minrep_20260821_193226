"""PiPER I1 seven-axis path with native CAN gripper feedback and commands."""

import math

from agilex_arm import AgileXArm, number
from bus import State, bounded_target


MAX_WIDTH_MM = 100.0
SMALL_WIDTH_MM = 70.0
GRIPPER_FEEDBACK_ID = 0x2A8
GRIPPER_ENABLED = 0x40


class I1CanState(State):
    def __init__(self, now):
        super().__init__(now)
        self.observed_large_gripper = False

    def ready(self, now):
        super().ready(now)
        if self.widths[-1][2] != GRIPPER_ENABLED:
            raise ValueError("原生 CAN 夹爪未使能，请现场确认")
        if not self.observed_large_gripper:
            raise ValueError("等待原生 CAN 夹爪回报大于 70 mm 的示教开度")


class I1CanArm(AgileXArm):
    def _observe(self, state, cid, stamp, wall):
        if cid != GRIPPER_FEEDBACK_ID:
            return super()._observe(state, cid, stamp, wall)

        report = self.interface.GetArmGripperMsgs_V3()
        feedback = report.gripper_state
        if report.time_stamp != wall or number(feedback.mode) != 0:
            raise ValueError("缺少新鲜的原生 CAN 夹爪开度反馈")

        width_mm = feedback.grippers_val / 1000
        status = number(feedback.status_code) & 0x7F
        if not 0 <= width_mm <= MAX_WIDTH_MM:
            raise ValueError("原生 CAN 夹爪实测开度超出保护范围")
        if state.active and status != GRIPPER_ENABLED:
            raise RuntimeError("原生 CAN 夹爪状态异常")
        if status in (0, GRIPPER_ENABLED) and width_mm > SMALL_WIDTH_MM:
            state.observed_large_gripper = True
        # The CAN field reports torque rather than current. Keep the fourth slot empty.
        state.widths.append((stamp, width_mm, status, None))

    def command(self, target, receipt):
        if (len(target) != 7 or not all(map(math.isfinite, target))
                or not 0 <= target[6] <= MAX_WIDTH_MM):
            raise ValueError("无效的 I1 六轴或原生 CAN 夹爪目标")
        joints = [round(math.degrees(q) * 1000) for q in target[:6]]
        self._call(receipt, 3, self.interface.JointCtrl, *joints)
        self._call(receipt, 1, self.interface.GripperCtrl_V3, round(target[6] * 1000), 1000, 1, 0)


def bounded_i1_target(prediction, measured, previous, dt, **options):
    return bounded_target(prediction, measured, previous, dt,
                          gripper_max_width_mm=MAX_WIDTH_MM, **options)
