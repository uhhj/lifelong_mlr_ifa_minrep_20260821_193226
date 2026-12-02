"""Use the existing Pika USB feedback review with streamed ODE opening targets."""
import math
import time
from b1_gripper import B1Gripper
from pika_limits import PIKA_MAX_WIDTH_MM, PIKA_TRACKING_LIMIT_MM


class StreamGripper(B1Gripper):
    def send_width(self, width, stamp, deadline_ns):
        if not math.isfinite(width) or not 0 <= width <= PIKA_MAX_WIDTH_MM:
            raise ValueError("ODE 夹爪目标超出硬件行程")
        self.verify_feedback()
        now = time.monotonic_ns()
        if now < self.ready_after_ns or now > deadline_ns:
            raise ValueError("Pika 尚未稳定或本次预测已过期")
        if self.last_target == width:
            return False
        fields = dict(goal_mm=width, prediction_ns=stamp)
        self.trace.record("pika_target_write_start", **fields)
        try:
            written = self.device.set_gripper_distance(width)
        except Exception:
            self.trace.record("pika_target_write_end", outcome="exception", **fields)
            raise
        self.trace.record("pika_target_write_end", outcome="sent" if written else "failed", **fields)
        if not written:
            raise OSError("Pika SDK 绝对开度写入失败")
        self.bounds = (max(0., width - PIKA_TRACKING_LIMIT_MM),
                       min(PIKA_MAX_WIDTH_MM, width + PIKA_TRACKING_LIMIT_MM))
        self.last_target = width
        return True
