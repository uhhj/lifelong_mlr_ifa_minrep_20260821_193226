"""B1 jaw command state, shared by the ROS sender and the block fixture. Units are mm."""
import math
OPEN_MM = 66.
CLOSE_MM = 35.
MIN_INTERVAL_NS = 2_000_000_000

class Binary17:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sent = None
        self.intent = None
        self.last_write_ns = None

    def confirm_open_start(self, observed):
        if not math.isfinite(observed) or abs(observed-OPEN_MM)>1:
            raise ValueError("initial width not at open target")
        self.sent = self.intent = OPEN_MM
        self.last_write_ns = None

    def next_target(self, width, now_ns, *, trusted):
        if self.sent is None:
            raise RuntimeError("fresh open start required")
        if not math.isfinite(width):
            raise ValueError("nonfinite policy opening")
        if width < 50.:
            self.intent = CLOSE_MM
        elif width > 55.:
            self.intent = OPEN_MM
        if (not trusted or self.intent == self.sent or
                (self.last_write_ns is not None and now_ns-self.last_write_ns < MIN_INTERVAL_NS)):
            return None
        return self.intent

    def written(self, target, written_ns):
        if target != self.intent or target == self.sent:
            raise ValueError("unexpected USB target acknowledgment")
        if self.last_write_ns is not None and written_ns-self.last_write_ns < MIN_INTERVAL_NS:
            raise ValueError("position interval below verified single-write regime")
        self.sent = target
        self.last_write_ns = written_ns


class Binary17Preview:
    """Record virtual edges for one uninterrupted history; has no device or writer."""

    def __init__(self):
        self.channel = Binary17()
        self.session = None
        self.previous_stamp = None

    def observe(self, session, stamp, predicted_mm, measured_mm):
        if (session != self.session or self.previous_stamp is None or
                not 0 < stamp - self.previous_stamp <= 100_000_000):
            self.channel.reset()
        self.session = session
        self.previous_stamp = stamp
        if self.channel.sent is None:
            if not math.isfinite(measured_mm) or abs(measured_mm - OPEN_MM) > 1:
                return {"ready": False, "virtual_goal_mm": None}
            self.channel.confirm_open_start(measured_mm)
        goal = self.channel.next_target(predicted_mm, stamp, trusted=True)
        if goal is not None:
            self.channel.written(goal, stamp)
        return {"ready": True, "virtual_goal_mm": goal}
