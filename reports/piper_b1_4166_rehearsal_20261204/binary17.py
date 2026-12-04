"""Sparse binary jaw intent for the native six-axis preview. All openings are in mm."""
import math

OPEN_MM = 66.0
CLOSE_MM = 41.0
CLOSE_BELOW_MM = 50.0
OPEN_ABOVE_MM = 55.0
CONFIRM_FRAMES = 3
MIN_INTERVAL_NS = 2_000_000_000

class Binary17:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sent = None
        self.intent = None
        self.last_write_ns = None
        self.previous_sample_ns = None
        self.candidate = None
        self.count = 0

    def confirm_open_start(self, observed):
        if not math.isfinite(observed) or abs(observed - OPEN_MM) > 1:
            raise ValueError("initial width not at open target")
        self.reset()
        self.sent = self.intent = OPEN_MM

    def next_target(self, width, now_ns, *, trusted):
        if self.sent is None:
            raise RuntimeError("fresh open start required")
        if not math.isfinite(width):
            raise ValueError("nonfinite policy opening")
        if self.previous_sample_ns is not None and not 0 < now_ns - self.previous_sample_ns <= 100_000_000:
            self.count = 0
            self.candidate = None
            self.intent = self.sent
        self.previous_sample_ns = now_ns
        side = None
        if trusted:
            if width < CLOSE_BELOW_MM:
                side = CLOSE_MM
            elif width > OPEN_ABOVE_MM:
                side = OPEN_MM
        if side is None:
            self.count = 0
            self.candidate = None
            if not trusted:
                self.intent = self.sent
                return None
        else:
            self.count = self.count + 1 if side == self.candidate else 1
            self.candidate = side
            if self.count >= CONFIRM_FRAMES:
                self.intent = side
        if self.intent == self.sent or (self.last_write_ns is not None and now_ns - self.last_write_ns < MIN_INTERVAL_NS):
            return None
        return self.intent

    def written(self, target, written_ns):
        if target != self.intent or target == self.sent:
            raise ValueError("unexpected target acknowledgement")
        if self.last_write_ns is not None and written_ns - self.last_write_ns < MIN_INTERVAL_NS:
            raise ValueError("position interval below verified single-write regime")
        self.sent = target
        self.last_write_ns = written_ns


class ReleaseFeedback:
    """Assess a real 66 mm write using accepted, enabled feedback on the write clock."""
    def __init__(self, actual_open_write_ns):
        self.issued = actual_open_write_ns
        self.last = self.stable = None
        self.complete = False

    def observe(self, ns, width, speed, *, accepted, enabled):
        if self.complete:
            return True
        if not accepted or not enabled or ns <= self.issued or not all(map(math.isfinite, (width, speed))):
            self.stable = None
            return False
        if self.last is not None and not 0 < ns-self.last < 25_000_000:
            self.stable = None
            if ns <= self.last:
                return False
        self.last = ns
        if abs(width-OPEN_MM) > 1. or abs(speed) >= .1:
            self.stable = None
            return False
        if self.stable is None:
            self.stable = ns
        self.complete = ns-self.stable >= 100_000_000
        return self.complete


class Binary17Preview:
    def __init__(self):
        self.channel = Binary17()
        self.session = self.previous_stamp = None

    def observe(self, session, stamp, predicted_mm, measured_mm):
        if session != self.session or self.previous_stamp is None or not 0 < stamp-self.previous_stamp <= 100_000_000:
            self.channel.reset()
        self.session, self.previous_stamp = session, stamp
        result = dict(ready=False, virtual_goal_mm=None, physical_release_confirmed=None)
        if self.channel.sent is None:
            if not math.isfinite(measured_mm) or abs(measured_mm-OPEN_MM) > 1:
                return result
            self.channel.confirm_open_start(measured_mm)
        goal = self.channel.next_target(predicted_mm, stamp, trusted=True)
        if goal is not None:
            self.channel.written(goal, stamp)
        return dict(result, ready=True, virtual_goal_mm=goal)
