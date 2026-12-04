"""Bounded repeats of the last absolute target, only inside the empty gripper fixture."""
class NoMotionRetry:
    interval = .200
    max_repeats = 2

    def __init__(self):
        self.packet = None
        self.due = None
        self.moved = False
        self.quiet_since = None
        self.count = 0

    def begin(self, packet, start, goal, now):
        self.packet = packet
        self.start = start
        self.due = now + self.interval
        self.count = 0
        self.moved = abs(goal-start) <= 1.
        self.quiet_since = None

    def observed(self, width, speed, now):
        if self.packet is None:
            return
        if abs(width-self.start) > .5 or abs(speed) > .20:
            self.moved = True
        if abs(speed) >= .1:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = now

    def decision(self, now):
        if self.packet is None or self.moved or now < self.due:
            return None
        if self.quiet_since is None or now-self.quiet_since < .025:
            return None
        if self.count >= self.max_repeats:
            return "stop"
        return "repeat"

    def written(self, now):
        self.count += 1
        self.due = now + self.interval
