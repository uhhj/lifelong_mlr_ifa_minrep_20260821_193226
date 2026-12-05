"""Bounded, OFF-only confirmation after the position-command producer exits."""
class ConfirmOff:
    def __init__(self, start):
        self.start = start
        self.last = self.still = None
        self.corrective = None
        self.count = 0

    def sample(self, t, status, speed, valid):
        if self.last is not None and (t < self.last or t-self.last >= .025):
            self.still = None
        self.last = t
        self.count += 1
        if not valid or status != "0x00" or speed != 0:
            self.still = None
            if valid and status == "0x40" and self.corrective is None:
                self.corrective = t
                return "off"
            return "wait"
        if self.still is None:
            self.still = t
        if t-self.start >= 1.0 and t-self.still >= .500:
            return "confirmed"
        return "wait"
