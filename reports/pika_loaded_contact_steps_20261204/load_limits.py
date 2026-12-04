"""Evaluate the two specified contact limits on complete motor reports.
The sustained-current candidate is evaluated offline. Temperature is also available
as an immediate guard for the next bench invocation.
"""
from math import isfinite

def valid_temperature_stop(report):
    fields=report["motorstatus"]
    return max(fields["DriverTemp"],fields["MotorTemp"]) > 55

class SustainedCurrent:
    def __init__(self):
        self.above_since_ns=None
        self.previous_ns=None

    def update(self, stamp_ns, current_ma):
        if not isfinite(current_ma):
            raise ValueError("complete, finite feedback required")
        if self.previous_ns is not None:
            if stamp_ns < self.previous_ns:
                raise ValueError("out of order motor feedback")
            if stamp_ns-self.previous_ns >= 25_000_000:
                raise ValueError("feedback timeout; preserve independent stop")
        self.previous_ns=stamp_ns
        if abs(current_ma) <= 1300:
            self.above_since_ns=None
            return False
        if self.above_since_ns is None:
            self.above_since_ns=stamp_ns
        return stamp_ns-self.above_since_ns >= 200_000_000
