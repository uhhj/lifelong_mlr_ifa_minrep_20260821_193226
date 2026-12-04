"""Load-specific checks. The upstream Boundary continues to enforce drive, reversal and 25 ms guards."""
import math
from statistics import median

class BlockHold:
    def __init__(self):
        self.started = None
        self.contact_mm = None
        self.samples = []
        self.confirm = []

    def sample(self, t, width, speed, current):
        if not all(math.isfinite(x) for x in (t,width,speed,current)):
            raise ValueError("invalid trusted sample")
        if abs(current) >= 1000:
            raise ValueError("measured motor current reached configured 1 A")
        # The empty 35-mm run settled as wide as 35.515 mm. Demand a distinguishable contact plateau.
        near = 35.6 <= width <= 41.0
        if self.started is None:
            if not near or abs(speed)>.10:
                self.confirm.clear()
                return False
            self.confirm.append((t,width))
            while len(self.confirm)>1 and t-self.confirm[1][0]>.20:
                self.confirm.pop(0)
            if t-self.confirm[0][0]<.20 or max(v for _,v in self.confirm)-min(v for _,v in self.confirm)>.35:
                return False
            self.started=t
            self.contact_mm=median(v for _,v in self.confirm)
        if not near or abs(width-self.contact_mm)>.75 or abs(speed)>.20:
            raise ValueError("grip moved from the observed contact plateau")
        self.samples.append((t,width,current))
        return t-self.started>=8.

    def summary(self):
        if len(self.samples)<2 or self.samples[-1][0]-self.started<8:
            raise ValueError("incomplete hold")
        currents=sorted(abs(s[2]) for s in self.samples)
        return dict(seconds=self.samples[-1][0]-self.started,frames=len(currents),
                    width_range=[min(x[1] for x in self.samples),max(x[1] for x in self.samples)],
                    abs_current_median_ma=median(currents),abs_current_max_ma=currents[-1])
