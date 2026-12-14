"""Recent real pairs only. Never synthesize pixels or tell the watchdog a prediction was made."""
from i1_schedule import HISTORY, latest_window, seq_of, stamp_of

class Reacquire:
    def __init__(self):
        self.warm=False
        self.pending=None
        self.recovery=None
        self.last=0

    def choose(self,groups,previous):
        self.recovery=None
        window=latest_window(groups,previous)
        if not window:return []
        # Original warmup is unchanged. Once warm, a short suffix cannot be used
        # as policy input. Leave the controller alive on its own watchdog clock.
        if len(window)<HISTORY and self.warm:
            if self.pending is None:
                self.pending=dict(last_prediction_stamp=self.last,
                    first_short=stamp_of(window[-1]),pair=seq_of(window[-1]),
                    real_suffix=len(window))
            return []
        if len(window)==HISTORY:
            self.warm=True
            if self.pending is not None:
                self.recovery=dict(self.pending,new_start=stamp_of(window[0]),
                                   new_end=stamp_of(window[-1]))
                self.pending=None
            self.last=stamp_of(window[-1])
        return window
