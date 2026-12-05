"""Per-feedback direction check shared by the bench transport and its supervisor."""
class ReverseGuard:
    def __init__(self):
        self.previous_fast_reverse = False
        self.exemptions = 0

    def trips(self, start, goal, previous, current, speed, *, complete=True):
        direction = 1 if goal > start else -1
        reverse_speed = -direction * speed
        if reverse_speed <= 0.2:
            self.previous_fast_reverse = False
            return False
        small_settling_step = (
            complete and not self.previous_fast_reverse and previous is not None
            and abs(previous - goal) <= 1 and abs(current - goal) <= 1
            and abs(current - previous) <= 0.5 and reverse_speed <= 0.35
        )
        self.previous_fast_reverse = True
        if small_settling_step:
            self.exemptions += 1
        return not small_settling_step
