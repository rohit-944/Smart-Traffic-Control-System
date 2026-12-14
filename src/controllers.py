"""Signal controllers. Each decides when the current green phase should end.

A controller only sees the queue lengths per side. Today they come from the
simulator; later they can come from YOLO vehicle counts without changing
the controller code.
"""

SIDES = ["N", "E", "S", "W"]
MAX_GREEN = 60
MIN_GREEN = 5
YELLOW = 3


class FixedController:
    """Baseline: every side gets the same green time, regardless of traffic."""

    name = "fixed"

    def __init__(self, green=30):
        self.green = green

    def end_green(self, side, elapsed, queues):
        return elapsed >= self.green


class EarlyCutoffController:
    """Green ends when the side's queue is empty (after MIN_GREEN) or at MAX_GREEN."""

    name = "early-cutoff"

    def end_green(self, side, elapsed, queues):
        if elapsed >= MAX_GREEN:
            return True
        return elapsed >= MIN_GREEN and queues[side] == 0

    # Note: sides with an empty queue still get a MIN_GREEN slot in the
    # round-robin. See next_side() to skip them.

    def next_side(self, current, queues):
        """Next side in order that has waiting vehicles; plain round-robin if none."""
        i = SIDES.index(current)
        for step in range(1, len(SIDES) + 1):
            candidate = SIDES[(i + step) % len(SIDES)]
            if queues[candidate] > 0:
                return candidate
        return SIDES[(i + 1) % len(SIDES)]


def default_next_side(current, queues):
    return SIDES[(SIDES.index(current) + 1) % len(SIDES)]


class MLController(EarlyCutoffController):
    """Early cut-off, plus a green-time target predicted by the ML model from the queue at green start."""
    name = "ml-timing"

    def __init__(self, model, arrival_rate=0.1):
        from src.ml_timing import predict_green  # lazy: avoids a circular import
        self.model, self.arrival_rate, self._predict = model, arrival_rate, predict_green
        self.target = MAX_GREEN

    def end_green(self, side, elapsed, queues):
        if elapsed == 1:  # first second of a new green
            self.target = self._predict(self.model, queues[side], self.arrival_rate)
        return elapsed >= self.target or super().end_green(side, elapsed, queues)


class EmergencyController:
    """Wraps any controller. While an emergency is active on a side, that side gets green as soon
    as possible (after MIN_GREEN on the current side + yellow) and keeps it until clear()."""

    def __init__(self, base):
        self.base = base
        self.name = base.name + "+emergency"
        self.emergency = None

    def trigger(self, side):
        self.emergency = side

    def clear(self, side=None):
        if side is None or side == self.emergency:
            self.emergency = None

    def end_green(self, side, elapsed, queues):
        if elapsed >= MAX_GREEN * 2:  # safety cap even for emergencies
            return True
        if self.emergency is None:
            return self.base.end_green(side, elapsed, queues)
        if side == self.emergency:
            return False
        return elapsed >= MIN_GREEN

    def next_side(self, current, queues):
        if self.emergency is not None:
            return self.emergency
        return getattr(self.base, "next_side", default_next_side)(current, queues)
