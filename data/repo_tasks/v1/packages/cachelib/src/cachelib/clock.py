import time


def monotonic():
    return time.monotonic()


class ManualClock:
    """Deterministic clock for tests and simulations."""

    def __init__(self, start=0.0):
        self.now = float(start)

    def advance(self, seconds):
        if seconds < 0:
            raise ValueError("clocks only move forward")
        self.now += seconds

    def __call__(self):
        return self.now
