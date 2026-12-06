"""Deterministic simulation clock."""
class SimClock:
    def __init__(self, t0: float = 0.0):
        self.t = float(t0)

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t
