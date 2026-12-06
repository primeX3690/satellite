"""Fault injection schedule shared by all missions."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(order=True)
class Fault:
    t: float
    kind: str = field(compare=False)      # link_loss | node_loss | seu | power_dip | thermal_spike
    target: str = field(compare=False, default="")
    duration: float = field(compare=False, default=0.0)
    params: dict = field(compare=False, default_factory=dict)


class FaultInjector:
    def __init__(self):
        self._q: list[Fault] = []
        self._active: list[tuple[float, Fault]] = []

    def schedule(self, kind: str, t: float, target: str = "", duration: float = 0.0, **params):
        self._q.append(Fault(t, kind, target, duration, params))
        self._q.sort()

    def due(self, t: float) -> list[Fault]:
        out = []
        while self._q and self._q[0].t <= t:
            f = self._q.pop(0)
            out.append(f)
            if f.duration > 0:
                self._active.append((f.t + f.duration, f))
        return out

    def active(self, t: float, kind: str | None = None) -> list[Fault]:
        self._active = [(e, f) for e, f in self._active if e > t]
        return [f for _, f in self._active if kind is None or f.kind == kind]
