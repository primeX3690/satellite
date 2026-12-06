"""Runtime context handed to apps each step."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Context:
    t: float
    dt: float
    bus: Any
    budgets: Any
    telemetry: Any
    mode: int
    sunlit: bool = True
    shared: dict = field(default_factory=dict)   # mission-provided inputs (visibility, ephemeris...)
