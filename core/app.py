"""Mission-app API (cFS / F Prime style). Every mission is a plug-in App."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Cost:
    power_w: float = 0.0
    cpu_ms: float = 0.0
    downlink_bytes: int = 0


class App(ABC):
    name: str = "app"
    priority: int = 5            # higher = more important
    period_s: float = 1.0        # nominal execution period
    essential: bool = False      # still runs in SAFE mode
    degradable: bool = True      # may run at reduced duty in DEGRADED
    max_step_s: float | None = None   # overrun watchdog (wall time of one step); None disables

    def __init__(self):
        self.enabled = True
        self.last_run = -1e18
        self.restarts = 0

    def init(self, ctx: "Context") -> None:      # noqa: F821
        pass

    @abstractmethod
    def cost(self) -> Cost: ...

    @abstractmethod
    def step(self, ctx: "Context") -> None: ...

    def on_fault(self, fault) -> None:
        pass

    def reset(self) -> None:
        """Warm restart after FDIR isolates a fault."""
        pass
