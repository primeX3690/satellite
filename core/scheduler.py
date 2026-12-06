"""Budget-aware priority scheduler.

Each tick: apps that are due are ordered by priority; an app runs only if power, CPU, thermal
and downlink budgets all allow it. Rejected apps are *deferred* (not dropped) and tracked as
deadline misses once they are late by more than one period. Mode policy:
  SAFE      -> essential apps only
  DEGRADED  -> degradable apps run at half rate
"""
from __future__ import annotations
from dataclasses import dataclass, field
from .fdir import SAFE, DEGRADED


@dataclass
class SchedStats:
    runs: dict = field(default_factory=dict)
    deferred: dict = field(default_factory=dict)
    deadline_miss: dict = field(default_factory=dict)
    due: dict = field(default_factory=dict)

    def miss_rate(self, name=None) -> float:
        if name:
            d = self.due.get(name, 0)
            return self.deadline_miss.get(name, 0) / d if d else 0.0
        d = sum(self.due.values())
        return sum(self.deadline_miss.values()) / d if d else 0.0


class Scheduler:
    def __init__(self):
        self.stats = SchedStats()

    def plan(self, t, apps, budgets, mode):
        """Return the ordered list of apps to run this tick (budgets are *committed* here)."""
        due = []
        for a in apps:
            if not a.enabled:
                continue
            period = a.period_s * (2.0 if (mode == DEGRADED and a.degradable) else 1.0)
            if t - a.last_run + 1e-9 >= period:
                due.append((a, period))
        due.sort(key=lambda x: (-x[0].priority, x[0].last_run))
        plan = []
        for a, period in due:
            n = a.name
            self.stats.due[n] = self.stats.due.get(n, 0) + 1
            if mode == SAFE and not a.essential:
                self.stats.deferred[n] = self.stats.deferred.get(n, 0) + 1
                continue
            c = a.cost()
            if budgets.can_run(c.power_w, c.cpu_ms, c.downlink_bytes):
                budgets.commit(c.power_w, c.cpu_ms, c.downlink_bytes)
                plan.append(a)
                self.stats.runs[n] = self.stats.runs.get(n, 0) + 1
            else:
                self.stats.deferred[n] = self.stats.deferred.get(n, 0) + 1
                if t - a.last_run > 2 * period:
                    self.stats.deadline_miss[n] = self.stats.deadline_miss.get(n, 0) + 1
        return plan
