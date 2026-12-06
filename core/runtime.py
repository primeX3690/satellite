"""Executive: the onboard 'brain' main loop shared by every mission."""
from __future__ import annotations
import time
from .bus import Bus
from .budgets import Budgets, BudgetConfig
from .context import Context
from .fdir import FDIR, NOMINAL
from .scheduler import Scheduler
from .telemetry import Telemetry


class Executive:
    def __init__(self, apps, budget_cfg: BudgetConfig | None = None, soc0: float = 0.9,
                 faults=None, name: str = "sat"):
        self.name = name
        self.apps = list(apps)
        self.bus = Bus()
        self.budgets = Budgets(budget_cfg, soc0)
        self.telemetry = Telemetry()
        self.fdir = FDIR()
        self.scheduler = Scheduler()
        self.faults = faults
        self.t = 0.0
        self._init_done = False
        self.time_in_mode = {0: 0.0, 1: 0.0, 2: 0.0}

    def _ctx(self, t, dt, sunlit, shared):
        return Context(t=t, dt=dt, bus=self.bus, budgets=self.budgets, telemetry=self.telemetry,
                       mode=self.fdir.mode, sunlit=sunlit, shared=shared)

    def tick(self, t: float, dt: float, sunlit: bool = True, downlink_bytes: int = 0,
             shared: dict | None = None):
        shared = shared if shared is not None else {}
        ctx = self._ctx(t, dt, sunlit, shared)
        if not self._init_done:
            for a in self.apps:
                a.init(ctx)
            self._init_done = True
        b = self.budgets
        b.begin_tick(dt, sunlit, downlink_bytes)
        if self.faults is not None:
            for f in self.faults.due(t):
                self.fdir.inject(t, f, self.apps, b, self.telemetry)
            if not self.faults.active(t, "power_dip"):
                b.solar_scale = 1.0
        self.fdir.update_mode(t, b, self.telemetry)
        self.fdir.recover(t, self.apps, self.telemetry)
        ctx.mode = self.fdir.mode
        plan = self.scheduler.plan(t, self.apps, b, self.fdir.mode)
        for a in plan:
            t0 = time.perf_counter() if a.max_step_s is not None else 0.0
            try:
                a.step(ctx)
                if a.max_step_s is not None and (time.perf_counter() - t0) > a.max_step_s:
                    self.fdir.report_app_fault(t, a, "overrun", self.telemetry)     # watchdog: step took too long
                else:
                    a.last_run = t
            except Exception as e:      # isolate the faulty app, keep the platform alive
                self.fdir.report_app_fault(t, a, f"exception:{type(e).__name__}", self.telemetry)
            self.bus.dispatch()
        self.bus.dispatch()
        b.end_tick()
        self.time_in_mode[self.fdir.mode] += dt
        self.telemetry.record(t, "soc", b.soc)
        self.telemetry.record(t, "temp_k", b.temp_k)
        self.telemetry.record(t, "power_w", b.power_w)
        self.telemetry.record(t, "mode", self.fdir.mode)
        self.t = t + dt
        return plan
