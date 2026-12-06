"""FDIR: Fault Detection, Isolation and Recovery with a safe-mode state machine.

Modes: NOMINAL -> DEGRADED -> SAFE with hysteresis. Detects: low SoC, over-temperature,
app exceptions and step-time overruns (isolate + warm restart), injected SEU/power faults.
"""
from __future__ import annotations

NOMINAL, DEGRADED, SAFE = 0, 1, 2
MODE_NAMES = {NOMINAL: "NOMINAL", DEGRADED: "DEGRADED", SAFE: "SAFE"}


class FDIR:
    def __init__(self, soc_degraded=0.35, soc_safe=0.18, soc_recover_deg=0.45, soc_recover_nom=0.60,
                 temp_degraded_k=312.0, restart_delay_s=20.0):
        self.mode = NOMINAL
        self.soc_degraded, self.soc_safe = soc_degraded, soc_safe
        self.soc_recover_deg, self.soc_recover_nom = soc_recover_deg, soc_recover_nom
        self.temp_degraded_k = temp_degraded_k
        self.restart_delay_s = restart_delay_s
        self._restart_at: dict[str, float] = {}
        self.fault_log: list[dict] = []
        self.recovery_times: list[float] = []
        self._fault_t: dict[str, float] = {}

    # ---- detection
    def update_mode(self, t, budgets, telemetry):
        prev = self.mode
        soc, temp = budgets.soc, budgets.temp_k
        if soc < self.soc_safe:
            self.mode = SAFE
        elif self.mode == SAFE:
            if soc > self.soc_recover_deg:
                self.mode = DEGRADED
        if self.mode != SAFE:
            if soc < self.soc_degraded or temp > self.temp_degraded_k:
                self.mode = DEGRADED
            elif self.mode == DEGRADED and soc > self.soc_recover_nom and temp < self.temp_degraded_k - 3:
                self.mode = NOMINAL
        # safe mode relaxes the power reserve so essential apps can keep running
        budgets.min_soc_override = 0.02 if self.mode == SAFE else None
        if self.mode != prev:
            telemetry.event(t, "mode_change", frm=MODE_NAMES[prev], to=MODE_NAMES[self.mode], soc=round(soc, 3))
            if self.mode == NOMINAL:
                for k, t0 in list(self._fault_t.items()):
                    if k == "mode":
                        self.recovery_times.append(t - t0); self._fault_t.pop(k)
            elif prev == NOMINAL:
                self._fault_t["mode"] = t

    def report_app_fault(self, t, app, reason, telemetry):
        app.enabled = False
        self._restart_at[app.name] = t + self.restart_delay_s
        self._fault_t[app.name] = t
        self.fault_log.append({"t": t, "app": app.name, "reason": reason})
        telemetry.event(t, "app_fault", app=app.name, reason=reason)

    # ---- recovery
    def recover(self, t, apps, telemetry):
        for a in apps:
            ra = self._restart_at.get(a.name)
            if ra is not None and t >= ra:
                a.reset(); a.enabled = True; a.restarts += 1
                self._restart_at.pop(a.name)
                self.recovery_times.append(t - self._fault_t.pop(a.name, t))
                telemetry.event(t, "app_restart", app=a.name)

    def inject(self, t, fault, apps, budgets, telemetry):
        """Handle an injected fault event."""
        if fault.kind == "seu":
            for a in apps:
                if a.name == fault.target:
                    self.report_app_fault(t, a, "seu", telemetry)
        elif fault.kind == "power_dip":
            budgets.solar_scale = fault.params.get("scale", 0.3)
            telemetry.event(t, "power_dip", scale=budgets.solar_scale)
        elif fault.kind == "thermal_spike":
            budgets.temp_k += fault.params.get("delta_k", 15.0)
            telemetry.event(t, "thermal_spike")
        for a in apps:
            a.on_fault(fault)
