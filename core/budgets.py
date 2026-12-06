"""Resource budgets: battery/solar, thermal, CPU, downlink.

First-order models, parameterised for a 6U-class smallsat. The scheduler consults
`can_run` before dispatching any app, so no mission can overdraw the platform.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class BudgetConfig:
    battery_wh: float = 80.0
    solar_w: float = 45.0
    base_load_w: float = 6.0          # bus housekeeping, always on
    cpu_ms_per_s: float = 800.0       # usable CPU per wall second (flight CPU class)
    soc_reserve: float = 0.15         # never schedule below this (NOMINAL)
    thermal_cap_j_per_k: float = 4000.0
    thermal_rad_w_per_k: float = 0.35
    thermal_env_nom_k: float = 285.0
    thermal_limit_k: float = 318.0
    charge_eff: float = 0.92


class Budgets:
    def __init__(self, cfg: BudgetConfig | None = None, soc: float = 0.9):
        self.cfg = cfg or BudgetConfig()
        self.energy_wh = self.cfg.battery_wh * soc
        self.temp_k = self.cfg.thermal_env_nom_k
        self.sunlit = True
        self.dt = 1.0
        self._power_w = self.cfg.base_load_w
        self._cpu_ms = 0.0
        self._dl_bytes = 0
        self._dl_avail = 0
        self.min_soc_override: float | None = None
        self.solar_scale = 1.0
        self.extra_load_w = 0.0

    # ---- tick lifecycle
    def begin_tick(self, dt: float, sunlit: bool, downlink_bytes: int = 0):
        self.dt, self.sunlit = dt, sunlit
        self._power_w = self.cfg.base_load_w + self.extra_load_w
        self._cpu_ms = 0.0
        self._dl_bytes = 0
        self._dl_avail = int(downlink_bytes)

    @property
    def soc(self) -> float:
        return self.energy_wh / self.cfg.battery_wh

    @property
    def min_soc(self) -> float:
        return self.cfg.soc_reserve if self.min_soc_override is None else self.min_soc_override

    def _generation_w(self) -> float:
        return self.cfg.solar_w * self.solar_scale if self.sunlit else 0.0

    def can_run(self, power_w: float, cpu_ms: float, dl_bytes: int = 0) -> bool:
        c = self.cfg
        if self._cpu_ms + cpu_ms > c.cpu_ms_per_s * self.dt:
            return False
        if self._dl_bytes + dl_bytes > self._dl_avail:
            return False
        net_w = self._generation_w() * c.charge_eff - (self._power_w + power_w)
        soc_after = (self.energy_wh + net_w * self.dt / 3600.0) / c.battery_wh
        if net_w < 0 and soc_after < self.min_soc:
            return False
        if self.temp_k > c.thermal_limit_k and power_w > 1.0:
            return False
        return True

    def commit(self, power_w: float, cpu_ms: float, dl_bytes: int = 0):
        self._power_w += power_w
        self._cpu_ms += cpu_ms
        self._dl_bytes += dl_bytes

    def end_tick(self):
        c = self.cfg
        gen = self._generation_w()
        net = gen * c.charge_eff - self._power_w
        if net > 0:
            self.energy_wh += net * self.dt / 3600.0
        else:
            self.energy_wh += net * self.dt / 3600.0
        self.energy_wh = min(max(self.energy_wh, 0.0), c.battery_wh)
        # thermal: heat from load, radiative loss to environment
        heat = 0.7 * self._power_w
        loss = c.thermal_rad_w_per_k * (self.temp_k - c.thermal_env_nom_k + 20.0)
        self.temp_k += (heat - loss) * self.dt / c.thermal_cap_j_per_k
        if not self.sunlit:
            self.temp_k -= 0.002 * self.dt / 60.0

    @property
    def cpu_used_frac(self) -> float:
        return self._cpu_ms / (self.cfg.cpu_ms_per_s * self.dt)

    @property
    def power_w(self) -> float:
        return self._power_w
