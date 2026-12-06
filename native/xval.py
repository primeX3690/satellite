"""Cross-validation harness: run the same scenario through the Python and the C executive."""
from __future__ import annotations
import numpy as np
from core.app import App, Cost
from core.budgets import BudgetConfig
from core.runtime import Executive
from . import opc_c


class _TraceApp(App):
    def __init__(self, i, spec):
        super().__init__()
        self.name = f"app{i}"
        self.priority, self.essential, self.degradable = spec["priority"], bool(spec.get("essential", 0)), bool(spec.get("degradable", 1))
        self.period_s = spec["period_s"]
        self._c = Cost(spec["power_w"], spec["cpu_ms"], int(spec.get("dl_bytes", 0)))

    def cost(self): return self._c
    def step(self, ctx): pass


def python_trace(apps, cfg, soc0, sunlit, dl_avail, solar_scale, dt):
    ex = Executive([_TraceApp(i, a) for i, a in enumerate(apps)], BudgetConfig(**(cfg or {})), soc0=soc0)
    n = len(sunlit)
    soc, mode, temp = np.zeros(n), np.zeros(n, np.uint8), np.zeros(n)
    for k in range(n):
        ex.budgets.solar_scale = float(solar_scale[k])
        ex.tick(k * dt, dt, sunlit=bool(sunlit[k]), downlink_bytes=int(dl_avail[k]))
        soc[k], mode[k], temp[k] = ex.budgets.soc, ex.fdir.mode, ex.budgets.temp_k
    st = ex.scheduler.stats
    names = [f"app{i}" for i in range(len(apps))]
    return {"soc": soc, "mode": mode, "temp": temp,
            "runs": np.array([st.runs.get(n_, 0) for n_ in names], np.uint32),
            "deferred": np.array([st.deferred.get(n_, 0) for n_ in names], np.uint32),
            "deadline_miss": np.array([st.deadline_miss.get(n_, 0) for n_ in names], np.uint32)}


def compare(apps, cfg, soc0, sunlit, dl_avail, solar_scale, dt):
    py = python_trace(apps, cfg, soc0, sunlit, dl_avail, solar_scale, dt)
    c = opc_c.run_trace(apps, cfg, soc0, sunlit, dl_avail, solar_scale, dt)
    return py, c, {
        "max_soc_err": float(np.abs(py["soc"] - c["soc"]).max()),
        "max_temp_err": float(np.abs(py["temp"] - c["temp"]).max()),
        "mode_mismatches": int((py["mode"] != c["mode"]).sum()),
        "stats_equal": all(np.array_equal(py[k], c[k]) for k in ("runs", "deferred", "deadline_miss")),
    }
