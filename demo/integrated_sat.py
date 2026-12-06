"""One onboard brain, three missions (+routing) on a single satellite - the USP demonstration.

Runs 8 h of operation with injected faults (SEU, power dip, thermal spike) and an incoming
conjunction warning, comparing:
  core   : orbital-prime Executive (budget-aware scheduler + FDIR)
  naive  : same apps run unconditionally (no budget awareness, no FDIR)
usage: python -m demo.integrated_sat
"""
from __future__ import annotations
import json
import numpy as np

from core.app import App, Cost
from core.budgets import BudgetConfig
from core.runtime import Executive
from sim_common.faults import FaultInjector
from sim_common.geo import lla_to_ecef, elevation_deg
from sim_common.orbit import Constellation, walker
from sat_iot.satellite_node import SatelliteNode, IoTReceiverApp, DownlinkApp
from sat_iot.protocol import Bundle
from sar_edge.ingest import synth_scene
from sar_edge.pipeline import SarProcessingApp
from sar_edge.run import quick_pipeline
from leo_gateway.apps import ConjunctionApp, RoutingApp
from leo_gateway import conjunction as cj

DT = 30.0
T_END = 8 * 3600.0
GS = lla_to_ecef(13.03, 77.57)
FLEET = lla_to_ecef(15.0, 68.0)


def build(naive: bool, pipeline=None, seed=0):
    recs, ids, pl, sl = walker(6, 4, 600, 97.8)
    sat = 3
    t = np.arange(0, T_END + DT, DT)
    const = Constellation([recs[sat]], [ids[sat]], t)
    deb, miss, tca = cj.craft_conjunction(recs[sat], 20000.0, 0.25, 90.0, 80001)
    node = SatelliteNode(0, ids[sat], 2_000_000)
    pipeline = pipeline or quick_pipeline()
    sar = SarProcessingApp(pipeline, None)
    conj = ConjunctionApp(recs[sat], {0: deb}, period_s=DT)
    apps = [IoTReceiverApp(node, DT, autonomy=not naive), DownlinkApp(node, DT), sar, conj, RoutingApp(period_s=DT)]
    faults = FaultInjector()
    faults.schedule("seu", 1.5 * 3600.0, "sar_proc")
    faults.schedule("power_dip", 2 * 3600.0, duration=3 * 3600.0, scale=0.05)
    faults.schedule("thermal_spike", 5 * 3600.0, delta_k=12.0)
    ex = Executive(apps, BudgetConfig(solar_w=30.0, battery_wh=45.0), soc0=0.9, faults=faults, name="demo-sat")
    scenes = [synth_scene(512, 6, seed=400 + i) for i in range(4)]
    return dict(const=const, node=node, sar=sar, conj=conj, apps=apps, ex=ex, scenes=scenes, tca=tca, plan_deb={0: deb})


def run(naive: bool = False, pipeline=None) -> dict:
    s = build(naive, pipeline)
    const, node, sar, conj, ex = s["const"], s["node"], s["sar"], s["conj"], s["ex"]
    dead_at = None
    rng = np.random.default_rng(1)
    for k, t in enumerate(const.t[:-1]):
        pos = const.r_ecef[0, k]
        el_gs = elevation_deg(GS, pos)
        el_fl = elevation_deg(FLEET, pos)
        node.want_rx = bool(el_fl >= 10)
        node.dl_window_bytes = int(1e6 / 8 * DT) if el_gs >= 5 else 0
        if t >= 1800 and not conj.warnings and not getattr(conj, "_warned", False):
            tca = s["tca"]
            w = cj.Conjunction(0, 0, tca, 0.25, 12.0, float(cj.pc_estimate(0.25)))
            conj.warnings.append(w); conj._warned = True
        if k % 20 == 0:                                               # a SAR scene arrives every 10 min
            sar.queue.append(s["scenes"][(k // 20) % len(s["scenes"])])
        if node.want_rx and node.rx_ran:
            for j in range(20):
                node.store.add(Bundle(1, t, int(rng.integers(0, 1 << 20)), int(rng.integers(0, 1 << 20)), 40))
        sunlit = bool(const.sunlit[0, k])
        if not naive:
            ex.tick(t, DT, sunlit=sunlit, downlink_bytes=node.dl_window_bytes)
        else:
            b = ex.budgets
            b.begin_tick(DT, sunlit, node.dl_window_bytes)
            for f in ex.faults.due(t):
                ex.fdir.inject(t, f, ex.apps, b, ex.telemetry)          # faults still happen...
            if not ex.faults.active(t, "power_dip"):
                b.solar_scale = 1.0
            if b.energy_wh > 0.5:                                       # ...but no budget check, no FDIR recovery
                ctx = ex._ctx(t, DT, sunlit, {})
                for a in ex.apps:
                    if a.enabled and t - a.last_run >= a.period_s:
                        c = a.cost(); b.commit(c.power_w, c.cpu_ms, c.downlink_bytes)
                        try:
                            a.step(ctx); a.last_run = t
                        except Exception:
                            pass
                ex.bus.dispatch()
            elif dead_at is None:
                dead_at = t
            b.end_tick()
            ex.telemetry.record(t, "soc", b.soc)
    st = ex.scheduler.stats
    soc = [v for _, v in ex.telemetry.series("soc")]
    modes = ex.time_in_mode
    res = {
        "mode": "naive" if naive else "core",
        "min_soc": round(float(min(soc)), 3),
        "blackout_at_h": None if dead_at is None else round(dead_at / 3600, 2),
        "sar_scenes_processed": len(sar.results),
        "avoidance_burn_executed": len(conj.executed) > 0,
        "maneuver_planned": len(conj.plans) > 0,
    }
    if conj.plans:
        p = list(conj.plans.values())[0]
        res["maneuver"] = {"dv_mps": round(p.dv_mps, 3), "pc_before": p.old_pc, "pc_after": p.new_pc}
    if not naive:
        res.update({
            "time_in_mode_h": {k: round(v / 3600, 2) for k, v in zip(("nominal", "degraded", "safe"), (modes[0], modes[1], modes[2]))},
            "app_runs": st.runs, "app_deferred": st.deferred,
            "deadline_miss_rate": round(st.miss_rate(), 4),
            "fdir_recoveries": len(ex.fdir.recovery_times),
            "events": [e for e in ex.telemetry.events if e["kind"] in ("mode_change", "app_fault", "app_restart", "burn_executed",
                                                                        "maneuver_planned", "power_dip", "thermal_spike", "burn_blocked_by_budget")][:30],
        })
    return res


if __name__ == "__main__":
    from sar_edge.run import quick_pipeline as qp
    pipe = qp()
    out = {"core": run(False, pipe), "naive": run(True, pipe)}
    print(json.dumps(out, indent=2, default=str))
