"""LEO gateway mission benchmarks.

usage: python -m leo_gateway.run [--quick]
"""
from __future__ import annotations
import json
import sys
import time
import numpy as np
import yaml

from sim_common.orbit import Constellation, walker
from . import routing, conjunction as cj, maneuver as mv
from .recovery import simulate_availability, busiest_elements


def run_network(cfg: dict, quick=False) -> dict:
    n = cfg["network"]
    dt = n["step_s"]
    k0, k1 = n["eval_start"], n["eval_start"] + (n["eval_steps"] // (3 if quick else 1))
    t = np.arange(0, (k1 + 10) * dt, dt)
    const = Constellation.walker(n["planes"], n["per_plane"], n["alt_km"], n["inc_deg"], t)
    e, nd = busiest_elements(const, k0)
    fail_t = t[k0 + 10]
    dur = n["fail_duration_s"]
    out = {"constellation": f"{n['planes']}x{n['per_plane']}={const.n} sats", "busiest_edge": e, "busiest_node": nd}
    for kind, tgt in (("link", e), ("node", nd)):
        f = [{"kind": kind, "t": fail_t, "duration": dur, "target": tgt}]
        for name, aut in (("autonomous", True), ("ground_loop", False)):
            r = simulate_availability(const, dt, routing.LoadAwareRouter(), aut, f, t_start=k0, t_end=k1,
                                      detect_s=n["detect_s"], ground_loop_s=n["ground_loop_s"])
            out[f"{kind}_failure_{name}"] = {"availability": r["availability"],
                                             "worst_step_availability": r["min_step_availability"],
                                             "reroute_s": r["reroute_s"]}
    nofail = simulate_availability(const, dt, routing.LoadAwareRouter(), True, [], t_start=k0, t_end=k1)
    out["no_failure_availability"] = nofail["availability"]
    # congestion: load-aware vs static under 3x demand
    for nm, rt in (("static", routing.StaticRouter()), ("load_aware", routing.LoadAwareRouter())):
        r = simulate_availability(const, dt, rt, True, [], t_start=k0, t_end=k0 + 60, peak_scale=n["congestion_scale"])
        out[f"congested_{nm}_availability"] = r["availability"]
    return out


def run_conjunction(cfg: dict, quick=False) -> dict:
    c = cfg["conjunction"]
    recs, ids, pl, sl = walker(c["planes"], c["per_plane"], c["alt_km"], c["inc_deg"])
    deb = cj.random_debris(c["n_debris"] // (4 if quick else 1), seed=c["seed"])
    rng = np.random.default_rng(c["seed"])
    truth = []
    crafted = []
    for i in range(c["n_threats"]):
        s = int(rng.integers(0, len(recs)))
        miss = float(rng.uniform(0.1, 0.6))
        d, got, tca = cj.craft_conjunction(recs[s], float(rng.uniform(4500, c["horizon_s"] - 3600)), miss,
                                           float(rng.choice([35, 60, 90, 120])), 70000 + i)
        crafted.append(d); truth.append((s, got, tca))
    cat = deb + crafted
    t0 = time.time()
    found = cj.screen(recs, cat, c["horizon_s"], dt=10.0, coarse_km=120.0)
    t_screen = time.time() - t0
    n0 = len(deb)
    hits = 0
    plans = []
    for (s, got, tca), idx in zip(truth, range(n0, n0 + len(crafted))):
        m = [x for x in found if x.sat == s and x.deb == idx and abs(x.tca - tca) < 120]
        if m:
            hits += 1
            p = mv.plan_avoidance(recs[s], cat[idx], m[0].tca)
            plans.append(p)
            if not (p.feasible and p.dv_mps > 0):
                print("  plan issue:", p.reason, "tca", round(m[0].tca), file=sys.stderr)
    significant = [x for x in found if x.pc > 1e-6]
    bg_alarms = [x for x in significant if x.deb < n0]
    ok_plans = [p for p in plans if p.feasible and p.dv_mps > 0]
    return {
        "satellites": len(recs), "debris_objects": len(cat), "horizon_h": c["horizon_s"] / 3600,
        "screen_wall_s": round(t_screen, 1),
        "planted_threats": len(truth), "detected": hits, "recall": hits / max(len(truth), 1),
        "background_false_alarms_pc_gt_1e-6": len(bg_alarms),
        "maneuvers_planned": len(ok_plans),
        "dv_mps_median": float(np.median([p.dv_mps for p in ok_plans])) if ok_plans else None,
        "dv_mps_max": float(np.max([p.dv_mps for p in ok_plans])) if ok_plans else None,
        "propellant_g_median": float(np.median([p.propellant_kg * 1000 for p in ok_plans])) if ok_plans else None,
        "pc_before_median": float(np.median([p.old_pc for p in ok_plans])) if ok_plans else None,
        "pc_after_max": float(np.max([p.new_pc for p in ok_plans])) if ok_plans else None,
        "all_plans_below_limit": all(p.new_pc <= 1e-6 for p in ok_plans) if ok_plans else None,
    }


def main():
    quick = "--quick" in sys.argv
    with open("configs/leo_gateway_demo.yaml") as f:
        cfg = yaml.safe_load(f)
    res = {"network": run_network(cfg, quick), "conjunction": run_conjunction(cfg, quick)}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
