"""Satellite-IoT mission simulator.

usage: python -m sat_iot.run configs/sat_iot_arabian_sea.yaml
"""
from __future__ import annotations
import copy
import json
import sys
import time
import numpy as np

from core.budgets import BudgetConfig
from core.runtime import Executive
from sim_common.faults import FaultInjector
from sim_common.geo import lla_to_ecef, elevation_deg
from sim_common.orbit import Constellation
from . import uplink as ul
from .devices import Fleet
from .protocol import Bundle, PRIO_ALERT, PRIO_NORMAL
from .satellite_node import SatelliteNode, IoTReceiverApp, DownlinkApp
from . import scenarios

ACK_LOSS = 0.05
DEV_BUF = 50


def simulate(cfg: dict, autonomy: bool = True, uplink_cfg: ul.UplinkConfig | None = None,
             budget_cfg: BudgetConfig | None = None, faults: list | None = None,
             grace_h: float = 6.0, verbose: bool = False) -> dict:
    t0_wall = time.time()
    rng = np.random.default_rng(cfg.get("seed", 1))
    ucfg = uplink_cfg or ul.UplinkConfig()
    dt = float(cfg["dt_s"])
    T = float(cfg["duration_h"]) * 3600.0
    tg = np.arange(0.0, T + dt, dt)
    cc = cfg["constellation"]
    const = Constellation.walker(cc["planes"], cc["per_plane"], cc["alt_km"], cc["inc_deg"], tg)
    v_ecef = np.gradient(const.r_ecef, tg, axis=1)
    S = const.n

    fleets = [Fleet(fs, rng) for fs in cfg["fleets"]]
    D = sum(f.n for f in fleets)
    off = np.cumsum([0] + [f.n for f in fleets])
    msg_bytes = np.concatenate([np.full(f.n, f.spec.msg_bytes) for f in fleets])

    gs = np.array([lla_to_ecef(*scenarios.GROUND[g]) for g in cfg["ground"]])
    gs_vis = np.stack([elevation_deg(g, const.r_ecef) >= 5.0 for g in gs], axis=0).any(axis=0)  # (S,T)

    nodes = [SatelliteNode(i, const.ids[i], cfg.get("store_bytes", 4_000_000)) for i in range(S)]
    sat_faults = FaultInjector()
    node_events = []
    for f in (faults or []):
        if f["kind"] == "node_loss":
            node_events.append(f)
        else:
            sat_faults.schedule(f["kind"], f["t"], f.get("target", ""), f.get("duration", 0.0),
                                **f.get("params", {}))
    execs = []
    bps = float(cfg.get("downlink_bps", 1e6))
    for n in nodes:
        apps = [IoTReceiverApp(n, dt, autonomy=autonomy), DownlinkApp(n, dt)]
        sf = FaultInjector() if faults is None else None
        ex = Executive(apps, budget_cfg or BudgetConfig(solar_w=30.0, battery_wh=60.0), soc0=0.9,
                       faults=FaultInjector(), name=n.id)
        for f in (faults or []):
            if f["kind"] != "node_loss" and (f.get("sat") in (None, n.id)):
                ex.faults.schedule(f["kind"], f["t"], f.get("target", ""), f.get("duration", 0.0),
                                   **f.get("params", {}))
        execs.append(ex)

    pending: list[list] = [[] for _ in range(D)]
    next_attempt = np.zeros(D)
    fails = np.zeros(D, int)
    mid_ctr = np.zeros(D, int)
    gen_log = {}       # (dev, mid) -> (t_gen, prio)
    attempts = successes = collisions = 0
    dev_drop = 0
    nslots = ul.slots_per_step(ucfg, dt)
    min_el = ucfg.min_elev_deg
    mode_time = np.zeros(3)

    for k, t in enumerate(tg[:-1]):
        for ev in node_events:
            sid = const.ids.index(ev["target"]) if isinstance(ev["target"], str) else ev["target"]
            if ev["t"] <= t < ev["t"] + dt:
                nodes[sid].fail()
            if ev.get("duration") and ev["t"] + ev["duration"] <= t < ev["t"] + ev["duration"] + dt:
                nodes[sid].recover()
        # devices move and generate
        pos = np.empty((D, 3))
        for fi, f in enumerate(fleets):
            f.step(dt)
            pos[off[fi]:off[fi + 1]] = f.ecef()
            per, al = f.due_messages(t, dt)
            for idx, prio in ((per, PRIO_NORMAL), (al, PRIO_ALERT)):
                for j in idx:
                    d = off[fi] + int(j)
                    m = int(mid_ctr[d]); mid_ctr[d] += 1
                    gen_log[(d, m)] = (t, prio)
                    if len(pending[d]) >= DEV_BUF:
                        victims = [x for x in pending[d] if x[2] == PRIO_NORMAL]
                        if victims:
                            pending[d].remove(min(victims, key=lambda x: x[1])); dev_drop += 1
                        else:
                            dev_drop += 1; continue
                    pending[d].append((m, t, prio))
        # satellite state
        sp = const.r_ecef[:, k, :]
        el = elevation_deg(pos[:, None, :], sp[None, :, :])               # (D,S)
        cover = el >= min_el
        for i, n in enumerate(nodes):
            n.want_rx = bool(cover[:, i].any())
            n.dl_window_bytes = int(bps / 8 * dt) if gs_vis[i, k] else 0
        for i, ex in enumerate(execs):
            n = nodes[i]
            n.rx_ran = False
            if n.online:
                ex.tick(t, dt, sunlit=bool(const.sunlit[i, k]), downlink_bytes=n.dl_window_bytes)
                mode_time[ex.fdir.mode] += dt
            else:
                ex.budgets.begin_tick(dt, bool(const.sunlit[i, k]), 0); ex.budgets.end_tick()
        # uplink attempts
        rx_ok = np.array([n.rx_ran and n.online for n in nodes])
        elig = cover & rx_ok[None, :]
        has_pend = np.array([bool(p) for p in pending])
        cand = np.where(has_pend & elig.any(axis=1) & (next_attempt <= t))[0]
        if len(cand):
            best = np.argmax(np.where(elig[cand], el[cand], -90.0), axis=1)
            sl = np.linalg.norm(sp[best] - pos[cand], axis=1)
            rr = np.sum((sp[best] - pos[cand]) * v_ecef[best, k, :], axis=1) / sl * 1000.0
            ok, col = ul.contend(cand, best, sl, rr, nslots, ucfg, rng)
            attempts += len(cand); collisions += col
            for q, d in enumerate(cand):
                if ok[q]:
                    p = min(pending[d], key=lambda x: (x[2], x[1]))
                    b = Bundle(prio=p[2], t_gen=p[1], dev=int(d), mid=p[0], size=int(msg_bytes[d]))
                    added = nodes[best[q]].store.add(b)
                    if added or (d, p[0]) in nodes[best[q]].store._seen:
                        successes += 1
                        if rng.random() > ACK_LOSS:
                            pending[d].remove(p); fails[d] = 0
                        else:
                            fails[d] += 1
                            next_attempt[d] = t + dt * rng.integers(1, 4)
                else:
                    fails[d] += 1
                    next_attempt[d] = t + dt * rng.integers(1, 2 ** min(fails[d], 5) + 1)
        if verbose and k % 500 == 0:
            print(f"  step {k}/{len(tg)}", flush=True)

    # ---- metrics (unique delivery at ground)
    first = {}
    for n in nodes:
        for b in n.delivered:
            key = (b.dev, b.mid)
            if key not in first or b.t_sat < first[key]:
                first[key] = b.t_sat
    cutoff = T - grace_h * 3600.0
    meas = [(key, v) for key, v in gen_log.items() if v[0] <= cutoff]
    lat, lat_alert, deliv = [], [], 0
    for key, (tgen, prio) in meas:
        ts = first.get(key)
        if ts is not None:
            deliv += 1
            lat.append(ts - tgen)
            if prio == PRIO_ALERT:
                lat_alert.append(ts - tgen)
    tx_energy_j = attempts * ucfg.airtime_s * ucfg.dev_tx_power_w
    stats = {}
    for ex in execs:
        for kname, v in ex.scheduler.stats.deadline_miss.items():
            stats[kname] = stats.get(kname, 0) + v
    lat = np.array(lat) if lat else np.array([np.nan])
    res = {
        "name": cfg.get("name", ""), "satellites": S, "devices": int(D), "autonomy": autonomy,
        "generated": len(meas), "delivered": deliv,
        "delivery_ratio": deliv / max(len(meas), 1),
        "latency_mean_min": float(np.nanmean(lat) / 60), "latency_p50_min": float(np.nanmedian(lat) / 60),
        "latency_p95_min": float(np.nanpercentile(lat, 95) / 60),
        "alert_latency_p95_min": float(np.percentile(lat_alert, 95) / 60) if lat_alert else None,
        "attempts": int(attempts), "uplink_successes": int(successes),
        "collision_groups": int(collisions),
        "attempts_per_delivered": attempts / max(deliv, 1),
        "device_energy_per_delivered_j": tx_energy_j / max(deliv, 1),
        "device_buffer_drops": int(dev_drop),
        "store_overflow_drops": int(sum(n.store.dropped_overflow for n in nodes)),
        "ttl_drops": int(sum(n.store.dropped_ttl for n in nodes)),
        "lost_in_node_failure": int(sum(n.lost_in_failure for n in nodes)),
        "fraction_time_nominal": float(mode_time[0] / max(mode_time.sum(), 1)),
        "fraction_time_safe": float(mode_time[2] / max(mode_time.sum(), 1)),
        "min_soc": float(min(min((v for _, v in ex.telemetry.series("soc")), default=1.0) for ex in execs)),
        "avg_rx_power_cycle": float(np.mean([ex.scheduler.stats.runs.get("iot_rx", 0) for ex in execs])),
        "wall_s": round(time.time() - t0_wall, 1),
    }
    res["_execs"] = execs
    return res


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "configs/sat_iot_arabian_sea.yaml"
    cfg = scenarios.load(path)
    r = simulate(cfg, verbose=True)
    r.pop("_execs")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
