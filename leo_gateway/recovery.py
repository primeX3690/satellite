"""Failure-recovery experiments: reroute time and demand availability, ground-in-loop vs autonomous."""
from __future__ import annotations
import numpy as np
from . import routing, traffic
from .topology import Topology


def simulate_availability(const, plan_dt: float, router, autonomous: bool, failures: list,
                          detect_s=2.0, ground_loop_s=120.0, peak_scale=1.0,
                          t_start=0, t_end=None, seed=0):
    """Time-stepped demand delivery.

    failures: list of dict(kind=link|node, t, duration, target=int edge/node id or 'auto')
    Router state refresh: autonomous -> every step after `detect_s`; ground -> routes refreshed
    only `ground_loop_s` after a topology change was first observed.
    Returns metrics dict.
    """
    rng = np.random.default_rng(seed)
    cities, w, lon = traffic.city_arrays()
    gws = traffic.gateway_ecef()
    topo = Topology(const, gws, cities, min_elev=15.0)
    S = const.n
    nt = len(const.t)
    t_end = t_end or nt
    G = len(gws)
    edges_n = len(topo.edges)
    offered = delivered = 0.0
    avail_series, reroute_times = [], []
    known_fe = np.zeros(edges_n, bool)
    known_fn = np.zeros(S, bool)
    pending_t = None

    for k in range(t_start, t_end):
        t = const.t[k]
        fe = np.zeros(edges_n, bool); fn = np.zeros(S, bool)
        for f in failures:
            if f["t"] <= t < f["t"] + f["duration"]:
                if f["kind"] == "link":
                    fe[f["target"]] = True
                else:
                    fn[f["target"]] = True
        edges, up, delay = topo.isl_state(k)
        (csat, cdel, cok), (gsat, gdel, gok) = topo.access(k)
        dem = traffic.demand_gbps(t, w, lon) * peak_scale
        # each city sends to its nearest *reachable* gateway (by ground delay + path); choose by index of gateway with ok & max elevation proxy
        gw_choice = np.zeros(len(cities), int)
        for ci in range(len(cities)):
            cand = np.where(gok)[0]
            if len(cand):
                d = np.linalg.norm(gws[cand] - cities[ci], axis=1)
                gw_choice[ci] = cand[np.argmin(d)]
        valid = cok & gok[gw_choice]
        src, dst, dm = csat[valid], gsat[gw_choice[valid]], dem[valid]
        offered += dem[valid].sum() * plan_dt
        if not len(src):
            avail_series.append(1.0)
            continue
        # --- belief state: when does the network learn of the failure?
        differs = (fe != known_fe).any() or (fn != known_fn).any()
        if differs and pending_t is None:
            pending_t = t
        if not differs:
            pending_t = None
        delay_needed = detect_s if autonomous else ground_loop_s
        if pending_t is not None and t - pending_t >= delay_needed:
            reroute_times.append(t - pending_t)
            known_fe, known_fn = fe.copy(), fn.copy()
            pending_t = None
        known_fail = (known_fe, known_fn)
        # route using *known* topology, then find flows blackholed by true failures
        load, ok, d, h, paths = router.solve(S, G, edges, up, delay, src, dst, dm, known_fail[0], known_fail[1])
        deliv = np.zeros(len(src), bool)
        scale = np.ones(len(src))
        for fi in range(len(src)):
            if not ok[fi]:
                continue
            pe = paths[fi]
            bad = any(fe[e] or fn[edges[e, 0]] or fn[edges[e, 1]] for e in pe)
            deliv[fi] = not bad
            if deliv[fi] and pe:
                ratio = min(routing.ISL_CAP_GBPS / max(load[e], 1e-9) for e in pe)
                scale[fi] = min(1.0, ratio)
        got = float((dm * deliv * scale).sum())
        delivered += got * plan_dt
        avail_series.append(got / max(dm.sum(), 1e-9))
    return {
        "availability": delivered / max(offered, 1e-9),
        "min_step_availability": float(np.min(avail_series)),
        "p01_step_availability": float(np.percentile(avail_series, 1)),
        "reroute_s": float(np.mean(reroute_times)) if reroute_times else 0.0,
        "series": avail_series,
    }


def busiest_elements(const, k: int):
    """Most heavily used ISL (edge id) and transit satellite (node id) at step k - worst-case failure targets."""
    cities, w, lon = traffic.city_arrays()
    gws = traffic.gateway_ecef()
    topo = Topology(const, gws, cities, min_elev=15.0)
    edges, up, delay = topo.isl_state(k)
    (csat, cdel, cok), (gsat, gdel, gok) = topo.access(k)
    dem = traffic.demand_gbps(const.t[k], w, lon)
    gw_choice = np.zeros(len(cities), int)
    for ci in range(len(cities)):
        cand = np.where(gok)[0]
        if len(cand):
            gw_choice[ci] = cand[np.argmin(np.linalg.norm(gws[cand] - cities[ci], axis=1))]
    valid = cok & gok[gw_choice]
    src, dst, dm = csat[valid], gsat[gw_choice[valid]], dem[valid]
    load, ok, d, h, paths = routing.StaticRouter().solve(const.n, len(gws), edges, up, delay, src, dst, dm)
    node_load = np.zeros(const.n)
    for pe in paths:
        if pe:
            for e in pe[1:]:
                node_load[edges[e, 0]] += 1; node_load[edges[e, 1]] += 1
    ends = set(src.tolist()) | set(dst.tolist())
    for n in ends:
        node_load[n] = 0
    return int(np.argmax(load)), int(np.argmax(node_load))
