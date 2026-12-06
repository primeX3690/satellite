"""Mesh experiments: constellation scenario builder, worst-case failure selection, decentralised vs ground-in-loop."""
from __future__ import annotations
import copy
import numpy as np
from sim_common.orbit import Constellation
from leo_gateway import traffic
from . import scenario as S
from .sim import Sim


def build(planes=18, per_plane=12, k0=100, seconds=60, step=5.0, n_flows=16, seed=0, params=None):
    nsteps = int(seconds / step)
    t = np.arange(0, (k0 + nsteps + 2) * step, step)
    const = Constellation.walker(planes, per_plane, 550, 53, t)
    gws = traffic.gateway_ecef()
    rng = np.random.default_rng(seed)
    srcs = rng.choice(const.n, n_flows, replace=False)
    return S.from_constellation(const, k0, nsteps, gws, srcs, params=params), const


def busiest_transit(sc, until_us=25_000_000):
    """Transit satellite used by the most flow paths once routes have converged (flow sources excluded)."""
    s = copy.deepcopy(sc); s["end"] = until_us; s["fails"] = []
    sim = Sim(s); sim.run()
    count = {}
    srcs = {f["src"] for f in sc["flows"]}
    for f in sc["flows"]:
        x, hops = f["src"], 0
        while x < sim.n and hops < 40:
            ag = sim.agents[x]
            g = ag.best_gateway() if f["dst"] < 0 else f["dst"]
            nh = ag.nexthop.get(g)
            if nh is None:
                break
            if nh < sim.n and nh not in srcs:
                count[nh] = count.get(nh, 0) + 1
            x, hops = nh, hops + 1
    return max((c, n) for n, c in count.items())[1] if count else None


def with_failure(sc, node, t_us=30_000_000, dur_us=20_000_000):
    s = copy.deepcopy(sc)
    s["fails"] = [dict(t=t_us, dur=dur_us, kind="node", a=int(node))]
    return s


def compare_reaction(sc, node):
    """Same silent failure: decentralised hello detection (3 s) vs failure reported through the ground loop (120 s).
    Predictable geometry-driven handovers are signalled immediately in both cases (ground plans them from ephemeris)."""
    out = {}
    for name, dead in (("decentralised", 3_000_000), ("ground_in_loop", 120_000_000)):
        s = with_failure(sc, node)
        s["params"] = dict(sc.get("params", {}), dead_us=dead)
        out[name] = Sim(s).run()
    return out
