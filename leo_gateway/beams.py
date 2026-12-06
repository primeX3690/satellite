"""Dynamic traffic load balancing at a LEO gateway: beam steering + frequency-channel reassignment.

Model: a hexagonal cell grid under one gateway satellite; B steerable beams each illuminate one cell; each beam may use up
to K_MAX of F frequency channels (c Mbit/s each). Adjacent illuminated cells must not share a channel (co-channel
interference). Policies:
  StaticPlan   - fixed beams on the historically busiest cells, fixed reuse-3 channel partition (classic design)
  DynamicPlan  - every step: steer beams to the cells with the highest unmet demand (Hungarian assignment with slew limit
                 and hysteresis), then allocate channels demand-proportionally with conflict-free first-fit colouring.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


def hex_cells(radius):
    return [(q, r) for q in range(-radius, radius + 1) for r in range(-radius, radius + 1) if abs(q + r) <= radius]


def hex_dist(a, b):
    dq, dr = a[0] - b[0], a[1] - b[1]
    return max(abs(dq), abs(dr), abs(dq + dr))


@dataclass
class Resources:
    beams: int = 14
    channels: int = 12
    chan_mbps: float = 60.0
    k_max: int = 8
    slew_cells: int = 3


class Demand:
    """Base load plus moving hotspots (events / city surges), Mbit/s per cell."""

    def __init__(self, cells, seed=0, base=4.0, hotspots=3, horizon=600.0):
        rng = np.random.default_rng(seed)
        self.cells = cells
        self.base = base * rng.lognormal(0, 0.4, len(cells))
        R = max(max(abs(q), abs(r), abs(q + r)) for q, r in cells)
        self.hot = []
        for _ in range(hotspots):
            c0 = cells[int(rng.integers(len(cells)))]; c1 = cells[int(rng.integers(len(cells)))]
            t0 = rng.uniform(0, 0.4 * horizon); t1 = t0 + rng.uniform(0.3, 0.6) * horizon
            self.hot.append((c0, c1, t0, t1, rng.uniform(250, 500)))

    def at(self, t):
        d = self.base.copy()
        for c0, c1, t0, t1, peak in self.hot:
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0)
                cq, cr = c0[0] + f * (c1[0] - c0[0]), c0[1] + f * (c1[1] - c0[1])
                for i, (q, r) in enumerate(self.cells):
                    dd = (abs(q - cq) + abs(r - cr) + abs((q + r) - (cq + cr))) / 2
                    d[i] += peak * np.exp(-0.5 * (dd / 1.4) ** 2)
        return d


def adjacent(a, b):
    return hex_dist(a, b) == 1


def assign_channels(lit, demand, res: Resources):
    """lit: list of illuminated cells; demand: dict cell->Mbps. Conflict-free first-fit with multiplicity, busiest first."""
    alloc: dict = {}
    for cell in sorted(lit, key=lambda c: -demand[c]):
        need = min(res.k_max, max(1, int(np.ceil(demand[cell] / res.chan_mbps))))
        used = set()
        for other, chs in alloc.items():
            if adjacent(cell, other):
                used |= chs
        free = [ch for ch in range(res.channels) if ch not in used]
        alloc[cell] = set(free[:need])
    return alloc


class StaticPlan:
    def __init__(self, cells, res: Resources, historic_demand):
        self.res = res
        order = np.argsort(-historic_demand)[: res.beams]
        self.lit = [cells[i] for i in order]
        per = res.channels // 3                                              # classic reuse-3: 4 channels per colour
        self.alloc = {c: set(range(((c[0] - c[1]) % 3) * per, ((c[0] - c[1]) % 3) * per + per)) for c in self.lit}
        self.reconfigs = 0

    def step(self, t, demand):
        return self.lit, self.alloc


class DynamicPlan:
    """Steering with a physical cost: a beam that re-points is dark for ceil(distance / slew) steps, so a move is made only
    when the demand it will capture within `persist` steps outweighs the service lost while slewing (hysteresis)."""

    def __init__(self, cells, res: Resources, persist=6, ewma=0.5):
        self.cells, self.res, self.persist, self.ewma = cells, res, persist, ewma
        self.index = {c: i for i, c in enumerate(cells)}
        self.beam_cell: list = []
        self.dark: list = []
        self.smooth = None
        self.reconfigs = 0
        self.alloc = {}

    def step(self, t, demand_vec):
        res, cells = self.res, self.cells
        self.smooth = demand_vec.copy() if self.smooth is None else self.ewma * demand_vec + (1 - self.ewma) * self.smooth
        want = [cells[i] for i in np.argsort(-self.smooth)[: res.beams]]
        if not self.beam_cell:
            self.beam_cell, self.dark = list(want), [0] * res.beams
        else:
            have = set(self.beam_cell)
            targets = [c for c in want if c not in have]
            movable = [i for i, c in enumerate(self.beam_cell) if c not in set(want)]
            if targets and movable:
                cost = np.array([[hex_dist(self.beam_cell[i], c) for c in targets] for i in movable], float)
                ri, ci = linear_sum_assignment(cost)
                for r_, c_ in zip(ri, ci):
                    i, tgt = movable[r_], targets[c_]
                    dark_steps = int(np.ceil(cost[r_, c_] / res.slew_cells))
                    cur = self.smooth[self.index[self.beam_cell[i]]]; new = self.smooth[self.index[tgt]]
                    if (new - cur) * self.persist > new * dark_steps:
                        self.beam_cell[i] = tgt; self.dark[i] = dark_steps; self.reconfigs += 1
        self.dark = [max(d - 1, 0) if d > 0 else 0 for d in self.dark]
        active = [c for c, d in zip(self.beam_cell, self.dark) if d == 0]
        dem = {c: float(demand_vec[self.index[c]]) for c in cells}
        self.alloc = assign_channels(active, dem, res)
        return active, self.alloc


def evaluate(plan, cells, demand: Demand, res: Resources, horizon=600.0, dt=10.0):
    served_tot = dem_tot = 0.0; violations = 0; ratios = []
    per_cell_served = np.zeros(len(cells)); per_cell_dem = np.zeros(len(cells))
    idx = {c: i for i, c in enumerate(cells)}
    for t in np.arange(0, horizon, dt):
        d = demand.at(t)
        lit, alloc = plan.step(t, d)
        for a in lit:
            for b in lit:
                if a < b and adjacent(a, b) and alloc[a] & alloc[b]:
                    violations += 1
        for c in lit:
            cap = len(alloc[c]) * res.chan_mbps
            s = min(cap, d[idx[c]]); served_tot += s; per_cell_served[idx[c]] += s
        dem_tot += d.sum(); per_cell_dem += d
    ratio = per_cell_served / np.maximum(per_cell_dem, 1e-9)
    jain = float(ratio.sum() ** 2 / (len(ratio) * (ratio ** 2).sum()))
    return {"served_fraction": served_tot / dem_tot, "blocked_fraction": 1 - served_tot / dem_tot, "interference_violations": violations,
            "jain_fairness": jain, "reconfigurations": getattr(plan, "reconfigs", 0)}


def compare(seed=0, radius=3, horizon=600.0):
    cells = hex_cells(radius); res = Resources()
    demand = Demand(cells, seed, horizon=horizon)
    return {"static": evaluate(StaticPlan(cells, res, demand.base), cells, demand, res, horizon),   # planned from the base profile only
            "dynamic": evaluate(DynamicPlan(cells, res), cells, demand, res, horizon)}
