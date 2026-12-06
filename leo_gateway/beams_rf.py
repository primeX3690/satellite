"""RF layer for the beam load balancer: antenna pattern, co-channel C/I and interference-aware channel assignment.

Closes the roadmap gap "beam model is abstract (no antenna patterns)": `beams.assign_channels` only forbids *adjacent*
co-channel cells; with a real pattern, non-adjacent co-channel beams still leak through their sidelobes.  Here every
(cell, channel) gets a computed C/I, channels below the modem threshold are unusable (capacity derating), and an
interference-aware allocator avoids creating such channels.

Pattern (ITU-R S.672 style, single circular beam, relative to peak, dB):
    G(phi) = -12 (phi/theta3)^2                          main lobe  (-3 dB at phi = theta3/2)
    beyond phi_1 where the main-lobe parabola reaches Ls:  Ls - 25 log10(phi/phi_1), floored at `floor_db`
(Ls = -20 dB sidelobe level, floor_db = -40 dB).  This is an envelope model, not a measured phased-array pattern: grating
lobes, scan loss and element failures are NOT modelled.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .beams import hex_cells, Resources, adjacent, assign_channels

RE_KM = 6371.0


@dataclass(frozen=True)
class Pattern:
    theta3_deg: float = 4.0       # full 3 dB beamwidth
    ls_db: float = -20.0
    floor_db: float = -40.0

    def gain_db(self, phi_deg):
        phi = np.abs(np.asarray(phi_deg, float))
        main = -12.0 * (phi / self.theta3_deg) ** 2
        phi1 = self.theta3_deg * np.sqrt(-self.ls_db / 12.0)
        side = self.ls_db - 25.0 * np.log10(np.maximum(phi, 1e-9) / phi1)
        g = np.where(phi <= phi1, main, np.minimum(side, self.ls_db))
        return np.maximum(g, self.floor_db)


def cell_xy_km(cell, spacing_km):
    q, r = cell
    return spacing_km * (q + r / 2.0), spacing_km * (np.sqrt(3) / 2.0) * r


def _ground_vec(x_km, y_km):
    """3-D position (km) of a ground point at flat offset (x, y) from the sub-satellite point on a spherical Earth."""
    d = np.hypot(x_km, y_km)
    g = d / RE_KM
    az = np.arctan2(y_km, x_km)
    return np.array([RE_KM * np.sin(g) * np.cos(az), RE_KM * np.sin(g) * np.sin(az), RE_KM * np.cos(g)])


class Geometry:
    """Satellite at altitude `alt_km` above the centre of the hex grid; angles measured at the satellite."""

    def __init__(self, cells, alt_km=550.0, spacing_km=45.0):
        self.cells, self.alt, self.sp = list(cells), alt_km, spacing_km
        self.sat = np.array([0.0, 0.0, RE_KM + alt_km])
        self.dirs = {}
        for c in self.cells:
            v = _ground_vec(*cell_xy_km(c, spacing_km)) - self.sat
            self.dirs[c] = v / np.linalg.norm(v)

    def angle_deg(self, a, b):
        return float(np.degrees(np.arccos(np.clip(np.dot(self.dirs[a], self.dirs[b]), -1, 1))))


class RFModel:
    def __init__(self, cells, pattern: Pattern | None = None, alt_km=550.0, spacing_km=45.0, ci_min_db=12.0):
        self.geo = Geometry(cells, alt_km, spacing_km)
        self.pat = pattern or Pattern()
        self.ci_min_db = ci_min_db
        self._leak = {}                                         # (interferer_cell, victim_cell) -> linear power ratio

    def leak(self, b, a):
        """Power received in cell a's centre from a beam pointed at cell b, relative to a beam pointed at a."""
        k = (b, a)
        if k not in self._leak:
            self._leak[k] = float(10 ** (self.pat.gain_db(self.geo.angle_deg(a, b)) / 10.0))
        return self._leak[k]

    def ci_db(self, lit, alloc):
        """{(cell, channel): C/I in dB} for every allocated channel (thermal noise ignored: interference-limited bound)."""
        out = {}
        for a in lit:
            for ch in alloc[a]:
                i = sum(self.leak(b, a) for b in lit if b != a and ch in alloc[b])
                out[(a, ch)] = 10 * np.log10(1.0 / i) if i > 0 else 99.0
        return out

    def usable(self, lit, alloc):
        ci = self.ci_db(lit, alloc)
        return {a: {ch for ch in alloc[a] if ci[(a, ch)] >= self.ci_min_db} for a in lit}, ci


def assign_channels_ci(lit, demand, res: Resources, rf: RFModel):
    """Busiest-first allocation; a channel is granted to a cell only if, after granting, no already-granted (cell, channel)
    -- including the new one -- falls below the C/I threshold.  Adjacent cells never share a channel (kept from the
    baseline).  Channels with the least aggregate leakage are preferred."""
    thr = 10 ** (-rf.ci_min_db / 10.0)                          # max tolerable I/C
    alloc = {c: set() for c in lit}
    interf = {}                                                 # (cell, ch) -> accumulated I/C
    for cell in sorted(lit, key=lambda c: -demand[c]):
        need = min(res.k_max, max(1, int(np.ceil(demand[cell] / res.chan_mbps))))
        cand = []
        for ch in range(res.channels):
            if any(adjacent(cell, o) and ch in alloc[o] for o in lit if o != cell):
                continue
            users = [o for o in lit if o != cell and ch in alloc[o]]
            own = sum(rf.leak(o, cell) for o in users)
            if own > thr:
                continue
            if any(interf.get((o, ch), 0.0) + rf.leak(cell, o) > thr for o in users):
                continue
            cand.append((own + sum(rf.leak(cell, o) for o in users), ch))
        for _, ch in sorted(cand)[:need]:
            for o in [o for o in lit if o != cell and ch in alloc[o]]:
                interf[(o, ch)] = interf.get((o, ch), 0.0) + rf.leak(cell, o)
                interf[(cell, ch)] = interf.get((cell, ch), 0.0) + rf.leak(o, cell)
            alloc[cell].add(ch)
    return alloc


def evaluate_rf(plan_step, cells, demand, res: Resources, rf: RFModel, horizon=600.0, dt=10.0):
    """Served traffic when channels below the C/I threshold are unusable (the honest metric for an RF-aware comparison)."""
    idx = {c: i for i, c in enumerate(cells)}
    served = tot = 0.0
    worst, below, chans = [], 0, 0
    for t in np.arange(0, horizon, dt):
        d = demand.at(t)
        lit, alloc = plan_step(t, d)
        use, ci = rf.usable(lit, alloc)
        for c in lit:
            served += min(len(use[c]) * res.chan_mbps, d[idx[c]])
        tot += d.sum()
        v = list(ci.values())
        if v:
            worst.append(min(v)); below += sum(x < rf.ci_min_db for x in v); chans += len(v)
    return {"served_fraction": served / tot, "worst_ci_db": float(min(worst)) if worst else None,
            "median_ci_db": float(np.median(worst)) if worst else None,
            "channels_below_threshold_frac": below / max(chans, 1)}


def compare_rf(seed=0, radius=3, horizon=600.0, theta3=4.0, spacing_km=45.0, ci_min_db=12.0):
    """Static reuse-3 vs dynamic (adjacency-only colouring) vs dynamic interference-aware colouring, all scored with the RF model."""
    from .beams import Demand, StaticPlan, DynamicPlan
    cells = hex_cells(radius); res = Resources()
    demand = Demand(cells, seed, horizon=horizon)
    rf = RFModel(cells, Pattern(theta3_deg=theta3), spacing_km=spacing_km, ci_min_db=ci_min_db)
    out = {}
    sp = StaticPlan(cells, res, demand.base)
    out["static_reuse3"] = evaluate_rf(sp.step, cells, demand, res, rf, horizon)
    dp = DynamicPlan(cells, res)
    out["dynamic_adjacency_only"] = evaluate_rf(dp.step, cells, demand, res, rf, horizon)
    dq = DynamicPlan(cells, res)

    def step_ci(t, d):
        lit, _ = dq.step(t, d)
        dem = {c: float(d[i]) for i, c in enumerate(cells)}
        a = assign_channels_ci(lit, dem, res, rf)
        return lit, a
    out["dynamic_ci_aware"] = evaluate_rf(step_ci, cells, demand, res, rf, horizon)
    return out
