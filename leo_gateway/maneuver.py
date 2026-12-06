"""Minimum-delta-v avoidance planner.

Burn effect is computed with a batched RK4 two-body+J2 propagator (as a *difference* against the
un-burned trajectory, so model error common to both cancels) and applied to the SGP4-derived
relative geometry. Candidates: burn lead time x direction (+/-along-track, +/-radial) x dv grid.
Chooses the smallest dv that drives Pc below the threshold, subject to dv / fuel / power limits.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sim_common.geo import MU, RE, A as RE_EQ
from sim_common.orbit import propagate
from .conjunction import pc_estimate, J2

G0 = 9.80665


def accel(r):
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    a = -MU * r / rn ** 3
    z2 = (r[..., 2:3] / rn) ** 2
    f = 1.5 * J2 * MU * RE_EQ ** 2 / rn ** 5
    j = np.concatenate([r[..., 0:1] * (5 * z2 - 1), r[..., 1:2] * (5 * z2 - 1), r[..., 2:3] * (5 * z2 - 3)], axis=-1)
    return a + f * j


def rk4_batch(x0, t_total, dt=2.0, native=None):
    """x0: (K,6) km, km/s -> trajectory (K, N+1, 6) sampled every dt. native: None = use C++ kernel if built."""
    from native import opc_dsp
    if native is None:
        native = opc_dsp.available()
    if native:
        return opc_dsp.rk4_batch(x0, t_total, dt, j2=True)
    n = int(np.ceil(t_total / dt))
    x = x0.copy()
    out = np.empty((x0.shape[0], n + 1, 6))
    out[:, 0] = x

    def f(s):
        return np.concatenate([s[:, 3:], accel(s[:, :3])], axis=1)

    for i in range(n):
        k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, i + 1] = x
    return out


def rtn_frame(r, v):
    R = r / np.linalg.norm(r)
    N = np.cross(r, v); N /= np.linalg.norm(N)
    T = np.cross(N, R)
    return R, T, N


@dataclass
class ManeuverPlan:
    feasible: bool
    dv_mps: float = 0.0
    direction: str = ""
    t_burn: float = 0.0
    lead_s: float = 0.0
    new_miss_km: float = 0.0
    new_pc: float = 0.0
    old_miss_km: float = 0.0
    old_pc: float = 0.0
    propellant_kg: float = 0.0
    reason: str = ""


def _seg_min_dist(rel):
    """Min distance of piecewise-linear path rel (..., N, 3)."""
    a, b = rel[..., :-1, :], rel[..., 1:, :]
    d = b - a
    dd = np.sum(d * d, axis=-1)
    t = np.clip(-np.sum(a * d, axis=-1) / np.maximum(dd, 1e-12), 0, 1)
    p = a + d * t[..., None]
    return np.linalg.norm(p, axis=-1).min(axis=-1)


def plan_avoidance(sat_rec, deb_rec, tca: float, now: float = 0.0, pc_limit: float = 1e-6,
                   sigma_km: float = 0.5, hard_body_m: float = 10.0, sat_mass_kg: float = 120.0,
                   isp_s: float = 220.0, dv_max_mps: float = 1.0, min_lead_s: float = 900.0,
                   lead_orbits=(0.25, 0.5, 0.75, 1.0, 1.25), n_dv: int = 48, window_s: float = 120.0) -> ManeuverPlan:
    period = 2 * np.pi * np.sqrt(((RE + 600.0) ** 3) / MU)
    tw = np.arange(tca - window_s, tca + window_s + 1.0, 1.0)
    rs_w, _ = propagate([sat_rec], tw)
    rd_w, _ = propagate([deb_rec], tw)
    rel0 = rd_w[0] - rs_w[0]
    old_miss = float(_seg_min_dist(rel0[None])[0])
    old_pc = float(pc_estimate(old_miss, sigma_km, hard_body_m))
    if old_pc <= pc_limit:
        return ManeuverPlan(True, 0.0, "none", now, 0.0, old_miss, old_pc, old_miss, old_pc, 0.0, "no maneuver needed")
    dvs = np.geomspace(0.002, dv_max_mps, n_dv) / 1000.0                      # km/s
    best = None
    for lead in lead_orbits:
        tau = lead * period
        t_burn = tca - tau
        if t_burn - now < min_lead_s * 0 + 0 or tau < min_lead_s:
            continue
        if t_burn < now:
            continue
        rb, vb = propagate([sat_rec], np.array([t_burn]))
        r0, v0 = rb[0, 0], vb[0, 0]
        R, T, N = rtn_frame(r0, v0)
        dirs = {"+T": T, "-T": -T, "+R": R, "-R": -R}
        states = [np.concatenate([r0, v0])]
        meta = [None]
        for name, u in dirs.items():
            for dv in dvs:
                states.append(np.concatenate([r0, v0 + dv * u])); meta.append((name, dv))
        total = tau + window_s
        traj = rk4_batch(np.array(states), total, dt=1.0)          # (K, N+1, 6), 1 s samples
        i0 = int(round(tau - window_s)); i1 = int(round(tau + window_s))
        delta = traj[1:, i0:i1 + 1, :3] - traj[0:1, i0:i1 + 1, :3]  # displacement due to burn
        rel = rel0[None, : delta.shape[1]] - delta                 # new relative vector (debris - sat')
        miss = _seg_min_dist(rel)
        pc = pc_estimate(miss, sigma_km, hard_body_m)
        ok = np.where(pc <= pc_limit)[0]
        if len(ok):
            j = ok[np.argmin([meta[1 + q][1] for q in ok])]
            name, dv = meta[1 + j]
            if best is None or dv < best[0]:
                best = (dv, name, t_burn, tau, float(miss[j]), float(pc[j]))
    if best is None:
        return ManeuverPlan(False, 0, "", 0, 0, old_miss, old_pc, old_miss, old_pc, 0, "no feasible burn within limits")
    dv, name, t_burn, tau, miss, pc = best
    prop = sat_mass_kg * (1 - np.exp(-dv * 1000.0 / (G0 * isp_s)))
    return ManeuverPlan(True, dv * 1000.0, name, t_burn, tau, miss, pc, old_miss, old_pc, float(prop), "ok")


def burn_feasible(budgets, plan: ManeuverPlan, power_w: float = 35.0, cpu_ms: float = 200.0) -> bool:
    """Check the platform can afford ADCS slew + thruster power for this burn right now."""
    return plan.feasible and budgets.can_run(power_w, cpu_ms, 0)
