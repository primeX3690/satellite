"""Conjunction screening vs a debris catalog: coarse screen -> TCA refinement -> Pc estimate.

Catalog: synthetic LEO population (random elements) plus *crafted* threat objects whose
orbits are numerically tuned (using SGP4 itself) to pass a chosen satellite at a chosen
miss distance - this gives the screening a known ground truth to be validated against.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sim_common.orbit import make_satrec, propagate, EPOCH_JD
from sim_common.geo import MU, RE, A as _A

J2 = 1.08262668e-3


def raan_rate_deg_s(alt_km, inc_deg):
    a = RE + alt_km
    n = np.sqrt(MU / a ** 3)
    return np.degrees(-1.5 * J2 * n * (RE / a) ** 2 * np.cos(np.radians(inc_deg)))


def seg_min(rel, t):
    """Exact minimum of |rel(t)| for piecewise-linear rel. rel (..., N, 3), t (N,). Returns (dmin, t_at_min)."""
    a, b = rel[..., :-1, :], rel[..., 1:, :]
    d = b - a
    dd = np.sum(d * d, axis=-1)
    s = np.clip(-np.sum(a * d, axis=-1) / np.maximum(dd, 1e-12), 0.0, 1.0)
    dist = np.linalg.norm(a + d * s[..., None], axis=-1)
    k = dist.argmin(axis=-1)
    kk = k[..., None]
    smin = np.take_along_axis(s, kk, axis=-1)[..., 0]
    tt = t[k] + smin * (t[k + 1] - t[k])
    return np.take_along_axis(dist, kk, axis=-1)[..., 0], tt


def orbit_elements(rec):
    """(alt_km, inc_deg, raan_deg, ma_deg) of an SGP4 satrec at epoch."""
    n = rec.no_kozai / 60.0
    a = (MU / n ** 2) ** (1 / 3)
    return a - RE, np.degrees(rec.inclo), np.degrees(rec.nodeo), np.degrees(rec.mo)


def random_debris(n: int, seed: int = 0, alt_range=(450, 750), base_id=50000):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        recs.append(make_satrec(base_id + i, rng.uniform(*alt_range), rng.uniform(30, 100),
                                rng.uniform(0, 360), rng.uniform(0, 360), ecc=rng.uniform(0, 0.01),
                                argp_deg=rng.uniform(0, 360), bstar=rng.uniform(1e-5, 1e-4)))
    return recs


def _min_dist_window(rec_s, recs_d, t_c, half=150.0, dt=0.5):
    t = np.arange(t_c - half, t_c + half + dt, dt)
    rs, _ = propagate([rec_s], t)
    rd, _ = propagate(recs_d, t)
    return seg_min(rd - rs, t)


def craft_conjunction(rec_sat, t_c: float, miss_km: float, rel_inc_deg: float, satnum: int):
    """Debris orbit that passes `rec_sat` near time t_c at ~miss_km (found by grid search on SGP4)."""
    alt, inc, raan, ma = orbit_elements(rec_sat)
    # time at which sat crosses its ascending node nearest to t_c  -> adjust MA so debris crosses then too
    n_deg_s = np.degrees(rec_sat.no_kozai / 60.0)
    # snap t_c to the next node crossing (arg. of latitude = 0 or 180 deg): planes only intersect there
    u0 = ma % 360.0
    k = np.ceil(((n_deg_s * t_c + u0) / 180.0) - 1e-9)
    t_c = (k * 180.0 - u0) / n_deg_s
    u_c = (k * 180.0) % 360.0                                  # 0 (asc.) or 180 (desc.)
    inc_d = (inc + rel_inc_deg) % 180.0
    d_raan = (raan_rate_deg_s(alt, inc) - raan_rate_deg_s(alt, inc_d)) * t_c
    # 3-parameter search (RAAN, phase, altitude): SGP4's Kozai->Brouwer conversion makes the
    # semi-major axis depend on inclination, so altitude must be a free parameter too.
    cO, cM, cA, spO, spM, spA = 0.0, 0.0, 0.0, 1.5, 1.5, 15.0
    for it in range(6):
        cands = []
        for dO in np.linspace(cO - spO, cO + spO, 9):
            for dM in np.linspace(cM - spM, cM + spM, 17):
                for dA in np.linspace(cA - spA, cA + spA, 9):
                    ma0 = (u_c - n_deg_s * t_c + dM) % 360.0
                    cands.append((dO, dM, dA, make_satrec(satnum, alt + dA, inc_d, (raan + d_raan + dO) % 360.0, ma0)))
        d, tt = _min_dist_window(rec_sat, [c[3] for c in cands], t_c, half=300.0, dt=0.5)
        if it < 5:
            j = int(np.argmin(d))
            cO, cM, cA = cands[j][0], cands[j][1], cands[j][2]
            spO, spM, spA = spO / 3.5, spM / 4.0, spA / 3.5
    i = int(np.argmin(np.abs(d - miss_km) + 5.0 * (d < 0.02)))
    cands = [c[3] for c in cands]
    return cands[i], float(d[i]), float(tt[i])


@dataclass
class Conjunction:
    sat: int
    deb: int
    tca: float
    miss_km: float
    rel_speed_kms: float
    pc: float = 0.0


def pc_estimate(miss_km, sigma_km=0.5, hard_body_m=10.0):
    """Small-target 2-D isotropic Gaussian approximation of collision probability."""
    R = hard_body_m / 1000.0
    return (R ** 2 / (2 * sigma_km ** 2)) * np.exp(-(np.asarray(miss_km) ** 2) / (2 * sigma_km ** 2))


def _coarse_numpy(rs, rd, thr_km, ch=40):
    S, D, T = rs.shape[0], rd.shape[0], rs.shape[1]
    out = []
    for a in range(0, T, ch):
        b = min(a + ch, T)
        dist = np.linalg.norm(rs[:, None, a:b, :] - rd[None, :, a:b, :], axis=-1)       # (S,D,Tc)
        s, d, k = np.nonzero(dist < thr_km)
        out.append((s, d, k + a, dist[s, d, k]))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


def screen(sat_recs, deb_recs, horizon_s: float, dt: float = 10.0, coarse_km: float = 120.0,
           sigma_km: float = 0.5, hard_body_m: float = 10.0, report_km: float = 5.0, native=None):
    """Return conjunctions with refined miss < report_km, sorted by Pc (desc). native=None -> C++ if built."""
    from native import opc_dsp
    if native is None:
        native = opc_dsp.available()
    t = np.arange(0.0, horizon_s + dt, dt)
    rs, vs = propagate(sat_recs, t)
    rd, vd = propagate(deb_recs, t)
    hs, hd, hk, hdist = opc_dsp.screen_coarse(rs, rd, coarse_km) if native else _coarse_numpy(rs, rd, coarse_km)
    hits = {}
    for s, d, k, dist in zip(hs.tolist(), hd.tolist(), hk.tolist(), hdist.tolist()):
        hits.setdefault((int(s), int(d)), []).append((int(k), float(dist)))
    # a pair can have several distinct encounters (planes cross twice per orbit): cluster by time
    cand = {}
    gap = max(int(600.0 / dt), 2)
    for key, lst in hits.items():
        lst.sort()
        cluster = [lst[0]]
        for item in lst[1:] + [None]:
            if item is not None and item[0] - cluster[-1][0] <= gap:
                cluster.append(item); continue
            kbest = min(cluster, key=lambda x: x[1])
            cand[key + (kbest[0],)] = (kbest[1], kbest[0])
            if item is not None:
                cluster = [item]
    out = []
    for (s, d, _kk), (_, k) in cand.items():
        tc = t[k]
        half = 2.0 * dt
        tt = np.arange(max(tc - half, 0.0), tc + half + 0.5, 0.5)
        r1, v1 = propagate([sat_recs[s]], tt)
        r2, v2 = propagate([deb_recs[d]], tt)
        dmin, tmin = seg_min((r2[0] - r1[0])[None], tt)
        dmin, tmin = float(dmin[0]), float(tmin[0])
        if dmin < report_km:
            j = int(np.clip(np.searchsorted(tt, tmin), 0, len(tt) - 1))
            rel = float(np.linalg.norm(v2[0, j] - v1[0, j]))
            out.append(Conjunction(s, d, tmin, dmin, rel, float(pc_estimate(dmin, sigma_km, hard_body_m))))
    # merge duplicates of the same pair within one orbit (keep closest)
    out.sort(key=lambda c: -c.pc)
    return out
