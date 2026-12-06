"""SGP4-based constellation propagation, Walker generation, pass prediction.

Uses the `sgp4` reference implementation (same propagator behind TLE tooling).
Positions are TEME; rotated to ECEF with GMST (polar motion neglected: <10 m).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sgp4.api import Satrec, SatrecArray, WGS84, jday
from sgp4.propagation import gstime
from .geo import lla_to_ecef, elevation_deg, MU, RE

EPOCH_JD, EPOCH_FR = jday(2026, 1, 1, 0, 0, 0.0)
_EPOCH_SGP4 = (EPOCH_JD + EPOCH_FR) - 2433281.5   # days since 1949 Dec 31


def make_satrec(satnum: int, alt_km: float, inc_deg: float, raan_deg: float,
                ma_deg: float, ecc: float = 0.0001, argp_deg: float = 0.0,
                bstar: float = 1e-5) -> Satrec:
    a = RE + alt_km
    n_rad_min = np.sqrt(MU / a ** 3) * 60.0
    s = Satrec()
    s.sgp4init(WGS84, 'i', satnum, _EPOCH_SGP4, bstar, 0.0, 0.0, ecc,
               np.radians(argp_deg), np.radians(inc_deg), np.radians(ma_deg),
               n_rad_min, np.radians(raan_deg))
    return s


def walker(planes: int, per_plane: int, alt_km: float, inc_deg: float,
           phasing: int = 1, base_id: int = 10000):
    """Walker-delta i:T/P/F constellation. Returns (satrecs, ids, plane_idx, slot_idx)."""
    recs, ids, pl, sl = [], [], [], []
    total = planes * per_plane
    for p in range(planes):
        raan = 360.0 * p / planes
        for k in range(per_plane):
            ma = 360.0 * k / per_plane + 360.0 * phasing * p / total
            recs.append(make_satrec(base_id + len(recs), alt_km, inc_deg, raan, ma % 360.0))
            ids.append(f"SAT-{p:02d}-{k:02d}")
            pl.append(p); sl.append(k)
    return recs, ids, np.array(pl), np.array(sl)


def eci_to_ecef(r_eci, t_s):
    """Rotate TEME positions (..., T, 3) by GMST at times t_s (T,)."""
    jd = EPOCH_JD + EPOCH_FR + np.asarray(t_s) / 86400.0
    th = np.array([gstime(j) for j in np.atleast_1d(jd)])
    c, s = np.cos(th), np.sin(th)
    x = r_eci[..., 0]; y = r_eci[..., 1]; z = r_eci[..., 2]
    xe = c * x + s * y
    ye = -s * x + c * y
    return np.stack([xe, ye, z], axis=-1)


def propagate(recs, t_s):
    """Return (r_eci, v_eci) with shapes (N,T,3), times in seconds from epoch."""
    t_s = np.asarray(t_s, float)
    jd = np.full_like(t_s, EPOCH_JD)
    fr = EPOCH_FR + t_s / 86400.0
    e, r, v = SatrecArray(recs).sgp4(jd, fr)
    if np.any(e != 0):
        raise RuntimeError("SGP4 propagation error")
    return r, v


def sun_direction_eci(t_s):
    """Low-precision Sun unit vector in ECI (J2000-ish), good to ~1 deg."""
    d = (EPOCH_JD + EPOCH_FR - 2451545.0) + np.asarray(t_s) / 86400.0
    g = np.radians((357.529 + 0.98560028 * d) % 360)
    lam = np.radians((280.459 + 0.98564736 * d + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)
    eps = np.radians(23.439 - 3.56e-7 * d)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], axis=-1)


def in_sunlight(r_eci, t_s):
    """Cylindrical shadow model. r_eci (N,T,3) -> bool (N,T)."""
    s = sun_direction_eci(t_s)[None, :, :]
    proj = np.sum(r_eci * s, axis=-1)
    perp = np.linalg.norm(r_eci - proj[..., None] * s, axis=-1)
    return ~((proj < 0) & (perp < RE))


@dataclass
class Pass:
    start: float
    end: float
    max_elev_deg: float


class Constellation:
    """Precomputed ephemeris on a fixed time grid."""

    def __init__(self, recs, ids, t_grid, plane=None, slot=None):
        self.recs, self.ids = recs, list(ids)
        self.t = np.asarray(t_grid, float)
        r, v = propagate(recs, self.t)
        self.r_eci, self.v_eci = r, v
        self.r_ecef = eci_to_ecef(r, self.t)
        self.sunlit = in_sunlight(r, self.t)
        self.plane, self.slot = plane, slot
        self.n = len(recs)

    @classmethod
    def walker(cls, planes, per_plane, alt_km, inc_deg, t_grid, phasing=1):
        recs, ids, pl, sl = walker(planes, per_plane, alt_km, inc_deg, phasing)
        return cls(recs, ids, t_grid, pl, sl)

    def position(self, idx: int, k: int):
        return self.r_ecef[idx, k]

    def elevation(self, site_ecef, k: int):
        return elevation_deg(site_ecef[None, :], self.r_ecef[:, k, :])

    def passes(self, idx: int, lat: float, lon: float, min_elev: float = 10.0):
        site = lla_to_ecef(lat, lon)
        el = elevation_deg(site, self.r_ecef[idx])
        vis = el >= min_elev
        out, start = [], None
        for k, v in enumerate(vis):
            if v and start is None:
                start = k
            if (not v or k == len(vis) - 1) and start is not None:
                end = k if not v else k
                out.append(Pass(self.t[start], self.t[end], float(el[start:end + 1].max())))
                start = None
        return out
