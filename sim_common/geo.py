"""WGS84 geodesy helpers (vectorised)."""
from __future__ import annotations
import numpy as np

A = 6378.137            # km
F = 1 / 298.257223563
E2 = F * (2 - F)
RE = 6371.0             # mean radius, km
MU = 398600.4418        # km^3/s^2
OMEGA_E = 7.2921150e-5  # rad/s


def lla_to_ecef(lat_deg, lon_deg, alt_km=0.0):
    lat = np.radians(lat_deg); lon = np.radians(lon_deg)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    x = (n + alt_km) * np.cos(lat) * np.cos(lon)
    y = (n + alt_km) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - E2) + alt_km) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_lla(r):
    r = np.asarray(r, float)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(5):
        n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - E2 * n / (n + alt)))
    return np.degrees(lat), np.degrees(lon), alt


def elevation_deg(site_ecef, sat_ecef):
    """Elevation of sat(s) seen from site(s). Broadcasts over leading dims."""
    site = np.asarray(site_ecef, float); sat = np.asarray(sat_ecef, float)
    rho = sat - site
    up = site / np.linalg.norm(site, axis=-1, keepdims=True)
    rng = np.linalg.norm(rho, axis=-1)
    s = np.sum(rho * up, axis=-1) / np.maximum(rng, 1e-9)
    return np.degrees(np.arcsin(np.clip(s, -1, 1)))


def slant_range_km(site_ecef, sat_ecef):
    return np.linalg.norm(np.asarray(sat_ecef) - np.asarray(site_ecef), axis=-1)


def line_of_sight(r1, r2, margin_km=80.0):
    """True if segment r1-r2 clears Earth (+atmosphere margin). Vectorised."""
    r1 = np.asarray(r1, float); r2 = np.asarray(r2, float)
    d = r2 - r1
    dd = np.sum(d * d, axis=-1)
    t = np.clip(-np.sum(r1 * d, axis=-1) / np.maximum(dd, 1e-12), 0.0, 1.0)
    closest = r1 + d * t[..., None]
    return np.linalg.norm(closest, axis=-1) > (RE + margin_km)
