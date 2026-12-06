"""Traffic demand: city hot-spots (population-weighted) to internet gateways, with diurnal profile."""
from __future__ import annotations
import numpy as np
from sim_common.geo import lla_to_ecef

# (name, lat, lon, weight)
CITIES = [
    ("Delhi", 28.61, 77.21, 3.0), ("Mumbai", 19.08, 72.88, 2.8), ("Bengaluru", 12.97, 77.59, 2.2),
    ("Kolkata", 22.57, 88.36, 1.8), ("Chennai", 13.08, 80.27, 1.6), ("Hyderabad", 17.39, 78.49, 1.5),
    ("Lagos", 6.52, 3.38, 2.0), ("Nairobi", -1.29, 36.82, 1.0), ("Dhaka", 23.81, 90.41, 1.8),
    ("Jakarta", -6.21, 106.85, 2.0), ("Manila", 14.60, 120.98, 1.4), ("Cairo", 30.04, 31.24, 1.6),
    ("Sao Paulo", -23.55, -46.63, 1.8), ("Mexico City", 19.43, -99.13, 1.6), ("Istanbul", 41.01, 28.98, 1.4),
]
GATEWAYS = [("Bengaluru-GW", 13.0, 77.6), ("Frankfurt-GW", 50.1, 8.7), ("Singapore-GW", 1.35, 103.8),
            ("Virginia-GW", 38.9, -77.4)]


def city_arrays():
    lat = np.array([c[1] for c in CITIES]); lon = np.array([c[2] for c in CITIES])
    w = np.array([c[3] for c in CITIES])
    return lla_to_ecef(lat, lon), w, lon


def gateway_ecef():
    return lla_to_ecef(np.array([g[1] for g in GATEWAYS]), np.array([g[2] for g in GATEWAYS]))


def demand_gbps(t_s: float, weights, lon_deg, peak_gbps_per_unit=0.9):
    """Diurnal demand: peak ~20:00 local solar time, trough ~04:00."""
    local_h = (t_s / 3600.0 + lon_deg / 15.0) % 24.0
    diurnal = 0.55 + 0.45 * np.cos((local_h - 20.0) / 24.0 * 2 * np.pi)
    return weights * peak_gbps_per_unit * diurnal
