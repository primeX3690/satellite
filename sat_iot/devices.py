"""IoT device fleets: ships (moving), farm sensors (static), trucks (route-following)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sim_common.geo import lla_to_ecef

KM_PER_DEG = 111.195


def _hav_km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


@dataclass
class FleetSpec:
    kind: str                    # ship | farm | truck
    count: int
    box: tuple = (0, 0, 0, 0)    # lat_min, lat_max, lon_min, lon_max
    speed_kmh: float = 0.0
    period_s: float = 900.0
    msg_bytes: int = 32
    alert_rate_per_day: float = 0.05
    route: list | None = None


class Fleet:
    def __init__(self, spec: FleetSpec, rng: np.random.Generator):
        self.spec = spec
        n = spec.count
        self.n = n
        if spec.kind == "truck":
            route = np.array(spec.route, float)
            seg = np.array([_hav_km(route[i], route[i + 1]) for i in range(len(route) - 1)])
            self.route, self.cum = route, np.concatenate([[0], np.cumsum(seg)])
            self.s = rng.uniform(0, self.cum[-1], n)
            self.dir = rng.choice([-1.0, 1.0], n)
            self.lat = np.zeros(n); self.lon = np.zeros(n)
            self._place_trucks()
        else:
            la0, la1, lo0, lo1 = spec.box
            self.lat = rng.uniform(la0, la1, n)
            self.lon = rng.uniform(lo0, lo1, n)
            self.heading = rng.uniform(0, 2 * np.pi, n)
        self.next_tx = rng.uniform(0, spec.period_s, n)
        self.rng = rng
        self.alert_p_per_s = spec.alert_rate_per_day / 86400.0

    def _place_trucks(self):
        s = np.clip(self.s, 0, self.cum[-1])
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.cum) - 2)
        f = (s - self.cum[i]) / np.maximum(self.cum[i + 1] - self.cum[i], 1e-9)
        self.lat = self.route[i, 0] + f * (self.route[i + 1, 0] - self.route[i, 0])
        self.lon = self.route[i, 1] + f * (self.route[i + 1, 1] - self.route[i, 1])

    def step(self, dt: float):
        v = self.spec.speed_kmh / 3600.0 * dt
        k = self.spec.kind
        if k == "ship":
            self.heading += self.rng.normal(0, 0.02, self.n)
            self.lat += v * np.cos(self.heading) / KM_PER_DEG
            self.lon += v * np.sin(self.heading) / (KM_PER_DEG * np.cos(np.radians(self.lat)))
            la0, la1, lo0, lo1 = self.spec.box
            bad = (self.lat < la0) | (self.lat > la1) | (self.lon < lo0) | (self.lon > lo1)
            self.heading[bad] += np.pi
            self.lat = np.clip(self.lat, la0, la1); self.lon = np.clip(self.lon, lo0, lo1)
        elif k == "truck":
            self.s += self.dir * v
            over = (self.s > self.cum[-1]) | (self.s < 0)
            self.dir[over] *= -1
            self.s = np.clip(self.s, 0, self.cum[-1])
            self._place_trucks()

    def ecef(self):
        return lla_to_ecef(self.lat, self.lon, 0.0)

    def due_messages(self, t: float, dt: float):
        """Return (idx_periodic, idx_alert) of devices generating messages in [t, t+dt)."""
        per = np.where(self.next_tx < t + dt)[0]
        self.next_tx[per] += self.spec.period_s * self.rng.uniform(0.9, 1.1, len(per))
        al = np.where(self.rng.random(self.n) < self.alert_p_per_s * dt)[0]
        return per, al
