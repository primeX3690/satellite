"""Time-varying LEO network graph: +Grid ISLs (intra-plane + inter-plane) and ground access links."""
from __future__ import annotations
import numpy as np
from sim_common.geo import line_of_sight, elevation_deg, slant_range_km

C_KM_S = 299792.458


class Topology:
    def __init__(self, const, gateways_ecef: np.ndarray, cities_ecef: np.ndarray,
                 max_isl_km: float = 5000.0, min_elev: float = 25.0):
        self.c = const
        self.gw, self.cities = gateways_ecef, cities_ecef
        self.max_isl = max_isl_km
        self.min_elev = min_elev
        P = int(const.plane.max()) + 1
        K = int(const.slot.max()) + 1
        self.P, self.K = P, K
        idx = lambda p, k: (p % P) * K + (k % K)
        edges = set()
        for p in range(P):
            for k in range(K):
                a = idx(p, k)
                edges.add(tuple(sorted((a, idx(p, k + 1)))))        # intra-plane
                edges.add(tuple(sorted((a, idx(p + 1, k)))))        # inter-plane (adjacent)
        self.edges = np.array(sorted(edges))
        self.S = const.n

    def isl_state(self, k: int):
        """Return (edge array, up-mask, delay_s) for ISLs at time index k."""
        r = self.c.r_ecef[:, k, :]
        a, b = r[self.edges[:, 0]], r[self.edges[:, 1]]
        d = np.linalg.norm(a - b, axis=1)
        up = (d < self.max_isl) & line_of_sight(a, b)
        return self.edges, up, d / C_KM_S

    def access(self, k: int):
        """Best serving sat per city and per gateway (index, delay_s, ok-mask)."""
        r = self.c.r_ecef[:, k, :]

        def best(sites):
            el = elevation_deg(sites[:, None, :], r[None, :, :])
            i = np.argmax(el, axis=1)
            ok = el[np.arange(len(sites)), i] >= self.min_elev
            d = slant_range_km(sites, r[i]) / C_KM_S
            return i, d, ok

        return best(self.cities), best(self.gw)
