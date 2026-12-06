"""Ground-segment contact planning: pass windows over a station network and antenna-time scheduling.

* contact_windows : visibility windows (satellite x station) from the ephemeris.
* schedule_exact  : optimal weighted-interval scheduling for ONE antenna (dynamic programming).
* schedule_greedy : multi-antenna / multi-station planner (greedy by volume; a satellite can use only one
                    antenna at a time and an antenna one satellite at a time). Heuristic: compare with
                    schedule_exact on single-resource instances (tests/test_ground_segment.py).
"""
from __future__ import annotations
from dataclasses import dataclass
import bisect
import numpy as np
from sim_common.geo import lla_to_ecef, elevation_deg


@dataclass(frozen=True)
class Contact:
    sat: int
    station: int
    t_start: float
    t_end: float
    max_elev: float
    volume_bytes: float = 0.0

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def contact_windows(const, stations_lla, min_elev=5.0, rate_bps=1e6, setup_s=30.0):
    """stations_lla: list of (lat, lon). Returns Contacts with usable volume (setup/teardown time removed)."""
    out = []
    for g, (lat, lon) in enumerate(stations_lla):
        site = lla_to_ecef(lat, lon)
        el = elevation_deg(site, const.r_ecef)                      # (S,T)
        vis = el >= min_elev
        for s in range(const.n):
            v = vis[s]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(int), [0]])))
            for a, b in zip(edges[::2], edges[1::2]):
                t0, t1 = const.t[a], const.t[b - 1]
                usable = max(t1 - t0 - setup_s, 0.0)
                if usable > 0:
                    out.append(Contact(s, g, float(t0), float(t1), float(el[s, a:b].max()), usable * rate_bps / 8.0))
    return sorted(out, key=lambda c: c.t_start)


def schedule_exact(contacts):
    """Max-volume subset of non-overlapping contacts for a single antenna (weighted interval scheduling, O(n log n))."""
    cs = sorted(contacts, key=lambda c: c.t_end)
    ends = [c.t_end for c in cs]
    best = [0.0] * (len(cs) + 1)
    take = [False] * (len(cs) + 1)
    prev = []
    for c in cs:
        prev.append(bisect.bisect_right(ends, c.t_start))
    for i, c in enumerate(cs, 1):
        incl = c.volume_bytes + best[prev[i - 1]]
        if incl > best[i - 1]:
            best[i], take[i] = incl, True
        else:
            best[i] = best[i - 1]
    chosen, i = [], len(cs)
    while i > 0:
        if take[i]:
            chosen.append(cs[i - 1]); i = prev[i - 1]
        else:
            i -= 1
    return sorted(chosen, key=lambda c: c.t_start), best[-1]


def schedule_greedy(contacts, antennas_per_station=1, n_stations=None):
    """Greedy by volume with per-antenna and per-satellite conflict checks. Returns (chosen, total_bytes)."""
    n_st = n_stations if n_stations is not None else (max(c.station for c in contacts) + 1 if contacts else 0)
    ant = {(g, k): [] for g in range(n_st) for k in range(antennas_per_station)}
    sat_busy: dict[int, list] = {}
    chosen = []

    def free(slots, c):
        return all(c.t_end <= a or c.t_start >= b for a, b in slots)

    for c in sorted(contacts, key=lambda c: -c.volume_bytes):
        if not free(sat_busy.get(c.sat, []), c):
            continue
        for k in range(antennas_per_station):
            if free(ant[(c.station, k)], c):
                ant[(c.station, k)].append((c.t_start, c.t_end))
                sat_busy.setdefault(c.sat, []).append((c.t_start, c.t_end))
                chosen.append(c)
                break
    return sorted(chosen, key=lambda c: c.t_start), float(sum(c.volume_bytes for c in chosen))


def validate_schedule(chosen, antennas_per_station=1):
    """True iff no satellite is double-booked and no station exceeds its antenna count at any instant."""
    ev = {}
    for c in chosen:
        ev.setdefault(("sat", c.sat), []).append(c)
        ev.setdefault(("gs", c.station), []).append(c)
    for (kind, _), lst in ev.items():
        limit = 1 if kind == "sat" else antennas_per_station
        pts = sorted([(c.t_start, 1) for c in lst] + [(c.t_end, -1) for c in lst], key=lambda x: (x[0], x[1]))
        load = 0
        for _, d in pts:
            load += d
            if load > limit:
                return False
    return True
