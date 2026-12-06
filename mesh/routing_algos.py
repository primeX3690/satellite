"""Point-to-point path algorithms for orbital routing: Dijkstra and A* with a geometric (light-time) heuristic.

On a +Grid ISL graph with edge cost = propagation delay = distance / c, the straight-line light time between two
satellites is an admissible and consistent heuristic, so A* returns the same optimal cost as Dijkstra while
expanding fewer nodes. (Congestion-priced costs are >= delay, so the heuristic stays admissible.)
"""
from __future__ import annotations
import heapq
import numpy as np

C_KM_S = 299792.458


def dijkstra(adj, src, dst):
    """adj: {u: [(v, cost)]}. Returns (cost, path, expanded)."""
    dist = {src: 0.0}; prev = {}; heap = [(0.0, src)]; done = set(); expanded = 0
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u); expanded += 1
        if u == dst:
            break
        for v, c in adj.get(u, ()):
            nd = d + c
            if nd < dist.get(v, float("inf")):
                dist[v] = nd; prev[v] = u; heapq.heappush(heap, (nd, v))
    if dst not in dist:
        return float("inf"), [], expanded
    return dist[dst], _path(prev, src, dst), expanded


def astar(adj, src, dst, h):
    """h(u) = admissible estimate of cost from u to dst."""
    g = {src: 0.0}; prev = {}; heap = [(h(src), 0.0, src)]; closed = set(); expanded = 0
    while heap:
        f, gu, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u); expanded += 1
        if u == dst:
            return gu, _path(prev, src, dst), expanded
        for v, c in adj.get(u, ()):
            ng = gu + c
            if ng < g.get(v, float("inf")):
                g[v] = ng; prev[v] = u; heapq.heappush(heap, (ng + h(v), ng, v))
    return float("inf"), [], expanded


def _path(prev, src, dst):
    p = [dst]
    while p[-1] != src:
        p.append(prev[p[-1]])
    return p[::-1]


def light_time_heuristic(positions_km: np.ndarray, dst: int):
    tgt = positions_km[dst]
    return lambda u: float(np.linalg.norm(positions_km[u] - tgt) / C_KM_S)


def adjacency_from_topology(topo, k: int, congestion=None):
    """Build adjacency {sat: [(nbr, delay_s)]} from leo_gateway.topology.Topology at time index k."""
    edges, up, delay = topo.isl_state(k)
    adj = {}
    for (a, b), u, d in zip(edges, up, delay):
        if u:
            w = d + (congestion.get((int(a), int(b)), 0.0) if congestion else 0.0)
            adj.setdefault(int(a), []).append((int(b), float(w)))
            adj.setdefault(int(b), []).append((int(a), float(w)))
    return adj
