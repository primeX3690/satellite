"""Routing engines on the time-varying graph.

* StaticRouter       - delay-only shortest paths (what ground-planned networks do)
* LoadAwareRouter    - congestion-priced shortest paths, iterative (onboard, no ground in the loop)
Failure handling is modelled by *when* the router learns of a failure:
  ground-controlled: detect -> downlink -> ground recompute -> uplink  (tens of seconds to minutes)
  autonomous       : local hello timeout + onboard recompute          (seconds)
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ISL_CAP_GBPS = 10.0
ACCESS_CAP_GBPS = 20.0


def build_graph(S, G, edges, up, delay, failed_edges=None, failed_nodes=None, load=None, alpha=3.0, cap=ISL_CAP_GBPS):
    """Nodes: 0..S-1 satellites. Returns csr weight matrix over satellites (symmetric)."""
    m = up.copy()
    if failed_edges is not None and len(failed_edges):
        m &= ~failed_edges
    if failed_nodes is not None and len(failed_nodes):
        m &= ~(failed_nodes[edges[:, 0]] | failed_nodes[edges[:, 1]])
    w = delay.copy()
    if load is not None:
        u = np.clip(load / cap, 0, 3.0)
        w = w * (1.0 + alpha * u ** 2)
    i = np.concatenate([edges[m, 0], edges[m, 1]])
    j = np.concatenate([edges[m, 1], edges[m, 0]])
    ww = np.concatenate([w[m], w[m]])
    return csr_matrix((ww, (i, j)), shape=(S, S)), m


def route_flows(graph, edges, mask, src_sat, dst_sat, demand):
    """Route each flow on shortest path; return (per-edge load Gbps (both dirs summed), delivered mask, path delay)."""
    S = graph.shape[0]
    uniq = np.unique(src_sat)
    dist, pred = dijkstra(graph, directed=False, indices=uniq, return_predecessors=True)
    row = {s: i for i, s in enumerate(uniq)}
    eid = {}
    for e, (a, b) in enumerate(edges):
        eid[(a, b)] = e; eid[(b, a)] = e
    load = np.zeros(len(edges))
    ok = np.zeros(len(src_sat), bool)
    delay = np.full(len(src_sat), np.inf)
    hops = np.zeros(len(src_sat), int)
    paths = [None] * len(src_sat)
    for f, (s, d) in enumerate(zip(src_sat, dst_sat)):
        r = row[s]
        if not np.isfinite(dist[r, d]):
            continue
        ok[f] = True
        delay[f] = dist[r, d]
        node = d
        pe = []
        while node != s:
            p = pred[r, node]
            load[eid[(p, node)]] += demand[f]
            pe.append(eid[(p, node)])
            node = p; hops[f] += 1
        paths[f] = pe
    return load, ok, delay, hops, paths


def paths_edges(graph, edges, src, dst):
    """Edge-id list of the shortest path src->dst (or None)."""
    dist, pred = dijkstra(graph, directed=False, indices=[src], return_predecessors=True)
    if not np.isfinite(dist[0, dst]):
        return None
    eid = {}
    for e, (a, b) in enumerate(edges):
        eid[(a, b)] = e; eid[(b, a)] = e
    out, node = [], dst
    while node != src:
        p = pred[0, node]
        out.append(eid[(p, node)]); node = p
    return out


class LoadAwareRouter:
    def __init__(self, iters=3):
        self.iters = iters

    def solve(self, S, G, edges, up, delay, src, dst, demand, failed_edges=None, failed_nodes=None):
        load = None
        best = None
        for _ in range(self.iters):
            g, m = build_graph(S, G, edges, up, delay, failed_edges, failed_nodes, load)
            new_load, ok, d, h, paths = route_flows(g, edges, m, src, dst, demand)
            load = new_load if load is None else 0.5 * load + 0.5 * new_load
            best = (new_load, ok, d, h, paths)
        return best


class StaticRouter:
    def solve(self, S, G, edges, up, delay, src, dst, demand, failed_edges=None, failed_nodes=None):
        g, m = build_graph(S, G, edges, up, delay, failed_edges, failed_nodes, None)
        return route_flows(g, edges, m, src, dst, demand)
