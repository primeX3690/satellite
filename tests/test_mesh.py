import numpy as np
import pytest
from mesh import scenario as S
from mesh.sim import Sim
from mesh.agent import Params
from mesh import routing_algos as ra


def _line(extra_params=None, gw_at=0, end=20_000_000, flow_start=5_000_000, count=100):
    topo = [{"t": 0, "isl": [(0, 1, 5000, 1_000_000), (1, 2, 5000, 1_000_000)], "gw": [(2, 3, 3000, 1_000_000)]}]
    if gw_at:
        topo = [{"t": 0, "isl": topo[0]["isl"], "gw": []}, {"t": gw_at, "isl": topo[0]["isl"], "gw": topo[0]["gw"]}]
    return {"n": 3, "g": 1, "end": end, "params": extra_params or {}, "topo": topo,
            "flows": [dict(src=0, dst=-1, start=flow_start, interval=100_000, count=count, size=500)], "fails": []}


def _ring(n=8, dead_us=3_000_000, fail=True, dur=0, end=40_000_000):
    """Ring of n sats; gateway attached to sat 0 and sat n//2; flow from sat n//4 -> either gateway."""
    cap = 10_000_000
    isl = [(i, (i + 1) % n, 5000, cap) if i < (i + 1) % n else ((i + 1) % n, i, 5000, cap) for i in range(n)]
    sc = {"n": n, "g": 2, "end": end, "params": {"dead_us": dead_us},
          "topo": [{"t": 0, "isl": sorted(isl), "gw": [(0, n, 3000, cap), (n // 2, n + 1, 3000, cap)]}],
          "flows": [dict(src=n // 4, dst=-1, start=5_000_000, interval=20_000, count=1500, size=500)], "fails": []}
    return sc


def test_line_scenario_delivers_with_exact_latency():
    # verifies: REQ-MESH-01
    m = Sim(_line()).run()
    assert m["sent"] == m["delivered"] == 100 and m["dropped"] == 0
    assert m["latency_mean_us"] == 5000 + 5000 + 3000 + 3 * 500           # 3 hops: propagation + serialisation at 1 MB/s


def test_blind_spot_store_carry_forward_then_delivery():
    # verifies: REQ-MESH-02
    m = Sim(_line(gw_at=10_000_000, end=25_000_000)).run()
    assert m["sent"] == m["delivered"] == 100 and m["dropped"] == 0        # nothing lost while no gateway is visible
    assert m["latency_p95_us"] > 4_000_000                                 # early packets really were held


def test_decentralised_recovery_vs_ground_in_loop():
    # verifies: REQ-MESH-03
    res = {}
    for name, dead in (("local", 3_000_000), ("ground", 30_000_000)):
        sc = _ring(dead_us=dead)
        base = Sim(sc).run()
        a = Sim(sc)
        a.run()
        path_node = None
        for x, ag in a.agents.items():                                     # find the transit node on the converged route
            if x == sc["flows"][0]["src"]:
                path_node = ag.nexthop[ag.best_gateway()]
        sc["fails"] = [dict(t=15_000_000, dur=0, kind="node", a=int(path_node))]
        res[name] = Sim(sc).run()
        res[name]["base_delivered"] = base["delivered"]
    assert res["local"]["delivered"] > res["ground"]["delivered"]
    assert res["local"]["max_delivery_gap_us"] < 5_000_000 < res["ground"]["max_delivery_gap_us"]
    assert res["local"]["delivered"] > 0.90 * res["local"]["base_delivered"]      # ~3 s detection outage at 50 pkt/s
    assert res["ground"]["delivered"] < 0.6 * res["local"]["base_delivered"]
    assert res["local"]["convergence_us"] < 4_000_000


def test_congestion_awareness_spreads_load():
    # verifies: REQ-MESH-04
    cap = 625_000                                                          # 5 Mb/s per path
    isl = [(0, 1, 5000, cap), (0, 2, 6000, cap)]
    sc = {"n": 3, "g": 2, "end": 40_000_000, "params": {}, "topo": [{"t": 0, "isl": isl, "gw": [(1, 3, 3000, cap), (2, 4, 3000, cap)]}],
          "flows": [dict(src=0, dst=-1, start=5_000_000, interval=1000, count=30000, size=1000)], "fails": []}   # 8 Mb/s offered
    aware = Sim(dict(sc, params={"cost_thresh_us": 2000})).run()
    blind = Sim(dict(sc, params={"cost_thresh_us": 10**12})).run()
    assert aware["delivered"] > 1.15 * blind["delivered"]
    assert aware["dropped"] < blind["dropped"]


def test_ttl_stops_loops_and_expired_packets_dropped():
    # verifies: REQ-MESH-01
    sc = _line(extra_params={"ttl": 1})
    m = Sim(sc).run()
    assert m["delivered"] == 0 and m.get("drop_ttl", 0) == 100             # 3 hops needed, ttl budget 1
    sc = _line(extra_params={"pkt_life_us": 1000}, gw_at=10_000_000, end=25_000_000)
    m = Sim(sc).run()
    assert m.get("drop_expired", 0) > 0


def test_scenario_text_roundtrip():
    # verifies: REQ-MESH-05
    sc = _ring(); sc["fails"] = [dict(t=1, dur=2, kind="node", a=3), dict(t=4, dur=0, kind="link", a=0, b=1)]
    assert S.loads(S.dumps(sc))["fails"] == sc["fails"] and S.loads(S.dumps(sc))["topo"][0]["isl"] == sc["topo"][0]["isl"]


def test_astar_equals_dijkstra_and_expands_fewer_nodes():
    # verifies: REQ-MESH-06
    from sim_common.orbit import Constellation
    from leo_gateway.topology import Topology
    from leo_gateway import traffic
    t = np.arange(0, 60, 30.0)
    c = Constellation.walker(18, 12, 550, 53, t)
    topo = Topology(c, traffic.gateway_ecef(), traffic.city_arrays()[0])
    adj = ra.adjacency_from_topology(topo, 0)
    pos = c.r_ecef[:, 0, :]
    rng = np.random.default_rng(0)
    exp_d = exp_a = 0
    for _ in range(40):
        s, d = rng.choice(c.n, 2, replace=False)
        cd, pd, ed = ra.dijkstra(adj, int(s), int(d))
        ca, pa, ea = ra.astar(adj, int(s), int(d), ra.light_time_heuristic(pos, int(d)))
        assert abs(cd - ca) < 1e-12 and np.isfinite(cd)
        exp_d += ed; exp_a += ea
    assert exp_a < exp_d
