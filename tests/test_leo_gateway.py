import numpy as np
from sim_common.orbit import Constellation, walker
from leo_gateway import conjunction as cj, maneuver as mv, routing
from leo_gateway.topology import Topology
from leo_gateway.recovery import simulate_availability, busiest_elements
from leo_gateway import traffic


# verifies: REQ-GW-01
def test_topology_plus_grid_edges():
    t = np.arange(0, 120, 30.0)
    c = Constellation.walker(18, 12, 550, 53, t)
    topo = Topology(c, traffic.gateway_ecef(), traffic.city_arrays()[0])
    assert len(topo.edges) == 2 * 18 * 12        # each sat: 1 intra + 1 inter edge
    e, up, d = topo.isl_state(0)
    assert up.mean() > 0.9 and d.max() < 5000 / 299792


# verifies: REQ-GW-04
def test_pc_monotonic():
    assert cj.pc_estimate(0.1) > cj.pc_estimate(0.5) > cj.pc_estimate(2.0)


# verifies: REQ-GW-04
def test_seg_min_exact():
    rel = np.array([[[-10.0, 1.0, 0], [10.0, 1.0, 0]]])
    d, t = cj.seg_min(rel, np.array([0.0, 20.0]))
    assert abs(d[0] - 1.0) < 1e-9 and abs(t[0] - 10.0) < 1e-9


# verifies: REQ-GW-04, REQ-GW-05
def test_screening_finds_crafted_conjunction_and_planner_fixes_it():
    recs, ids, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.3, 70.0, 60001)
    assert abs(miss - 0.3) < 0.05
    bg = cj.random_debris(150, seed=2)
    found = cj.screen(recs, bg + [deb], 14000.0, dt=10.0)
    hit = [f for f in found if f.sat == 3 and f.deb == len(bg) and abs(f.tca - tca) < 60]
    assert hit and abs(hit[0].miss_km - miss) < 0.1
    assert not [f for f in found if f.deb < len(bg) and f.pc > 1e-6]      # no false high-Pc alarms
    plan = mv.plan_avoidance(recs[3], deb, hit[0].tca)
    assert plan.feasible and plan.dv_mps > 0 and plan.new_pc <= 1e-6 < plan.old_pc
    assert plan.dv_mps < 1.0 and plan.propellant_kg < 0.05


# verifies: REQ-GW-05
def test_planner_returns_no_burn_when_safe():
    recs, ids, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.4, 70.0, 60002)
    plan = mv.plan_avoidance(recs[3], deb, tca, pc_limit=1e-2)      # operator tolerates Pc up to 1e-2
    assert plan.dv_mps == 0.0 and plan.reason == "no maneuver needed"


# verifies: REQ-GW-06
def test_planner_infeasible_when_too_late():
    recs, ids, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.2, 70.0, 60003)
    plan = mv.plan_avoidance(recs[3], deb, tca, now=tca - 300.0)
    assert not plan.feasible


# verifies: REQ-GW-02
def test_autonomous_reroute_beats_ground_loop():
    t = np.arange(0, 1500, 5.0)
    c = Constellation.walker(18, 12, 550, 53, t)
    e, n = busiest_elements(c, 20)
    f = [{"kind": "node", "t": 150.0, "duration": 600.0, "target": n}]
    kw = dict(t_start=20, t_end=200, detect_s=2.0, ground_loop_s=120.0)
    a = simulate_availability(c, 5, routing.LoadAwareRouter(), True, f, **kw)
    g = simulate_availability(c, 5, routing.LoadAwareRouter(), False, f, **kw)
    assert a["availability"] > g["availability"]
    assert a["reroute_s"] < g["reroute_s"]
    ok = simulate_availability(c, 5, routing.LoadAwareRouter(), True, [], **kw)
    assert ok["availability"] > 0.999


# verifies: REQ-GW-03
def test_load_aware_beats_static_when_congested():
    t = np.arange(0, 600, 5.0)
    c = Constellation.walker(18, 12, 550, 53, t)
    s = simulate_availability(c, 5, routing.StaticRouter(), True, [], t_start=10, t_end=40, peak_scale=4.0)
    l = simulate_availability(c, 5, routing.LoadAwareRouter(), True, [], t_start=10, t_end=40, peak_scale=4.0)
    assert l["availability"] >= s["availability"]
