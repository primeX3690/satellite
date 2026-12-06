import numpy as np
from leo_gateway import beams


def test_channel_assignment_never_violates_interference_and_serves_busy_cells_first():
    # verifies: REQ-GW-10
    cells = beams.hex_cells(4); res = beams.Resources()
    rng = np.random.default_rng(0)
    for _ in range(200):
        lit = [cells[i] for i in rng.choice(len(cells), 14, replace=False)]
        dem = {c: float(rng.exponential(120)) for c in cells}
        alloc = beams.assign_channels(lit, dem, res)
        for a in lit:
            assert 1 <= len(alloc[a]) <= res.k_max or not alloc[a]
            for b in lit:
                if beams.adjacent(a, b):
                    assert not (alloc[a] & alloc[b])
        busiest = max(lit, key=lambda c: dem[c])
        assert len(alloc[busiest]) == min(res.k_max, max(1, int(np.ceil(dem[busiest] / res.chan_mbps))))


def test_hex_grid_geometry():
    # verifies: REQ-GW-10
    assert len(beams.hex_cells(3)) == 37 and len(beams.hex_cells(6)) == 127
    assert sum(beams.hex_dist((0, 0), (dq, dr)) == 1 for dq, dr in beams.DIRS) == 6
    assert beams.hex_dist((0, 0), (3, -3)) == 3 and beams.hex_dist((2, 1), (-1, 2)) == 3


def test_dynamic_balancer_beats_static_plan_without_interference():
    # verifies: REQ-GW-10, REQ-GW-11
    wins, st, dy = 0, [], []
    for seed in range(8):
        r = beams.compare(seed=seed)
        assert r["static"]["interference_violations"] == 0 and r["dynamic"]["interference_violations"] == 0
        wins += r["dynamic"]["served_fraction"] > r["static"]["served_fraction"]
        st.append(r["static"]["served_fraction"]); dy.append(r["dynamic"]["served_fraction"])
        assert r["dynamic"]["jain_fairness"] > r["static"]["jain_fairness"]
    assert wins >= 7 and np.mean(dy) > 1.15 * np.mean(st)
