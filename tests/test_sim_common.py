import numpy as np
from sim_common import geo, link_budget as lb
from sim_common.orbit import Constellation, walker, propagate


# verifies: REQ-SIM-01
def test_fspl_known_value():
    assert abs(lb.fspl_db(1000, 2000) - 158.46) < 0.05


# verifies: REQ-SIM-01
def test_doppler_sign_and_magnitude():
    assert lb.doppler_hz(-7000.0, 2e9) > 0          # approaching -> positive shift
    assert abs(lb.doppler_hz(7000.0, 2e9)) < 50e3


# verifies: REQ-SIM-01
def test_lla_roundtrip():
    r = geo.lla_to_ecef(np.array([13.0, -45.0]), np.array([77.6, 120.0]), np.array([0.1, 0.5]))
    la, lo, al = geo.ecef_to_lla(r)
    assert np.allclose(la, [13.0, -45.0], atol=1e-6) and np.allclose(al, [0.1, 0.5], atol=1e-5)


# verifies: REQ-SIM-01
def test_elevation_zenith_and_horizon():
    site = geo.lla_to_ecef(0.0, 0.0)
    assert abs(geo.elevation_deg(site, geo.lla_to_ecef(0.0, 0.0, 600.0)) - 90) < 1e-6
    assert geo.elevation_deg(site, geo.lla_to_ecef(0.0, 60.0, 600.0)) < 0


# verifies: REQ-SIM-01
def test_line_of_sight_blocked_by_earth():
    a, b = np.array([7000.0, 0, 0]), np.array([-7000.0, 0, 0])
    assert not geo.line_of_sight(a, b)
    assert geo.line_of_sight(a, np.array([6990.0, 500.0, 0.0]))


# verifies: REQ-SIM-01
def test_walker_geometry():
    t = np.arange(0, 6000, 60.0)
    c = Constellation.walker(4, 6, 600, 97.8, t)
    alt = np.linalg.norm(c.r_eci, axis=-1) - geo.RE
    assert np.all(np.abs(alt - 600) < 25)
    assert 0.55 < c.sunlit.mean() < 0.95
    la, lo, al = geo.ecef_to_lla(c.r_ecef)
    assert np.abs(la).max() < 98.5 and np.abs(la).max() > 80


# verifies: REQ-SIM-01
def test_period_matches_kepler():
    recs, *_ = walker(1, 1, 600, 53.0)
    r, v = propagate(recs, np.array([0.0]))
    speed = np.linalg.norm(v[0, 0])
    assert abs(speed - np.sqrt(geo.MU / (geo.RE + 600))) < 0.05
