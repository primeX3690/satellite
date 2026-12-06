import numpy as np
import pytest
from leo_gateway import tracking as tk, conjunction as cj
from sim_common.orbit import walker


def test_linear_kf_converges_to_riccati_steady_state_and_is_consistent():
    # verifies: REQ-GW-08
    dt, q, r = 1.0, 0.05, 2.0
    F, H, Q, R = tk.cv_model(dt, q, r, dim=1)
    P = np.eye(2) * 100.0
    for _ in range(500):                                   # Riccati recursion
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R; K = P @ H.T @ np.linalg.inv(S); P = (np.eye(2) - K @ H) @ P
    kf = tk.LinearKF(np.zeros(2), np.eye(2) * 100.0, F, H, Q, R)
    rng = np.random.default_rng(0)
    x = np.array([0.0, 1.0]); nis = []; err = []
    for _ in range(3000):
        x = F @ x + rng.multivariate_normal(np.zeros(2), Q)
        kf.predict(); nis.append(kf.update(x[:1] + rng.normal(0, r, 1))); err.append(kf.x - x)
    assert np.allclose(kf.P, P, rtol=1e-6, atol=1e-8)                      # filter covariance == Riccati solution
    assert 0.85 < np.mean(nis[200:]) < 1.15                                # NIS ~ chi-square(1): mean 1
    assert np.std(np.array(err)[200:, 0]) < r                              # filtered position beats the raw measurement
    assert np.allclose(kf.P, kf.P.T) and np.all(np.linalg.eigvalsh(kf.P) > 0)


def test_foster_matches_closed_forms():
    # verifies: REQ-GW-09
    for s in (0.05, 0.5, 2.0):
        assert tk.pc_foster(np.zeros(2), np.eye(2) * s * s, 0.01) == pytest.approx(1 - np.exp(-0.01 ** 2 / (2 * s * s)), rel=1e-9)
    approx = (0.01 ** 2 / (2 * 0.5 * 0.4)) * np.exp(-0.5 * (0.3 ** 2 / 0.25 + 0.1 ** 2 / 0.16))
    assert tk.pc_foster(np.array([0.3, 0.1]), np.diag([0.25, 0.16]), 0.01) == pytest.approx(approx, rel=2e-3)
    assert tk.pc_foster(np.array([0.1, 0.0]), np.eye(2) * 0.04, 0.01) > tk.pc_foster(np.array([0.5, 0.0]), np.eye(2) * 0.04, 0.01)
    assert tk.equivalent_sigma(np.diag([4.0, 1.0])) == pytest.approx(np.sqrt(2.0))


def test_measurement_jacobian_and_stm_match_finite_differences():
    # verifies: REQ-GW-08
    d = np.array([120.0, -80.0, 45.0]); H = tk.meas_jacobian(d)
    for i in range(3):
        e = np.zeros(3); e[i] = 1e-4
        num = (tk.radec_range(d + e) - tk.radec_range(d - e)) / 2e-4
        assert np.allclose(H[:, i], num, rtol=1e-5, atol=1e-9)
    recs, *_ = walker(1, 1, 600, 97.8)
    from sim_common.orbit import propagate
    r, v = propagate(recs, np.array([0.0])); x = np.hstack([r[0, 0], v[0, 0]])
    xn, Phi = tk.propagate_with_stm(x, 300.0)
    assert abs(np.linalg.det(Phi) - 1.0) < 1e-4                           # conservative dynamics: phase-space volume preserved
    dx = np.array([0.01, -0.02, 0.005, 1e-5, -2e-5, 1e-5])
    xn2, _ = tk.propagate_with_stm(x + dx, 300.0)
    assert np.allclose(xn2 - xn, Phi @ dx, atol=2e-4)                      # linearisation predicts the perturbed state


def test_ekf_fusion_shrinks_uncertainty_is_consistent_and_discriminates_hazards():
    # verifies: REQ-GW-08, REQ-GW-09
    recs, *_ = walker(4, 4, 600, 97.8)
    res = {}
    for name, target in (("hazard", 0.05), ("benign", 0.4)):
        deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, target, 70.0, 60001)
        res[name] = tk.monte_carlo(recs[3], deb, tca, trials=60, seed=1)
    for name in res:
        cat, rad = res[name]["catalogue_only"], res[name]["catalogue_plus_radar"]
        assert rad["err_plane_km_median"] < 0.1 * cat["err_plane_km_median"]
        assert rad["sigma_eq_km_median"] < 0.1 * cat["sigma_eq_km_median"]
        assert 3.0 < rad["mean_nees6"] < 9.0 and 3.0 < cat["mean_nees6"] < 9.0           # statistically consistent (expected 6)
    assert res["hazard"]["catalogue_plus_radar"]["maneuver_rate"] > 0.8                   # real threat is flagged
    assert res["benign"]["catalogue_plus_radar"]["maneuver_rate"] < 0.1                   # benign pass is not
    assert res["benign"]["catalogue_only"]["maneuver_rate"] > 0.1                         # catalogue alone causes unnecessary burns
