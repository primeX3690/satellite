"""Cross-validation of the C++ kernels against the Python/numpy/scipy reference implementations."""
import subprocess
import time
import numpy as np
import pytest
import native

pytestmark = pytest.mark.skipif(not native.have("g++") or not native.have("make"), reason="no C++ toolchain")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "all"], cwd=native.ROOT / "cpp", check=True)


# verifies: REQ-CORE-10
def test_cpp_unit_tests_pass():
    r = subprocess.run([str(native.CPP_BUILD / "test_dsp")], capture_output=True, text=True)
    assert r.returncode == 0 and " 0 failures" in r.stdout


# verifies: REQ-SAR-05
def test_cfar_statistic_matches_scipy():
    from native import opc_dsp
    from sar_edge import detector as dt, preprocess as pp
    from sar_edge.ingest import synth_scene
    for seed in (1, 2):
        img = pp.calibrate_sigma0(synth_scene(512, 5, seed=seed).dn)
        s_py, mu_py, cv_py = dt.cfar_statistic(img)
        s_c, mu_c, cv_c = opc_dsp.cfar_statistic(img)
        for a, b in ((s_py, s_c), (mu_py, mu_c)):
            assert np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-9)) < 2e-4
        assert np.max(np.abs(cv_py - cv_c)) < 5e-3


# verifies: REQ-SAR-05
def test_cfar_candidates_identical():
    from sar_edge import detector as dt, preprocess as pp
    from sar_edge.ingest import synth_scene
    for seed in (3, 4, 5):
        sc = synth_scene(768, 8, seed=seed)
        img = pp.calibrate_sigma0(sc.dn)
        lm = pp.land_mask_from_prior(sc.land, img.shape)
        a = dt.cfar_candidates(img, 5.2, lm, native=False)
        b = dt.cfar_candidates(img, 5.2, lm, native=True)
        assert len(a) == len(b) > 5
        assert [(x["r"], x["c"], x["area"]) for x in a] == [(x["r"], x["c"], x["area"]) for x in b]
        for x, y in zip(a, b):
            assert abs(x["cfar"] - y["cfar"]) / x["cfar"] < 1e-3 and abs(x["peak"] - y["peak"]) < 1e-6


def test_cfar_native_is_faster():
    from sar_edge import detector as dt, preprocess as pp
    from sar_edge.ingest import synth_scene
    img = pp.calibrate_sigma0(synth_scene(1024, 8, seed=9).dn)
    best = {}
    for nat in (False, True):
        ts = []
        for _ in range(3):
            t = time.perf_counter(); dt.cfar_candidates(img, 5.2, None, native=nat); ts.append(time.perf_counter() - t)
        best[nat] = min(ts)
    assert best[True] < best[False] / 1.5


# verifies: REQ-GW-07
def test_screen_hits_identical_and_faster():
    from sim_common.orbit import walker, propagate
    from leo_gateway import conjunction as cj
    from native import opc_dsp
    recs, *_ = walker(4, 6, 600, 97.8)
    deb = cj.random_debris(300, seed=5)
    t = np.arange(0, 7200.0, 10.0)
    rs, _ = propagate(recs, t); rd, _ = propagate(deb, t)
    t0 = time.perf_counter(); ref = cj._coarse_numpy(rs, rd, 200.0); t_np = time.perf_counter() - t0
    t0 = time.perf_counter(); nat = opc_dsp.screen_coarse(rs, rd, 200.0); t_c = time.perf_counter() - t0
    key = lambda r: sorted(zip(r[0].tolist(), r[1].tolist(), r[2].tolist()))
    assert key(ref) == key(nat) and len(ref[0]) > 0
    assert t_c < t_np


# verifies: REQ-GW-07
def test_full_screen_native_equals_python_on_planted_threat():
    from sim_common.orbit import walker
    from leo_gateway import conjunction as cj
    recs, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.3, 70.0, 60001)
    cat = cj.random_debris(120, seed=2) + [deb]
    a = cj.screen(recs, cat, 14000.0, native=False)
    b = cj.screen(recs, cat, 14000.0, native=True)
    ka = sorted((c.sat, c.deb, round(c.tca, 3), round(c.miss_km, 4)) for c in a)
    kb = sorted((c.sat, c.deb, round(c.tca, 3), round(c.miss_km, 4)) for c in b)
    assert ka == kb and any(c.deb == len(cat) - 1 for c in b)


# verifies: REQ-GW-07
def test_rk4_matches_python_reference():
    from sim_common.orbit import walker, propagate
    from leo_gateway import maneuver as mv
    from native import opc_dsp
    recs, *_ = walker(2, 2, 600, 97.8)
    r, v = propagate(recs, np.array([100.0]))
    x0 = np.concatenate([r[:, 0], v[:, 0]], axis=1)
    py = mv.rk4_batch(x0, 3000.0, dt=1.0, native=False)
    cc = opc_dsp.rk4_batch(x0, 3000.0, 1.0, j2=True)
    assert np.max(np.abs(py[..., :3] - cc[..., :3])) < 1e-6      # km
    assert np.max(np.abs(py[..., 3:] - cc[..., 3:])) < 1e-9      # km/s


# verifies: REQ-GW-07
def test_planner_result_unchanged_with_native_propagator():
    from sim_common.orbit import walker
    from leo_gateway import conjunction as cj, maneuver as mv
    recs, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.3, 70.0, 60001)
    saved = mv.rk4_batch
    mv.rk4_batch = lambda x0, t, dt=2.0, native=None: saved(x0, t, dt, native=False)
    try:
        p_py = mv.plan_avoidance(recs[3], deb, tca)
    finally:
        mv.rk4_batch = saved
    p_c = mv.plan_avoidance(recs[3], deb, tca)
    assert abs(p_py.dv_mps - p_c.dv_mps) < 1e-9 and p_py.direction == p_c.direction
