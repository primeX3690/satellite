import itertools
import subprocess
import numpy as np
import pytest
import native
from sim_common import tle
from sim_common.orbit import Constellation, walker, propagate
from ground_segment import contacts as gc


# verifies: REQ-GND-01
def test_tle_roundtrip_positions():
    recs, ids, *_ = walker(3, 4, 600, 97.8)
    text = tle.export_catalog(recs, ids)
    back, names = tle.parse_catalog(text)
    assert names == ids and len(back) == len(recs)
    t = np.array([0.0, 3600.0, 86400.0])
    r0, _ = propagate(recs, t); r1, _ = propagate(back, t)
    assert np.max(np.linalg.norm(r0 - r1, axis=-1)) < 0.5            # < 500 m after one day (TLE rounding)


# verifies: REQ-GND-01
def test_tle_two_line_format_and_checksum_rejection():
    recs, ids, *_ = walker(1, 2, 550, 53.0)
    text = tle.export_catalog(recs, ids)
    two_line = "\n".join(text.splitlines()[1:3]) + "\n"                # no name line
    assert len(tle.parse_catalog(two_line)[0]) == 1
    bad = text.replace("97.8000", "97.8001").replace("53.0000", "53.0001")
    with pytest.raises(ValueError):
        tle.parse_catalog(bad)
    with pytest.raises(ValueError):
        tle.parse_catalog("garbage line\nanother\n")


# verifies: REQ-GND-01
def test_screening_works_on_tle_ingested_catalogue():
    from leo_gateway import conjunction as cj
    recs, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.3, 70.0, 60001)
    cat_back, _ = tle.parse_catalog(tle.export_catalog(cj.random_debris(60, seed=1) + [deb]))
    sats_back, _ = tle.parse_catalog(tle.export_catalog(recs))
    found = cj.screen(sats_back, cat_back, 14000.0)
    # TLE rounding moves the miss distance by ~0.1 km but the encounter must still be found
    assert any(c.sat == 3 and c.deb == len(cat_back) - 1 and abs(c.tca - tca) < 30 and c.miss_km < 2.0 for c in found)


def _const(hours=12):
    t = np.arange(0, hours * 3600.0, 20.0)
    return Constellation.walker(4, 6, 600, 97.8, t)


# verifies: REQ-GND-02
def test_contact_windows_are_visible_and_bounded():
    from sim_common.geo import lla_to_ecef, elevation_deg
    c = _const()
    gs = [(13.03, 77.57), (78.23, 15.41)]
    cw = gc.contact_windows(c, gs, min_elev=5.0)
    assert len(cw) > 10 and all(w.volume_bytes > 0 and w.t_end > w.t_start for w in cw)
    w = cw[len(cw) // 2]
    k = int(np.searchsorted(c.t, (w.t_start + w.t_end) / 2))
    assert elevation_deg(lla_to_ecef(*gs[w.station]), c.r_ecef[w.sat, k]) >= 5.0 - 1e-6


def _brute(contacts):
    best = 0.0
    for r in range(len(contacts) + 1):
        for sub in itertools.combinations(contacts, r):
            ok = all(a.t_end <= b.t_start or b.t_end <= a.t_start for a, b in itertools.combinations(sub, 2))
            if ok:
                best = max(best, sum(x.volume_bytes for x in sub))
    return best


# verifies: REQ-GND-02
def test_exact_scheduler_is_optimal_vs_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(30):
        cs = []
        for i in range(int(rng.integers(3, 11))):
            a = float(rng.uniform(0, 100)); d = float(rng.uniform(5, 40))
            cs.append(gc.Contact(i, 0, a, a + d, 30.0, float(rng.uniform(1, 100))))
        chosen, val = gc.schedule_exact(cs)
        assert abs(val - _brute(cs)) < 1e-9
        assert gc.validate_schedule(chosen, 1)


# verifies: REQ-GND-02
def test_greedy_schedule_is_valid_and_reasonable():
    c = _const()
    cw = gc.contact_windows(c, [(13.03, 77.57), (78.23, 15.41), (64.84, -147.72)])
    for ants in (1, 2):
        chosen, vol = gc.schedule_greedy(cw, ants, 3)
        assert gc.validate_schedule(chosen, ants) and vol > 0
    one, v1 = gc.schedule_greedy(cw, 1, 3)
    two, v2 = gc.schedule_greedy(cw, 2, 3)
    assert v2 >= v1
    # on a single station, greedy should be close to the optimum
    st0 = [w for w in cw if w.station == 0]
    _, opt = gc.schedule_exact(st0)
    _, gre = gc.schedule_greedy(st0, 1, 1)
    assert gre >= 0.8 * opt


@pytest.mark.skipif(not native.have("gcc"), reason="no C toolchain")
# verifies: REQ-CORE-08
def test_replay_tool_matches_library(tmp_path):
    from native import opc_c
    subprocess.run(["make", "-s", "all"], cwd=native.ROOT / "flight" / "c", check=True)
    rng = np.random.default_rng(2)
    n = 800
    apps = [dict(priority=9, essential=1, degradable=0, period_s=30.0, power_w=2.0, cpu_ms=150.0, dl_bytes=0),
            dict(priority=5, essential=0, degradable=1, period_s=60.0, power_w=16.0, cpu_ms=9000.0, dl_bytes=0)]
    sun = ((np.arange(n) % 190) < 130).astype(int)
    dl = np.where(rng.random(n) < 0.1, 1_000_000, 0)
    scale = np.ones(n)
    (tmp_path / "apps.csv").write_text("\n".join(",".join(str(a[k]) for k in ("priority", "essential", "degradable", "period_s", "power_w", "cpu_ms", "dl_bytes")) for a in apps) + "\n")
    (tmp_path / "trace.csv").write_text("\n".join(f"{s},{d},{c}" for s, d, c in zip(sun, dl, scale)) + "\n")
    r = subprocess.run([str(native.C_BUILD / "opc_replay"), str(tmp_path / "apps.csv"), str(tmp_path / "trace.csv"), "30", "0.9", "solar_w=30", "battery_wh=45"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    rows = [ln.split(",") for ln in r.stdout.strip().splitlines()[1:]]
    soc = np.array([float(x[1]) for x in rows]); mode = np.array([int(x[2]) for x in rows])
    ref = opc_c.run_trace(apps, {"solar_w": 30.0, "battery_wh": 45.0}, 0.9, sun, dl, scale, 30.0)
    assert np.allclose(soc, ref["soc"], atol=1e-9) and np.array_equal(mode, ref["mode"])
