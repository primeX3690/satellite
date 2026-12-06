"""Cross-validation of the C flight core against the Python reference models."""
import subprocess
import numpy as np
import pytest
import native
from core import ccsds

pytestmark = pytest.mark.skipif(not native.have("gcc") or not native.have("make"), reason="no C toolchain")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "all"], cwd=native.ROOT / "flight" / "c", check=True)


# verifies: REQ-CORE-10
def test_c_unit_tests_pass():
    r = subprocess.run([str(native.C_BUILD / "test_opc")], capture_output=True, text=True)
    assert r.returncode == 0 and " 0 failures" in r.stdout


# verifies: REQ-CORE-09
def test_crc_matches_python():
    from native import opc_c
    rng = np.random.default_rng(0)
    assert opc_c.crc16(b"123456789") == 0x29B1
    for _ in range(300):
        d = bytes(rng.integers(0, 256, int(rng.integers(0, 200)), dtype=np.uint8))
        assert opc_c.crc16(d) == ccsds.crc16_ccitt(d)


# verifies: REQ-CORE-09, REQ-CORE-07
def test_pack_bytes_identical_and_unpack_agrees():
    from native import opc_c
    rng = np.random.default_rng(1)
    for _ in range(400):
        apid, seq, pt = int(rng.integers(0, 2048)), int(rng.integers(0, 1 << 14)), int(rng.integers(0, 2))
        pl = bytes(rng.integers(0, 256, int(rng.integers(1, 120)), dtype=np.uint8))
        assert opc_c.pack(apid, seq, pl, pt) == ccsds.pack(apid, seq, pl, pt)       # byte-for-byte
        a, s, p, got = opc_c.unpack(ccsds.pack(apid, seq, pl, pt))
        assert (a, s, p, got) == (apid, seq, pt, pl)
        bad = bytearray(ccsds.pack(apid, seq, pl, pt)); bad[int(rng.integers(0, len(bad)))] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(ValueError):
            opc_c.unpack(bytes(bad))
        with pytest.raises(ValueError):
            ccsds.unpack(bytes(bad))


def _scenario(n=6000, seed=3):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    sunlit = ((k % 190) < 135).astype(np.uint8)                      # ~95 min orbit at dt=30 s
    dl = np.where(rng.random(n) < 0.15, 2_000_000, 0).astype(np.uint32)
    scale = np.ones(n); scale[2000:3500] = 0.08                       # array degradation event
    apps = [dict(priority=9, essential=1, degradable=0, period_s=30.0, power_w=2.0, cpu_ms=150.0),
            dict(priority=7, essential=0, degradable=1, period_s=60.0, power_w=14.0, cpu_ms=9000.0, dl_bytes=400_000),
            dict(priority=6, essential=0, degradable=1, period_s=30.0, power_w=18.0, cpu_ms=12000.0),
            dict(priority=3, essential=0, degradable=1, period_s=90.0, power_w=9.0, cpu_ms=20000.0)]
    return apps, {"solar_w": 30.0, "battery_wh": 45.0}, 0.9, sunlit, dl, scale, 30.0


# verifies: REQ-CORE-08
def test_scheduler_fdir_budgets_identical_to_python():
    from native import xval
    py, c, err = xval.compare(*_scenario())
    assert err["mode_mismatches"] == 0
    assert err["max_soc_err"] < 1e-9 and err["max_temp_err"] < 1e-9
    assert err["stats_equal"]
    assert set(np.unique(py["mode"])) >= {0, 1}           # scenario really exercises DEGRADED
    assert py["deferred"].sum() > 0


# verifies: REQ-CORE-08
def test_scheduler_identical_across_random_scenarios():
    from native import xval
    rng = np.random.default_rng(9)
    for s in range(6):
        n = 1500
        apps = [dict(priority=int(rng.integers(1, 10)), essential=int(rng.random() < 0.3), degradable=int(rng.random() < 0.7),
                     period_s=float(rng.choice([10, 30, 60, 120])), power_w=float(rng.uniform(0.5, 25)),
                     cpu_ms=float(rng.uniform(10, 15000)), dl_bytes=int(rng.choice([0, 0, 100_000]))) for _ in range(int(rng.integers(2, 7)))]
        sun = (rng.random(n) < 0.7).astype(np.uint8)
        dl = np.where(rng.random(n) < 0.2, 500_000, 0).astype(np.uint32)
        py, c, err = xval.compare(apps, {"solar_w": float(rng.uniform(15, 50)), "battery_wh": float(rng.uniform(20, 80))},
                                  float(rng.uniform(0.3, 1.0)), sun, dl, np.ones(n), 30.0)
        assert err["mode_mismatches"] == 0 and err["max_soc_err"] < 1e-9 and err["stats_equal"], (s, err)
