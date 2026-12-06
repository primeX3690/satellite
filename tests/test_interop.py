import numpy as np
import pytest
from sim_common import ccsds_nav as nav
from sim_common.orbit import Constellation, walker, propagate


def test_oem_roundtrip_and_required_keywords():
    # verifies: REQ-INT-01
    t = np.arange(0, 3600.0, 60.0)
    c = Constellation.walker(2, 2, 600, 97.8, t)
    txt = nav.export_oem(c.r_eci[1], c.v_eci[1], t, object_name="SAT-00-01")
    assert txt.startswith("CCSDS_OEM_VERS = 2.0") and "META_START" in txt and "REF_FRAME = TEME" in txt
    d = nav.parse_oem(txt)
    assert d["meta"]["OBJECT_NAME"] == "SAT-00-01" and d["meta"]["START_TIME"] == "2026-01-01T00:00:00.000"
    assert np.allclose(d["t"], t) and np.abs(d["r"] - c.r_eci[1]).max() < 1e-6 and np.abs(d["v"] - c.v_eci[1]).max() < 1e-9
    with pytest.raises(ValueError):
        nav.parse_oem(txt.replace("CENTER_NAME = EARTH\n", ""))
    with pytest.raises(ValueError):
        nav.parse_oem(txt + "2026-01-01T02:00:00.000 1 2 3\n")


def test_cdm_roundtrip_with_covariance_and_probability():
    # verifies: REQ-INT-02
    from leo_gateway import conjunction as cj, tracking as tk
    recs, *_ = walker(4, 4, 600, 97.8)
    deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, 0.1, 70.0, 60001)
    r = tk.assess_encounter(recs[3], deb, tca, np.random.default_rng(0))
    host_P = np.diag([1e-4, 1e-4, 1e-4, 1e-10, 1e-10, 1e-10])
    txt = nav.export_cdm(tca, dict(x=r["x_host"], P=host_P), dict(x=r["x_deb"], P=r["P_deb"]), miss_m=r["true_miss_km"] * 1000,
                         rel_speed_ms=r["vrel_kms"] * 1000, pc=r["pc"])
    d = nav.parse_cdm(txt)
    assert d["CCSDS_CDM_VERS"] == 1.0 and abs(nav.from_iso(d["TCA"]) - tca) < 1e-3
    assert d["COLLISION_PROBABILITY"] == pytest.approx(r["pc"], rel=1e-5) and d["RELATIVE_SPEED"] == pytest.approx(r["vrel_kms"] * 1000, rel=1e-6)
    o1, o2 = d["objects"]
    assert o1["OBJECT"] == "OBJECT1" and o2["OBJECT"] == "OBJECT2" and o1["MANEUVERABLE"] == "YES"
    assert o2["X"] == pytest.approx(r["x_deb"][0], abs=1e-6)
    for o in (o1, o2):
        C = np.array([[o["CR_R"], o["CT_R"], o["CN_R"]], [o["CT_R"], o["CT_T"], o["CN_T"]], [o["CN_R"], o["CN_T"], o["CN_N"]]])
        assert np.all(np.linalg.eigvalsh(C) > 0)                                    # valid (positive-definite) covariance
    rel = np.array([d[f"RELATIVE_POSITION_{a}"] for a in "RTN"])                    # relative position at TCA, host RTN frame
    rv = np.array([d[f"RELATIVE_VELOCITY_{a}"] for a in "RTN"])
    assert np.linalg.norm(rv) == pytest.approx(d["RELATIVE_SPEED"], rel=1e-3)         # consistent with the stated relative speed
    assert np.linalg.norm(rel) < 2000.0                                                # estimated miss geometry is metres-to-km, not garbage
    with pytest.raises(ValueError):
        nav.parse_cdm(txt.replace("TCA = ", "TXA = "))
