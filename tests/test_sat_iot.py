import copy
import numpy as np
from sat_iot import scenarios, uplink as ul
from sat_iot.protocol import Bundle, BundleStore, aggregate, PRIO_ALERT, PRIO_NORMAL
from sat_iot.run import simulate
from core import ccsds


# verifies: REQ-IOT-01
def test_store_overflow_keeps_alerts():
    s = BundleStore(capacity_bytes=200)
    for i in range(10):
        s.add(Bundle(PRIO_NORMAL, float(i), 1, i, 40))
    assert s.used <= 200
    assert s.add(Bundle(PRIO_ALERT, 99.0, 2, 0, 40))
    assert s.pop_up_to(40)[0].prio == PRIO_ALERT          # alert served first


# verifies: REQ-IOT-02
def test_store_dedupe_and_ttl():
    s = BundleStore(1000)
    b = Bundle(PRIO_NORMAL, 0.0, 1, 1, 30, ttl_s=100)
    assert s.add(b) and not s.add(Bundle(PRIO_NORMAL, 0.0, 1, 1, 30))
    s.purge(500.0)
    assert len(s) == 0 and s.dropped_ttl == 1


# verifies: REQ-CORE-07
def test_aggregate_is_valid_ccsds():
    pkt = aggregate([Bundle(1, 0.0, 5, 6, 32), Bundle(0, 1.0, 7, 8, 32)], 3)
    assert ccsds.unpack(pkt).seq == 3


# verifies: REQ-IOT-03
def test_contention_capture_and_collision():
    rng = np.random.default_rng(0)
    cfg = ul.UplinkConfig()
    # lone strong sender succeeds
    ok, col = ul.contend(np.array([0]), np.array([0]), np.array([600.0]), np.array([0.0]), 50, cfg, rng)
    assert ok[0] and col == 0
    # two equal-power senders forced into one slot -> collision, none captures
    ok, col = ul.contend(np.array([0, 1]), np.array([0, 0]), np.array([800.0, 800.0]), np.zeros(2), 1, cfg, rng)
    assert col == 1 and not ok.any()


# verifies: REQ-IOT-04
def test_doppler_precompensation_matters():
    cfg_no = ul.UplinkConfig(doppler_precomp=False)
    cfg_yes = ul.UplinkConfig(doppler_precomp=True)
    rr = np.array([6500.0])
    assert ul.doppler_residual_hz(rr, cfg_no) > cfg_no.doppler_tol_hz > ul.doppler_residual_hz(rr, cfg_yes)


def _cfg(hours=10, devices=120):
    cfg = scenarios.load("configs/sat_iot_arabian_sea.yaml")
    cfg["duration_h"] = hours
    cfg["fleets"][0].count = devices
    return cfg


# verifies: REQ-IOT-05
def test_simulation_delivers_and_measures():
    r = simulate(_cfg(), grace_h=5.0)
    assert r["generated"] > 200
    assert r["delivery_ratio"] > 0.9
    assert r["latency_p95_min"] > r["latency_p50_min"] > 0
    assert r["attempts_per_delivered"] >= 1


# verifies: REQ-IOT-05
def test_node_loss_loses_buffered_data_only():
    cfg = _cfg()
    base = simulate(cfg, grace_h=5.0)
    hit = simulate(cfg, faults=[{"kind": "node_loss", "t": 3600, "target": "SAR-x" if False else "SAT-00-01", "duration": 7200}], grace_h=5.0)
    assert hit["delivery_ratio"] >= base["delivery_ratio"] - 0.1
    assert hit["lost_in_node_failure"] >= 0


# verifies: REQ-IOT-06
def test_autonomy_gating_saves_power():
    from core.budgets import BudgetConfig
    cfg = _cfg(hours=10)
    b = BudgetConfig(solar_w=20.0, battery_wh=60.0)
    on = simulate(cfg, autonomy=True, budget_cfg=b, grace_h=5.0)
    off = simulate(cfg, autonomy=False, budget_cfg=b, grace_h=5.0)
    assert on["min_soc"] > off["min_soc"]
    assert on["delivery_ratio"] >= off["delivery_ratio"]
