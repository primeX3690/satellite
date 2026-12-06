import pytest
from core import ccsds
from core.app import App, Cost
from core.budgets import Budgets, BudgetConfig
from core.fdir import FDIR, NOMINAL, DEGRADED, SAFE
from core.runtime import Executive
from sim_common.faults import FaultInjector


# verifies: REQ-CORE-07
def test_ccsds_roundtrip():
    p = ccsds.pack(0x123, 77, b"hello world")
    sp = ccsds.unpack(p)
    assert (sp.apid, sp.seq, sp.payload) == (0x123, 77, b"hello world")


# verifies: REQ-CORE-07
def test_ccsds_crc_detects_corruption():
    p = bytearray(ccsds.pack(5, 1, b"abcdef"))
    p[8] ^= 0x01
    with pytest.raises(ValueError):
        ccsds.unpack(bytes(p))


# verifies: REQ-CORE-07
def test_ccsds_apid_range():
    with pytest.raises(ValueError):
        ccsds.pack(4096, 0, b"x")


class Load(App):
    def __init__(self, name, prio, power, essential=False, period=30.0, cpu=50):
        super().__init__()
        self.name, self.priority, self.p, self.essential, self.period_s = name, prio, power, essential, period
        self.cpu = cpu
        self.runs = 0

    def cost(self): return Cost(self.p, self.cpu)
    def step(self, ctx): self.runs += 1


# verifies: REQ-CORE-01
def test_scheduler_never_overdraws_battery():
    apps = [Load("a", 9, 30, True), Load("b", 5, 40), Load("c", 1, 60)]
    ex = Executive(apps, BudgetConfig(solar_w=20, battery_wh=30), soc0=0.5)
    socs = []
    for k in range(2000):
        ex.tick(k * 30.0, 30.0, sunlit=(k % 3 != 0))
        socs.append(ex.budgets.soc)
    assert min(socs) >= 0.0
    assert min(socs) > 0.01            # reserve protects the battery
    assert ex.scheduler.stats.deferred.get("c", 0) > 0     # lowest priority deferred first


# verifies: REQ-CORE-02
def test_priority_order_under_pressure():
    # CPU budget per 30 s tick is 24000 ms: two 15000 ms apps cannot both fit
    hi, lo = Load("hi", 9, 1, cpu=15000), Load("lo", 1, 1, cpu=15000)
    ex = Executive([lo, hi])
    for k in range(100):
        ex.tick(k * 30.0, 30.0)
    assert hi.runs == 100 and lo.runs == 0
    assert ex.scheduler.stats.deferred["lo"] == 100


# verifies: REQ-CORE-03
def test_fdir_mode_hysteresis_and_safe_only_essential():
    ess, non = Load("ess", 9, 2, essential=True), Load("non", 5, 2)
    ex = Executive([ess, non], BudgetConfig(solar_w=0, battery_wh=20), soc0=0.5)
    modes = []
    for k in range(3000):
        ex.tick(k * 30.0, 30.0, sunlit=False)
        modes.append(ex.fdir.mode)
    assert DEGRADED in modes and SAFE in modes
    assert modes.index(DEGRADED) < modes.index(SAFE)
    n0 = non.runs
    for k in range(10):
        ex.tick(1e6 + k * 30.0, 30.0, sunlit=False)
    assert ex.fdir.mode == SAFE and non.runs == n0 and ess.runs > 0


# verifies: REQ-CORE-04
def test_fault_isolation_and_restart():
    class Boom(Load):
        def step(self, ctx):
            super().step(ctx)
            if self.runs == 3:
                raise RuntimeError("bad")
    b, ok = Boom("boom", 5, 1), Load("ok", 5, 1)
    ex = Executive([b, ok])
    for k in range(60):
        ex.tick(k * 30.0, 30.0)
    assert ok.runs == 60                      # healthy app unaffected
    assert b.restarts >= 1 and b.enabled      # isolated, then warm-restarted
    assert any(e["kind"] == "app_fault" for e in ex.telemetry.events)


# verifies: REQ-CORE-06
def test_injected_seu_and_power_dip():
    f = FaultInjector()
    f.schedule("seu", 100.0, "a")
    f.schedule("power_dip", 200.0, duration=300.0, scale=0.2)
    a = Load("a", 5, 1)
    ex = Executive([a], faults=f)
    for k in range(40):
        ex.tick(k * 30.0, 30.0)
    kinds = [e["kind"] for e in ex.telemetry.events]
    assert "app_fault" in kinds and "power_dip" in kinds and "app_restart" in kinds
    assert ex.budgets.solar_scale == 1.0     # restored after the dip


# verifies: REQ-CORE-04, REQ-CORE-05
def test_overrun_watchdog_isolates_slow_app_but_not_deferred_app():
    import time

    class Slow(Load):
        def step(self, ctx):
            super().step(ctx)
            time.sleep(0.02)

    slow = Slow("slow", 5, 1)
    slow.max_step_s = 0.005
    # a *deferred* app (starved by CPU budget) must NOT be treated as faulty
    hi, starved = Load("hi", 9, 1, cpu=15000), Load("starved", 1, 1, cpu=15000)
    ex = Executive([slow, hi, starved])
    for k in range(40):
        ex.tick(k * 30.0, 30.0)
    kinds = [(e["kind"], e.get("app")) for e in ex.telemetry.events]
    assert ("app_fault", "slow") in kinds and ("app_restart", "slow") in kinds
    assert ("app_fault", "starved") not in kinds and starved.enabled
