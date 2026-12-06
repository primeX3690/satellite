"""Onboard store-and-forward payload as core.App plug-ins (receiver + downlink)."""
from __future__ import annotations
from core.app import App, Cost
from .protocol import BundleStore, aggregate, packet_overhead_bytes


class SatelliteNode:
    def __init__(self, idx: int, sat_id: str, store_bytes: int = 4_000_000):
        self.idx, self.id = idx, sat_id
        self.store = BundleStore(store_bytes)
        self.online = True
        self.rx_ran = False
        self.want_rx = True
        self.dl_window_bytes = 0
        self.dl_sent_bytes = 0
        self.seq = 0
        self.delivered: list = []
        self.lost_in_failure = 0

    def fail(self):
        self.online = False
        self.lost_in_failure += self.store.lose_all()

    def recover(self):
        self.online = True


class IoTReceiverApp(App):
    """Autonomy-managed RX: powered only when devices are in footprint (want_rx), else ~idle."""
    name = "iot_rx"
    priority = 6
    essential = False

    def __init__(self, node: SatelliteNode, period_s: float, rx_power_w=18.0, autonomy=True):
        super().__init__()
        self.node, self.period_s, self.rx_power_w, self.autonomy = node, period_s, rx_power_w, autonomy

    def cost(self):
        if self.autonomy and not self.node.want_rx:
            return Cost(1.0, 10)
        return Cost(self.rx_power_w, 120)

    def step(self, ctx):
        self.node.rx_ran = self.node.online and (self.node.want_rx or not self.autonomy)
        self.node.store.purge(ctx.t)

    def reset(self):
        self.node.rx_ran = False


class DownlinkApp(App):
    name = "iot_dl"
    priority = 7

    def __init__(self, node: SatelliteNode, period_s: float, tx_power_w=12.0):
        super().__init__()
        self.node, self.period_s, self.tx_power_w = node, period_s, tx_power_w
        self._plan = 0

    def cost(self):
        n = self.node
        want = min(n.store.used, n.dl_window_bytes) if n.online else 0
        self._plan = want
        if want <= 0:
            return Cost(0.2, 5, 0)
        return Cost(self.tx_power_w, 60, want)

    def step(self, ctx):
        n = self.node
        if self._plan <= 0 or not n.online:
            return
        budget = self._plan
        bundles = n.store.pop_up_to(int(budget * 0.95))
        if not bundles:
            return
        n.seq += 1
        aggregate(bundles, n.seq)       # real CCSDS framing exercised on every downlink
        n.dl_sent_bytes += sum(b.size for b in bundles) + packet_overhead_bytes(len(bundles))
        for b in bundles:
            b.t_sat = ctx.t
            n.delivered.append(b)
