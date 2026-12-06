"""A satellite as an autonomous micro-server: its own gRPC endpoint, onboard Executive, decentralised routing agent.

Decisions (routing, failure reaction, telemetry filtering) are taken locally from messages received from neighbouring
satellites; the orchestrator only supplies the virtual clock, the physical link state and traffic - never routes.
Messages are queued by the RPC handlers and processed on the node's own tick (one tick of virtual time per hop).
"""
from __future__ import annotations
import threading
from collections import deque
import grpc
import numpy as np
from core.app import App, Cost
from core.budgets import BudgetConfig
from core.runtime import Executive
from mesh.agent import Agent, Packet, Params
from zerowaste.pipeline import Channel, Compressor
from . import opc_pb2 as pb, opc_pb2_grpc as pbg


def _pkt_to_pb(p: Packet, frm: int):
    return pb.IslPacket(pid=p.pid, flow=p.flow, dst=p.dst, size=p.size, birth_us=p.birth, ttl=p.ttl, **{"from": frm})


def _pkt_from_pb(m):
    return Packet(m.pid, m.flow, m.dst, m.size, m.birth_us, m.ttl)


class MeshApp(App):
    """Routing and forwarding: essential, so it keeps running in SAFE mode."""
    name, priority, period_s, essential, degradable = "mesh", 9, 0.0, True, False

    def __init__(self, node):
        super().__init__(); self.node = node

    def cost(self): return Cost(1.5, 2.0)
    def step(self, ctx): self.node._process(ctx)


class TelemetryApp(App):
    """Onboard zero-waste telemetry: sample housekeeping, compress with SDT, ship batches to ground over gRPC."""
    name, priority, period_s, degradable = "telemetry", 3, 30.0, True

    def __init__(self, node, flush_s=240.0):
        super().__init__()
        self.node, self.flush_s, self.next_flush = node, flush_s, flush_s
        self.comp = Compressor([Channel("v", 0.08, 0.005, 0.01), Channel("t", 0.25, 0.01, 0.03)], max_gap_s=300.0)
        self.sent = 0

    def cost(self): return Cost(0.8, 1.0)

    def step(self, ctx):
        t = ctx.t
        orbit = 5700.0
        self.comp.push(0, t, 28.0 - (1.4 if (t % orbit) > 0.62 * orbit else 0.0))
        self.comp.push(1, t, 15 + 6 * np.sin(2 * np.pi * t / orbit))
        if t >= self.next_flush:
            self.flush(t)

    def flush(self, t, final=False):
        if self.node.ground is None:
            return
        if final:
            self.comp.finish()
        pts = [pb.Point(channel=i, t_ms=tm, value_q=v) for i, pl in enumerate(self.comp.points) for tm, v in pl]
        evs = [pb.Event(channel=c, t_ms=tm, kind=k, magnitude_q=m) for c, tm, k, m in self.comp.events]
        if pts or evs:
            self.node.ground.StreamTelemetry(iter([pb.TelemetryBatch(sat_id=self.node.id, points=pts, events=evs)]))
            self.sent += len(pts)
        for pl in self.comp.points:
            pl.clear()
        self.comp.events.clear()
        self.next_flush = t + self.flush_s


class SatNode(pbg.IslServicer):
    def __init__(self, nid: int, n_sats: int, terminals: list[int], params: Params, ground_stub=None, telemetry=True):
        self.id, self.n = nid, n_sats
        self.agent = Agent(nid, n_sats, terminals, params, lambda a, b: 0)
        self.lock = threading.Lock()
        self.inbox: deque = deque()
        self.peers: dict[int, pbg.IslStub] = {}
        self.link: dict[int, tuple[bool, int]] = {}
        self.alive = True
        self.ground = ground_stub
        self.rpc_out = 0
        self.now_us = 0
        apps = [MeshApp(self)] + ([TelemetryApp(self)] if telemetry else [])
        self.exec = Executive(apps, BudgetConfig(solar_w=60.0, battery_wh=80.0), name=f"sat{nid}")
        self.telemetry_app = apps[-1] if telemetry else None

    # ---- RPC handlers: only enqueue (processing happens on the node's own tick)
    def Control(self, request, context):
        with self.lock:
            self.inbox.append(("ctl", request))
        return pb.Empty()

    def Forward(self, request, context):
        with self.lock:
            self.inbox.append(("pkt", request))
        return pb.Empty()

    def Inject(self, request, context):
        with self.lock:
            self.inbox.append(("inj", request))
        return pb.Empty()

    def SetLinkState(self, request, context):
        with self.lock:
            self.link = {l.peer: (l.up, l.delay_us) for l in request.links}
        return pb.Empty()

    def Tick(self, request, context):
        self.tick(request.now_us, request.dt_us); return pb.Empty()

    def SetAlive(self, request, context):
        self.alive = request.alive; return pb.Empty()

    def GetStats(self, request, context):
        return pb.Stats(rpc_out=self.rpc_out, spf_runs=self.agent.spf_runs)

    # ---- virtual-time step (called by the orchestrator)
    def tick(self, now_us: int, dt_us: int):
        self.now_us = now_us
        if not self.alive:
            with self.lock:
                self.inbox.clear()
            return
        self.exec.tick(now_us / 1e6, dt_us / 1e6, sunlit=True)

    def _process(self, ctx):
        now = self.now_us
        with self.lock:
            items, self.inbox = list(self.inbox), deque()
        a = self.agent
        for kind, m in items:
            if kind == "ctl":
                if m.WhichOneof("msg") == "hello":
                    a.on_ctl(now, getattr(m, "from"), ("hello", m.hello.ts_us))
                else:
                    a.on_ctl(now, getattr(m, "from"), ("lsa", m.lsa.origin, m.lsa.seq, dict(m.lsa.links)))
            elif kind == "pkt":
                a.handle_packet(now, _pkt_from_pb(m))
            else:
                a.handle_packet(now, _pkt_from_pb(m))
        a.on_timer(now)
        out, a.out = a.out, []
        for item in out:
            if item[0] == "ctl":
                self._send_ctl(item[1], item[2], now)
            elif item[0] == "pkt":
                self._send_pkt(item[1], item[2])

    def _send_ctl(self, to, msg, now):
        up, delay = self.link.get(to, (False, 0))
        if not up or to not in self.peers:
            return
        if msg[0] == "hello":
            ctl = pb.IslCtl(hello=pb.Hello(ts_us=max(now - delay, 0)), **{"from": self.id})        # emulate propagation delay
        else:
            ctl = pb.IslCtl(lsa=pb.Lsa(origin=msg[1], seq=msg[2], links=msg[3]), **{"from": self.id})
        self.peers[to].Control(ctl); self.rpc_out += 1

    def _send_pkt(self, to, pkt):
        up, _ = self.link.get(to, (False, 0))
        if up and to in self.peers:
            self.peers[to].Forward(_pkt_to_pb(pkt, self.id)); self.rpc_out += 1


class GatewayNode(pbg.IslServicer):
    """Ground gateway: terminates packets, emits beacons to the satellites that see it."""

    def __init__(self, gid: int, hello_us: int = 1_000_000):
        self.id, self.hello_us = gid, hello_us
        self.lock = threading.Lock()
        self.inbox: list = []
        self.delivered: list[int] = []          # latencies (us)
        self.times: list[int] = []
        self.flow_counts: dict[int, int] = {}
        self.sat_stubs: dict[int, pbg.IslStub] = {}
        self.delay: dict[int, int] = {}
        self.now_us = 0
        self._next = 0

    def Forward(self, request, context):
        with self.lock:
            self.inbox.append(request)
        return pb.Empty()

    def Control(self, request, context): return pb.Empty()
    def Inject(self, request, context): return pb.Empty()
    def SetLinkState(self, request, context): return pb.Empty()
    def SetAlive(self, request, context): return pb.Empty()

    def Tick(self, request, context):
        self.tick(request.now_us, request.dt_us); return pb.Empty()

    def GetStats(self, request, context):
        return pb.Stats(delivered=len(self.delivered), latency_us=self.delivered, arrival_us=self.times)

    def tick(self, now_us: int, dt_us: int):
        self.now_us = now_us
        with self.lock:
            items, self.inbox = self.inbox, []
        for m in items:
            self.delivered.append(now_us - m.birth_us); self.times.append(now_us); self.flow_counts[m.flow] = self.flow_counts.get(m.flow, 0) + 1
        if now_us >= self._next:
            self._next = now_us + self.hello_us
            for sat, stub in self.sat_stubs.items():
                stub.Control(pb.IslCtl(hello=pb.Hello(ts_us=max(now_us - self.delay.get(sat, 0), 0)), **{"from": self.id}))


def serve_isl(servicer, port=0, workers=16):
    from concurrent import futures
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=workers))
    pbg.add_IslServicer_to_server(servicer, server)
    p = server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, p
