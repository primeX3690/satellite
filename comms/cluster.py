"""In-process cluster of independent gRPC satellite nodes + virtual-time orchestrator (also usable across containers)."""
from __future__ import annotations
import time
import grpc
from mesh.agent import Params
from . import opc_pb2 as pb, opc_pb2_grpc as pbg
from .ground import GroundService, serve
from .node import SatNode, GatewayNode, serve_isl


class Cluster:
    def __init__(self, n_sats: int, isl_edges, gw_links, params: Params | None = None, delay_us: int = 5000, telemetry=True):
        """isl_edges: [(a, b)], gw_links: [(sat, gateway_index)]; gateway ids are n_sats + index."""
        self.n, self.params, self.delay_us = n_sats, params or Params(), delay_us
        self.ground_svc = GroundService()
        gs, gp = serve(self.ground_svc, pbg.add_GroundServicer_to_server)
        self.ground_server = gs
        self.ground_stub = pbg.GroundStub(grpc.insecure_channel(f"127.0.0.1:{gp}"))
        terminals = {i: [] for i in range(n_sats)}
        for a, b in isl_edges:
            terminals[a].append(b); terminals[b].append(a)
        self.nodes = [SatNode(i, n_sats, terminals[i], self.params, self.ground_stub, telemetry) for i in range(n_sats)]
        self.n_gw = 1 + max([g for _, g in gw_links], default=-1)
        self.gws = [GatewayNode(n_sats + g, self.params.hello_us) for g in range(self.n_gw)]
        self.servers, self.ports, self.stubs = [], {}, {}
        for node in self.nodes + self.gws:
            srv, port = serve_isl(node)
            self.servers.append(srv); self.ports[node.id] = port
            self.stubs[node.id] = pbg.IslStub(grpc.insecure_channel(f"127.0.0.1:{port}"))
        for a, b in isl_edges:
            self.nodes[a].peers[b] = self.stubs[b]; self.nodes[b].peers[a] = self.stubs[a]
        self.edges, self.gw_links = [tuple(e) for e in isl_edges], list(gw_links)
        for s, g in gw_links:
            self.nodes[s].peers[n_sats + g] = self.stubs[n_sats + g]
            self.gws[g].sat_stubs[s] = self.stubs[s]; self.gws[g].delay[s] = delay_us
        self.dead_links: set = set()
        self._push_links()
        self.now_us = 0
        self.flows: list = []
        self.sent = 0

    def _push_links(self):
        for i in range(self.n):
            ls = []
            for a, b in self.edges:
                if i in (a, b):
                    peer = b if i == a else a
                    ls.append(pb.SetLinks.Link(peer=peer, up=(min(a, b), max(a, b)) not in self.dead_links, delay_us=self.delay_us))
            for s, g in self.gw_links:
                if s == i:
                    ls.append(pb.SetLinks.Link(peer=self.n + g, up=True, delay_us=self.delay_us))
            self.stubs[i].SetLinkState(pb.SetLinks(links=ls))

    def add_flow(self, src, dst, start_us, interval_us, count, size=500):
        self.flows.append(dict(src=src, dst=dst, start=start_us, interval=interval_us, count=count, size=size, k=0))

    def fail_node(self, i): self.nodes[i].alive = False
    def recover_node(self, i): self.nodes[i].alive = True

    def run(self, until_us: int, dt_us: int = 10_000, events=()):
        events = sorted(events)
        while self.now_us < until_us:
            t = self.now_us
            while events and events[0][0] <= t:
                events.pop(0)[1](self)
            for f in self.flows:
                while f["k"] < f["count"] and f["start"] + f["k"] * f["interval"] <= t:
                    self.stubs[f["src"]].Inject(pb.IslPacket(pid=f["k"], flow=self.flows.index(f), dst=f["dst"], size=f["size"], birth_us=t, ttl=64))
                    f["k"] += 1; self.sent += 1
            for n in self.nodes + self.gws:
                n.tick(t, dt_us)
            self.now_us += dt_us

    def delivered(self):
        return sum(len(g.delivered) for g in self.gws)

    def close(self):
        for s in self.servers + [self.ground_server]:
            s.stop(0)
