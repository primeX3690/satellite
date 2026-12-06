"""Standalone satellite / gateway process (container entrypoint).

  python -m comms.node_main --role sat --id 3 --topology /etc/opc/topology.json --port 5000 --ground ground:6000

Topology JSON: {"n_sats": N, "isl_edges": [[a,b],...], "gw_links": [[sat, gw_index],...], "delay_us": 5000,
                "hosts": {"<node id>": "host:port", ...}}   (gateway ids are n_sats + index)
When --id is omitted the id is taken from the trailing ordinal of the hostname (Kubernetes StatefulSet: sat-3 -> 3).
"""
from __future__ import annotations
import argparse
import json
import re
import signal
import socket
import threading
import grpc
from mesh.agent import Params
from . import opc_pb2 as pb, opc_pb2_grpc as pbg
from .node import SatNode, GatewayNode, serve_isl


def build(topo: dict, role: str, nid: int, ground: str | None, telemetry=True):
    n = topo["n_sats"]; delay = topo.get("delay_us", 5000)
    params = Params(**topo.get("params", {}))
    ground_stub = pbg.GroundStub(grpc.insecure_channel(ground)) if ground else None
    stub = lambda i: pbg.IslStub(grpc.insecure_channel(topo["hosts"][str(i)]))
    if role == "sat":
        terminals = [b if a == nid else a for a, b in topo["isl_edges"] if nid in (a, b)]
        node = SatNode(nid, n, terminals, params, ground_stub, telemetry)
        links = [pb.SetLinks.Link(peer=p, up=True, delay_us=delay) for p in terminals]
        for p in terminals:
            node.peers[p] = stub(p)
        for s, g in topo["gw_links"]:
            if s == nid:
                node.peers[n + g] = stub(n + g)
                links.append(pb.SetLinks.Link(peer=n + g, up=True, delay_us=delay))
        node.SetLinkState(pb.SetLinks(links=links), None)
        return node
    gw = GatewayNode(nid, params.hello_us)
    for s, g in topo["gw_links"]:
        if n + g == nid:
            gw.sat_stubs[s] = stub(s); gw.delay[s] = delay
    return gw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["sat", "gateway"], default="sat")
    ap.add_argument("--id", type=int)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--ground")
    ap.add_argument("--no-telemetry", action="store_true")
    a = ap.parse_args(argv)
    topo = json.load(open(a.topology))
    nid = a.id if a.id is not None else int(re.search(r"(\d+)$", socket.gethostname()).group(1)) + (topo["n_sats"] if a.role == "gateway" else 0)
    node = build(topo, a.role, nid, a.ground, telemetry=not a.no_telemetry)
    from concurrent import futures
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    pbg.add_IslServicer_to_server(node, server)
    port = server.add_insecure_port(f"{a.bind}:{a.port}")
    server.start()
    print(f"{a.role} {nid} listening on {port}", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    server.stop(0)


if __name__ == "__main__":
    main()
