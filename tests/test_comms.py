import json
import grpc
import numpy as np
import pytest
from comms import opc_pb2 as pb, opc_pb2_grpc as pbg
from comms.cluster import Cluster
from comms.ground import CommandGateway, GroundService, command_tag, serve
from mesh.agent import Params
from zerowaste import codec


def _ring(n=10, gws=((0, 0), (5, 1)), telemetry=False):
    return Cluster(n, [(i, (i + 1) % n) for i in range(n)], list(gws), Params(), delay_us=5000, telemetry=telemetry)


def test_distributed_nodes_are_independent_grpc_servers_and_route_without_a_controller():
    # verifies: REQ-COM-01
    cl = _ring()
    try:
        assert len(set(cl.ports.values())) == len(cl.ports) == 12                        # 10 satellites + 2 gateways, each its own endpoint
        cl.add_flow(2, -1, 4_000_000, 20_000, 1000)
        cl.run(25_000_000)
        assert cl.sent == 1000 and cl.delivered() == 1000
        assert sum(n.rpc_out for n in cl.nodes) > 1000                                    # forwarding really happened over RPC
        assert all(n.agent.spf_runs > 0 and n.agent.lsdb for n in cl.nodes)               # every node built its own link-state database
    finally:
        cl.close()


def test_failure_is_detected_locally_and_traffic_reroutes():
    # verifies: REQ-COM-02
    cl = _ring()
    try:
        cl.add_flow(2, -1, 4_000_000, 20_000, 1300)
        cl.run(32_000_000, events=[(12_000_000, lambda c: c.fail_node(1))])               # node 1 carries the 2-hop route to gateway 0
        t = np.array(sorted(x for g in cl.gws for x in g.times))
        before = t[t < 12_000_000]; after = t[t > 12_500_000]
        assert len(before) > 300 and len(after) > 500                                     # delivery resumes after the failure
        gap = np.diff(t).max() / 1e6
        assert 2.0 < gap < 7.0                                                            # ~ hello dead interval (3 s) + convergence
        assert cl.delivered() / cl.sent > 0.8
        assert cl.nodes[2].agent.nexthop[cl.n + 1] == 3                                   # rerouted the long way, to gateway 1
    finally:
        cl.close()


def test_zero_waste_telemetry_flows_to_ground_over_grpc():
    # verifies: REQ-COM-03
    cl = Cluster(3, [(0, 1), (1, 2)], [(0, 0)], Params(), delay_us=5000, telemetry=True)
    try:
        cl.run(1300_000_000, dt_us=1_000_000)
        for n in cl.nodes:
            n.telemetry_app.flush(cl.now_us / 1e6, final=True)
        g = cl.ground_svc
        assert set(g.points) == {0, 1, 2} and g.batches >= 3
        pts0 = sorted((t, v * 0.005) for c, t, v in g.points[0] if c == 0)
        t = np.arange(0, 1300, 30.0)
        truth = np.array([28.0 - (1.4 if (x % 5700) > 0.62 * 5700 else 0.0) for x in t])
        rec = np.interp(t * 1000, [p[0] for p in pts0], [p[1] for p in pts0])
        assert np.abs(rec - truth).max() <= 0.08 + 1e-6                                   # within the channel tolerance
        raw_points = len(t) * 2
        assert len(g.points[0]) < raw_points / 4                                          # compressed at the source
    finally:
        cl.close()


def test_command_gateway_authentication_allowlist_and_replay_protection():
    # verifies: REQ-COM-04
    key = b"sat-7-command-key"
    gw = CommandGateway(7, key)
    server, port = serve(gw, pbg.add_GroundServicer_to_server)
    try:
        stub = pbg.GroundStub(grpc.insecure_channel(f"127.0.0.1:{port}"))
        mk = lambda name, counter, sat=7, k=key: pb.Command(sat_id=sat, name=name, counter=counter, args={"mode": "safe"}, auth_tag=command_tag(k, sat, name, counter))
        assert stub.SendCommand(mk("set_mode", 1)).accepted
        assert not stub.SendCommand(mk("set_mode", 1)).accepted                           # replay
        assert not stub.SendCommand(mk("set_mode", 2, k=b"wrong-key-material")).accepted    # bad tag
        assert not stub.SendCommand(mk("self_destruct", 3)).accepted                      # not in allow-list
        assert not stub.SendCommand(mk("set_mode", 4, sat=8)).accepted                    # wrong satellite
        assert stub.SendCommand(mk("reboot_app", 5)).accepted and [c[0] for c in gw.log] == ["set_mode", "reboot_app"]
    finally:
        server.stop(0)


def test_wire_size_comparison_protobuf_vs_ccsds_vs_json():
    # verifies: REQ-COM-05
    pts = [(0, 1000 * k, 5600 + (k % 7)) for k in range(100)]
    pbm = pb.TelemetryBatch(sat_id=3, points=[pb.Point(channel=c, t_ms=t, value_q=v) for c, t, v in pts]).SerializeToString()
    ccsds = codec.encode_points(0, [(t, v) for _, t, v in pts])
    js = json.dumps([{"channel": c, "t_ms": t, "value_q": v} for c, t, v in pts]).encode()
    assert len(ccsds) < len(pbm) < len(js)
    assert len(ccsds) < 0.5 * len(pbm) and len(pbm) < 0.5 * len(js)
    back = pb.TelemetryBatch.FromString(pbm)
    assert [(p.channel, p.t_ms, p.value_q) for p in back.points] == pts                  # lossless round-trip
