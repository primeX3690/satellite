"""Virtual-time orchestrator for remote node processes/containers: drives ticks, injects traffic, schedules failures.

  python -m comms.orchestrator_main --topology topo.json --seconds 30 --flow 2:-1:4:0.02:1000 --fail 12:1
The orchestrator never computes or installs routes: nodes decide on their own (decentralised link-state).
"""
from __future__ import annotations
import argparse
import json
import time
import grpc
from . import opc_pb2 as pb, opc_pb2_grpc as pbg


def run(topo: dict, seconds: float, flows, fails=(), dt_us=100_000, wait_s=30.0):
    n, G = topo["n_sats"], 1 + max((g for _, g in topo["gw_links"]), default=-1)
    ids = list(range(n + G))
    stubs = {i: pbg.IslStub(grpc.insecure_channel(topo["hosts"][str(i)])) for i in ids}
    chans = {i: grpc.insecure_channel(topo["hosts"][str(i)]) for i in ids}
    for i in ids:
        grpc.channel_ready_future(chans[i]).result(timeout=wait_s)
    stubs = {i: pbg.IslStub(chans[i]) for i in ids}
    sent = 0
    fl = [dict(src=s, dst=d, start=int(st * 1e6), interval=int(iv * 1e6), count=int(c), k=0, size=size) for s, d, st, iv, c, size in flows]
    now = 0
    fail_q = sorted((int(t * 1e6), nid) for t, nid in fails)
    while now < seconds * 1e6:
        while fail_q and fail_q[0][0] <= now:
            stubs[fail_q.pop(0)[1]].SetAlive(pb.Alive(alive=False))
        for f in fl:
            while f["k"] < f["count"] and f["start"] + f["k"] * f["interval"] <= now:
                stubs[f["src"]].Inject(pb.IslPacket(pid=f["k"], flow=fl.index(f), dst=f["dst"], size=f["size"], birth_us=now, ttl=64)); f["k"] += 1; sent += 1
        for i in ids:
            stubs[i].Tick(pb.TickMsg(now_us=now, dt_us=dt_us))
        now += dt_us
    delivered, arrivals = 0, []
    for g in range(G):
        st = stubs[n + g].GetStats(pb.Empty()); delivered += st.delivered; arrivals += list(st.arrival_us)
    return {"sent": sent, "delivered": delivered, "arrivals_us": sorted(arrivals), "rpc_out": sum(stubs[i].GetStats(pb.Empty()).rpc_out for i in range(n))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--flow", action="append", default=[], help="src:dst:start_s:interval_s:count[:size]")
    ap.add_argument("--fail", action="append", default=[], help="t_s:node")
    a = ap.parse_args(argv)
    flows = [(int(f.split(":")[0]), int(f.split(":")[1]), float(f.split(":")[2]), float(f.split(":")[3]), int(f.split(":")[4]),
              int(f.split(":")[5]) if f.count(":") >= 5 else 500) for f in a.flow]
    fails = [(float(f.split(":")[0]), int(f.split(":")[1])) for f in a.fail]
    r = run(json.load(open(a.topology)), a.seconds, flows, fails)
    print(json.dumps({k: v for k, v in r.items() if k != "arrivals_us"}))


if __name__ == "__main__":
    main()
