"""Run the distributed constellation as real OS processes on localhost (the same entrypoints the containers use).

  python -m deploy.local_demo --sats 8 --seconds 30 --fail-at 12
Spawns one `comms.node_main` process per satellite and gateway, drives them with `comms.orchestrator_main`, kills a transit
satellite silently, prints delivery statistics and stops everything.
"""
from __future__ import annotations
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sats", type=int, default=8); ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fail-at", type=float, default=12.0, help="seconds; negative disables the failure")
    a = ap.parse_args(argv)
    n = a.sats
    ports = {i: _free_port() for i in range(n + 2)}
    topo = {"n_sats": n, "isl_edges": [[i, (i + 1) % n] for i in range(n)], "gw_links": [[0, 0], [n // 2, 1]], "delay_us": 5000,
            "hosts": {str(i): f"127.0.0.1:{p}" for i, p in ports.items()}}
    procs = []
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "topology.json"); json.dump(topo, open(tp, "w"))
        try:
            for i in range(n + 2):
                role = "sat" if i < n else "gateway"
                procs.append(subprocess.Popen([sys.executable, "-m", "comms.node_main", "--role", role, "--id", str(i), "--topology", tp, "--port", str(ports[i]),
                                               "--bind", "127.0.0.1", "--no-telemetry"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            from comms import orchestrator_main as om
            src = max(n // 4, 1)
            fails = [(a.fail_at, src - 1)] if a.fail_at >= 0 else []
            r = om.run(topo, a.seconds, [(src, -1, 4.0, 0.05, int((a.seconds - 5) / 0.05), 500)], fails, dt_us=100_000)
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                p.wait(timeout=10)
    arr = r["arrivals_us"]
    out = {"sent": r["sent"], "delivered": r["delivered"], "rpcs": r["rpc_out"],
           "longest_gap_s": round(max((b - c for c, b in zip(arr, arr[1:])), default=0) / 1e6, 2)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main()
