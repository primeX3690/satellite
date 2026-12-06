"""Ground-segment telemetry service process:  python -m comms.ground_main --port 6000"""
from __future__ import annotations
import argparse
import signal
import threading
from . import opc_pb2_grpc as pbg
from .ground import GroundService, serve


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=6000)
    a = ap.parse_args(argv)
    svc = GroundService()
    server, port = serve(svc, pbg.add_GroundServicer_to_server, a.port)
    print(f"ground listening on {port}", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    print(f"ground received {sum(len(v) for v in svc.points.values())} points in {svc.batches} batches", flush=True)
    server.stop(0)


if __name__ == "__main__":
    main()
