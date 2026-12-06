"""Ground-segment gRPC service: telemetry ingestion (client streaming) and authenticated command uplink."""
from __future__ import annotations
import hashlib
import hmac
import threading
from concurrent import futures
import grpc
from . import opc_pb2 as pb, opc_pb2_grpc as pbg

ALLOWED = {"set_mode", "reboot_app", "schedule_burn", "set_downlink_rate"}


def command_tag(key: bytes, sat_id: int, name: str, counter: int) -> bytes:
    return hmac.new(key, f"{sat_id}|{name}|{counter}".encode(), hashlib.sha256).digest()[:8]


class GroundService(pbg.GroundServicer):
    def __init__(self):
        self.lock = threading.Lock()
        self.points: dict[int, list] = {}          # sat -> [(channel, t_ms, value_q)]
        self.events: list = []
        self.batches = 0

    def StreamTelemetry(self, request_iterator, context):
        n = 0
        for b in request_iterator:
            with self.lock:
                self.batches += 1
                self.points.setdefault(b.sat_id, []).extend((p.channel, p.t_ms, p.value_q) for p in b.points)
                self.events += [(b.sat_id, e.channel, e.t_ms, e.kind, e.magnitude_q) for e in b.events]
            n += len(b.points) + len(b.events)
        return pb.Ack(received=n)

    def SendCommand(self, request, context):
        return pb.CommandResult(accepted=False, detail="ground does not accept commands (use CommandGateway)")


class CommandGateway(pbg.GroundServicer):
    """Satellite-side command receiver: allow-listed names, HMAC tag, strictly increasing counter (replay protection)."""

    def __init__(self, sat_id: int, key: bytes):
        self.sat_id, self.key, self.last_counter, self.log = sat_id, key, 0, []

    def SendCommand(self, request, context):
        if request.sat_id != self.sat_id:
            return pb.CommandResult(accepted=False, detail="wrong satellite")
        if request.name not in ALLOWED:
            return pb.CommandResult(accepted=False, detail="command not in allow-list")
        if not hmac.compare_digest(command_tag(self.key, request.sat_id, request.name, request.counter), request.auth_tag):
            return pb.CommandResult(accepted=False, detail="bad authentication tag")
        if request.counter <= self.last_counter:
            return pb.CommandResult(accepted=False, detail="replayed counter")
        self.last_counter = request.counter
        self.log.append((request.name, dict(request.args)))
        return pb.CommandResult(accepted=True, detail="ok")


def serve(servicer, add_fn, port: int = 0, workers: int = 8):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=workers))
    add_fn(servicer, server)
    p = server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, p
