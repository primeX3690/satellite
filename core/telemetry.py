"""Housekeeping telemetry + replayable event log."""
from __future__ import annotations
import json
from collections import defaultdict


class Telemetry:
    def __init__(self):
        self.hk: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.events: list[dict] = []

    def record(self, t: float, key: str, value: float):
        self.hk[key].append((t, float(value)))

    def event(self, t: float, kind: str, **data):
        self.events.append({"t": t, "kind": kind, **data})

    def last(self, key: str, default=None):
        s = self.hk.get(key)
        return s[-1][1] if s else default

    def series(self, key: str):
        return self.hk.get(key, [])

    def events_of(self, kind: str):
        return [e for e in self.events if e["kind"] == kind]

    def dump(self, path: str):
        with open(path, "w") as f:
            json.dump({"events": self.events}, f, indent=1, default=str)
