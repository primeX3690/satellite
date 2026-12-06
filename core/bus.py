"""Typed publish/subscribe software bus (cFS SB analogue). Apps never call each other directly."""
from __future__ import annotations
from collections import defaultdict
from typing import Any, Callable


class Bus:
    def __init__(self):
        self._subs: dict[str, list[Callable[[Any], None]]] = defaultdict(list)
        self._pending: list[tuple[str, Any]] = []
        self.counts: dict[str, int] = defaultdict(int)

    def subscribe(self, topic: str, cb: Callable[[Any], None]):
        self._subs[topic].append(cb)

    def publish(self, topic: str, msg: Any):
        self.counts[topic] += 1
        self._pending.append((topic, msg))

    def dispatch(self):
        """Deliver queued messages (called by the executive between app steps)."""
        while self._pending:
            topic, msg = self._pending.pop(0)
            for cb in list(self._subs.get(topic, [])):
                cb(msg)
