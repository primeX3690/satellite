"""Delay-tolerant store-and-forward protocol (Bundle-Protocol-style), CCSDS framing."""
from __future__ import annotations
import heapq
import itertools
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from core import ccsds

APID_IOT = 0x101
PRIO_ALERT, PRIO_NORMAL = 0, 1


_SEQ = itertools.count()


@dataclass(order=True)
class Bundle:
    sort_key: tuple = field(init=False, repr=False)
    prio: int
    t_gen: float
    dev: int = field(compare=False)
    mid: int = field(compare=False)
    size: int = field(compare=False, default=32)
    ttl_s: float = field(compare=False, default=86400.0)
    t_sat: float = field(compare=False, default=0.0)
    hops: int = field(compare=False, default=0)

    def __post_init__(self):
        # (priority, generation time, arrival sequence): total order, deterministic tie-break (FIFO)
        self.sort_key = (self.prio, self.t_gen, next(_SEQ))

    def expired(self, t: float) -> bool:
        return t - self.t_gen > self.ttl_s


class BundleStore:
    """Priority store: TTL purge, bounded dedupe window, evict-lowest-priority-newest overflow policy."""

    def __init__(self, capacity_bytes: int, seen_capacity: int = 200_000):
        self.capacity = capacity_bytes
        self.seen_capacity = seen_capacity
        self.used = 0
        self._heap: list[Bundle] = []
        self._seen: "OrderedDict[tuple[int, int], None]" = OrderedDict()
        self.dropped_overflow = 0
        self.dropped_ttl = 0
        self.duplicates = 0

    def __len__(self):
        return len(self._heap)

    def add(self, b: Bundle) -> bool:
        key = (b.dev, b.mid)
        if key in self._seen:
            self.duplicates += 1
            return False
        if b.size > self.capacity:                      # can never fit: reject, never exceed capacity
            self.dropped_overflow += 1
            return False
        while self.used + b.size > self.capacity and self._heap:
            worst = max(self._heap)                  # lowest priority, newest -> keep old alerts
            if worst.sort_key <= b.sort_key:
                self.dropped_overflow += 1
                return False
            self._heap.remove(worst); heapq.heapify(self._heap)
            self.used -= worst.size
            self.dropped_overflow += 1
        self._seen[key] = None
        while len(self._seen) > self.seen_capacity:     # bounded memory: forget the oldest ids
            self._seen.popitem(last=False)
        heapq.heappush(self._heap, b)
        self.used += b.size
        return True

    def purge(self, t: float):
        keep = [b for b in self._heap if not b.expired(t)]
        n = len(self._heap) - len(keep)
        if n:
            self.dropped_ttl += n
            self.used = sum(b.size for b in keep)
            self._heap = keep
            heapq.heapify(self._heap)

    def pop_up_to(self, nbytes: int) -> list[Bundle]:
        out, total = [], 0
        while self._heap and total + self._heap[0].size <= nbytes:
            b = heapq.heappop(self._heap)
            total += b.size
            self.used -= b.size
            out.append(b)
        return out

    def lose_all(self) -> int:
        n = len(self._heap)
        self._heap.clear(); self.used = 0
        return n


def aggregate(bundles: list[Bundle], seq: int) -> bytes:
    """Aggregate bundles into one CCSDS packet (11 B/record header amortised)."""
    body = b"".join(struct.pack(">IIHH", b.dev, b.mid, b.prio, b.size) + bytes(min(b.size, 4)) for b in bundles)
    return ccsds.pack(APID_IOT, seq, body[:65000])


def packet_overhead_bytes(n_bundles: int) -> int:
    return 8 + 12 * n_bundles
