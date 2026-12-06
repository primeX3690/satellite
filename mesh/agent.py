"""Autonomous routing agent for one LEO satellite (decentralised link-state mesh).

The agent sees ONLY what a real satellite would: hello/beacon messages from physically adjacent terminals,
link-state advertisements flooded by other satellites, packets handed to it, and its own queue depths.
It has no access to global topology, ground commands or other agents' state.

Protocol (all times integer microseconds so the Python and Java engines are bit-identical):
  * hello every `hello_us` on every terminal; neighbour declared down after `dead_us` of silence
  * link cost = measured one-way delay (hello timestamp) + local queue delay  (congestion awareness)
  * LSA (origin, seq, {neighbour: cost}) flooded on adjacency change or cost drift > `cost_thresh_us`
  * SPF (Dijkstra) over the LSDB with the OSPF two-way check, throttled by `spf_delay_us`
  * hop-by-hop forwarding with TTL; packets with no route are held (store-carry-forward) until a route appears
"""
from __future__ import annotations
import heapq
from dataclasses import dataclass


@dataclass
class Params:
    hello_us: int = 1_000_000
    dead_us: int = 3_000_000
    spf_delay_us: int = 50_000          # reaction delay (also models ground-in-the-loop when set to ~120 s)
    cost_thresh_us: int = 5_000
    store_cap_bytes: int = 2_000_000
    pkt_life_us: int = 600_000_000
    ttl: int = 64
    queue_cap_bytes: int = 200_000
    retry_us: int = 1_000_000


class Packet:
    __slots__ = ("pid", "flow", "dst", "size", "birth", "ttl")

    def __init__(self, pid, flow, dst, size, birth, ttl):
        self.pid, self.flow, self.dst, self.size, self.birth, self.ttl = pid, flow, dst, size, birth, ttl


class Agent:
    def __init__(self, nid: int, n_sats: int, terminals: list[int], p: Params, queue_delay_fn):
        self.id, self.n, self.p = nid, n_sats, p
        self.terminals = sorted(terminals)
        self.queue_delay = queue_delay_fn
        self.last_seen: dict[int, int] = {}
        self.cost_meas: dict[int, int] = {}
        self.lsdb: dict[int, tuple[int, dict[int, int]]] = {}
        self.seq = 0
        self.adv: dict[int, int] = {}
        self.nexthop: dict[int, int] = {}
        self.dist: dict[int, int] = {}
        self.spf_due: int | None = None
        self.next_hello = nid * 1000
        self.lsa_pending = True
        self.store: list[Packet] = []
        self.store_bytes = 0
        self.timers: list[int] = [self.next_hello]
        self.out: list[tuple] = []          # ("ctl", to, msg) | ("pkt", to, Packet) | ("drop", reason, pkt)
        self.spf_runs = 0
        self.lsa_originated = 0

    # ------------------------------------------------------------- helpers
    def alive(self) -> list[int]:
        return sorted(self.last_seen)

    def _cost_now(self, nb: int) -> int:
        return self.cost_meas[nb] + (self.queue_delay(self.id, nb) if nb < self.n else 0)

    def _request(self, t: int):
        self.timers.append(t)

    # ------------------------------------------------------------- message / timer entry points
    def on_ctl(self, now: int, frm: int, msg):
        kind = msg[0]
        if kind == "hello":
            was = frm in self.last_seen
            self.last_seen[frm] = now
            self.cost_meas[frm] = max(now - msg[1], 1)
            if not was:
                self.lsa_pending = True
                if frm < self.n:                       # new adjacency: database exchange (like OSPF DBD)
                    for origin in sorted(self.lsdb):
                        seq, links = self.lsdb[origin]
                        self.out.append(("ctl", frm, ("lsa", origin, seq, links)))
            self._request(now + self.p.dead_us)
        elif kind == "lsa":
            origin, seq, links = msg[1], msg[2], msg[3]
            cur = self.lsdb.get(origin)
            if origin != self.id and (cur is None or seq > cur[0]):
                self.lsdb[origin] = (seq, dict(links))
                for nb in self.alive():
                    if nb != frm and nb < self.n:
                        self.out.append(("ctl", nb, msg))
                self._dirty(now)
        self.on_timer(now)

    def on_link_lost(self, now: int, nb: int):
        """Carrier loss / ephemeris-predicted handover: the terminal reports the link gone immediately."""
        if nb in self.last_seen:
            del self.last_seen[nb]; self.cost_meas.pop(nb, None)
            self.lsa_pending = True
        self.on_timer(now)

    def on_timer(self, now: int):
        # hello transmission
        if now >= self.next_hello:
            for t in self.terminals:
                self.out.append(("ctl", t, ("hello", now)))
            self.next_hello = now + self.p.hello_us
            self._request(self.next_hello)
            for nb in self.alive():                     # cost drift check (congestion awareness)
                if abs(self._cost_now(nb) - self.adv.get(nb, -10**9)) > self.p.cost_thresh_us:
                    self.lsa_pending = True
        # dead-neighbour detection
        for nb in self.alive():
            if now - self.last_seen[nb] >= self.p.dead_us:
                del self.last_seen[nb]; self.cost_meas.pop(nb, None)
                self.lsa_pending = True
        if self.lsa_pending:
            self._originate(now)
        if self.spf_due is not None and now >= self.spf_due:
            self.spf_due = None
            self._spf()
            self._flush(now)
        elif self.store and now >= self._store_retry:
            self._flush(now)
        if self.store:
            self._store_retry = now + self.p.retry_us
            self._request(self._store_retry)

    _store_retry = 0

    def _originate(self, now: int):
        self.lsa_pending = False
        self.seq += 1
        links = {nb: self._cost_now(nb) for nb in self.alive()}
        self.adv = dict(links)
        self.lsdb[self.id] = (self.seq, links)
        self.lsa_originated += 1
        for nb in self.alive():
            if nb < self.n:
                self.out.append(("ctl", nb, ("lsa", self.id, self.seq, links)))
        self._dirty(now)

    def _dirty(self, now: int):
        if self.spf_due is None:
            self.spf_due = now + self.p.spf_delay_us
            self._request(self.spf_due)

    # ------------------------------------------------------------- SPF
    def _spf(self):
        self.spf_runs += 1
        dist = {self.id: 0}
        first: dict[int, int] = {}
        heap = [(0, self.id, -1)]
        done = set()
        while heap:
            d, u, f = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u >= self.n:                              # gateways are sinks
                continue
            ent = self.lsdb.get(u)
            if ent is None:
                continue
            for v in sorted(ent[1]):
                cost = ent[1][v]
                if v < self.n:                           # two-way check for satellite links
                    back = self.lsdb.get(v)
                    if back is None or u not in back[1]:
                        continue
                nd = d + cost
                nf = v if u == self.id else f
                old = dist.get(v)
                if old is None or nd < old or (nd == old and nf < first[v]):
                    dist[v] = nd; first[v] = nf
                    heapq.heappush(heap, (nd, v, nf))
        self.dist = {g: dist[g] for g in dist if g >= self.n}
        self.nexthop = {g: first[g] for g in self.dist}

    # ------------------------------------------------------------- data plane
    def best_gateway(self):
        if not self.dist:
            return None
        return min(self.dist, key=lambda g: (self.dist[g], g))

    def handle_packet(self, now: int, pkt: Packet):
        if now - pkt.birth > self.p.pkt_life_us:
            self.out.append(("drop", "expired", pkt)); return
        if pkt.ttl <= 0:
            self.out.append(("drop", "ttl", pkt)); return
        g = pkt.dst if pkt.dst >= 0 else self.best_gateway()
        nh = self.nexthop.get(g) if g is not None else None
        if nh is None:
            if self.store_bytes + pkt.size <= self.p.store_cap_bytes:
                self.store.append(pkt); self.store_bytes += pkt.size
                self._request(now + self.p.retry_us)
            else:
                self.out.append(("drop", "store_full", pkt))
            return
        pkt.ttl -= 1
        self.out.append(("pkt", nh, pkt))

    def _flush(self, now: int):
        held, self.store, self.store_bytes = self.store, [], 0
        for pkt in held:
            self.handle_packet(now, pkt)
