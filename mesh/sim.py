"""Packet-level discrete-event simulator for the decentralised satellite mesh (integer microsecond time).

Reads a text scenario (see mesh/scenario.py) so the identical scenario can be executed by the Java engine
(java/src/prime/mesh/Mesh.java); the two engines are cross-validated to produce identical metrics.
"""
from __future__ import annotations
import heapq
from .agent import Agent, Packet, Params

SER = lambda size, cap: (size * 1_000_000 + cap - 1) // cap


class Link:
    __slots__ = ("delay", "cap", "busy", "backlog", "epoch", "up")

    def __init__(self):
        self.delay = self.cap = self.busy = self.backlog = self.epoch = 0
        self.up = False


class Sim:
    def __init__(self, sc: dict, p: Params | None = None):
        self.now = 0
        self.sc, self.p = sc, p or Params(**sc.get("params", {}))
        self.n, self.g = sc["n"], sc["g"]
        self.heap: list = []
        self.seq = 0
        self.links: dict[tuple[int, int], Link] = {}
        self.agents: dict[int, Agent] = {}
        self.dead_nodes: set[int] = set()
        self.dead_links: set[tuple[int, int]] = set()
        self.terminals = {i: set() for i in range(self.n)}
        for snap in sc["topo"]:                                   # terminals = every neighbour ever seen (fixed hardware)
            for a, b, *_ in snap["isl"]:
                self.terminals[a].add(b); self.terminals[b].add(a)
        self.delivered, self.latencies = 0, []
        self.drops: dict[str, int] = {}
        self.sent = 0
        self.flow_deliveries: dict[int, list[int]] = {}
        self.conv: dict[str, int] = {}
        self.fail_watch: list[tuple] = []
        self.gw_access: dict[int, list[int]] = {}
        for i in range(self.n):
            self._new_agent(i)

    # ---------------------------------------------------------------- plumbing
    def _push(self, t, kind, *args):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, args))

    def _new_agent(self, i):
        self.agents[i] = Agent(i, self.n, list(self.terminals[i]), self.p, lambda a, b, _s=self: _s._qdelay(a, b))
        self.agents[i].next_hello = self.now + i * 1000
        self.agents[i].timers = []
        self._push(self.agents[i].next_hello, "timer", i)

    def _link(self, a, b):
        return self.links.setdefault((a, b), Link())

    def _qdelay(self, a, b):
        l = self.links.get((a, b))
        return max(0, l.busy - self.now) if l else 0

    def _is_up(self, a, b):
        l = self.links.get((a, b))
        return bool(l and l.up and a not in self.dead_nodes and b not in self.dead_nodes
                    and (min(a, b), max(a, b)) not in self.dead_links)

    def _drop(self, reason):
        self.drops[reason] = self.drops.get(reason, 0) + 1

    def _drain(self, a):
        ag = self.agents[a]
        out, ag.out = ag.out, []
        for item in out:
            if item[0] == "ctl":
                self._send_ctl(a, item[1], item[2])
            elif item[0] == "pkt":
                self._send_pkt(a, item[1], item[2])
            else:
                self._drop(item[1])
        timers, ag.timers = ag.timers, []
        for t in timers:
            self._push(max(t, self.now), "timer", a)

    def _send_ctl(self, a, b, msg):
        if self._is_up(a, b):
            self._push(self.now + self.links[(a, b)].delay, "ctl", b, a, msg)

    def _send_pkt(self, a, b, pkt):
        l = self.links.get((a, b))
        if not self._is_up(a, b):
            self._drop("blackhole"); return
        if l.backlog + pkt.size > self.p.queue_cap_bytes:
            self._drop("queue"); return
        start = max(self.now, l.busy)
        fin = start + SER(pkt.size, l.cap)
        l.busy = fin; l.backlog += pkt.size
        self._push(fin, "txdone", a, b, pkt.size)
        self._push(fin + l.delay, "arrive", b, a, pkt, l.epoch)

    # ---------------------------------------------------------------- topology
    def _apply_topo(self, snap):
        up = {}
        for a, b, d, c in snap["isl"]:
            up[(a, b)] = (d, c); up[(b, a)] = (d, c)
        for a, g, d, c in snap["gw"]:
            up[(a, g)] = (d, c); up[(g, a)] = (d, c)
        lost = []
        for key in list(self.links):
            if key not in up and self.links[key].up:
                self.links[key].up = False; self.links[key].epoch += 1
                lost.append(key)
        for key in sorted(up):
            l = self._link(*key)
            l.delay, l.cap = up[key]
            if not l.up:
                l.up = True; l.busy = max(l.busy, self.now)
        self.gw_access = {}
        for a, g, _, _ in snap["gw"]:
            self.gw_access.setdefault(g, []).append(a)
        for a, b in sorted(lost):                      # geometry-driven (predictable) loss is signalled to the terminals
            if a < self.n and a not in self.dead_nodes:
                self.agents[a].on_link_lost(self.now, b)
                self._drain(a)

    # ---------------------------------------------------------------- main loop
    def run(self):
        sc = self.sc
        self.now = 0
        for snap in sc["topo"]:
            self._push(snap["t"], "topo", snap)
        for i, f in enumerate(sc["flows"]):
            self._push(f["start"], "gen", i, 0)
        for fl in sc["fails"]:
            self._push(fl["t"], "fail", fl)
            if fl["dur"] > 0:
                self._push(fl["t"] + fl["dur"], "recover", fl)
        for g in range(self.n, self.n + self.g):
            self._push(g * 1000 % self.p.hello_us, "beacon", g)
        end = sc["end"]
        while self.heap:
            t, _, kind, args = heapq.heappop(self.heap)
            if t > end:
                break
            self.now = t
            getattr(self, "_ev_" + kind)(*args)
        return self.metrics()

    def _ev_topo(self, snap):
        self._apply_topo(snap)

    def _ev_timer(self, a):
        if a in self.dead_nodes:
            return
        self.agents[a].on_timer(self.now)
        self._drain(a); self._after_agent(a)

    def _ev_ctl(self, b, frm, msg):
        if b in self.dead_nodes or b >= self.n:
            return
        self.agents[b].on_ctl(self.now, frm, msg)
        self._drain(b); self._after_agent(b)

    def _ev_txdone(self, a, b, size):
        l = self.links.get((a, b))
        if l:
            l.backlog -= size

    def _ev_arrive(self, b, frm, pkt, epoch):
        l = self.links.get((frm, b))
        if l is None or l.epoch != epoch or not self._is_up(frm, b):
            self._drop("link_down"); return
        if b >= self.n:
            self.delivered += 1
            self.latencies.append(self.now - pkt.birth)
            self.flow_deliveries.setdefault(pkt.flow, []).append(self.now)
            return
        if b in self.dead_nodes:
            self._drop("node_down"); return
        self.agents[b].handle_packet(self.now, pkt)
        self._drain(b)

    def _ev_gen(self, fi, k):
        f = self.sc["flows"][fi]
        if f["src"] not in self.dead_nodes:
            self.sent += 1
            self.agents[f["src"]].handle_packet(self.now, Packet(fi * 1_000_000 + k, fi, f["dst"], f["size"], self.now, self.p.ttl))
            self._drain(f["src"])
        else:
            self.sent += 1; self._drop("src_down")
        if k + 1 < f["count"]:
            self._push(f["start"] + (k + 1) * f["interval"], "gen", fi, k + 1)

    def _ev_beacon(self, g):
        for a in sorted(self.gw_access.get(g, [])):
            self._send_ctl_gw(g, a)
        self._push(self.now + self.p.hello_us, "beacon", g)

    def _send_ctl_gw(self, g, a):
        if self._is_up(g, a):
            self._push(self.now + self.links[(g, a)].delay, "ctl", a, g, ("hello", self.now))

    def _ev_fail(self, fl):
        if fl["kind"] == "node":
            self.dead_nodes.add(fl["a"])
            for key, l in self.links.items():
                if fl["a"] in key and l.up:
                    l.epoch += 1
        else:
            self.dead_links.add((min(fl["a"], fl["b"]), max(fl["a"], fl["b"])))
            for key in ((fl["a"], fl["b"]), (fl["b"], fl["a"])):
                if key in self.links:
                    self.links[key].epoch += 1
        self.fail_watch.append((self.now, fl))

    def _ev_recover(self, fl):
        if fl["kind"] == "node":
            self.dead_nodes.discard(fl["a"])
            self._new_agent(fl["a"])
            for key, l in self.links.items():
                if fl["a"] in key:
                    l.epoch += 1
        else:
            self.dead_links.discard((min(fl["a"], fl["b"]), max(fl["a"], fl["b"])))

    def _after_agent(self, a):
        """Convergence bookkeeping: first time no live agent routes through a failed element."""
        if not self.fail_watch:
            return
        for t0, fl in self.fail_watch:
            key = f"{fl['kind']}:{fl['a']}:{fl.get('b', '')}"
            if key in self.conv:
                continue
            bad = 0
            for i, ag in self.agents.items():
                if i in self.dead_nodes:
                    continue
                for nh in ag.nexthop.values():
                    if (fl["kind"] == "node" and nh == fl["a"]) or (fl["kind"] == "link" and ((i == fl["a"] and nh == fl["b"]) or (i == fl["b"] and nh == fl["a"]))):
                        bad += 1
            if bad == 0 and self.now > t0:
                self.conv[key] = self.now - t0

    # ---------------------------------------------------------------- results
    def metrics(self):
        lat = sorted(self.latencies)
        pct = lambda q: lat[min(int(q * len(lat)), len(lat) - 1)] if lat else 0
        gaps = {}                                     # service gap: first generation .. deliveries .. last generation
        for fi, f in enumerate(self.sc["flows"]):
            pts = sorted([f["start"], f["start"] + (f["count"] - 1) * f["interval"]] + self.flow_deliveries.get(fi, []))
            gaps[fi] = max(b - a for a, b in zip(pts, pts[1:]))
        total_drop = sum(self.drops.values())
        return {
            "sent": self.sent, "delivered": self.delivered, "dropped": total_drop,
            "in_flight_or_held": self.sent - self.delivered - total_drop,
            "latency_mean_us": (sum(lat) // len(lat)) if lat else 0, "latency_p50_us": pct(0.5), "latency_p95_us": pct(0.95),
            "max_delivery_gap_us": max(gaps.values()) if gaps else 0,
            "convergence_us": max(self.conv.values()) if self.conv else -1,
            "spf_runs": sum(a.spf_runs for a in self.agents.values()),
            "lsa_originated": sum(a.lsa_originated for a in self.agents.values()),
            **{f"drop_{k}": v for k, v in sorted(self.drops.items())},
        }
