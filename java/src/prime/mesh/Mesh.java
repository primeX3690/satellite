package prime.mesh;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

/**
 * Decentralised LEO mesh engine (Java port of mesh/agent.py + mesh/sim.py).
 * Integer-microsecond time, deterministic event ordering and iteration order: results are bit-identical to the
 * Python reference on the same scenario file (verified by tests/test_mesh_java.py).
 * usage: java -cp build prime.mesh.Mesh scenario.txt
 */
public final class Mesh {
    // ------------------------------------------------------------------ parameters
    static final class Params {
        long helloUs = 1_000_000, deadUs = 3_000_000, spfDelayUs = 50_000, costThreshUs = 5_000;
        long storeCapBytes = 2_000_000, pktLifeUs = 600_000_000, ttl = 64, queueCapBytes = 200_000, retryUs = 1_000_000;

        void set(String k, long v) {
            switch (k) {
                case "hello_us": helloUs = v; break;
                case "dead_us": deadUs = v; break;
                case "spf_delay_us": spfDelayUs = v; break;
                case "cost_thresh_us": costThreshUs = v; break;
                case "store_cap_bytes": storeCapBytes = v; break;
                case "pkt_life_us": pktLifeUs = v; break;
                case "ttl": ttl = v; break;
                case "queue_cap_bytes": queueCapBytes = v; break;
                case "retry_us": retryUs = v; break;
                default: throw new IllegalArgumentException("unknown param " + k);
            }
        }
    }

    // ------------------------------------------------------------------ scenario
    static final class Snap { long t; List<long[]> isl = new ArrayList<>(), gw = new ArrayList<>(); }
    static final class Flow { int src, dst; long start, interval, count, size; }
    static final class Fail { long t, dur; boolean node; int a, b; }
    static final class Scenario {
        int n, g; long end; Params p = new Params();
        List<Snap> topo = new ArrayList<>(); List<Flow> flows = new ArrayList<>(); List<Fail> fails = new ArrayList<>();
    }

    static Scenario load(String path) throws IOException {
        Scenario sc = new Scenario();
        Snap cur = null;
        for (String line : Files.readAllLines(Paths.get(path))) {
            String[] w = line.trim().split("\\s+");
            if (w.length == 0 || w[0].isEmpty()) continue;
            switch (w[0]) {
                case "N": sc.n = Integer.parseInt(w[1]); sc.g = Integer.parseInt(w[2]); break;
                case "END": sc.end = Long.parseLong(w[1]); break;
                case "PARAM": sc.p.set(w[1], Long.parseLong(w[2])); break;
                case "TOPO": cur = new Snap(); cur.t = Long.parseLong(w[1]); sc.topo.add(cur); break;
                case "L": cur.isl.add(new long[]{Long.parseLong(w[1]), Long.parseLong(w[2]), Long.parseLong(w[3]), Long.parseLong(w[4])}); break;
                case "G": cur.gw.add(new long[]{Long.parseLong(w[1]), Long.parseLong(w[2]), Long.parseLong(w[3]), Long.parseLong(w[4])}); break;
                case "FLOW": {
                    Flow f = new Flow();
                    f.src = Integer.parseInt(w[1]); f.dst = Integer.parseInt(w[2]); f.start = Long.parseLong(w[3]);
                    f.interval = Long.parseLong(w[4]); f.count = Long.parseLong(w[5]); f.size = Long.parseLong(w[6]);
                    sc.flows.add(f); break;
                }
                case "FAIL": {
                    Fail f = new Fail();
                    f.t = Long.parseLong(w[1]); f.dur = Long.parseLong(w[2]); f.node = w[3].equals("node"); f.a = Integer.parseInt(w[4]);
                    if (!f.node) f.b = Integer.parseInt(w[5]);
                    sc.fails.add(f); break;
                }
                default: throw new IllegalArgumentException("bad line: " + line);
            }
        }
        return sc;
    }

    // ------------------------------------------------------------------ packets and messages
    static final class Packet {
        final long pid; final int flow; final int dst; final long size; final long birth; long ttl;
        Packet(long pid, int flow, int dst, long size, long birth, long ttl) {
            this.pid = pid; this.flow = flow; this.dst = dst; this.size = size; this.birth = birth; this.ttl = ttl;
        }
    }

    static final class Msg {
        final boolean hello; final long ts; final int origin; final int seq; final TreeMap<Integer, Long> links;
        Msg(long ts) { hello = true; this.ts = ts; origin = 0; seq = 0; links = null; }
        Msg(int origin, int seq, TreeMap<Integer, Long> links) { hello = false; ts = 0; this.origin = origin; this.seq = seq; this.links = links; }
    }

    /** Agent output: kind 0 = control message, 1 = packet, 2 = drop. */
    static final class Out {
        final int kind; final int to; final Msg msg; final Packet pkt; final String reason;
        Out(int kind, int to, Msg msg, Packet pkt, String reason) { this.kind = kind; this.to = to; this.msg = msg; this.pkt = pkt; this.reason = reason; }
    }

    interface QueueDelay { long get(int a, int b); }

    // ------------------------------------------------------------------ agent
    static final class Agent {
        final int id, n; final Params p; final int[] terminals; final QueueDelay queueDelay;
        final TreeMap<Integer, Long> lastSeen = new TreeMap<>(), costMeas = new TreeMap<>(), adv = new TreeMap<>();
        final TreeMap<Integer, long[]> lsdbSeq = new TreeMap<>();            // origin -> {seq}
        final TreeMap<Integer, TreeMap<Integer, Long>> lsdbLinks = new TreeMap<>();
        int seq = 0;
        TreeMap<Integer, Integer> nexthop = new TreeMap<>(); TreeMap<Integer, Long> dist = new TreeMap<>();
        Long spfDue = null; long nextHello; boolean lsaPending = true;
        ArrayList<Packet> store = new ArrayList<>(); long storeBytes = 0; long storeRetry = 0;
        ArrayList<Long> timers = new ArrayList<>(); ArrayList<Out> out = new ArrayList<>();
        long spfRuns = 0, lsaOriginated = 0;

        Agent(int id, int n, TreeSet<Integer> terminals, Params p, QueueDelay qd, long now) {
            this.id = id; this.n = n; this.p = p; this.queueDelay = qd;
            this.terminals = terminals.stream().mapToInt(Integer::intValue).toArray();
            this.nextHello = now + id * 1000L;
        }

        List<Integer> alive() { return new ArrayList<>(lastSeen.keySet()); }
        long costNow(int nb) { return costMeas.get(nb) + (nb < n ? queueDelay.get(id, nb) : 0L); }
        void request(long t) { timers.add(t); }

        void onCtl(long now, int frm, Msg m) {
            if (m.hello) {
                boolean was = lastSeen.containsKey(frm);
                lastSeen.put(frm, now);
                costMeas.put(frm, Math.max(now - m.ts, 1L));
                if (!was) {
                    lsaPending = true;
                    if (frm < n) {
                        for (int origin : new ArrayList<>(lsdbSeq.keySet()))
                            out.add(new Out(0, frm, new Msg(origin, (int) lsdbSeq.get(origin)[0], lsdbLinks.get(origin)), null, null));
                    }
                }
                request(now + p.deadUs);
            } else {
                long[] cur = lsdbSeq.get(m.origin);
                if (m.origin != id && (cur == null || m.seq > cur[0])) {
                    lsdbSeq.put(m.origin, new long[]{m.seq});
                    lsdbLinks.put(m.origin, new TreeMap<>(m.links));
                    for (int nb : alive()) if (nb != frm && nb < n) out.add(new Out(0, nb, m, null, null));
                    dirty(now);
                }
            }
            onTimer(now);
        }

        void onLinkLost(long now, int nb) {
            if (lastSeen.containsKey(nb)) { lastSeen.remove(nb); costMeas.remove(nb); lsaPending = true; }
            onTimer(now);
        }

        void onTimer(long now) {
            if (now >= nextHello) {
                for (int t : terminals) out.add(new Out(0, t, new Msg(now), null, null));
                nextHello = now + p.helloUs;
                request(nextHello);
                for (int nb : alive()) {
                    Long a = adv.get(nb);
                    long advv = a == null ? -1_000_000_000L : a;
                    if (Math.abs(costNow(nb) - advv) > p.costThreshUs) lsaPending = true;
                }
            }
            for (int nb : alive()) {
                if (now - lastSeen.get(nb) >= p.deadUs) { lastSeen.remove(nb); costMeas.remove(nb); lsaPending = true; }
            }
            if (lsaPending) originate(now);
            if (spfDue != null && now >= spfDue) {
                spfDue = null; spf(); flush(now);
            } else if (!store.isEmpty() && now >= storeRetry) {
                flush(now);
            }
            if (!store.isEmpty()) { storeRetry = now + p.retryUs; request(storeRetry); }
        }

        void originate(long now) {
            lsaPending = false;
            seq += 1;
            TreeMap<Integer, Long> links = new TreeMap<>();
            for (int nb : alive()) links.put(nb, costNow(nb));
            adv.clear(); adv.putAll(links);
            lsdbSeq.put(id, new long[]{seq});
            lsdbLinks.put(id, links);
            lsaOriginated++;
            Msg m = new Msg(id, seq, links);
            for (int nb : alive()) if (nb < n) out.add(new Out(0, nb, m, null, null));
            dirty(now);
        }

        void dirty(long now) {
            if (spfDue == null) { spfDue = now + p.spfDelayUs; request(spfDue); }
        }

        void spf() {
            spfRuns++;
            HashMap<Integer, Long> dist = new HashMap<>(); HashMap<Integer, Integer> first = new HashMap<>();
            dist.put(id, 0L);
            PriorityQueue<long[]> heap = new PriorityQueue<>((x, y) -> x[0] != y[0] ? Long.compare(x[0], y[0]) : x[1] != y[1] ? Long.compare(x[1], y[1]) : Long.compare(x[2], y[2]));
            heap.add(new long[]{0, id, -1});
            HashSet<Integer> done = new HashSet<>();
            while (!heap.isEmpty()) {
                long[] e = heap.poll();
                long d = e[0]; int u = (int) e[1]; int f = (int) e[2];
                if (!done.add(u)) continue;
                if (u >= n) continue;
                TreeMap<Integer, Long> ent = lsdbLinks.get(u);
                if (ent == null) continue;
                for (Map.Entry<Integer, Long> ve : ent.entrySet()) {
                    int v = ve.getKey(); long cost = ve.getValue();
                    if (v < n) {
                        TreeMap<Integer, Long> back = lsdbLinks.get(v);
                        if (back == null || !back.containsKey(u)) continue;
                    }
                    long nd = d + cost;
                    int nf = (u == id) ? v : f;
                    Long old = dist.get(v);
                    if (old == null || nd < old || (nd == old && nf < first.get(v))) {
                        dist.put(v, nd); first.put(v, nf);
                        heap.add(new long[]{nd, v, nf});
                    }
                }
            }
            this.dist = new TreeMap<>(); this.nexthop = new TreeMap<>();
            for (Map.Entry<Integer, Long> de : dist.entrySet()) {
                if (de.getKey() >= n) { this.dist.put(de.getKey(), de.getValue()); this.nexthop.put(de.getKey(), first.get(de.getKey())); }
            }
        }

        Integer bestGateway() {
            Integer best = null;
            for (Map.Entry<Integer, Long> e : dist.entrySet())
                if (best == null || e.getValue() < dist.get(best)) best = e.getKey();   // TreeMap order => ties pick smaller id
            return best;
        }

        void handlePacket(long now, Packet pkt) {
            if (now - pkt.birth > p.pktLifeUs) { out.add(new Out(2, 0, null, pkt, "expired")); return; }
            if (pkt.ttl <= 0) { out.add(new Out(2, 0, null, pkt, "ttl")); return; }
            Integer g = pkt.dst >= 0 ? (Integer) pkt.dst : bestGateway();
            Integer nh = g != null ? nexthop.get(g) : null;
            if (nh == null) {
                if (storeBytes + pkt.size <= p.storeCapBytes) { store.add(pkt); storeBytes += pkt.size; request(now + p.retryUs); }
                else out.add(new Out(2, 0, null, pkt, "store_full"));
                return;
            }
            pkt.ttl -= 1;
            out.add(new Out(1, nh, null, pkt, null));
        }

        void flush(long now) {
            ArrayList<Packet> held = store;
            store = new ArrayList<>(); storeBytes = 0;
            for (Packet pk : held) handlePacket(now, pk);
        }
    }

    // ------------------------------------------------------------------ simulator
    static final class Link { long delay, cap, busy, backlog, epoch; boolean up; }

    static final class Ev {
        final long t, seq; final String kind; final Object[] a;
        Ev(long t, long seq, String kind, Object... a) { this.t = t; this.seq = seq; this.kind = kind; this.a = a; }
    }

    final Scenario sc; final Params p; final int n, g;
    final PriorityQueue<Ev> heap = new PriorityQueue<>((x, y) -> x.t != y.t ? Long.compare(x.t, y.t) : Long.compare(x.seq, y.seq));
    long seq = 0, now = 0;
    final HashMap<Long, Link> links = new HashMap<>(); final ArrayList<Long> linkOrder = new ArrayList<>();
    final Agent[] agents; final HashSet<Integer> deadNodes = new HashSet<>(); final HashSet<Long> deadLinks = new HashSet<>();
    final ArrayList<TreeSet<Integer>> terminals = new ArrayList<>();
    long delivered = 0, sent = 0; final ArrayList<Long> latencies = new ArrayList<>();
    final TreeMap<String, Long> drops = new TreeMap<>();
    final HashMap<Integer, ArrayList<Long>> flowDeliveries = new HashMap<>();
    final HashMap<String, Long> conv = new HashMap<>(); final ArrayList<Object[]> failWatch = new ArrayList<>();
    HashMap<Integer, ArrayList<Integer>> gwAccess = new HashMap<>();

    static long key(int a, int b) { return ((long) a << 32) | (b & 0xffffffffL); }

    Mesh(Scenario sc) {
        this.sc = sc; this.p = sc.p; this.n = sc.n; this.g = sc.g;
        agents = new Agent[n];
        for (int i = 0; i < n; i++) terminals.add(new TreeSet<>());
        for (Snap s : sc.topo) for (long[] l : s.isl) { terminals.get((int) l[0]).add((int) l[1]); terminals.get((int) l[1]).add((int) l[0]); }
        for (int i = 0; i < n; i++) newAgent(i);
    }

    void push(long t, String kind, Object... a) { seq++; heap.add(new Ev(t, seq, kind, a)); }

    void newAgent(int i) {
        agents[i] = new Agent(i, n, terminals.get(i), p, (a, b) -> qdelay(a, b), now);
        push(agents[i].nextHello, "timer", i);
    }

    Link link(int a, int b) {
        long k = key(a, b);
        Link l = links.get(k);
        if (l == null) { l = new Link(); links.put(k, l); linkOrder.add(k); }
        return l;
    }

    long qdelay(int a, int b) { Link l = links.get(key(a, b)); return l == null ? 0 : Math.max(0, l.busy - now); }

    boolean isUp(int a, int b) {
        Link l = links.get(key(a, b));
        return l != null && l.up && !deadNodes.contains(a) && !deadNodes.contains(b) && !deadLinks.contains(key(Math.min(a, b), Math.max(a, b)));
    }

    void drop(String r) { drops.merge(r, 1L, Long::sum); }

    void drain(int a) {
        Agent ag = agents[a];
        ArrayList<Out> out = ag.out; ag.out = new ArrayList<>();
        for (Out o : out) {
            if (o.kind == 0) sendCtl(a, o.to, o.msg);
            else if (o.kind == 1) sendPkt(a, o.to, o.pkt);
            else drop(o.reason);
        }
        ArrayList<Long> ts = ag.timers; ag.timers = new ArrayList<>();
        for (long t : ts) push(Math.max(t, now), "timer", a);
    }

    void sendCtl(int a, int b, Msg m) { if (isUp(a, b)) push(now + links.get(key(a, b)).delay, "ctl", b, a, m); }

    void sendPkt(int a, int b, Packet pkt) {
        Link l = links.get(key(a, b));
        if (!isUp(a, b)) { drop("blackhole"); return; }
        if (l.backlog + pkt.size > p.queueCapBytes) { drop("queue"); return; }
        long start = Math.max(now, l.busy);
        long fin = start + (pkt.size * 1_000_000L + l.cap - 1) / l.cap;
        l.busy = fin; l.backlog += pkt.size;
        push(fin, "txdone", a, b, pkt.size);
        push(fin + l.delay, "arrive", b, a, pkt, l.epoch);
    }

    void applyTopo(Snap s) {
        TreeMap<Long, long[]> up = new TreeMap<>();
        for (long[] l : s.isl) { up.put(key((int) l[0], (int) l[1]), new long[]{l[2], l[3]}); up.put(key((int) l[1], (int) l[0]), new long[]{l[2], l[3]}); }
        for (long[] l : s.gw) { up.put(key((int) l[0], (int) l[1]), new long[]{l[2], l[3]}); up.put(key((int) l[1], (int) l[0]), new long[]{l[2], l[3]}); }
        ArrayList<long[]> lost = new ArrayList<>();
        for (long k : new ArrayList<>(linkOrder)) {
            Link l = links.get(k);
            if (!up.containsKey(k) && l.up) { l.up = false; l.epoch++; lost.add(new long[]{k >> 32, (int) (k & 0xffffffffL)}); }
        }
        for (Map.Entry<Long, long[]> e : up.entrySet()) {
            long k = e.getKey();
            Link l = link((int) (k >> 32), (int) (k & 0xffffffffL));
            l.delay = e.getValue()[0]; l.cap = e.getValue()[1];
            if (!l.up) { l.up = true; l.busy = Math.max(l.busy, now); }
        }
        gwAccess = new HashMap<>();
        for (long[] l : s.gw) gwAccess.computeIfAbsent((int) l[1], x -> new ArrayList<>()).add((int) l[0]);
        lost.sort((x, y) -> x[0] != y[0] ? Long.compare(x[0], y[0]) : Long.compare(x[1], y[1]));
        for (long[] ab : lost) {
            int a = (int) ab[0], b = (int) ab[1];
            if (a < n && !deadNodes.contains(a)) { agents[a].onLinkLost(now, b); drain(a); }
        }
    }

    Map<String, Long> run() {
        now = 0;
        for (Snap s : sc.topo) push(s.t, "topo", s);
        for (int i = 0; i < sc.flows.size(); i++) push(sc.flows.get(i).start, "gen", i, 0L);
        for (Fail f : sc.fails) { push(f.t, "fail", f); if (f.dur > 0) push(f.t + f.dur, "recover", f); }
        for (int gi = n; gi < n + g; gi++) push((gi * 1000L) % p.helloUs, "beacon", gi);
        while (!heap.isEmpty()) {
            Ev e = heap.poll();
            if (e.t > sc.end) break;
            now = e.t;
            event(e);
        }
        return metrics();
    }

    @SuppressWarnings("unchecked")
    void event(Ev e) {
        switch (e.kind) {
            case "topo": applyTopo((Snap) e.a[0]); break;
            case "timer": {
                int a = (Integer) e.a[0];
                if (deadNodes.contains(a)) return;
                agents[a].onTimer(now); drain(a); afterAgent();
                break;
            }
            case "ctl": {
                int b = (Integer) e.a[0], frm = (Integer) e.a[1];
                if (deadNodes.contains(b) || b >= n) return;
                agents[b].onCtl(now, frm, (Msg) e.a[2]); drain(b); afterAgent();
                break;
            }
            case "txdone": { Link l = links.get(key((Integer) e.a[0], (Integer) e.a[1])); if (l != null) l.backlog -= (Long) e.a[2]; break; }
            case "arrive": {
                int b = (Integer) e.a[0], frm = (Integer) e.a[1]; Packet pkt = (Packet) e.a[2]; long epoch = (Long) e.a[3];
                Link l = links.get(key(frm, b));
                if (l == null || l.epoch != epoch || !isUp(frm, b)) { drop("link_down"); return; }
                if (b >= n) { delivered++; latencies.add(now - pkt.birth); flowDeliveries.computeIfAbsent(pkt.flow, x -> new ArrayList<>()).add(now); return; }
                if (deadNodes.contains(b)) { drop("node_down"); return; }
                agents[b].handlePacket(now, pkt); drain(b);
                break;
            }
            case "gen": {
                int fi = (Integer) e.a[0]; long k = (Long) e.a[1]; Flow f = sc.flows.get(fi);
                sent++;
                if (!deadNodes.contains(f.src)) { agents[f.src].handlePacket(now, new Packet(fi * 1_000_000L + k, fi, f.dst, f.size, now, p.ttl)); drain(f.src); }
                else drop("src_down");
                if (k + 1 < f.count) push(f.start + (k + 1) * f.interval, "gen", fi, k + 1);
                break;
            }
            case "beacon": {
                int gi = (Integer) e.a[0];
                ArrayList<Integer> acc = gwAccess.get(gi);
                if (acc != null) { ArrayList<Integer> s = new ArrayList<>(acc); Collections.sort(s);
                    for (int a : s) if (isUp(gi, a)) push(now + links.get(key(gi, a)).delay, "ctl", a, gi, new Msg(now)); }
                push(now + p.helloUs, "beacon", gi);
                break;
            }
            case "fail": {
                Fail f = (Fail) e.a[0];
                if (f.node) { deadNodes.add(f.a); for (long k : linkOrder) { Link l = links.get(k); int ka = (int) (k >> 32), kb = (int) (k & 0xffffffffL); if ((ka == f.a || kb == f.a) && l.up) l.epoch++; } }
                else { deadLinks.add(key(Math.min(f.a, f.b), Math.max(f.a, f.b)));
                    for (long k : new long[]{key(f.a, f.b), key(f.b, f.a)}) { Link l = links.get(k); if (l != null) l.epoch++; } }
                failWatch.add(new Object[]{now, f});
                break;
            }
            case "recover": {
                Fail f = (Fail) e.a[0];
                if (f.node) { deadNodes.remove(f.a); newAgent(f.a);
                    for (long k : linkOrder) { int ka = (int) (k >> 32), kb = (int) (k & 0xffffffffL); if (ka == f.a || kb == f.a) links.get(k).epoch++; } }
                else deadLinks.remove(key(Math.min(f.a, f.b), Math.max(f.a, f.b)));
                break;
            }
            default: throw new IllegalStateException(e.kind);
        }
    }

    void afterAgent() {
        if (failWatch.isEmpty()) return;
        for (Object[] w : failWatch) {
            long t0 = (Long) w[0]; Fail f = (Fail) w[1];
            String k = (f.node ? "node" : "link") + ":" + f.a + ":" + (f.node ? "" : String.valueOf(f.b));
            if (conv.containsKey(k)) continue;
            int bad = 0;
            for (int i = 0; i < n; i++) {
                if (deadNodes.contains(i)) continue;
                for (int nh : agents[i].nexthop.values()) {
                    if (f.node ? nh == f.a : ((i == f.a && nh == f.b) || (i == f.b && nh == f.a))) bad++;
                }
            }
            if (bad == 0 && now > t0) conv.put(k, now - t0);
        }
    }

    Map<String, Long> metrics() {
        ArrayList<Long> lat = new ArrayList<>(latencies); Collections.sort(lat);
        TreeMap<String, Long> m = new TreeMap<>();
        long totalDrop = 0; for (long v : drops.values()) totalDrop += v;
        long sum = 0; for (long v : lat) sum += v;
        m.put("sent", sent); m.put("delivered", delivered); m.put("dropped", totalDrop);
        m.put("in_flight_or_held", sent - delivered - totalDrop);
        m.put("latency_mean_us", lat.isEmpty() ? 0 : sum / lat.size());
        m.put("latency_p50_us", lat.isEmpty() ? 0 : lat.get(Math.min((int) (0.5 * lat.size()), lat.size() - 1)));
        m.put("latency_p95_us", lat.isEmpty() ? 0 : lat.get(Math.min((int) (0.95 * lat.size()), lat.size() - 1)));
        long maxGap = Long.MIN_VALUE;                       // service gap: first generation .. deliveries .. last generation
        for (int fi = 0; fi < sc.flows.size(); fi++) {
            Flow f = sc.flows.get(fi);
            ArrayList<Long> pts = new ArrayList<>();
            pts.add(f.start); pts.add(f.start + (f.count - 1) * f.interval);
            ArrayList<Long> ts = flowDeliveries.get(fi);
            if (ts != null) pts.addAll(ts);
            Collections.sort(pts);
            for (int i = 1; i < pts.size(); i++) maxGap = Math.max(maxGap, pts.get(i) - pts.get(i - 1));
        }
        if (sc.flows.isEmpty()) maxGap = 0;
        m.put("max_delivery_gap_us", maxGap);
        long cv = -1; for (long v : conv.values()) cv = Math.max(cv, v);
        m.put("convergence_us", cv);
        long spf = 0, lsa = 0; for (Agent a : agents) { spf += a.spfRuns; lsa += a.lsaOriginated; }
        m.put("spf_runs", spf); m.put("lsa_originated", lsa);
        for (Map.Entry<String, Long> e : drops.entrySet()) m.put("drop_" + e.getKey(), e.getValue());
        return m;
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 1) { System.err.println("usage: Mesh scenario.txt"); System.exit(1); }
        Map<String, Long> m = new Mesh(load(args[0])).run();
        for (Map.Entry<String, Long> e : m.entrySet()) System.out.println(e.getKey() + " " + e.getValue());
    }
}
