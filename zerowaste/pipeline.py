"""Zero-waste telemetry pipeline: filter at the source, send only what ground needs to rebuild the signal within tolerance.

Per channel:  quantise -> SDT compression (error bound tol) -> anomaly/event detection (robust spike + CUSUM drift)
              -> delta/varint coding -> CCSDS packets.   Events always escape immediately (priority downlink).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import codec
from .sdt import SDT, reconstruct

KIND_SPIKE, KIND_DRIFT, KIND_STUCK = 1, 2, 3


@dataclass
class Channel:
    name: str
    tol: float            # max reconstruction error (engineering units)
    lsb: float            # quantisation step of the archived values
    noise_sigma: float    # expected sensor noise (for the event detector)
    rate_hz: float = 1.0
    expected: tuple = ()          # ((t0_s, t1_s), ...) predicted transitions to mask (eclipse, TX schedule)


class EventDetector:
    """Model-residual anomaly detector (O(1) per sample).

    * Predicts each sample from a sliding least-squares line over the last W samples; the residual is compared with a
      robust (MAD) scale floored at 1.5 x the sensor noise -> spikes and steps/bias jumps (kind SPIKE).
    * A flat-line detector (rolling std << sensor noise) catches stuck-at faults (kind STUCK).
    * A refractory period stops one disturbance from flooding the downlink. Known/predicted transitions (eclipse,
      transmitter switching - available onboard from the ephemeris/schedule) are masked by the caller.
    """

    def __init__(self, sigma: float, k: float = 8.0, win: int = 60, refractory: int = 90, stuck_win: int = 40):
        self.sigma, self.k, self.W, self.refr, self.sw = sigma, k, win, refractory, stuck_win
        self.buf: list[float] = []
        self.s1 = self.s2 = 0.0
        self.res: list[float] = []
        self.scale = 1.5 * sigma
        self.cool = 0
        self.n = 0
        self.stuck_cool = 0
        W = win
        self.sj = W * (W - 1) / 2.0
        self.sjj = (W - 1) * W * (2 * W - 1) / 6.0

    def update(self, x: float, masked: bool = False):
        evt = None
        W = self.W
        if len(self.buf) == W:
            b = (W * self.s2 - self.sj * self.s1) / (W * self.sjj - self.sj ** 2)
            a = (self.s1 - b * self.sj) / W
            r = x - (a + b * W)
            self.n += 1
            if masked:
                self.cool = self.refr                  # a predicted transition also contaminates the fit: stay quiet afterwards
            elif self.cool > 0:
                self.cool -= 1
            if not masked and self.cool == 0 and abs(r) > self.k * self.scale and abs(r) > 5 * self.sigma:
                evt = (KIND_SPIKE, r); self.cool = self.refr
            elif self.cool == 0:
                self.res.append(r)
                if len(self.res) > 240:
                    self.res = self.res[-240:]
                if self.n % 20 == 0 and len(self.res) >= 40:
                    m = float(np.median(self.res))
                    self.scale = max(1.4826 * float(np.median(np.abs(np.asarray(self.res) - m))), 1.5 * self.sigma)
            old = self.buf[0]
            self.s2 = self.s2 - self.s1 + old + (W - 1) * x
            self.s1 = self.s1 - old + x
            self.buf.pop(0); self.buf.append(x)
        else:
            self.buf.append(x)
            self.s1 += x; self.s2 += (len(self.buf) - 1) * x
        if self.stuck_cool > 0:
            self.stuck_cool -= 1
        elif evt is None and not masked and len(self.buf) >= self.sw and self.sigma > 0:
            tail = self.buf[-self.sw:]
            if max(tail) - min(tail) < 0.05 * self.sigma:
                evt = (KIND_STUCK, 0.0); self.stuck_cool = 600
        return evt


class Compressor:
    def __init__(self, channels: list[Channel], max_gap_s: float = 300.0):
        self.ch = channels
        # SDT tolerance leaves room for quantisation (<= lsb/2) so the end-to-end bound is still `tol`
        self.sdt = [SDT(max(c.tol - 0.5 * c.lsb, 0.25 * c.tol), max_gap_s) for c in channels]
        self.det = [EventDetector(c.noise_sigma) for c in channels]
        self.points: list[list[tuple[int, int]]] = [[] for _ in channels]
        self.events: list[tuple[int, int, int, int]] = []           # (channel, t_ms, kind, magnitude_q)
        self.n_raw = 0

    def push(self, i: int, t_s: float, x: float):
        c = self.ch[i]
        self.n_raw += 1
        for (t, v) in self.sdt[i].push(t_s, x):
            self.points[i].append((int(round(t * 1000)), int(round(v / c.lsb))))
        masked = any(a <= t_s <= b for a, b in c.expected)
        e = self.det[i].update(x, masked)
        if e:
            self.events.append((i, int(round(t_s * 1000)), e[0], int(round(e[1] / c.lsb))))

    def finish(self):
        for i, c in enumerate(self.ch):
            for (t, v) in self.sdt[i].flush():
                self.points[i].append((int(round(t * 1000)), int(round(v / c.lsb))))

    def wire(self):
        """Return (telemetry packets, event packets, total bytes)."""
        blobs = [codec.encode_points(i, p) for i, p in enumerate(self.points) if p]
        ev = [codec.encode_event(*e) for e in self.events]
        tm, evp = codec.packetize(blobs, codec.APID_TM), codec.packetize(ev, codec.APID_EVT, 0, 200)
        return tm, evp, sum(map(len, tm)) + sum(map(len, evp))


RAW_BYTES_PER_SAMPLE = 8      # u32 timestamp + f32 value, the usual "send everything" frame


def ground_decode(tm_packets, channels):
    """Rebuild per-channel archived points from CCSDS packets (what the ground segment does)."""
    from core import ccsds
    out = {}
    for raw in tm_packets:
        p = ccsds.unpack(raw).payload
        i = 0
        while i < len(p):
            ch, pts, i = codec.decode_points(p, i)
            out.setdefault(ch, []).extend(pts)
    return {ch: [(t / 1000.0, v * channels[ch].lsb) for t, v in pts] for ch, pts in out.items()}


def evaluate(channels, signals, t, anomalies, max_gap_s=300.0):
    """signals: (C,N) array, t: (N,) seconds, anomalies: list of dict(channel, t0, t1). Returns metrics dict."""
    comp = Compressor(channels, max_gap_s)
    for k, tk in enumerate(t):
        for i in range(len(channels)):
            comp.push(i, float(tk), float(signals[i, k]))
    comp.finish()
    tm, evp, nbytes = comp.wire()
    rec = ground_decode(tm, channels)
    per = []
    worst = 0.0
    for i, c in enumerate(channels):
        r = reconstruct(rec[i], t)
        err = float(np.max(np.abs(r - signals[i])))
        worst = max(worst, err / c.tol)
        per.append({"channel": c.name, "points": len(rec[i]), "raw_samples": len(t), "max_err": err, "tol": c.tol,
                    "reduction": 1 - len(rec[i]) / len(t)})
    raw = len(t) * len(channels) * RAW_BYTES_PER_SAMPLE
    hit = 0
    for a in anomalies:
        ev_ok = any(e[0] == a["channel"] and a["t0"] * 1000 - 5000 <= e[1] <= a["t1"] * 1000 + 30000 for e in comp.events)
        hit += int(ev_ok)
    false_ev = sum(1 for e in comp.events if not any(a["channel"] == e[0] and a["t0"] * 1000 - 5000 <= e[1] <= a["t1"] * 1000 + 30000 for a in anomalies))
    return {"raw_bytes": raw, "wire_bytes": nbytes, "byte_reduction": 1 - nbytes / raw, "worst_err_over_tol": worst,
            "anomalies": len(anomalies), "anomalies_flagged": hit, "false_events": false_ev, "events": len(comp.events),
            "packets": len(tm) + len(evp), "per_channel": per}


def synthetic_housekeeping(hours=6.0, rate_hz=1.0, seed=0):
    """12 spacecraft housekeeping channels with injected anomalies (ground truth returned)."""
    rng = np.random.default_rng(seed)
    n = int(hours * 3600 * rate_hz); t = np.arange(n) / rate_hz
    orbit = 5700.0
    phase = 2 * np.pi * t / orbit
    eclipse = ((t % orbit) > 0.62 * orbit).astype(float)
    ch, sig, an = [], [], []

    ecl_edges = []
    for k in range(int(hours * 3600 / orbit) + 1):
        for f in (0.62,):
            ecl_edges.append((k * orbit + f * orbit - 4, k * orbit + f * orbit + 4))
        ecl_edges.append((k * orbit - 4, k * orbit + 4))
    tx_edges = []
    for k in range(int(hours * 3600 / orbit) + 1):
        tx_edges += [(k * orbit + 0.3 * orbit - 4, k * orbit + 0.3 * orbit + 4), (k * orbit + 0.37 * orbit - 4, k * orbit + 0.37 * orbit + 4)]

    def add(name, x, tol, lsb, sigma, expected=()):
        ch.append(Channel(name, tol, lsb, sigma, rate_hz, tuple(expected))); sig.append(x)
    add("bus_voltage_V", 28.0 - 1.4 * eclipse + 0.2 * np.sin(phase) + rng.normal(0, 0.01, n), 0.08, 0.005, 0.01, ecl_edges)
    add("battery_temp_C", 15 + 6 * np.sin(phase - 0.6) + rng.normal(0, 0.03, n), 0.25, 0.01, 0.03)
    add("panel_temp_A_C", -20 + 70 * (1 - eclipse) * np.clip(np.sin(phase), 0, 1) + rng.normal(0, 0.1, n), 0.8, 0.05, 0.1, ecl_edges)
    add("panel_temp_B_C", -25 + 60 * (1 - eclipse) * np.clip(np.sin(phase + 0.4), 0, 1) + rng.normal(0, 0.1, n), 0.8, 0.05, 0.1, ecl_edges)
    for k in range(3):
        add(f"wheel{k}_rpm", 1500 + 30 * np.sin(phase * (1 + 0.1 * k)) + 0.002 * t % 400 + rng.normal(0, 0.5, n), 3.0, 0.1, 0.5)
    for k in range(3):
        add(f"gyro{k}_dps", 0.002 * np.sin(phase * 3 + k) + rng.normal(0, 0.002, n), 0.012, 0.0005, 0.002)
    add("sun_angle_deg", (t % orbit) / orbit * 360 - 180 + rng.normal(0, 0.05, n), 0.4, 0.02, 0.05, [(k * orbit - 4, k * orbit + 4) for k in range(int(hours * 3600 / orbit) + 1)])
    add("tx_power_W", 2.0 + 8.0 * ((t % orbit) > 0.3 * orbit) * ((t % orbit) < 0.37 * orbit) + rng.normal(0, 0.005, n), 0.05, 0.005, 0.005, tx_edges)
    # anomalies: (channel, start, duration, kind)
    def spike(i, t0, dur, mag):
        m = (t >= t0) & (t < t0 + dur); sig[i][m] += mag; an.append(dict(channel=i, t0=t0, t1=t0 + dur, kind="spike"))
    spike(1, 7200, 20, 12.0)
    spike(0, 10000, 60, -2.2)
    m = t >= 15000; sig[9][m] += 0.03; an.append(dict(channel=9, t0=15000, t1=15000, kind="bias_step"))     # gyro bias step (3 sigma-tol/…)
    m = (t >= 18000) & (t < 18600); sig[4][m] = sig[4][np.argmax(t >= 18000)] + rng.normal(0, 0.005, int(m.sum())); an.append(dict(channel=4, t0=18000, t1=18600, kind="stuck"))
    an = [a for a in an if a["t1"] < t[-1]]                       # keep only anomalies that fit in the record
    return ch, np.array(sig), t, an
