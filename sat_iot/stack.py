"""Lightweight NB-IoT-over-LEO protocol stack (reference implementation; Rust port in rust/src/nbstack.rs).

Layers
  application : compact sensor TLV (varint / zig-zag, scaled integers)           ~10-16 B per reading
  frame       : 1 B type/flags + 2 B short device id + 1 B seq [+1 B fragment]   8-9 B overhead incl. 4 B auth tag
  reliability : fragmentation to the link MTU, selective-ACK bitmaps, bounded retransmission
  security    : truncated HMAC-SHA256 (4 B) over header|payload|frame-counter; counter window rejects replays
                (integrity/authentication only - add AEAD such as ChaCha20-Poly1305 for confidentiality in production)
"""
from __future__ import annotations
import hashlib
import hmac
from dataclasses import dataclass, field

VER = 1
T_DATA, T_ACK, T_BEACON, T_JOIN = 0, 1, 2, 3
F_FRAG, F_ACKREQ, F_ALERT = 1, 2, 4
TAG_LEN = 4
MTU_PAYLOAD = 40


class FrameError(ValueError):
    pass


@dataclass
class Frame:
    ftype: int
    dev: int
    seq: int
    payload: bytes = b""
    flags: int = 0
    frag_idx: int = 0
    frag_total: int = 1


def _header(f: Frame) -> bytes:
    if not (0 <= f.dev < 65536 and 0 <= f.seq < 256 and 0 <= f.ftype < 4 and 0 <= f.flags < 16):
        raise FrameError("field out of range")
    fl = f.flags | (F_FRAG if f.frag_total > 1 else 0)
    h = bytes([(VER << 6) | (f.ftype << 4) | fl]) + f.dev.to_bytes(2, "big") + bytes([f.seq])
    if fl & F_FRAG:
        if not (0 <= f.frag_idx < f.frag_total <= 16):
            raise FrameError("fragment index out of range")
        h += bytes([(f.frag_idx << 4) | (f.frag_total - 1)])
    return h


def _tag(key: bytes, body: bytes, counter: int) -> bytes:
    return hmac.new(key, body + counter.to_bytes(4, "big"), hashlib.sha256).digest()[:TAG_LEN]


def encode(f: Frame, key: bytes, counter: int) -> bytes:
    if len(f.payload) > MTU_PAYLOAD:
        raise FrameError("payload exceeds MTU; fragment first")
    body = _header(f) + f.payload
    return body + _tag(key, body, counter)


def decode(raw: bytes, key: bytes, last_counter: int, window: int = 16):
    """Returns (Frame, counter). Counter is not on the wire: the receiver finds it inside (last, last+window]."""
    if len(raw) < 4 + TAG_LEN:
        raise FrameError("short frame")
    b0 = raw[0]
    if (b0 >> 6) != VER:
        raise FrameError("bad version")
    fl = b0 & 0x0F
    hl = 5 if fl & F_FRAG else 4
    if len(raw) < hl + TAG_LEN:
        raise FrameError("short frame")
    body, tag = raw[:-TAG_LEN], raw[-TAG_LEN:]
    for c in range(last_counter + 1, last_counter + 1 + window):
        if hmac.compare_digest(_tag(key, body, c), tag):
            fidx, ftot = (raw[4] >> 4, (raw[4] & 0x0F) + 1) if fl & F_FRAG else (0, 1)
            return Frame((b0 >> 4) & 3, int.from_bytes(raw[1:3], "big"), raw[3], body[hl:], fl & ~F_FRAG, fidx, ftot), c
    raise FrameError("authentication failed or replayed/out-of-window counter")


def fragment(payload: bytes, dev: int, seq: int, flags: int = 0, mtu: int = MTU_PAYLOAD) -> list[Frame]:
    n = max(1, -(-len(payload) // mtu))
    if n > 16:
        raise FrameError("message too large (max 16 fragments)")
    return [Frame(T_DATA, dev, seq, payload[i * mtu:(i + 1) * mtu], flags | F_ACKREQ, i, n) for i in range(n)]


# ------------------------------------------------------------------------------- application layer
S_SHIP, S_SOIL, S_TRUCK, S_ALERT = 1, 2, 3, 4


def _zz(n): return (n << 1) ^ (n >> 63)
def _uz(u): return (u >> 1) ^ -(u & 1)


def _put(buf, u):
    while u >= 0x80:
        buf.append((u & 0x7F) | 0x80); u >>= 7
    buf.append(u)


def _get(b, i):
    u = s = 0
    while True:
        if i >= len(b) or s > 63:
            raise FrameError("bad varint")
        x = b[i]; i += 1; u |= (x & 0x7F) << s
        if not x & 0x80:
            return u, i
        s += 7


def encode_reading(kind: int, **v) -> bytes:
    """Scaled-integer TLV: positions 1e-5 deg, speeds 0.1 unit, temperatures 0.1 C, moisture 0.1 %."""
    b = bytearray([kind])
    q = lambda x, s: int(round(x * s))
    if kind == S_SHIP:
        for x in (q(v["lat"], 1e5), q(v["lon"], 1e5), q(v["sog_kn"], 10), q(v["cog_deg"], 1)): _put(b, _zz(x))
    elif kind == S_SOIL:
        for x in (q(v["moisture_pct"], 10), q(v["temp_c"], 10), q(v["ph"], 100)): _put(b, _zz(x))
    elif kind == S_TRUCK:
        for x in (q(v["lat"], 1e5), q(v["lon"], 1e5), q(v["speed_kmh"], 10), q(v["fuel_pct"], 1), int(v["door_open"])): _put(b, _zz(x))
    elif kind == S_ALERT:
        _put(b, _zz(int(v["code"])))
    else:
        raise FrameError("unknown sensor kind")
    return bytes(b)


def decode_reading(b: bytes) -> dict:
    kind, i = b[0], 1
    vals = []
    nfields = {S_SHIP: 4, S_SOIL: 3, S_TRUCK: 5, S_ALERT: 1}[kind]
    for _ in range(nfields):
        u, i = _get(b, i); vals.append(_uz(u))
    if kind == S_SHIP:
        return dict(kind=kind, lat=vals[0] / 1e5, lon=vals[1] / 1e5, sog_kn=vals[2] / 10, cog_deg=vals[3])
    if kind == S_SOIL:
        return dict(kind=kind, moisture_pct=vals[0] / 10, temp_c=vals[1] / 10, ph=vals[2] / 100)
    if kind == S_TRUCK:
        return dict(kind=kind, lat=vals[0] / 1e5, lon=vals[1] / 1e5, speed_kmh=vals[2] / 10, fuel_pct=vals[3], door_open=bool(vals[4]))
    return dict(kind=kind, code=vals[0])


# ------------------------------------------------------------------------------- reliability endpoints
@dataclass
class Sender:
    dev: int
    key: bytes
    counter: int = 0
    seq: int = 0
    max_rounds: int = 6
    _out: dict = field(default_factory=dict)          # seq -> (frames, acked set)

    def send(self, payload: bytes, alert=False) -> int:
        seq = self.seq; self.seq = (self.seq + 1) & 0xFF
        self._out[seq] = (fragment(payload, self.dev, seq, F_ALERT if alert else 0), set(), 0)
        return seq

    def frames_to_send(self, seq: int):
        """Frames not yet acknowledged (selective retransmission). Counter increments per transmitted frame."""
        frames, acked, rounds = self._out[seq]
        if rounds >= self.max_rounds:
            return []
        self._out[seq] = (frames, acked, rounds + 1)
        out = []
        for f in frames:
            if f.frag_idx not in acked:
                self.counter += 1
                out.append(encode(f, self.key, self.counter))
        return out

    def on_ack(self, seq: int, bitmap: int):
        frames, acked, rounds = self._out.get(seq, (None, None, 0))
        if frames is None:
            return
        for i in range(len(frames)):
            if bitmap >> i & 1:
                acked.add(i)

    def done(self, seq: int) -> bool:
        frames, acked, _ = self._out[seq]
        return len(acked) == len(frames)


@dataclass
class Receiver:
    key: bytes
    last_counter: int = 0
    window: int = 16
    _asm: dict = field(default_factory=dict)          # (dev, seq) -> {idx: payload}
    delivered: set = field(default_factory=set)
    rejected: int = 0

    def on_frame(self, raw: bytes):
        """Returns (ack_bitmap, seq, complete_payload|None). Authentication failures/replays are dropped silently."""
        try:
            f, c = decode(raw, self.key, self.last_counter, self.window)
        except FrameError:
            self.rejected += 1
            return None
        self.last_counter = max(self.last_counter, c)
        key = (f.dev, f.seq)
        if key in self.delivered:
            return (1 << f.frag_total) - 1, f.seq, None                    # duplicate of a completed message: just re-ACK
        parts = self._asm.setdefault(key, {})
        parts[f.frag_idx] = f.payload
        bitmap = sum(1 << i for i in parts)
        if len(parts) == f.frag_total:
            self.delivered.add(key); del self._asm[key]
            return bitmap, f.seq, b"".join(parts[i] for i in range(f.frag_total))
        return bitmap, f.seq, None


def overhead_comparison(reading: bytes) -> dict:
    """Bytes on air for one reading: this stack vs a conventional IPv6/UDP/CoAP stack and JSON."""
    ours = len(reading) + 4 + TAG_LEN
    coap = 40 + 8 + 4 + len(reading) + 6          # IPv6 + UDP + CoAP header + token/options approx.
    return {"payload": len(reading), "this_stack": ours, "ipv6_udp_coap": coap, "saving_vs_coap": 1 - ours / coap}
