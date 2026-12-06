"""Compact telemetry wire format: zig-zag varints, delta-coded points, CCSDS packaging (APID 0x301 / 0x302).

Point stream for one channel:  channel:varint | n:varint | t0_ms:varint | v0:zigzag | (dt_ms:varint, dv:zigzag)*
Values are quantised to the channel LSB (integer counts). Event record (APID 0x302):
channel:varint | t_ms:varint | kind:u8 | magnitude_q:zigzag
"""
from __future__ import annotations
from core import ccsds

APID_TM, APID_EVT = 0x301, 0x302


def zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63) if n >= -(1 << 63) else (_ for _ in ()).throw(ValueError("range"))


def unzigzag(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def put_varint(buf: bytearray, u: int):
    if u < 0:
        raise ValueError("varint must be unsigned")
    while u >= 0x80:
        buf.append((u & 0x7F) | 0x80)
        u >>= 7
    buf.append(u)


def get_varint(data: bytes, i: int):
    u = shift = 0
    while True:
        if i >= len(data) or shift > 63:
            raise ValueError("truncated or oversized varint")
        b = data[i]; i += 1
        u |= (b & 0x7F) << shift
        if not b & 0x80:
            return u, i
        shift += 7


def encode_points(channel: int, pts_q: list[tuple[int, int]]) -> bytes:
    """pts_q: [(t_ms, value_counts)] strictly increasing t."""
    buf = bytearray()
    put_varint(buf, channel); put_varint(buf, len(pts_q))
    pt, pv = 0, 0
    for k, (t, v) in enumerate(pts_q):
        put_varint(buf, t - pt if k else t)
        put_varint(buf, zigzag(v - pv if k else v))
        pt, pv = t, v
    return bytes(buf)


def decode_points(data: bytes, i: int = 0):
    ch, i = get_varint(data, i); n, i = get_varint(data, i)
    pts, t, v = [], 0, 0
    for k in range(n):
        dt, i = get_varint(data, i); dv, i = get_varint(data, i)
        t = dt if k == 0 else t + dt
        v = unzigzag(dv) if k == 0 else v + unzigzag(dv)
        pts.append((t, v))
    return ch, pts, i


def encode_event(channel: int, t_ms: int, kind: int, magnitude_q: int) -> bytes:
    buf = bytearray(); put_varint(buf, channel); put_varint(buf, t_ms); buf.append(kind); put_varint(buf, zigzag(magnitude_q))
    return bytes(buf)


def decode_event(data: bytes):
    ch, i = get_varint(data, 0); t, i = get_varint(data, i); kind = data[i]; i += 1; m, i = get_varint(data, i)
    return ch, t, kind, unzigzag(m)


def packetize(blobs: list[bytes], apid: int, seq0: int = 0, max_payload: int = 1000) -> list[bytes]:
    """Concatenate blobs into CCSDS packets without splitting a blob (a blob larger than max_payload gets its own packet)."""
    pkts, cur, seq = [], bytearray(), seq0
    for b in blobs:
        if cur and len(cur) + len(b) > max_payload:
            pkts.append(ccsds.pack(apid, seq & 0x3FFF, bytes(cur))); seq += 1; cur = bytearray()
        cur += b
    if cur:
        pkts.append(ccsds.pack(apid, seq & 0x3FFF, bytes(cur)))
    return pkts
