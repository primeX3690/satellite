"""CCSDS Space Packet Protocol (133.0-B) encode/decode with CRC-16/CCITT trailer."""
from __future__ import annotations
import struct
from dataclasses import dataclass

TM, TC = 0, 1


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass
class SpacePacket:
    apid: int
    seq: int
    payload: bytes
    ptype: int = TM
    sec_hdr: bool = False


def pack(apid: int, seq: int, payload: bytes, ptype: int = TM, with_crc: bool = True) -> bytes:
    if not 0 <= apid < 2048:
        raise ValueError("APID out of range")
    body = payload + (b"\x00\x00" if with_crc else b"")
    w1 = (0 << 13) | ((ptype & 1) << 12) | (0 << 11) | (apid & 0x7FF)
    w2 = (3 << 14) | (seq & 0x3FFF)                 # unsegmented
    hdr = struct.pack(">HHH", w1, w2, len(body) - 1)
    pkt = hdr + payload
    if with_crc:
        pkt += struct.pack(">H", crc16_ccitt(pkt))
    return pkt


def unpack(raw: bytes, with_crc: bool = True) -> SpacePacket:
    if len(raw) < 7:
        raise ValueError("packet too short")
    w1, w2, ln = struct.unpack(">HHH", raw[:6])
    if len(raw) != 6 + ln + 1:
        raise ValueError("length field mismatch")
    if w1 >> 13 != 0:
        raise ValueError("bad version")
    body = raw[6:]
    if with_crc:
        if crc16_ccitt(raw[:-2]) != struct.unpack(">H", raw[-2:])[0]:
            raise ValueError("CRC mismatch")
        body = raw[6:-2]
    return SpacePacket(apid=w1 & 0x7FF, seq=w2 & 0x3FFF, payload=body, ptype=(w1 >> 12) & 1)
