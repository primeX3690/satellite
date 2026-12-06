"""Chip extraction, compression and CCSDS packetisation of detections."""
from __future__ import annotations
import struct
import zlib
import numpy as np
from core import ccsds

APID_SAR = 0x201
CHIP_OUT = 48            # downlinked chip size (pixels)


def extract_chip(dn: np.ndarray, r: int, c: int, size: int = CHIP_OUT) -> np.ndarray:
    h = size // 2
    ch = dn[max(r - h, 0):r + h, max(c - h, 0):c + h].astype(np.float32)
    if ch.shape != (size, size):
        ch = np.pad(ch, ((0, size - ch.shape[0]), (0, size - ch.shape[1])), mode="edge")
    db = 20 * np.log10(np.maximum(ch, 1.0) / 3000.0)                 # amplitude dB
    return np.clip((db + 40.0) * (255.0 / 70.0), 0, 255).astype(np.uint8)


def encode_chip(chip: np.ndarray) -> bytes:
    return zlib.compress(chip.tobytes(), 6)


def packetize(det, chip_bytes: bytes, scene_id: int, seq: int) -> list[bytes]:
    meta = struct.pack(">HHHHBf", scene_id & 0xFFFF, det["r"], det["c"], len(chip_bytes), min(int(det["p"] * 255), 255),
                       float(det.get("area", 0.0)))
    body = meta + chip_bytes
    return [ccsds.pack(APID_SAR, seq, body)]


def decode_packet(raw: bytes):
    sp = ccsds.unpack(raw)
    scene, r, c, n, p, area = struct.unpack(">HHHHBf", sp.payload[:13])
    chip = np.frombuffer(zlib.decompress(sp.payload[13:13 + n]), np.uint8).reshape(CHIP_OUT, CHIP_OUT)
    return {"scene": scene, "r": r, "c": c, "p": p / 255.0, "chip": chip}


def thumbnail(dn: np.ndarray, factor: int = 16) -> bytes:
    """Context quick-look of the whole scene (block-mean, 8-bit, zlib)."""
    h, w = (dn.shape[0] // factor) * factor, (dn.shape[1] // factor) * factor
    m = dn[:h, :w].astype(np.float32).reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    db = 20 * np.log10(np.maximum(m, 1.0) / 3000.0)
    return zlib.compress(np.clip((db + 40.0) * (255.0 / 70.0), 0, 255).astype(np.uint8).tobytes(), 6)
