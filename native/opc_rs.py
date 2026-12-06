"""ctypes bindings for the Rust crate (rust/): CCSDS codec and DTN bundle store."""
from __future__ import annotations
import ctypes as C
import numpy as np
from . import librust

_lib = None


def lib():
    global _lib
    if _lib is None:
        L = librust()
        L.opc_rs_crc16.restype = C.c_uint16
        L.opc_rs_crc16.argtypes = [C.c_char_p, C.c_size_t, C.c_uint16]
        L.opc_rs_pack.restype = C.c_int64
        L.opc_rs_pack.argtypes = [C.c_uint16, C.c_uint16, C.c_uint8, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
        L.opc_rs_unpack.restype = C.c_int32
        L.opc_rs_unpack.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(C.c_uint16), C.POINTER(C.c_uint16),
                                    C.POINTER(C.c_uint8), C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
        L.opc_store_new.restype = C.c_void_p
        L.opc_store_new.argtypes = [C.c_uint64, C.c_uint64]
        L.opc_store_free.argtypes = [C.c_void_p]
        L.opc_store_add.restype = C.c_int32
        L.opc_store_add.argtypes = [C.c_void_p, C.c_uint8, C.c_double, C.c_uint32, C.c_uint32, C.c_uint32, C.c_double]
        L.opc_store_purge.restype = C.c_uint64
        L.opc_store_purge.argtypes = [C.c_void_p, C.c_double]
        L.opc_store_pop.restype = C.c_size_t
        L.opc_store_pop.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.c_size_t]
        L.opc_store_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        L.opc_store_lose_all.restype = C.c_uint64
        L.opc_store_lose_all.argtypes = [C.c_void_p]
        _lib = L
    return _lib


def crc16(data: bytes, init: int = 0xFFFF) -> int:
    return lib().opc_rs_crc16(data, len(data), init)


def pack(apid: int, seq: int, payload: bytes, ptype: int = 0) -> bytes:
    out = C.create_string_buffer(len(payload) + 8)
    n = lib().opc_rs_pack(apid, seq, ptype, payload, len(payload), out, len(out))
    if n < 0:
        raise ValueError(f"rust pack status {n}")
    return out.raw[:n]


def unpack(raw: bytes):
    apid, seq, pt, ln = C.c_uint16(), C.c_uint16(), C.c_uint8(), C.c_size_t()
    out = C.create_string_buffer(len(raw) + 1)
    rc = lib().opc_rs_unpack(raw, len(raw), C.byref(apid), C.byref(seq), C.byref(pt), out, len(out), C.byref(ln))
    if rc != 0:
        raise ValueError(f"rust unpack status {rc}")
    return apid.value, seq.value, pt.value, out.raw[:ln.value]


class RustStore:
    def __init__(self, capacity_bytes: int, seen_capacity: int = 200_000):
        self._h = lib().opc_store_new(capacity_bytes, seen_capacity)

    def __del__(self):
        if getattr(self, "_h", None):
            lib().opc_store_free(self._h)
            self._h = None

    def add(self, prio, t_gen, dev, mid, size, ttl_s) -> int:
        return lib().opc_store_add(self._h, prio, t_gen, dev, mid, size, ttl_s)

    def purge(self, t) -> int:
        return lib().opc_store_purge(self._h, t)

    def pop_up_to(self, nbytes: int, cap: int = 100_000):
        d = (C.c_uint32 * cap)(); m = (C.c_uint32 * cap)()
        n = lib().opc_store_pop(self._h, nbytes, d, m, cap)
        return [(d[i], m[i]) for i in range(n)]

    def stats(self) -> dict:
        a = (C.c_uint64 * 5)()
        lib().opc_store_stats(self._h, a)
        return dict(zip(("len", "used", "dropped_overflow", "dropped_ttl", "duplicates"), list(a)))

    def lose_all(self) -> int:
        return lib().opc_store_lose_all(self._h)


# ------------------------------------------------------------------------------- HMAC, NB-IoT frames, varints
def _lib2():
    L = lib()
    if not getattr(L, "_nb_ready", False):
        L.opc_rs_hmac_sha256.restype = C.c_int32
        L.opc_rs_hmac_sha256.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t, C.c_char_p]
        L.opc_nb_encode.restype = C.c_int64
        L.opc_nb_encode.argtypes = [C.c_uint8, C.c_uint16, C.c_uint8, C.c_uint8, C.c_uint8, C.c_uint8, C.c_char_p, C.c_size_t,
                                    C.c_char_p, C.c_size_t, C.c_uint32, C.c_char_p, C.c_size_t]
        L.opc_nb_decode.restype = C.c_int32
        L.opc_nb_decode.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t, C.c_uint32, C.c_uint32, C.POINTER(C.c_uint16),
                                    C.c_char_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t), C.POINTER(C.c_uint32)]
        L.opc_varint_encode.restype = C.c_int32
        L.opc_varint_encode.argtypes = [C.c_uint64, C.c_char_p, C.c_size_t]
        L.opc_varint_decode.restype = C.c_int32
        L.opc_varint_decode.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(C.c_uint64)]
        L.opc_zigzag.restype = C.c_uint64
        L.opc_zigzag.argtypes = [C.c_int64]
        L._nb_ready = True
    return L


def hmac_sha256(key: bytes, msg: bytes) -> bytes:
    out = C.create_string_buffer(32)
    if _lib2().opc_rs_hmac_sha256(key, len(key), msg, len(msg), out) != 0:
        raise ValueError("null argument")
    return out.raw


def nb_encode(ftype, dev, seq, payload, key, counter, flags=0, frag_idx=0, frag_total=1) -> bytes:
    out = C.create_string_buffer(len(payload) + 16)
    n = _lib2().opc_nb_encode(ftype, dev, seq, flags, frag_idx, frag_total, payload, len(payload), key, len(key), counter, out, len(out))
    if n < 0:
        raise ValueError(f"nb_encode status {n}")
    return out.raw[:n]


def nb_decode(raw: bytes, key: bytes, last_counter: int, window: int = 16):
    dev, plen, cnt = C.c_uint16(), C.c_size_t(), C.c_uint32()
    fields = C.create_string_buffer(5); payload = C.create_string_buffer(len(raw) + 1)
    rc = _lib2().opc_nb_decode(raw, len(raw), key, len(key), last_counter, window, C.byref(dev), fields, payload, len(payload), C.byref(plen), C.byref(cnt))
    if rc != 0:
        raise ValueError(f"nb_decode status {rc}")
    ftype, flags, seq, fidx, ftot = fields.raw
    return dict(ftype=ftype, dev=dev.value, seq=seq, flags=flags, frag_idx=fidx, frag_total=ftot, payload=payload.raw[:plen.value], counter=cnt.value)


def varint_encode(u: int) -> bytes:
    out = C.create_string_buffer(16)
    n = _lib2().opc_varint_encode(u, out, 16)
    if n < 0:
        raise ValueError("varint")
    return out.raw[:n]


def varint_decode(b: bytes):
    v = C.c_uint64()
    n = _lib2().opc_varint_decode(b, len(b), C.byref(v))
    if n < 0:
        raise ValueError("bad varint")
    return v.value, n


def zigzag(n: int) -> int:
    return _lib2().opc_zigzag(n)
