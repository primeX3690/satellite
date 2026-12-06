"""ctypes bindings for the C flight core (flight/c)."""
from __future__ import annotations
import ctypes as C
import numpy as np
from . import libopc

OPC_MAX_APPS = 16


class BudgetCfg(C.Structure):
    _fields_ = [(n, C.c_double) for n in ("battery_wh", "solar_w", "base_load_w", "cpu_ms_per_s", "soc_reserve",
                                           "thermal_cap_j_per_k", "thermal_rad_w_per_k", "thermal_env_nom_k",
                                           "thermal_limit_k", "charge_eff")]


class AppCfg(C.Structure):
    _fields_ = [("priority", C.c_int32), ("essential", C.c_int32), ("degradable", C.c_int32),
                ("period_s", C.c_double), ("power_w", C.c_double), ("cpu_ms", C.c_double), ("dl_bytes", C.c_uint32)]


class Packet(C.Structure):
    _fields_ = [("apid", C.c_uint16), ("seq", C.c_uint16), ("ptype", C.c_uint8),
                ("payload", C.POINTER(C.c_uint8)), ("payload_len", C.c_uint16)]


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = libopc()
        _lib.opc_crc16_ccitt.restype = C.c_uint16
        _lib.opc_crc16_ccitt.argtypes = [C.c_char_p, C.c_size_t, C.c_uint16]
        _lib.opc_ccsds_pack.restype = C.c_int
        _lib.opc_ccsds_pack.argtypes = [C.c_uint16, C.c_uint16, C.c_uint8, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
        _lib.opc_ccsds_unpack.restype = C.c_int
        _lib.opc_ccsds_unpack.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(Packet)]
        _lib.opc_budget_cfg_default.argtypes = [C.POINTER(BudgetCfg)]
        _lib.opc_run_trace.restype = C.c_int
    return _lib


def crc16(data: bytes, init: int = 0xFFFF) -> int:
    return lib().opc_crc16_ccitt(data, len(data), init)


def pack(apid: int, seq: int, payload: bytes, ptype: int = 0) -> bytes:
    out = C.create_string_buffer(len(payload) + 8)
    n = lib().opc_ccsds_pack(apid, seq, ptype, payload, len(payload), out, len(out))
    if n < 0:
        raise ValueError(f"opc_ccsds_pack status {n}")
    return out.raw[:n]


def unpack(raw: bytes):
    p = Packet()
    rc = lib().opc_ccsds_unpack(raw, len(raw), C.byref(p))
    if rc != 0:
        raise ValueError(f"opc_ccsds_unpack status {rc}")
    return p.apid, p.seq, p.ptype, bytes(C.string_at(p.payload, p.payload_len))


def run_trace(apps: list[dict], cfg: dict | None, soc0: float, sunlit, dl_avail, solar_scale, dt: float):
    """apps: dict(priority, essential, degradable, period_s, power_w, cpu_ms, dl_bytes)."""
    L = lib()
    bc = BudgetCfg()
    L.opc_budget_cfg_default(C.byref(bc))
    for k, v in (cfg or {}).items():
        setattr(bc, k, v)
    arr = (AppCfg * len(apps))(*[AppCfg(a["priority"], int(a.get("essential", 0)), int(a.get("degradable", 1)),
                                        a["period_s"], a["power_w"], a["cpu_ms"], int(a.get("dl_bytes", 0))) for a in apps])
    n = len(sunlit)
    sl = np.ascontiguousarray(sunlit, dtype=np.uint8)
    dl = np.ascontiguousarray(dl_avail, dtype=np.uint32)
    ss = np.ascontiguousarray(solar_scale, dtype=np.float64)
    soc = np.zeros(n); mode = np.zeros(n, np.uint8); temp = np.zeros(n)
    runs = np.zeros(len(apps), np.uint32); dfr = np.zeros(len(apps), np.uint32); miss = np.zeros(len(apps), np.uint32)
    P = lambda a, t: a.ctypes.data_as(C.POINTER(t))
    rc = L.opc_run_trace(arr, len(apps), C.byref(bc), C.c_double(soc0), P(sl, C.c_uint8), P(dl, C.c_uint32),
                         P(ss, C.c_double), n, C.c_double(dt), P(soc, C.c_double), P(mode, C.c_uint8),
                         P(runs, C.c_uint32), P(dfr, C.c_uint32), P(miss, C.c_uint32), P(temp, C.c_double))
    if rc != 0:
        raise RuntimeError(f"opc_run_trace rc={rc}")
    return {"soc": soc, "mode": mode, "temp": temp, "runs": runs, "deferred": dfr, "deadline_miss": miss}
