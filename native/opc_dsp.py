"""ctypes bindings for the C++ kernels (cpp/)."""
from __future__ import annotations
import ctypes as C
import numpy as np
from . import libdsp, CPP_BUILD, _EXT

_lib = None


def available() -> bool:
    return (CPP_BUILD / f"libopc_dsp{_EXT}").exists()


class Candidate(C.Structure):
    _fields_ = [("r", C.c_int32), ("c", C.c_int32), ("area", C.c_float), ("peak", C.c_float),
                ("cfar", C.c_float), ("mu", C.c_float), ("cv", C.c_float)]


def lib():
    global _lib
    if _lib is None:
        L = libdsp()
        P = np.ctypeslib.ndpointer
        L.opc_cfar_statistic.restype = C.c_int
        L.opc_cfar_statistic.argtypes = [P(np.float32, flags="C"), C.c_int, C.c_int, C.c_int, C.c_int,
                                         P(np.float32, flags="C,W"), P(np.float32, flags="C,W"), P(np.float32, flags="C,W")]
        L.opc_cfar_candidates.restype = C.c_int
        L.opc_cfar_candidates.argtypes = [P(np.float32, flags="C"), C.c_int, C.c_int, P(np.float32, flags="C"),
                                          P(np.float32, flags="C"), P(np.float32, flags="C"), C.c_float,
                                          C.c_void_p, C.c_int, C.POINTER(Candidate), C.c_int]
        L.opc_screen_coarse.restype = C.c_int64
        L.opc_screen_coarse.argtypes = [P(np.float64, flags="C"), C.c_int, P(np.float64, flags="C"), C.c_int, C.c_int,
                                        C.c_double, P(np.int32, flags="C,W"), P(np.int32, flags="C,W"),
                                        P(np.int32, flags="C,W"), P(np.float64, flags="C,W"), C.c_int64]
        L.opc_rk4_batch.restype = None
        L.opc_rk4_batch.argtypes = [P(np.float64, flags="C"), C.c_int, C.c_int, C.c_double, C.c_int, P(np.float64, flags="C,W")]
        _lib = L
    return _lib


def cfar_statistic(img: np.ndarray, guard: int = 7, bg: int = 31):
    img = np.ascontiguousarray(img, np.float32)
    h, w = img.shape
    stat = np.empty_like(img); mu = np.empty_like(img); cv = np.empty_like(img)
    rc = lib().opc_cfar_statistic(img, h, w, guard, bg, stat, mu, cv)
    if rc != 0:
        raise ValueError("opc_cfar_statistic rejected arguments (odd guard/bg with guard < bg required)")
    return stat, mu, cv


def cfar_candidates(img: np.ndarray, thr: float, land_mask=None, guard: int = 7, bg: int = 31, border: int = 12):
    img = np.ascontiguousarray(img, np.float32)
    h, w = img.shape
    stat, mu, cv = cfar_statistic(img, guard, bg)
    lm = None if land_mask is None else np.ascontiguousarray(land_mask, np.uint8)
    cap = 20000
    buf = (Candidate * cap)()
    n = lib().opc_cfar_candidates(img, h, w, stat, mu, cv, float(thr),
                                  None if lm is None else lm.ctypes.data_as(C.c_void_p), border, buf, cap)
    if n < 0:
        raise ValueError("opc_cfar_candidates rejected arguments")
    return [{"r": int(b.r), "c": int(b.c), "area": float(b.area), "peak": float(b.peak), "cfar": float(b.cfar),
             "mu": float(b.mu), "cv": float(b.cv)} for b in buf[:n]]


def screen_coarse(rs: np.ndarray, rd: np.ndarray, thr_km: float):
    """rs (S,T,3), rd (D,T,3) km -> arrays (s, d, t, dist) of all samples closer than thr_km."""
    rs = np.ascontiguousarray(rs, np.float64); rd = np.ascontiguousarray(rd, np.float64)
    S, T, _ = rs.shape; D = rd.shape[0]
    cap = 1 << 16
    while True:
        os_ = np.empty(cap, np.int32); od = np.empty(cap, np.int32); ot = np.empty(cap, np.int32); dd = np.empty(cap, np.float64)
        n = lib().opc_screen_coarse(rs, S, rd, D, T, float(thr_km), os_, od, ot, dd, cap)
        if n >= 0:
            return os_[:n].copy(), od[:n].copy(), ot[:n].copy(), dd[:n].copy()
        cap = int(-n) + 16


def rk4_batch(x0: np.ndarray, t_total: float, dt: float = 1.0, j2: bool = True):
    x0 = np.ascontiguousarray(x0, np.float64)
    K = x0.shape[0]
    n = int(np.ceil(t_total / dt))
    out = np.empty((K, n + 1, 6))
    lib().opc_rk4_batch(x0, K, n, float(dt), int(j2), out)
    return out
