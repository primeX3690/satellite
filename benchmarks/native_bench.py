"""Native-vs-Python performance and equivalence measurements (C flight core, C++ kernels, Rust store).

usage: python -m benchmarks.native_bench     (requires `python -m native.build` first)
"""
from __future__ import annotations
import json
import subprocess
import time
import numpy as np
import native


def _best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


def bench_scheduler(n=40000):
    from native import xval
    rng = np.random.default_rng(0)
    apps = [dict(priority=9, essential=1, degradable=0, period_s=30.0, power_w=2.0, cpu_ms=150.0),
            dict(priority=7, essential=0, degradable=1, period_s=60.0, power_w=14.0, cpu_ms=9000.0, dl_bytes=400_000),
            dict(priority=6, essential=0, degradable=1, period_s=30.0, power_w=18.0, cpu_ms=12000.0),
            dict(priority=3, essential=0, degradable=1, period_s=90.0, power_w=9.0, cpu_ms=20000.0)]
    sun = ((np.arange(n) % 190) < 135).astype(np.uint8); dl = np.where(rng.random(n) < 0.15, 2_000_000, 0).astype(np.uint32)
    ss = np.ones(n); cfg = {"solar_w": 30.0, "battery_wh": 45.0}
    from native import opc_c
    tc = _best(lambda: opc_c.run_trace(apps, cfg, 0.9, sun, dl, ss, 30.0))
    tp = _best(lambda: xval.python_trace(apps, cfg, 0.9, sun, dl, ss, 30.0), reps=1)
    py, c, err = xval.compare(apps, cfg, 0.9, sun, dl, ss, 30.0)
    return {"ticks": n, "python_ticks_per_s": n / tp, "c_ticks_per_s": n / tc, "speedup": tp / tc,
            "max_soc_error": err["max_soc_err"], "mode_mismatches": err["mode_mismatches"], "stats_equal": err["stats_equal"]}


def bench_codec(m=20000):
    from native import opc_c, opc_rs
    from core import ccsds
    payload = bytes(range(64))
    py = _best(lambda: [ccsds.unpack(ccsds.pack(0x101, i & 0x3FFF, payload)) for i in range(m)], reps=1)
    c = _best(lambda: [opc_c.unpack(opc_c.pack(0x101, i & 0x3FFF, payload)) for i in range(m)], reps=1)
    rs = _best(lambda: [opc_rs.unpack(opc_rs.pack(0x101, i & 0x3FFF, payload)) for i in range(m)], reps=1)
    return {"roundtrips": m, "python_s": py, "c_via_ctypes_s": c, "rust_via_ctypes_s": rs,
            "note": "ctypes call overhead dominates the native numbers here; see rust_native below for the codec without FFI"}


def bench_rust_native(n=200_000):
    from sat_iot.protocol import Bundle, BundleStore
    from core import ccsds
    r = subprocess.run(["cargo", "run", "--release", "--offline", "-q", "--example", "bench_store", "--", str(n)],
                       cwd=native.RUST_DIR, capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)

    def py_store():
        s = BundleStore(400_000, 200_000)
        for i in range(n):
            s.add(Bundle(i % 3, i * 0.1, i % 1000, i, 40, 1e9))
            if i % 50 == 49:
                s.pop_up_to(2000)
    t_store = _best(py_store, reps=1)
    payload = bytes([0xA5]) * 64
    m = 20000
    t_codec = _best(lambda: [ccsds.unpack(ccsds.pack(0x101, i & 0x3FFF, payload)) for i in range(m)], reps=1) * (j["codec_roundtrips"] / m)
    return {"store_ops": n, "rust_store_ops_per_s": j["store_ops"] / j["store_s"], "python_store_ops_per_s": n / t_store,
            "store_speedup": t_store / j["store_s"],
            "rust_codec_roundtrips_per_s": j["codec_roundtrips"] / j["codec_s"],
            "python_codec_roundtrips_per_s": j["codec_roundtrips"] / t_codec,
            "codec_speedup": t_codec / j["codec_s"]}


def bench_cpp():
    from sar_edge import detector as dt, preprocess as pp
    from sar_edge.ingest import synth_scene
    from sim_common.orbit import walker, propagate
    from leo_gateway import conjunction as cj, maneuver as mv
    from native import opc_dsp
    out = {}
    sc = synth_scene(1024, 8, seed=9)
    img = pp.calibrate_sigma0(sc.dn); lm = pp.land_mask_from_prior(sc.land, img.shape)
    tp = _best(lambda: dt.cfar_candidates(img, 5.2, lm, native=False)); tc = _best(lambda: dt.cfar_candidates(img, 5.2, lm, native=True))
    a = dt.cfar_candidates(img, 5.2, lm, native=False); b = dt.cfar_candidates(img, 5.2, lm, native=True)
    out["cfar_1Mpx"] = {"python_s": tp, "cpp_s": tc, "speedup": tp / tc, "candidates": len(a),
                        "identical_positions": [(x["r"], x["c"]) for x in a] == [(x["r"], x["c"]) for x in b]}
    recs, *_ = walker(8, 6, 600, 97.8)
    deb = cj.random_debris(1000, seed=3)
    t = np.arange(0, 21600.0, 10.0)
    rs, _ = propagate(recs, t); rd, _ = propagate(deb, t)
    tp = _best(lambda: cj._coarse_numpy(rs, rd, 120.0), reps=1); tc = _best(lambda: opc_dsp.screen_coarse(rs, rd, 120.0))
    ref = cj._coarse_numpy(rs, rd, 120.0); nat = opc_dsp.screen_coarse(rs, rd, 120.0)
    key = lambda r: sorted(zip(r[0].tolist(), r[1].tolist(), r[2].tolist()))
    out["coarse_screen_48sat_1000deb_6h"] = {"numpy_s": tp, "cpp_s": tc, "speedup": tp / tc, "hits": int(len(ref[0])), "identical_hits": key(ref) == key(nat)}
    r, v = propagate(recs[:1], np.array([0.0]))
    x0 = np.tile(np.concatenate([r[0, 0], v[0, 0]]), (193, 1)); x0[:, 3:] += np.linspace(0, 1e-3, 193)[:, None] * np.array([0.0, 1.0, 0.0])
    tp = _best(lambda: mv.rk4_batch(x0, 6000.0, 1.0, native=False), reps=1); tc = _best(lambda: mv.rk4_batch(x0, 6000.0, 1.0, native=True))
    pa = mv.rk4_batch(x0, 6000.0, 1.0, native=False); pb = mv.rk4_batch(x0, 6000.0, 1.0, native=True)
    out["rk4_j2_193_states_6000s"] = {"numpy_s": tp, "cpp_s": tc, "speedup": tp / tc, "max_position_diff_km": float(np.abs(pa[..., :3] - pb[..., :3]).max())}
    return out


def run():
    return {"scheduler_c_vs_python": bench_scheduler(), "ccsds_codec_ctypes": bench_codec(),
            "rust_native": bench_rust_native(), "cpp_kernels": bench_cpp()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=float))
