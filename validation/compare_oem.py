"""Compare two CCSDS OEM ephemerides (ours vs Orekit / STK / GMAT) and fail if they differ beyond tolerance.

usage:  python -m validation.compare_oem ours.oem reference.oem [--pos-tol-km 1.0] [--vel-tol-ms 1.0]

The reference file is produced by the tool under test from the SAME TLE/OMM (see validation/orekit/README.md).  Both files are
interpolated (cubic Hermite using the velocities) onto the common epochs; the report gives max/RMS position and velocity
differences and the along-track / cross-track / radial split (SGP4 implementations typically differ mostly along-track).
Exit status 1 when a tolerance is exceeded - suitable for CI once a reference file is available.
"""
from __future__ import annotations
import argparse, json, re, sys
import numpy as np
from sim_common import ccsds_nav as nav


def _normalise_times(text: str) -> str:
    """Orekit/STK/GMAT write 0..9 fractional digits (or none); our parser expects exactly three."""
    def fix(m):
        base, frac = m.group(1), (m.group(2) or "")[1:]
        return f"{base}.{(frac + '000')[:3]}"
    return re.sub(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(?=\s)", fix, text, flags=re.M)


def _states(oem_text):
    d = nav.parse_oem(_normalise_times(oem_text))
    return d["t"], np.hstack([d["r"], d["v"]])


def hermite(t, X, tq):
    """Cubic Hermite interpolation of position using velocities; velocity by derivative of the interpolant."""
    i = np.clip(np.searchsorted(t, tq) - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]; s = ((tq - t[i]) / h)[:, None]; hh = h[:, None]
    p0, p1, v0, v1 = X[i, :3], X[i + 1, :3], X[i, 3:] * 1.0, X[i + 1, 3:] * 1.0
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    pos = h00 * p0 + h10 * hh * v0 + h01 * p1 + h11 * hh * v1
    d00, d10, d01, d11 = (6 * s**2 - 6 * s) / hh, (3 * s**2 - 4 * s + 1), (-6 * s**2 + 6 * s) / hh, (3 * s**2 - 2 * s)
    vel = d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1
    return pos, vel


def compare(ours: tuple, ref: tuple, n=400):
    (t1, X1), (t2, X2) = ours, ref
    lo, hi = max(t1[0], t2[0]), min(t1[-1], t2[-1])
    if hi <= lo:
        raise ValueError("ephemerides do not overlap in time")
    tq = np.linspace(lo, hi, n)
    p1, v1 = hermite(t1, X1, tq); p2, v2 = hermite(t2, X2, tq)
    dp, dv = p1 - p2, v1 - v2
    # RTN split relative to the reference trajectory
    r = p2 / np.linalg.norm(p2, axis=1, keepdims=True)
    w = np.cross(p2, v2); w /= np.linalg.norm(w, axis=1, keepdims=True)
    s = np.cross(w, r)
    rad, alo, crs = (dp * r).sum(1), (dp * s).sum(1), (dp * w).sum(1)
    mag = np.linalg.norm(dp, axis=1)
    return {"span_s": float(hi - lo), "samples": int(n),
            "pos_max_km": float(mag.max()), "pos_rms_km": float(np.sqrt((mag**2).mean())),
            "vel_max_ms": float(np.linalg.norm(dv, axis=1).max() * 1000), "radial_max_km": float(np.abs(rad).max()),
            "along_max_km": float(np.abs(alo).max()), "cross_max_km": float(np.abs(crs).max())}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("ours"); ap.add_argument("ref")
    ap.add_argument("--pos-tol-km", type=float, default=1.0); ap.add_argument("--vel-tol-ms", type=float, default=1.0)
    a = ap.parse_args(argv)
    rep = compare(_states(open(a.ours).read()), _states(open(a.ref).read()))
    rep["pass"] = rep["pos_max_km"] <= a.pos_tol_km and rep["vel_max_ms"] <= a.vel_tol_ms
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
