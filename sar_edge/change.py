"""In-orbit frame triage and change detection for SAR revisits.

Pipeline per new frame: quality gate (blank / saturated / RFI / noise-dominated) -> registration to the previous accepted
frame (FFT phase correlation) -> log-ratio change map (Lee-filtered) -> object-level tracking of detections
(Hungarian association) -> {new, moved, departed, stationary} events with speed -> zone / border alerts.
Only compact event records leave the satellite; frames without change are discarded as redundant.
"""
from __future__ import annotations
import struct
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from core import ccsds
from . import preprocess as pp
from .ingest import PIXEL_M

APID_EVENTS = 0x202
KIND_NEW, KIND_MOVED, KIND_DEPARTED, KIND_STATIC, KIND_ZONE = 1, 2, 3, 4, 5


# ------------------------------------------------------------------ frame quality gate
def enl_estimate(img: np.ndarray, win: int = 15) -> float:
    """Equivalent number of looks from the most homogeneous 25% of local windows (mean^2 / variance)."""
    m = ndi.uniform_filter(img, win); v = np.maximum(ndi.uniform_filter(img * img, win) - m * m, 1e-30)
    cv2 = v / np.maximum(m * m, 1e-30)
    thr = np.quantile(cv2, 0.25)
    return float(1.0 / np.median(cv2[cv2 <= thr]))


def quality(dn: np.ndarray, expected_looks: float = 4.0) -> dict:
    img = pp.calibrate_sigma0(dn)
    H, W = dn.shape
    blank = float((dn < 2).mean())
    sat = float((dn >= 65000).mean())
    rm = np.log(img.mean(axis=1) + 1e-12)
    dev = rm - ndi.median_filter(rm, size=21, mode="nearest")          # compare each range line with its neighbours (land/sea
    mad = 1.4826 * np.median(np.abs(dev)) + 1e-4                       # boundaries change smoothly; RFI lines do not)
    rfi_rows = float((dev > max(10 * mad, 0.7)).mean())       # >= 2x brighter than neighbouring lines (bright point targets add far less)
    valid = dn > 2
    enl = enl_estimate(img) if valid.mean() > 0.3 else 0.0
    reasons = []
    if blank > 0.2: reasons.append("blank")
    if sat > 0.01: reasons.append("saturated")
    if rfi_rows > 0.02: reasons.append("rfi")
    if enl < 0.6 * expected_looks and "blank" not in reasons: reasons.append("noise")
    return {"blank": blank, "saturated": sat, "rfi_rows": rfi_rows, "enl": enl, "accept": not reasons, "reasons": reasons}


# ------------------------------------------------------------------ registration + change map
def _despeckled_log(dn):
    return np.log(pp.lee_filter(pp.calibrate_sigma0(dn), 7) + 1e-12)


def register(prev_dn: np.ndarray, cur_dn: np.ndarray, max_shift: int = 40):
    """Integer translation (dr, dc) such that cur ~ roll(prev, (dr, dc)); also returns peak quality."""
    a, b = _despeckled_log(prev_dn), _despeckled_log(cur_dn)
    a, b = a - a.mean(), b - b.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2(a * w) * np.conj(np.fft.fft2(b * w))
    R = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    k = np.unravel_index(np.argmax(R), R.shape)
    peak = float(R[k]); sec = float(np.partition(R.ravel(), -2)[-2])
    dr = k[0] - R.shape[0] if k[0] > R.shape[0] // 2 else k[0]
    dc = k[1] - R.shape[1] if k[1] > R.shape[1] // 2 else k[1]
    if abs(dr) > max_shift or abs(dc) > max_shift:
        return (0, 0), 0.0
    return (int(-dr), int(-dc)), peak / max(sec, 1e-9)


def change_map(prev_dn, cur_dn, k_sigma: float = 6.0):
    """Log-ratio change magnitude with a robust per-pair threshold; returns (signed log ratio, boolean mask)."""
    p = pp.lee_filter(pp.calibrate_sigma0(prev_dn), 7); c = pp.lee_filter(pp.calibrate_sigma0(cur_dn), 7)
    lr = np.log(c + 1e-12) - np.log(p + 1e-12)
    med = np.median(lr); mad = 1.4826 * np.median(np.abs(lr - med)) + 1e-9
    mask = np.abs(lr - med) > k_sigma * mad
    mask = ndi.binary_opening(mask, iterations=1) | (np.abs(lr - med) > 2.0 * k_sigma * mad)
    return lr - med, mask


# ------------------------------------------------------------------ object tracking
def track(prev_objs, cur_objs, dt_s: float, vmax_ms: float = 16.0, static_px: float = 3.0, pixel_m: float = PIXEL_M):
    """Hungarian association within a speed gate. Returns list of event dicts."""
    gate = vmax_ms * dt_s / pixel_m + 3.0
    events = []
    if prev_objs and cur_objs:
        P = np.array([[o["r"], o["c"]] for o in prev_objs], float); C = np.array([[o["r"], o["c"]] for o in cur_objs], float)
        D = np.linalg.norm(P[:, None] - C[None], axis=2)
        cost = np.where(D <= gate, D, 1e6)
        ri, ci = linear_sum_assignment(cost)
        matched_p, matched_c = set(), set()
        for i, j in zip(ri, ci):
            if cost[i, j] >= 1e6:
                continue
            matched_p.add(i); matched_c.add(j)
            disp = float(D[i, j]); speed = disp * pixel_m / dt_s
            ev = dict(kind=KIND_STATIC if disp <= static_px else KIND_MOVED, r=cur_objs[j]["r"], c=cur_objs[j]["c"],
                      pr=prev_objs[i]["r"], pc=prev_objs[i]["c"], speed_ms=speed, area=cur_objs[j].get("area", 0.0), p=cur_objs[j].get("p", 1.0))
            events.append(ev)
    else:
        matched_p, matched_c = set(), set()
    for j, o in enumerate(cur_objs):
        if j not in matched_c:
            events.append(dict(kind=KIND_NEW, r=o["r"], c=o["c"], speed_ms=0.0, area=o.get("area", 0.0), p=o.get("p", 1.0)))
    for i, o in enumerate(prev_objs):
        if i not in matched_p:
            events.append(dict(kind=KIND_DEPARTED, r=o["r"], c=o["c"], speed_ms=0.0, area=o.get("area", 0.0), p=o.get("p", 1.0)))
    return events


# ------------------------------------------------------------------ zones and borders
def point_in_polygon(pt, poly) -> bool:
    """Ray casting; pt and polygon vertices are (row, col)."""
    y, x = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    for k in range(n):
        y1, x1 = poly[k]; y2, x2 = poly[(k + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def crossed_line(p0, p1, a, b) -> bool:
    """True if segment p0->p1 properly intersects border segment a-b (all points are (r, c))."""
    def ccw(u, v, w): return (w[0] - u[0]) * (v[1] - u[1]) - (v[0] - u[0]) * (w[1] - u[1])
    return (ccw(p0, a, b) * ccw(p1, a, b) < 0) and (ccw(p0, p1, a) * ccw(p0, p1, b) < 0)


def zone_alerts(events, restricted=None, border=None):
    """Mark events: in_zone (new/moved object inside restricted polygon) and crossed (moved across border segment)."""
    for e in events:
        e["in_zone"] = bool(restricted and e["kind"] in (KIND_NEW, KIND_MOVED) and point_in_polygon((e["r"], e["c"]), restricted))
        e["crossed"] = bool(border and e["kind"] == KIND_MOVED and crossed_line((e["pr"], e["pc"]), (e["r"], e["c"]), *border))
    return events


# ------------------------------------------------------------------ metadata-only downlink
_REC = ">HBHHHHBB"           # scene, kind, r, c, area_px, speed_dm_s, flags, conf


def encode_events(scene_id: int, events, seq: int = 0) -> list[bytes]:
    recs = b""
    for e in events:
        if e["kind"] == KIND_STATIC and not (e.get("in_zone") or e.get("crossed")):
            continue                                            # stationary objects are not actionable
        flags = (1 if e.get("in_zone") else 0) | (2 if e.get("crossed") else 0)
        recs += struct.pack(_REC, scene_id & 0xFFFF, e["kind"], int(e["r"]), int(e["c"]), min(int(e.get("area", 0)), 65535),
                            min(int(round(e["speed_ms"] * 10)), 65535), flags, min(int(e.get("p", 1.0) * 255), 255))
    if not recs:
        return []
    size = struct.calcsize(_REC)
    per_pkt = max(1000 // size, 1)
    return [ccsds.pack(APID_EVENTS, (seq + k) & 0x3FFF, recs[i:i + per_pkt * size]) for k, i in enumerate(range(0, len(recs), per_pkt * size))]


def decode_events(packets):
    out = []; size = struct.calcsize(_REC)
    for raw in packets:
        p = ccsds.unpack(raw).payload
        for i in range(0, len(p), size):
            s, k, r, c, a, v, f, conf = struct.unpack(_REC, p[i:i + size])
            out.append(dict(scene=s, kind=k, r=r, c=c, area=a, speed_ms=v / 10.0, in_zone=bool(f & 1), crossed=bool(f & 2), p=conf / 255.0))
    return out
