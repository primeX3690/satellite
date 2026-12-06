"""Detection metrics: matching, recall at fixed false-alarm rate, throughput."""
from __future__ import annotations
import numpy as np


def match(dets, truth, tol_px: float = 6.0):
    """Greedy nearest matching. dets: list of dict(r,c,score). Returns (tp_flags per det, found flags per truth)."""
    tp = np.zeros(len(dets), bool)
    found = np.zeros(len(truth), bool)
    if not dets or not truth:
        return tp, found
    D = np.array([[d["r"], d["c"]] for d in dets], float)
    T = np.array([[t["r"], t["c"]] for t in truth], float)
    dist = np.linalg.norm(D[:, None] - T[None], axis=2)
    order = np.dstack(np.unravel_index(np.argsort(dist, axis=None), dist.shape))[0]
    for i, j in order:
        if dist[i, j] > tol_px:
            break
        if not tp[i] and not found[j]:
            tp[i] = found[j] = True
    return tp, found


def area_km2(shape, pixel_m=10.0):
    return shape[0] * shape[1] * (pixel_m / 1000.0) ** 2


def recall_at_far(all_scores, all_tp, n_truth, total_area_km2, far_per_100km2):
    """Best recall achievable with false alarms <= far_per_100km2 (sweeping the score threshold)."""
    s = np.asarray(all_scores); tp = np.asarray(all_tp)
    order = np.argsort(-s)
    tp_c = np.cumsum(tp[order]); fp_c = np.cumsum(~tp[order])
    far = fp_c / total_area_km2 * 100.0
    ok = np.where(far <= far_per_100km2)[0]
    if not len(ok):
        return 0.0, float("inf")
    i = ok[-1]
    return float(tp_c[i] / max(n_truth, 1)), float(s[order][i])


def recall_by_contrast(dets_tp_truth, bins=(0, 8, 12, 16, 30)):
    """dets_tp_truth: list of (contrast_db, found_bool)."""
    out = {}
    arr = np.array(dets_tp_truth, float)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (arr[:, 0] >= lo) & (arr[:, 0] < hi)
        out[f"{lo}-{hi}dB"] = (float(arr[m, 1].mean()), int(m.sum())) if m.any() else (None, 0)
    return out
