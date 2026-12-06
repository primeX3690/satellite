"""Value-of-information triage: choose what to downlink under a byte budget (greedy knapsack)."""
from __future__ import annotations
import numpy as np


def value(det, zone_weight: float = 1.0):
    """Expected value = P(ship) * zone priority * size/contrast factor (bigger/brighter = more actionable)."""
    size_f = 1.0 + 0.15 * np.log1p(det.get("area", 1.0))
    return float(det["p"] * zone_weight * size_f)


def select(dets, chip_bytes, budget_bytes: int, min_p: float = 0.0, zone_weight=lambda d: 1.0):
    """Greedy by value density. dets: list of dict with 'p'. chip_bytes: list of int. Returns indices."""
    items = [(value(d, zone_weight(d)) / chip_bytes[i], i) for i, d in enumerate(dets) if d["p"] >= min_p]
    items.sort(reverse=True)
    chosen, used = [], 0
    for _, i in items:
        if used + chip_bytes[i] <= budget_bytes:
            chosen.append(i); used += chip_bytes[i]
    return chosen, used
