"""Swinging-Door Trending (SDT) with a mathematically guaranteed error bound.

Keeps a piecewise-linear, continuous approximation of a sampled signal such that for EVERY raw sample
|x_i - approx(t_i)| <= tol. Between the previously archived point and the stream, the feasible slope interval
[m_lo, m_hi] is maintained; when it empties, the segment is closed with the mid-slope line (always feasible), so
the bound holds by construction (verified by property tests). A maximum segment length forces periodic keep-alives
so ground never sees data older than `max_gap_s`.
"""
from __future__ import annotations


class SDT:
    def __init__(self, tol: float, max_gap_s: float = 600.0):
        self.tol, self.max_gap = tol, max_gap_s
        self.anchor: tuple[float, float] | None = None
        self.lo = -float("inf"); self.hi = float("inf")
        self.last_t: float | None = None

    def _mid(self):
        m = 0.0 if (self.lo == -float("inf") or self.hi == float("inf")) else 0.5 * (self.lo + self.hi)
        return m

    def _close(self, t_end):
        t0, x0 = self.anchor
        return (t_end, x0 + self._mid() * (t_end - t0))

    def push(self, t: float, x: float):
        """Feed one raw sample; returns a list of newly archived (t, x) points."""
        out = []
        if self.anchor is None:
            self.anchor = (t, x); self.last_t = t
            return [(t, x)]
        t0, x0 = self.anchor
        dt = t - t0
        if self.last_t > t0 and dt > self.max_gap:                 # keep-alive: close the segment before this point
            p = self._close(self.last_t)
            out.append(p); self.anchor = p; self.lo, self.hi = -float("inf"), float("inf")
            t0, x0 = self.anchor; dt = t - t0
        lo = (x - x0 - self.tol) / dt
        hi = (x - x0 + self.tol) / dt
        n_lo, n_hi = max(self.lo, lo), min(self.hi, hi)
        if n_lo > n_hi:                                            # door closed: archive the previous sample's line point
            p = self._close(self.last_t)
            out.append(p); self.anchor = p
            t0, x0 = self.anchor; dt = t - t0
            self.lo, self.hi = (x - x0 - self.tol) / dt, (x - x0 + self.tol) / dt
            if self.lo > self.hi:                                  # cannot happen (tol >= 0) unless dt == 0
                self.lo, self.hi = -float("inf"), float("inf")
        else:
            self.lo, self.hi = n_lo, n_hi
        self.last_t = t
        return out

    def flush(self):
        if self.anchor is None or self.last_t == self.anchor[0]:
            return []
        p = self._close(self.last_t)
        self.anchor = p
        return [p]


def reconstruct(points, t_query):
    """Linear interpolation of archived points at the query times (ground side)."""
    import numpy as np
    pts = np.asarray(points, float)
    return np.interp(np.asarray(t_query, float), pts[:, 0], pts[:, 1])
