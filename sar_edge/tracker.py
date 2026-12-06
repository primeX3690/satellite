"""Multi-frame object tracker for sparse revisits: constant-velocity prediction, Hungarian association, coasting.

Why: a detector misses a ship in some frames; pairwise frame matching then fabricates a 'departure' followed by a
'new arrival'. Tracks survive `max_miss - 1` missed frames (coasting with a growing gate), a ship is declared departed
only after `max_miss` consecutive misses or when its predicted position has left the scene, and unconfirmed
(single-frame) tracks never generate events.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .ingest import PIXEL_M

KIND_NEW, KIND_MOVED, KIND_DEPARTED, KIND_STATIC = 1, 2, 3, 4


class Track:
    __slots__ = ("id", "r", "c", "vr", "vc", "t", "hits", "misses", "confirmed", "p", "area", "has_v", "pmax", "fr", "fc", "announced", "suppress", "confirmed_at_baseline", "hold_left")

    def __init__(self, tid, o, t, confirmed):
        self.id, self.r, self.c, self.t = tid, float(o["r"]), float(o["c"]), t
        self.vr = self.vc = 0.0
        self.hits, self.misses, self.confirmed, self.has_v = 1, 0, confirmed, False
        self.p, self.area = o.get("p", 1.0), o.get("area", 0.0)
        self.pmax = self.p
        self.fr, self.fc = float(o["r"]), float(o["c"])
        self.announced = False
        self.suppress = False
        self.confirmed_at_baseline = False
        self.hold_left = 0

    def predict(self, t):
        dt = t - self.t
        return self.r + self.vr * dt, self.c + self.vc * dt


class Tracker:
    def __init__(self, vmax_ms=16.0, pixel_m=PIXEL_M, static_px=3.0, max_miss=2, p_new=0.6, margin=12, hold=0):
        """hold: extra revisits a track that exceeded `max_miss` stays re-linkable before its DEPARTED event is emitted. Re-linking an
        unmatched detection to such a track (kinematic gate) turns a fabricated DEPARTED+NEW pair into one MOVED event.
        hold=0 reproduces the original behaviour exactly."""
        self.vmax, self.pm, self.static_px, self.max_miss, self.p_new, self.margin = vmax_ms, pixel_m, static_px, max_miss, p_new, margin
        self.hold = hold
        self.lost: list[Track] = []
        self.tracks: list[Track] = []
        self._id = 0

    def reset(self):
        self.tracks, self._id, self.lost = [], 0, []

    def _gate(self, tr, t):
        dt = t - tr.t
        return (22.0 + 0.4 * np.hypot(tr.vr, tr.vc) * dt) if tr.has_v else (self.vmax * dt / self.pm + 3.0)

    def update(self, objs, t, shape, first=False, seen_before=None):
        """seen_before(r, c) -> True if any candidate existed at that spot in the previous frame (static object, not an arrival)."""
        events = []
        preds = [tr.predict(t) for tr in self.tracks]
        if self.tracks and objs:
            D = np.array([[np.hypot(o["r"] - pr, o["c"] - pc) for o in objs] for (pr, pc) in preds])
            gates = np.array([self._gate(tr, t) for tr in self.tracks])[:, None]
            cost = np.where(D <= gates, D, 1e6)
            ri, ci = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(ri, ci) if cost[i, j] < 1e6]
        else:
            pairs = []
        mt = {i for i, _ in pairs}; mo = {j for _, j in pairs}
        for i, j in pairs:
            tr, o = self.tracks[i], objs[j]
            dt = max(t - tr.t, 1e-6)
            disp = float(np.hypot(o["r"] - tr.r, o["c"] - tr.c))
            ev = dict(kind=KIND_STATIC if disp <= self.static_px else KIND_MOVED, r=o["r"], c=o["c"], pr=tr.r, pc=tr.c,
                      speed_ms=disp * self.pm / dt, area=o.get("area", 0.0), p=o.get("p", 1.0), tid=tr.id)
            vr, vc = (o["r"] - tr.r) / dt, (o["c"] - tr.c) / dt
            if tr.has_v:
                tr.vr, tr.vc = 0.5 * tr.vr + 0.5 * vr, 0.5 * tr.vc + 0.5 * vc
            else:
                tr.vr, tr.vc, tr.has_v = vr, vc, True
            tr.r, tr.c, tr.t, tr.hits, tr.misses, tr.p = float(o["r"]), float(o["c"]), t, tr.hits + 1, 0, o.get("p", 1.0)
            tr.pmax = max(tr.pmax, tr.p)
            if not tr.confirmed and tr.hits >= 2 and tr.pmax >= self.p_new:
                tr.confirmed = True
            events.append(ev)
            if tr.hits == 2 and not tr.announced and not tr.suppress and not tr.confirmed_at_baseline and tr.pmax >= self.p_new:
                tr.announced = True
                events.append(dict(kind=KIND_NEW, r=o["r"], c=o["c"], pr=tr.fr, pc=tr.fc, first_r=tr.fr, first_c=tr.fc, speed_ms=ev["speed_ms"],
                                   area=o.get("area", 0.0), p=tr.pmax, tid=tr.id))
        keep = []
        for i, tr in enumerate(self.tracks):
            if i in mt:
                keep.append(tr); continue
            tr.misses += 1
            pr, pc = tr.predict(t)
            exited = tr.has_v and not (self.margin <= pr < shape[0] - self.margin and self.margin <= pc < shape[1] - self.margin)
            if tr.misses >= self.max_miss or exited:
                if tr.confirmed and tr.pmax >= self.p_new:
                    if self.hold > 0 and not exited:
                        tr.hold_left = self.hold; self.lost.append(tr)          # keep re-linkable; DEPARTED is decided later
                    else:
                        events.append(dict(kind=KIND_DEPARTED, r=int(tr.r), c=int(tr.c), pr=tr.r, pc=tr.c, speed_ms=0.0, area=tr.area, p=tr.p, tid=tr.id))
                continue
            keep.append(tr)
        self.tracks = keep
        if self.lost:
            events += self._relink(objs, mo, t, shape)
        for j, o in enumerate(objs):
            if j in mo:
                continue
            self._id += 1
            tr = Track(self._id, o, t, first and o.get("p", 1.0) >= self.p_new)
            tr.confirmed_at_baseline = first
            tr.suppress = bool(seen_before and not first and seen_before(o["r"], o["c"]))     # static object that merely re-surfaced
            self.tracks.append(tr)
        return events

    def _relink(self, objs, mo, t, shape):
        """Match still-unclaimed detections to lost tracks inside a kinematic gate; expire the rest into DEPARTED events."""
        events = []
        free = [j for j in range(len(objs)) if j not in mo]
        if free:
            D = np.full((len(self.lost), len(free)), 1e6)
            for a, tr in enumerate(self.lost):
                pr, pc = tr.predict(t)
                dt = t - tr.t
                gate = (22.0 + 0.4 * np.hypot(tr.vr, tr.vc) * dt) if tr.has_v else (self.vmax * dt / self.pm + 3.0)
                for b, j in enumerate(free):
                    d = float(np.hypot(objs[j]["r"] - pr, objs[j]["c"] - pc))
                    if d <= gate:
                        D[a, b] = d
            ri, ci = linear_sum_assignment(D)
            used_t = set()
            for a, b in zip(ri, ci):
                if D[a, b] >= 1e6:
                    continue
                tr, j = self.lost[a], free[b]; o = objs[j]
                dt = max(t - tr.t, 1e-6)
                disp = float(np.hypot(o["r"] - tr.r, o["c"] - tr.c))
                events.append(dict(kind=KIND_STATIC if disp <= self.static_px else KIND_MOVED, r=o["r"], c=o["c"], pr=tr.r, pc=tr.c,
                                   speed_ms=disp * self.pm / dt, area=o.get("area", 0.0), p=o.get("p", 1.0), tid=tr.id, relinked=True))
                tr.vr, tr.vc, tr.has_v = (o["r"] - tr.r) / dt, (o["c"] - tr.c) / dt, True
                tr.r, tr.c, tr.t, tr.misses, tr.p = float(o["r"]), float(o["c"]), t, 0, o.get("p", 1.0)
                self.tracks.append(tr); used_t.add(a); mo.add(j)
            self.lost = [tr for a, tr in enumerate(self.lost) if a not in used_t]
        keep = []
        for tr in self.lost:
            tr.hold_left -= 1
            if tr.hold_left <= 0:
                events.append(dict(kind=KIND_DEPARTED, r=int(tr.r), c=int(tr.c), pr=tr.r, pc=tr.c, speed_ms=0.0, area=tr.area, p=tr.p, tid=tr.id))
            else:
                keep.append(tr)
        self.lost = keep
        return events
