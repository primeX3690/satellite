"""Insight-as-a-Service pipeline: decide per frame what (if anything) leaves the satellite, and as how few bytes."""
from __future__ import annotations
import numpy as np
from . import change as ch
from .tracker import Tracker
from .ingest import Scene

KIND_QUALITY = 6


class InsightPipeline:
    def __init__(self, sar_pipeline, dt_s: float = 90.0, restricted=None, border=None, confirm_radius: int = 6, min_change_db: float = 7.0, p_obj: float = 0.3, hold: int = 0):
        self.sar, self.dt_s, self.restricted, self.border, self.rad = sar_pipeline, dt_s, restricted, border, confirm_radius
        self.min_change_db = min_change_db
        self.p_obj = p_obj
        self.hold = hold
        self.tracker = Tracker(hold=hold)
        self.reset()
        self.prev_dn = None
        self.prev_objs: list = []
        self.tracker = Tracker(hold=hold)
        self.stats = dict(frames=0, quality_rejects=0, redundant=0, reported=0, baseline=0)

    def reset(self):
        self.prev_dn, self.prev_objs, self.t = None, [], 0.0
        self.prev_cand_xy = np.zeros((0, 2))
        self.tracker.reset()

    def _confirmed(self, lr, r, c, sign):
        """Sign-aware evidence: a real arrival brightens (+), a departure darkens (-) by >= ~6 dB within a few pixels."""
        rr, cc = int(r), int(c); R = self.rad
        win = lr[max(rr - R, 0):rr + R + 1, max(cc - R, 0):cc + R + 1]
        if win.size == 0:
            return False
        thr = np.log(10 ** (self.min_change_db / 10))
        return bool((win.max() > thr) if sign > 0 else (win.min() < -thr))

    def process(self, scene: Scene, scene_id: int = 0, dt_s: float | None = None):
        dt = dt_s or self.dt_s
        self.stats["frames"] += 1
        q = ch.quality(scene.dn)
        raw_bytes = scene.dn.size * 2
        if not q["accept"]:
            self.stats["quality_rejects"] += 1
            code = {"blank": 1, "saturated": 2, "rfi": 3, "noise": 4}.get(q["reasons"][0], 9)
            ev = [dict(kind=KIND_QUALITY, r=0, c=0, area=code, speed_ms=0.0, p=1.0)]
            pk = ch.encode_events(scene_id, ev)
            return {"decision": "discard_quality", "reasons": q["reasons"], "events": ev, "packets": pk, "bytes": sum(map(len, pk)), "raw_bytes": raw_bytes}
        _, cands = self.sar.detect(scene)
        cand_xy = np.array([[d["r"], d["c"]] for d in cands], float) if cands else np.zeros((0, 2))
        # tracking uses a permissive object threshold; arrivals/departures/moves must still be confirmed by the change map
        objs = [dict(r=d["r"], c=d["c"], area=d["area"], p=d["p"]) for d in cands if d["p"] >= self.p_obj]
        self.t += dt
        if self.prev_dn is None:
            self.tracker.update(objs, self.t, scene.dn.shape, first=True)
            self.prev_dn, self.prev_cand_xy = scene.dn, cand_xy

            self.stats["baseline"] += 1
            return {"decision": "baseline", "events": [], "packets": [], "bytes": 0, "raw_bytes": raw_bytes}
        (dr, dc), peak = ch.register(self.prev_dn, scene.dn)
        if peak < 8.0:                                               # no trustworthy static structure: assume no platform shift
            dr = dc = 0
        prev_aligned = np.roll(self.prev_dn, (dr, dc), axis=(0, 1))
        lr, _mask = ch.change_map(prev_aligned, scene.dn)
        for tr in self.tracker.tracks:                               # platform motion moves every stored position
            tr.r += dr; tr.c += dc
        pc = self.prev_cand_xy + np.array([dr, dc])
        seen = lambda r, c: bool(len(pc) and (np.hypot(pc[:, 0] - r, pc[:, 1] - c) <= 5.0).any())
        events = self.tracker.update(objs, self.t, scene.dn.shape, seen_before=seen)
        kept = []
        for e in events:
            if e["kind"] == ch.KIND_STATIC or e["kind"] == ch.KIND_DEPARTED:
                kept.append(e)
            elif e["kind"] == ch.KIND_NEW:
                kept.append(e)                                       # confirmed by a second sighting at a consistent spot
            else:                                                    # moved: bright at the new spot OR dark at the old one
                if self._confirmed(lr, e["r"], e["c"], +1) or self._confirmed(lr, e["pr"], e["pc"], -1):
                    kept.append(e)
        kept = ch.zone_alerts(kept, self.restricted, self.border)
        self.prev_dn, self.prev_cand_xy = scene.dn, cand_xy
        pk = ch.encode_events(scene_id, kept)
        actionable = [e for e in kept if e["kind"] != ch.KIND_STATIC or e.get("in_zone") or e.get("crossed")]
        if not pk:
            self.stats["redundant"] += 1
            return {"decision": "discard_redundant", "events": kept, "packets": [], "bytes": 0, "raw_bytes": raw_bytes, "shift": (dr, dc)}
        self.stats["reported"] += 1
        return {"decision": "events", "events": kept, "actionable": actionable, "packets": pk, "bytes": sum(map(len, pk)),
                "raw_bytes": raw_bytes, "shift": (dr, dc)}


def truth_events(prev_vis, cur_vis, dt_s, static_px=3.0, pixel_m=10.0):
    pv = {s["id"]: s for s in prev_vis}; cv = {s["id"]: s for s in cur_vis}
    out = []
    for i, s in cv.items():
        if i not in pv:
            out.append(dict(kind=ch.KIND_NEW, r=s["r"], c=s["c"], speed_ms=0.0))
        else:
            d = float(np.hypot(s["r"] - pv[i]["r"], s["c"] - pv[i]["c"]))
            out.append(dict(kind=ch.KIND_STATIC if d <= static_px else ch.KIND_MOVED, r=s["r"], c=s["c"], speed_ms=d * pixel_m / dt_s))
    for i, s in pv.items():
        if i not in cv:
            out.append(dict(kind=ch.KIND_DEPARTED, r=s["r"], c=s["c"], speed_ms=0.0))
    return out


def evaluate(pipeline_factory, n_series=6, n_frames=5, size=768, dt_s=90.0, tol_px=8, dep_extra_slack=0):
    """Event-level precision/recall per kind on synthetic revisit series (+ quality-fault injection and a static-only control).
    MOVED must be reported in the right frame; NEW/DEPARTED may be reported one revisit late (tracker confirmation delay)."""
    from .ingest import synth_series, corrupt
    kinds = (ch.KIND_NEW, ch.KIND_MOVED, ch.KIND_DEPARTED)
    tp = {k: 0 for k in kinds}; fn = dict(tp); fp = dict(tp)
    speed_err = []; bytes_down = 0; raw = 0; frames = 0
    for s in range(n_series):
        pl = pipeline_factory(); pl.reset()
        fr = synth_series(size, n_frames, seed=100 + s, dt_s=dt_s)
        truth, rep = [], []
        for k, f in enumerate(fr):
            out = pl.process(f.scene, scene_id=k, dt_s=dt_s)
            frames += 1; raw += out["raw_bytes"]; bytes_down += out["bytes"]
            if k == 0:
                continue
            truth += [dict(t, frame=k) for t in truth_events(fr[k - 1].ships, f.ships, dt_s) if t["kind"] in kinds]
            rep += [dict(e, frame=k, r=e.get("first_r", e["r"]), c=e.get("first_c", e["c"])) for e in out["events"] if e["kind"] in kinds]
        used = set()
        for t in truth:
            best, bd = None, 1e9
            slack = 0 if t["kind"] == ch.KIND_MOVED else (1 + (dep_extra_slack if t["kind"] == ch.KIND_DEPARTED else 0))
            for j, e in enumerate(rep):
                if j in used or e["kind"] != t["kind"] or not (0 <= e["frame"] - t["frame"] <= slack):
                    continue
                d = float(np.hypot(e["r"] - t["r"], e["c"] - t["c"]))
                if d < bd:
                    best, bd = j, d
            if best is not None and bd <= tol_px * (2 if t["kind"] == ch.KIND_DEPARTED else 1):
                used.add(best); tp[t["kind"]] += 1
                if t["kind"] == ch.KIND_MOVED:
                    speed_err.append(abs(rep[best]["speed_ms"] - t["speed_ms"]))
            else:
                fn[t["kind"]] += 1
        for j, e in enumerate(rep):
            if j not in used:
                fp[e["kind"]] += 1
    res = {"frames": frames, "bytes_downlinked": bytes_down, "raw_bytes": raw, "reduction": 1 - bytes_down / raw}
    for k, name in ((ch.KIND_NEW, "new"), (ch.KIND_MOVED, "moved"), (ch.KIND_DEPARTED, "departed")):
        res[name] = {"recall": tp[k] / max(tp[k] + fn[k], 1), "precision": tp[k] / max(tp[k] + fp[k], 1), "tp": tp[k], "fn": fn[k], "fp": fp[k]}
    res["moved_speed_mae_ms"] = float(np.mean(speed_err)) if speed_err else None
    # quality gate: 4 fault types must be rejected; clean frames must pass
    fr = synth_series(size, 2, seed=900, dt_s=dt_s)
    rej = {kind: (not ch.quality(corrupt(fr[1], kind, 3).scene.dn)["accept"]) for kind in ("blank", "rfi", "saturated", "noise")}
    clean = [ch.quality(f.scene.dn)["accept"] for s in range(6) for f in synth_series(size, 2, seed=300 + s)]
    res["quality_faults_rejected"] = rej; res["clean_frames_accepted"] = float(np.mean(clean))
    # control: static scene (no moving/new ships) must be discarded as redundant
    pl = pipeline_factory(); pl.reset()
    from .ingest import synth_series as ss
    fr = ss(size, 4, seed=77, n_ships=6, n_arrivals=0, anchored_frac=1.0, dt_s=dt_s)
    dec = [pl.process(f.scene, k, dt_s)["decision"] for k, f in enumerate(fr)]
    res["static_control_decisions"] = dec
    return res
