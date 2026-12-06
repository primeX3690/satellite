"""End-to-end onboard SAR processing chain + core.App wrapper."""
from __future__ import annotations
import time
import numpy as np
from core.app import App, Cost
from . import detector as dt, preprocess as pp, triage, downlink as dl


class SarPipeline:
    def __init__(self, clf: dt.ChipClassifier, cfar_thr: float, p_thresh: float = 0.5, use_int8: bool = True):
        self.clf, self.cfar_thr, self.p_thresh, self.use_int8 = clf, cfar_thr, p_thresh, use_int8

    def detect(self, scene):
        img = pp.calibrate_sigma0(scene.dn)
        lm = pp.land_mask_from_prior(scene.land, img.shape)
        cands = dt.cfar_candidates(img, self.cfar_thr, lm)
        if not cands:
            return [], cands
        X = dt.features(img, cands)
        p = self.clf.predict_proba_int8(X) if self.use_int8 else self.clf.predict_proba_fp32(X)
        for d, pi in zip(cands, p):
            d["p"] = float(pi); d["score"] = float(pi)
        return [d for d in cands if d["p"] >= self.p_thresh], cands

    def process(self, scene, budget_bytes: int, scene_id: int = 0, with_thumb: bool = True):
        t0 = time.perf_counter()
        dets, cands = self.detect(scene)
        t_det = time.perf_counter() - t0
        chips = [dl.encode_chip(dl.extract_chip(scene.dn, d["r"], d["c"])) for d in dets]
        sizes = [len(c) + 13 + 8 for c in chips]
        thumb = dl.thumbnail(scene.dn) if with_thumb else b""
        budget = max(budget_bytes - len(thumb) - 16, 0)
        chosen, used = triage.select(dets, sizes, budget)
        packets = []
        for seq, i in enumerate(chosen):
            packets += dl.packetize(dets[i], chips[i], scene_id, seq)
        down_bytes = sum(len(p) for p in packets) + len(thumb)
        return {"detections": dets, "candidates": cands, "packets": packets, "downlink_bytes": down_bytes,
                "thumb_bytes": len(thumb), "latency_s": time.perf_counter() - t0, "detect_s": t_det,
                "n_selected": len(chosen)}


class SarProcessingApp(App):
    """Runs when a scene is queued; cost scales with scene size. Defers under power pressure."""
    name = "sar_proc"
    priority = 4
    period_s = 60.0

    def __init__(self, pipeline: SarPipeline, scene_source, budget_bytes=40_000):
        super().__init__()
        self.pipe, self.source, self.budget = pipeline, scene_source, budget_bytes
        self.queue: list = []
        self.results: list = []
        self.sid = 0

    def cost(self):
        return Cost(22.0, 600.0, 0) if self.queue else Cost(0.5, 5, 0)

    def step(self, ctx):
        if not self.queue:
            return
        sc = self.queue.pop(0)
        r = self.pipe.process(sc, self.budget, self.sid); self.sid += 1
        self.results.append((ctx.t, r))
        ctx.bus.publish("sar.detections", r)
