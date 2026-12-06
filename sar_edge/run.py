"""SAR edge benchmark: train on synthetic scenes, evaluate on unseen scenes.

usage: python -m sar_edge.run [--quick]
"""
from __future__ import annotations
import json
import sys
import time
import numpy as np
from . import detector as dt, preprocess as pp, metrics as mt
from .ingest import synth_scene
from .pipeline import SarPipeline


def build_training(n_scenes, size, thr, seed0):
    X, y = [], []
    for i in range(n_scenes):
        sc = synth_scene(size, int(np.random.default_rng(seed0 + i).integers(4, 14)), seed=seed0 + i)
        img = pp.calibrate_sigma0(sc.dn)
        c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(sc.land, img.shape))
        tp, _ = mt.match(c, sc.ships)
        X.append(dt.features(img, c)); y.append(tp)
    return np.concatenate(X), np.concatenate(y).astype(int)


def evaluate(n_train=80, n_test=16, size=1024, quick=False):
    train_size = 512
    if quick:
        n_train, n_test, size, train_size = 24, 6, 768, 512
    t0 = time.time()
    cl = [synth_scene(size, 0, seed=900 + i, n_decoys=0, land_fraction=0.0, spike_density=0) for i in range(3)]
    stats = np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl])
    thr = dt.calibrate_threshold(stats, 1e-5)
    X, y = build_training(n_train, train_size, thr, seed0=2000)
    clf = dt.ChipClassifier().fit(X, y)
    # operating point chosen on a held-out validation set at <=1 false alarm / 100 km^2
    vs, vt, vn, va = [], [], 0, 0.0
    for i in range(8):
        sc = synth_scene(train_size, int(np.random.default_rng(7000 + i).integers(4, 14)), seed=7000 + i)
        img = pp.calibrate_sigma0(sc.dn)
        c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(sc.land, img.shape))
        tp, _ = mt.match(c, sc.ships)
        if c:
            vs += list(clf.predict_proba_int8(dt.features(img, c))); vt += list(tp)
        vn += len(sc.ships); va += mt.area_km2(img.shape)
    _, p_op = mt.recall_at_far(np.array(vs), np.array(vt), vn, va, 1.0)
    p_op = float(min(max(p_op, 0.05), 0.95))
    pipe = SarPipeline(clf, thr, p_thresh=p_op, use_int8=True)

    area = 0.0; n_truth = 0
    rec = {"cfar": [], "fp32": [], "int8": []}
    contrast = {"cfar": [], "int8": []}
    ft_cfar = ft_int8 = 0
    reductions, bytes_down, lat, det_t = [], [], [], []
    raw_bytes_total = 0
    for i in range(n_test):
        sc = synth_scene(size, int(np.random.default_rng(5000 + i).integers(4, 14)), seed=5000 + i)
        img = pp.calibrate_sigma0(sc.dn)
        lm = pp.land_mask_from_prior(sc.land, img.shape)
        cands = dt.cfar_candidates(img, thr, lm)
        area += mt.area_km2(img.shape); n_truth += len(sc.ships)
        # CFAR only: score = cfar statistic
        tp_c, found_c = mt.match(cands, sc.ships)
        rec["cfar"].append(([d["cfar"] for d in cands], tp_c))
        contrast["cfar"] += [(s["contrast_db"], float(f)) for s, f in zip(sc.ships, found_c)]
        X = dt.features(img, cands)
        if len(cands):
            p32 = clf.predict_proba_fp32(X); p8 = clf.predict_proba_int8(X)
        else:
            p32 = p8 = np.zeros(0)
        rec["fp32"].append((list(p32), tp_c)); rec["int8"].append((list(p8), tp_c))
        # full pipeline timing and downlink
        out = pipe.process(sc, budget_bytes=60_000, scene_id=i)
        tp_i, found_i = mt.match(out["detections"], sc.ships)
        contrast["int8"] += [(s["contrast_db"], float(f)) for s, f in zip(sc.ships, found_i)]
        ft_cfar += int((~tp_c).sum()); ft_int8 += int((~tp_i).sum())
        raw = sc.dn.size * 2
        raw_bytes_total += raw
        bytes_down.append(out["downlink_bytes"]); reductions.append(1 - out["downlink_bytes"] / raw)
        lat.append(out["latency_s"]); det_t.append(out["detect_s"])

    def pooled(key):
        s = np.concatenate([np.asarray(a[0], float) for a in rec[key]]); t = np.concatenate([a[1] for a in rec[key]])
        return s, t

    res = {"scenes": n_test, "scene_px": size * size, "ground_truth_ships": n_truth, "area_km2": area,
           "cfar_threshold": thr, "operating_p_threshold": p_op, "classifier_bytes_int8": clf.model_bytes_int8(),
           "train_candidates": int(len(y)), "train_positive_frac": float(y.mean())}
    for key in ("cfar", "fp32", "int8"):
        s, t = pooled(key)
        row = {}
        for far in (0.1, 0.5, 1.0, 2.0):
            r, th = mt.recall_at_far(s, t, n_truth, area, far)
            row[f"recall@{far}FA/100km2"] = round(r, 4)
        res[key] = row
    # cfar candidate recall (upper bound for stage 2)
    s, t = pooled("cfar")
    res["cfar_candidate_recall"] = float(t.sum() / n_truth)
    res["cfar_false_alarms_per_scene"] = ft_cfar / n_test
    res["pipeline_false_alarms_per_scene"] = ft_int8 / n_test
    res["pipeline_recall_by_contrast"] = mt.recall_by_contrast(contrast["int8"])
    res["cfar_recall_by_contrast"] = mt.recall_by_contrast(contrast["cfar"])
    res["downlink_bytes_mean"] = float(np.mean(bytes_down))
    res["data_reduction_vs_image_product_mean"] = float(np.mean(reductions))
    res["data_reduction_vs_image_product_min"] = float(np.min(reductions))
    res["latency_s_per_scene_mean"] = float(np.mean(lat))
    res["throughput_Mpx_per_s"] = float(size * size / 1e6 / np.mean(det_t))
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def main():
    r = evaluate(quick="--quick" in sys.argv)
    print(json.dumps(r, indent=2, default=float))


if __name__ == "__main__":
    main()


def quick_pipeline(n_train: int = 14, size: int = 512, seed0: int = 3000):
    """Small trained pipeline for demos/tests (seconds, not minutes)."""
    cl = [synth_scene(size, 0, seed=910 + i, n_decoys=0, land_fraction=0.0, spike_density=0) for i in range(2)]
    stats = np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl])
    thr = dt.calibrate_threshold(stats, 1e-5)
    X, y = build_training(n_train, size, thr, seed0=seed0)
    clf = dt.ChipClassifier().fit(X, y)
    return SarPipeline(clf, thr, p_thresh=0.7, use_int8=True)


def insight_pipeline(n_scene: int = 30, n_series: int = 12, size: int = 512, seed0: int = 4000, hard_negatives: bool = False, **hn_kw):
    """Pipeline trained on BOTH synthetic generators (static scenes + revisit series) for robustness to scene variation.
    hard_negatives=True trains with mined ghost candidates instead (sar_edge/hardneg.py; kwargs are forwarded to it)."""
    if hard_negatives:
        from .hardneg import train_with_hard_negatives
        return train_with_hard_negatives(n_scene=n_scene, n_series=n_series, size=size, seed0=seed0, **hn_kw)[0]
    from .ingest import synth_series
    cl = [synth_scene(size, 0, seed=930 + i, n_decoys=0, land_fraction=0.0, spike_density=0) for i in range(2)]
    stats = np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl])
    thr = dt.calibrate_threshold(stats, 1e-5)
    X, y = build_training(n_scene, size, thr, seed0=seed0)
    Xs, ys = [X], [y]
    for s in range(n_series):
        for f in synth_series(size, 3, seed=seed0 + 500 + s, n_ships=int(np.random.default_rng(s).integers(4, 12))):
            img = pp.calibrate_sigma0(f.scene.dn)
            c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(f.scene.land, img.shape))
            tp, _ = mt.match(c, f.scene.ships)
            Xs.append(dt.features(img, c)); ys.append(tp.astype(int))
    clf = dt.ChipClassifier().fit(np.concatenate(Xs), np.concatenate(ys))
    return SarPipeline(clf, thr, p_thresh=0.5, use_int8=True)
