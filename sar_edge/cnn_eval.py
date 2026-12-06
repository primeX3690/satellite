"""Train, export, quantise and prune the CNN chip classifier; compare with the int8 MLP on unseen synthetic scenes."""
from __future__ import annotations
import os
import tempfile
import time
import numpy as np
from . import cnn, detector as dt, preprocess as pp, metrics as mt
from .ingest import synth_scene
from .run import build_training


def evaluate(n_train=60, n_test=12, size=1024, epochs=22, quick=False, seed=0):
    if quick:
        n_train, n_test, size, epochs = 24, 6, 768, 14
    t0 = time.time()
    cl = [synth_scene(512, 0, seed=900 + i, n_decoys=0, land_fraction=0.0, spike_density=0) for i in range(3)]
    thr = dt.calibrate_threshold(np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl]), 1e-5)
    X, y = build_training(n_train, 512, thr, seed0=2000)
    mlp = dt.ChipClassifier().fit(X, y)
    C, yc = cnn.augment_chips(cnn.chips_from_features(X), y)
    model = cnn.CNN(8, 16, seed=seed).fit(C, yc, epochs=epochs, seed=seed)
    # test set
    test = []
    for i in range(n_test):
        sc = synth_scene(size, int(np.random.default_rng(5000 + i).integers(4, 14)), seed=5000 + i)
        img = pp.calibrate_sigma0(sc.dn)
        c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(sc.land, img.shape))
        tp, _ = mt.match(c, sc.ships)
        test.append((dt.features(img, c) if c else np.zeros((0, dt.CHIP ** 2 + 6), np.float32), tp, len(sc.ships), mt.area_km2(img.shape)))
    Xt = np.concatenate([t[0] for t in test]); tpt = np.concatenate([t[1] for t in test]); n_truth = sum(t[2] for t in test); area = sum(t[3] for t in test)
    Ct = cnn.chips_from_features(Xt)

    def rec(scores):
        return {f"recall@{far}FA/100km2": round(mt.recall_at_far(scores, tpt, n_truth, area, far)[0], 4) for far in (0.5, 1.0, 2.0)}

    res = {"train_chips": int(len(y)), "test_candidates": int(len(tpt)), "mlp_int8_numpy": rec(mlp.predict_proba_int8(Xt)),
           "mlp_bytes_int8": mlp.model_bytes_int8()}
    with tempfile.TemporaryDirectory() as wd:
        ox = cnn.to_onnx(model)
        calib = cnn.chips_from_features(X)[::3]
        ox8 = cnn.quantize_int8(ox, calib, wd)
        clf = cnn.OnnxChipClassifier(ox, ox8)
        p_np = model.forward(Ct.astype(np.float64)); p32 = clf.predict_proba_fp32(Xt); p8 = clf.predict_proba_int8(Xt)
        res["cnn_params"] = model.n_params
        res["onnx_vs_numpy_max_abs_diff"] = float(np.abs(p_np - p32).max())
        res["cnn_fp32_onnx"] = rec(p32); res["cnn_int8_onnx"] = rec(p8)
        res["int8_decision_agreement"] = float(np.mean((p32 > 0.5) == (p8 > 0.5)))
        res["onnx_bytes_fp32"], res["onnx_bytes_int8"] = len(ox), len(ox8)
        res["latency_ms_per_chip_fp32"] = cnn.latency_ms_per_chip(clf.s32, Ct[:256])
        res["latency_ms_per_chip_int8"] = cnn.latency_ms_per_chip(clf.s8, Ct[:256])
        pruned = []
        for keep in (0.75, 0.5, 0.25):
            m2 = cnn.CNN(8, 16, seed=seed); m2.p = {k: v.copy() for k, v in model.p.items()}
            m2.prune(keep).fit(C, yc, epochs=max(epochs // 3, 4), lr=1e-3, seed=seed)
            c2 = cnn.OnnxChipClassifier(cnn.to_onnx(m2))
            pruned.append({"keep": keep, "params": m2.n_params, "onnx_bytes": c2.bytes32, **rec(c2.predict_proba_fp32(Xt)),
                           "latency_ms_per_chip": cnn.latency_ms_per_chip(c2.s32, Ct[:256])})
        res["pruned"] = pruned
    res["wall_s"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    import json, sys
    print(json.dumps(evaluate(quick="--quick" in sys.argv), indent=1))
