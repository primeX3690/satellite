import tempfile
import numpy as np
import pytest
from sar_edge import cnn, detector as dt, preprocess as pp, metrics as mt
from sar_edge.ingest import synth_scene
from sar_edge.run import build_training, SarPipeline


def test_backprop_matches_numerical_gradients():
    # verifies: REQ-SAR-12
    m = cnn.CNN(4, 6, seed=1); rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (6, 1, 24, 24)); y = rng.integers(0, 2, 6).astype(float)
    _, g = m.grads(x, y)
    for k in ("w1", "b1", "w2", "b2", "w3", "b3"):
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in m.p[k].shape); e = 1e-5
            m.p[k][idx] += e; lp, _ = m.grads(x, y); m.p[k][idx] -= 2 * e; lm, _ = m.grads(x, y); m.p[k][idx] += e
            assert g[k][idx] == pytest.approx((lp - lm) / (2 * e), rel=1e-4, abs=1e-9)


@pytest.fixture(scope="module")
def trained():
    cl = synth_scene(512, 0, seed=900, n_decoys=0, land_fraction=0.0, spike_density=0)
    thr = dt.calibrate_threshold(dt.cfar_statistic(pp.calibrate_sigma0(cl.dn))[0].ravel(), 1e-5)
    X, y = build_training(16, 512, thr, seed0=2100)
    Xt, yt = build_training(6, 512, thr, seed0=2900)
    C, yc = cnn.augment_chips(cnn.chips_from_features(X), y)
    model = cnn.CNN(8, 16, seed=0).fit(C, yc, epochs=14)
    return model, X, y, Xt, yt, thr


def test_onnx_export_matches_numpy_and_int8_agrees(trained):
    # verifies: REQ-SAR-13
    model, X, y, Xt, yt, _ = trained
    ox = cnn.to_onnx(model)
    with tempfile.TemporaryDirectory() as wd:
        ox8 = cnn.quantize_int8(ox, cnn.chips_from_features(X)[::2], wd)
    clf = cnn.OnnxChipClassifier(ox, ox8)
    p_np = model.forward(cnn.chips_from_features(Xt).astype(np.float64))
    assert np.abs(clf.predict_proba_fp32(Xt) - p_np).max() < 1e-5               # ONNX Runtime reproduces the trained network
    assert np.mean((clf.predict_proba_int8(Xt) > 0.5) == (clf.predict_proba_fp32(Xt) > 0.5)) > 0.95
    acc = np.mean((p_np > 0.5) == yt)
    assert acc > max(yt.mean(), 1 - yt.mean())                                  # better than the majority-class baseline
    assert len(ox) < 20_000                                                     # a few kB: fits any flight computer


def test_structured_pruning_shrinks_model_and_keeps_accuracy(trained):
    # verifies: REQ-SAR-13
    model, X, y, Xt, yt, _ = trained
    C, yc = cnn.augment_chips(cnn.chips_from_features(X), y)
    base_acc = np.mean((model.forward(cnn.chips_from_features(Xt).astype(np.float64)) > 0.5) == yt)
    m2 = cnn.CNN(8, 16); m2.p = {k: v.copy() for k, v in model.p.items()}
    m2.prune(0.5).fit(C, yc, epochs=6, lr=1e-3)
    assert m2.n_params < 0.4 * model.n_params and m2.p["w1"].shape[0] == 4 and m2.p["w2"].shape[:2] == (8, 4)
    acc = np.mean((m2.forward(cnn.chips_from_features(Xt).astype(np.float64)) > 0.5) == yt)
    assert acc >= base_acc - 0.05
    assert len(cnn.to_onnx(m2)) < 0.6 * len(cnn.to_onnx(model))


def test_onnx_classifier_is_a_drop_in_for_the_sar_pipeline(trained):
    # verifies: REQ-SAR-13
    model, X, y, Xt, yt, thr = trained
    clf = cnn.OnnxChipClassifier(cnn.to_onnx(model))
    pipe = SarPipeline(clf, thr, p_thresh=0.5, use_int8=True)
    sc = synth_scene(768, 8, seed=6100)
    out = pipe.process(sc, budget_bytes=60_000)
    tp, found = mt.match(out["detections"], sc.ships)
    assert found.sum() >= 5 and out["downlink_bytes"] < 0.02 * sc.dn.size * 2
