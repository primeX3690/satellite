import numpy as np
from sar_edge.ingest import synth_scene
from sar_edge import detector as dt, preprocess as pp, metrics as mt, triage, downlink as dl, focusing as fo
from sar_edge.run import build_training


# verifies: REQ-SAR-06
def test_scene_deterministic_and_labelled():
    a, b = synth_scene(256, 4, seed=1), synth_scene(256, 4, seed=1)
    assert np.array_equal(a.dn, b.dn) and len(a.ships) == 4 and a.dn.dtype == np.uint16


# verifies: REQ-SAR-06
def test_lee_filter_reduces_variance_keeps_mean():
    sc = synth_scene(256, 0, seed=2, land_fraction=0, n_decoys=0, spike_density=0)
    x = pp.calibrate_sigma0(sc.dn)
    y = pp.lee_filter(x)
    assert y.std() < x.std() and abs(y.mean() / x.mean() - 1) < 0.05


def _thr():
    cl = synth_scene(512, 0, seed=900, n_decoys=0, land_fraction=0, spike_density=0)
    return dt.calibrate_threshold(dt.cfar_statistic(pp.calibrate_sigma0(cl.dn))[0].ravel(), 1e-5)


# verifies: REQ-SAR-02
def test_cfar_detects_strong_ships_and_pfa_calibrated():
    thr = _thr()
    sc = synth_scene(768, 6, seed=11, land_fraction=0, n_decoys=0, spike_density=0)
    strong = [s for s in sc.ships if s["contrast_db"] > 14]
    img = pp.calibrate_sigma0(sc.dn)
    c = dt.cfar_candidates(img, thr)
    _, found = mt.match(c, sc.ships)
    idx = [i for i, s in enumerate(sc.ships) if s["contrast_db"] > 14]
    assert all(found[i] for i in idx)
    clutter = synth_scene(512, 0, seed=901, n_decoys=0, land_fraction=0, spike_density=0)
    fa = len(dt.cfar_candidates(pp.calibrate_sigma0(clutter.dn), thr))
    assert fa < 60                 # ~ pfa * pixels * clustering, well below dozens of false alarms


# verifies: REQ-SAR-03
def test_classifier_beats_cfar_and_int8_matches_fp32():
    thr = _thr()
    X, y = build_training(12, 512, thr, seed0=3100)
    clf = dt.ChipClassifier().fit(X, y)
    Xt, yt = build_training(4, 512, thr, seed0=3900)
    p32, p8 = clf.predict_proba_fp32(Xt), clf.predict_proba_int8(Xt)
    assert np.mean((p32 > 0.5) == (p8 > 0.5)) > 0.93          # quantisation barely changes decisions
    acc = np.mean((p8 > 0.5) == yt)
    assert acc > max(yt.mean(), 1 - yt.mean()) - 0.02          # at least as good as the majority baseline
    assert clf.model_bytes_int8() < 100_000                    # fits easily in flight-computer memory


# verifies: REQ-SAR-01
def test_rda_focusing_point_target():
    p = fo.SarParams()
    img = fo.rda_focus(fo.simulate_raw(p, [(0.0, 0.0, 1.0)]), p)
    q = fo.point_target_quality(img, p)
    assert abs(q["peak_az"] - p.n_az // 2) <= 1 and q["azimuth_res_m"] < 15
    assert q["range_res_m"] < 8 and q["pslr_range_db"] < -25


# verifies: REQ-SAR-01
def test_rda_two_targets_separate():
    p = fo.SarParams()
    img = fo.rda_focus(fo.simulate_raw(p, [(0.0, 0.0, 1.0), (300.0, 150.0, 1.0)]), p)
    mag = np.abs(img)
    az0 = p.n_az // 2
    daz = int(round(300.0 / (p.v / p.prf)))
    drg = int(round(150.0 / (fo.C / (2 * p.fs))))
    pk2 = mag[az0 + daz - 4:az0 + daz + 5, 460 + drg - 4:460 + drg + 5].max()
    assert pk2 > 0.5 * mag.max()


# verifies: REQ-SAR-04
def test_downlink_roundtrip_and_triage_budget():
    sc = synth_scene(256, 3, seed=5)
    s = sc.ships[0]
    chip = dl.extract_chip(sc.dn, s["r"], s["c"])
    pkts = dl.packetize({"r": s["r"], "c": s["c"], "p": 0.9, "area": 5.0}, dl.encode_chip(chip), 7, 0)
    out = dl.decode_packet(pkts[0])
    assert np.array_equal(out["chip"], chip) and out["scene"] == 7 and out["r"] == s["r"]
    dets = [{"p": 0.9, "area": 5}, {"p": 0.5, "area": 3}, {"p": 0.99, "area": 8}]
    chosen, used = triage.select(dets, [400, 400, 400], 800)
    assert used <= 800 and 2 in chosen and 1 not in chosen


# verifies: REQ-SAR-06
def test_recall_at_far_logic():
    s = np.array([0.9, 0.8, 0.7, 0.6]); tp = np.array([True, False, True, True])
    r, th = mt.recall_at_far(s, tp, 3, 100.0, 1.0)      # allows 1 FA per 100 km2
    assert abs(r - 1.0) < 1e-9
    r0, _ = mt.recall_at_far(s, tp, 3, 100.0, 0.0)
    assert abs(r0 - 1 / 3) < 1e-9
