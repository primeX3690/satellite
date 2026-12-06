"""Hard-negative mining for the SAR chip classifier (reduces the 'ghost' detections that become false NEW/DEPARTED events).

Method (all on simulated scenes - the same procedure applies unchanged to real chips):
  1. train a base classifier on ordinary scenes + revisit series;
  2. run it on a *separate mining set* rendered with rougher seas (higher spike density, wider wind range) and harvest every candidate that is NOT a
     ship but scores p >= `mine_p` (the ghosts the deployed detector would actually emit);
  3. add them `repeat` times to the training set (sklearn's MLP has no sample weights, so replication is the weighting) and retrain;
  4. repeat for `rounds` rounds, mining with the newest model each time.
Static platforms ("decoys") are excluded from the negatives: they are optically indistinguishable from anchored ships, and are
handled by the tracker (static objects stay silent) - labelling them 0 would only teach the net to be inconsistent.
"""
from __future__ import annotations
import numpy as np
from . import detector as dt, preprocess as pp, metrics as mt
from .ingest import synth_scene, synth_series
from .pipeline import SarPipeline


def _label(scene, cands, thr_decoy_px=10.0):
    """(is_ship, is_decoy) flags for CFAR candidates."""
    tp, _ = mt.match(cands, scene.ships)
    dec = np.zeros(len(cands), bool)
    for i, d in enumerate(cands):
        if not tp[i] and any(np.hypot(d["r"] - x["r"], d["c"] - x["c"]) <= thr_decoy_px for x in getattr(scene, "decoys", [])):
            dec[i] = True
    return tp.astype(int), dec


def _harvest(scenes, thr):
    Xs, ys = [], []
    for sc in scenes:
        img = pp.calibrate_sigma0(sc.dn)
        c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(sc.land, img.shape))
        if not c:
            continue
        y, dec = _label(sc, c)
        X = dt.features(img, c)
        Xs.append(X[~dec]); ys.append(y[~dec])
    return (np.concatenate(Xs), np.concatenate(ys)) if Xs else (np.zeros((0, 1)), np.zeros(0, int))


def training_scenes(n_scene, n_series, size, seed0):
    out = []
    for i in range(n_scene):
        out.append(synth_scene(size, int(np.random.default_rng(seed0 + i).integers(4, 14)), seed=seed0 + i))
    for s in range(n_series):
        out += [f.scene for f in synth_series(size, 3, seed=seed0 + 500 + s, n_ships=int(np.random.default_rng(s).integers(4, 12)))]
    return out


def mining_scenes(n, size, seed0):
    """Rougher clutter than the base set: more sea spikes, windier seas."""
    rng = np.random.default_rng(seed0)
    out = []
    for i in range(n):
        out.append(synth_scene(size, int(rng.integers(3, 12)), seed=seed0 + i, spike_density=float(rng.choice([4e-5, 8e-5, 1.6e-4])),
                               wind=float(rng.uniform(3, 12))))
    return out


def train_with_hard_negatives(n_scene=60, n_series=24, n_mine=40, size=512, seed0=4000, mine_seed0=9000, rounds=2, mine_p=0.3, repeat=4,
                              p_thresh=0.5, verbose=False):
    cl = [synth_scene(size, 0, seed=930 + i, n_decoys=0, land_fraction=0.0, spike_density=0) for i in range(2)]
    stats = np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl])
    thr = dt.calibrate_threshold(stats, 1e-5)
    X, y = _harvest(training_scenes(n_scene, n_series, size, seed0), thr)
    clf = dt.ChipClassifier().fit(X, y)
    log = [dict(round=0, n_train=int(len(y)), n_neg_added=0)]
    Xm, ym = _harvest(mining_scenes(n_mine, size, mine_seed0), thr)         # mined once; re-scored with each new model
    for r in range(1, rounds + 1):
        p = clf.predict_proba_fp32(Xm)
        hard = (ym == 0) & (p >= mine_p)
        Xh = np.repeat(Xm[hard], repeat, axis=0); yh = np.zeros(len(Xh), int)
        Xp, yp = Xm[ym == 1], ym[ym == 1]                    # the mining set's ships join as positives (rough-sea examples)
        X = np.concatenate([X, Xh, Xp]); y = np.concatenate([y, yh, yp])
        clf = dt.ChipClassifier().fit(X, y)
        log.append(dict(round=r, n_train=int(len(y)), n_neg_added=int(hard.sum()), mined_negatives=int((ym == 0).sum())))
        if verbose:
            print(log[-1], flush=True)
    return SarPipeline(clf, thr, p_thresh=p_thresh, use_int8=True), log


def ghost_and_recall(sp, n_series=8, size=768, seed0=100, dt_s=90.0, p=0.6):
    """Ghost detections per frame (non-ship, non-decoy, p >= `p`) and ship recall at the same threshold, on held-out series."""
    ghosts = frames = tp = truth = 0
    for s in range(n_series):
        for f in synth_series(size, 5, seed=seed0 + s, dt_s=dt_s):
            _, c = sp.detect(f.scene)
            c = [d for d in c if d["p"] >= p]
            flag, dec = _label(f.scene, c)
            ghosts += int(((flag == 0) & ~dec).sum()); frames += 1
            _, found = mt.match(c, f.scene.ships)
            tp += int(found.sum()); truth += len(f.scene.ships)
    return dict(ghosts_per_frame=ghosts / frames, recall=tp / max(truth, 1), frames=frames, truth=truth)
