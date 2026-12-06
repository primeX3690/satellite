"""Two-stage onboard ship detector.

Stage 1  CA-CFAR (2-D, integral-image windows) - high-recall candidate generator.
Stage 2  Compact neural classifier on candidate chips (+ shape/clutter statistics), trained to reject
         sea spikes, platforms and land clutter; deployed as an int8-quantised numpy MLP (CPU only,
         no framework dependency on the flight computer).
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from sklearn.neural_network import MLPClassifier

CHIP = 24


# ---------------------------------------------------------------- stage 1: CFAR
def cfar_statistic(img, guard: int = 7, bg: int = 31):
    """x / mean(background ring). Ring = bg x bg window minus guard x guard window."""
    outer = ndi.uniform_filter(img, bg, mode="reflect") * bg * bg
    inner = ndi.uniform_filter(img, guard, mode="reflect") * guard * guard
    n = bg * bg - guard * guard
    mu = (outer - inner) / n
    # robust-ish: second moment for coefficient of variation (clutter texture)
    o2 = ndi.uniform_filter(img * img, bg, mode="reflect") * bg * bg
    i2 = ndi.uniform_filter(img * img, guard, mode="reflect") * guard * guard
    var = np.maximum((o2 - i2) / n - mu * mu, 0)
    cv = np.sqrt(var) / np.maximum(mu, 1e-12)
    pk = ndi.maximum_filter(img, 3)
    return pk / np.maximum(mu, 1e-12), mu, cv


def calibrate_threshold(clutter_stat, pfa: float) -> float:
    """Threshold for a design per-pixel false-alarm probability on target-free clutter."""
    return float(np.quantile(clutter_stat, 1.0 - pfa))


def cfar_candidates(img, thr: float, land_mask=None, guard: int = 7, bg: int = 31, min_px: int = 1, native=None):
    """native=None -> use the C++ kernel when it has been built (identical results, ~10x faster)."""
    from native import opc_dsp
    if native is None:
        native = opc_dsp.available()
    if native:
        return opc_dsp.cfar_candidates(img, thr, land_mask, guard, bg, CHIP // 2)
    stat, mu, cv = cfar_statistic(img, guard, bg)
    m = stat > thr
    m[:CHIP // 2] = m[-CHIP // 2:] = False
    m[:, :CHIP // 2] = m[:, -CHIP // 2:] = False
    if land_mask is not None:
        m &= ~land_mask
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(m, lab, idx)
    coms = ndi.center_of_mass(img, lab, idx)
    peaks = ndi.maximum(img, lab, idx)
    smax = ndi.maximum(stat, lab, idx)
    out = []
    for k in range(n):
        if sizes[k] < min_px:
            continue
        r, c = int(round(coms[k][0])), int(round(coms[k][1]))
        out.append({"r": r, "c": c, "area": float(sizes[k]), "peak": float(peaks[k]), "cfar": float(smax[k]),
                    "mu": float(mu[r, c]), "cv": float(cv[r, c])})
    return out


# ---------------------------------------------------------------- stage 2: chip classifier
def make_chip(img, r, c, mu):
    h = CHIP // 2
    ch = img[r - h:r + h, c - h:c + h]
    if ch.shape != (CHIP, CHIP):
        ch = np.pad(ch, ((0, CHIP - ch.shape[0]), (0, CHIP - ch.shape[1])), mode="edge")
    return 10 * np.log10(np.maximum(ch / max(mu, 1e-12), 1e-3))     # clutter-normalised dB


def features(img, cands):
    if not cands:
        return np.zeros((0, CHIP * CHIP + 6), np.float32)
    X = []
    for d in cands:
        ch = make_chip(img, d["r"], d["c"], d["mu"])
        mask = ch > 6.0
        a = float(mask.sum())
        rr, cc = np.nonzero(mask)
        elong = 0.0
        if len(rr) > 2:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([rr, cc])) + 1e-6 * np.eye(2))
            elong = float(np.sqrt(ev[1] / ev[0]))
        rim = np.concatenate([ch[0], ch[-1], ch[:, 0], ch[:, -1]])
        scal = [10 * np.log10(d["cfar"] + 1e-3), np.log1p(a), elong, d["cv"], rim.mean(), rim.std()]
        X.append(np.concatenate([np.clip(ch, -10, 35).ravel() / 10.0, scal]))
    return np.asarray(X, np.float32)


class ChipClassifier:
    def __init__(self, hidden=(64, 32), seed=0):
        self.net = MLPClassifier(hidden, activation="relu", max_iter=400, random_state=seed,
                                 early_stopping=True, n_iter_no_change=15, alpha=1e-3)
        self.mu = self.sd = None
        self.q = None

    @staticmethod
    def augment(X, y):
        """8x dihedral augmentation of the chip part (scalar features are flip-invariant)."""
        n = CHIP
        ch = X[:, :n * n].reshape(-1, n, n)
        sc = X[:, n * n:]
        outs, ys = [], []
        for k in range(4):
            for fl in (False, True):
                c = np.rot90(ch, k, axes=(1, 2))
                c = c[:, :, ::-1] if fl else c
                outs.append(np.concatenate([c.reshape(len(c), -1), sc], 1)); ys.append(y)
        return np.concatenate(outs), np.concatenate(ys)

    def fit(self, X, y, augment=True):
        if augment:
            X, y = self.augment(X, y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.net.fit((X - self.mu) / self.sd, y)
        self.quantize()
        return self

    def predict_proba_fp32(self, X):
        return self.net.predict_proba((X - self.mu) / self.sd)[:, 1]

    # ---- int8 deployment path (pure numpy, integer matmuls)
    def quantize(self):
        W, B = self.net.coefs_, self.net.intercepts_
        qw, sw = [], []
        for w in W:
            s = np.abs(w).max() / 127.0
            qw.append(np.round(w / s).astype(np.int8)); sw.append(s)
        self.q = {"qw": qw, "sw": sw, "b": B, "in_scale": 6.0 / 127.0}

    def predict_proba_int8(self, X):
        q = self.q
        a = np.clip(np.round(((X - self.mu) / self.sd) / q["in_scale"]), -127, 127).astype(np.int8)
        scale = q["in_scale"]
        for li, (w, s, b) in enumerate(zip(q["qw"], q["sw"], q["b"])):
            acc = a.astype(np.int32) @ w.astype(np.int32)
            z = acc.astype(np.float32) * (scale * s) + b
            if li < len(q["qw"]) - 1:
                z = np.maximum(z, 0)
                m = max(float(z.max()), 1e-6)
                scale = m / 127.0
                a = np.clip(np.round(z / scale), 0, 127).astype(np.int8)
            else:
                return 1.0 / (1.0 + np.exp(-z[:, 0]))

    def model_bytes_int8(self):
        return int(sum(w.size for w in self.q["qw"]) + 4 * sum(b.size for b in self.q["b"]))
