"""Optical-payload cloud screening: discard cloudy frames/tiles in orbit, downlink only usable imagery.

(SAR sees through cloud; this serves the optical camera of a multi-sensor satellite and the 'cloud cover' filtering
requirement.) Rule-based multispectral test: clouds are bright, spectrally white and bright in NIR; sea is dark; land has
low NIR/blue contrast. Synthetic scenes include soft cloud edges and shadows.
"""
from __future__ import annotations
import zlib
import numpy as np
from scipy import ndimage as ndi


def synth_optical(size: int = 512, cloud_cover: float = 0.4, seed: int = 0):
    rng = np.random.default_rng(seed)
    H = W = size

    def field(sig):
        f = ndi.gaussian_filter(rng.standard_normal((H, W)), sig, mode="reflect")
        return (f - f.mean()) / f.std()
    land = field(70) > 0.2
    tex = 0.06 * field(2.0)
    rgb = np.where(land[..., None], np.array([0.22, 0.28, 0.14]), np.array([0.04, 0.10, 0.22])).astype(float)
    nir = np.where(land, 0.45, 0.02)
    rgb = rgb + tex[..., None]; nir = nir + 0.5 * tex
    f = 0.7 * field(35) + 0.3 * field(10)
    thr = np.quantile(f, 1 - cloud_cover) if cloud_cover > 0 else np.inf
    alpha = np.clip((f - thr) / 0.25 + 0.5, 0, 1) if cloud_cover > 0 else np.zeros((H, W))
    truth = alpha > 0.5
    shadow = ndi.shift(truth.astype(float), (10, 14), order=1) * (1 - alpha)
    rgb = rgb * (1 - 0.45 * shadow[..., None]); nir = nir * (1 - 0.45 * shadow)
    cloud_rgb = np.clip(np.array([0.92, 0.93, 0.95]) + 0.04 * field(6)[..., None], 0, 1)
    rgb = rgb * (1 - alpha[..., None]) + cloud_rgb * alpha[..., None]
    nir = nir * (1 - alpha) + 0.85 * alpha
    rgb = np.clip(rgb + rng.normal(0, 0.005, rgb.shape), 0, 1)
    return rgb.astype(np.float32), np.clip(nir, 0, 1).astype(np.float32), truth


def cloud_mask(rgb: np.ndarray, nir: np.ndarray, min_px: int = 25) -> np.ndarray:
    b = rgb.mean(axis=-1)
    white = rgb.max(axis=-1) - rgb.min(axis=-1)
    m = (b > 0.5) & (white < 0.14) & (nir > 0.5)
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, np.arange(1, n + 1))
        m = np.isin(lab, np.flatnonzero(sizes >= min_px) + 1)
    return ndi.binary_dilation(m, iterations=2)


def iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def triage(rgb, nir, frame_discard=0.7, tile=64, clear_max=0.1):
    """Decide what to downlink. Returns dict(decision, cloud_fraction, tiles=[(r, c, bytes)], bytes, raw_bytes)."""
    m = cloud_mask(rgb, nir)
    frac = float(m.mean()); H, W = m.shape
    raw = rgb.size  # 1 byte/sample (8-bit) raw frame
    if frac > frame_discard:
        return {"decision": "discard_cloudy", "cloud_fraction": frac, "tiles": [], "bytes": 0, "raw_bytes": raw}
    tiles, total = [], 0
    for r in range(0, H - tile + 1, tile):
        for c in range(0, W - tile + 1, tile):
            if m[r:r + tile, c:c + tile].mean() <= clear_max:
                blob = zlib.compress((rgb[r:r + tile, c:c + tile] * 255).astype(np.uint8).tobytes(), 6)
                tiles.append((r, c, len(blob))); total += len(blob) + 6
    return {"decision": "downlink_clear_tiles" if tiles else "discard_no_clear_tiles", "cloud_fraction": frac, "tiles": tiles,
            "bytes": total, "raw_bytes": raw}
