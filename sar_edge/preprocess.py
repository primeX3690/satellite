"""Calibration, Lee speckle filter, land masking, tiling."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from .ingest import AMP_SCALE


def calibrate_sigma0(dn: np.ndarray, a_const: float = AMP_SCALE) -> np.ndarray:
    """sigma0 = DN^2 / A^2 (linear). A from the product's calibration LUT (constant here)."""
    return (dn.astype(np.float32) / a_const) ** 2


def lee_filter(img: np.ndarray, win: int = 7, looks: int = 4) -> np.ndarray:
    """Classical Lee adaptive speckle filter for multilook intensity."""
    mean = ndi.uniform_filter(img, win)
    sq = ndi.uniform_filter(img * img, win)
    var = np.maximum(sq - mean * mean, 0)
    cu2 = 1.0 / looks
    ci2 = var / np.maximum(mean * mean, 1e-20)
    w = np.clip(1.0 - cu2 / np.maximum(ci2, 1e-9), 0, 1)
    return mean + w * (img - mean)


def land_mask_from_prior(land: np.ndarray | None, shape, dilate: int = 4) -> np.ndarray:
    """On orbit this comes from a coastline database indexed by geolocation; here the scene prior."""
    if land is None:
        return np.zeros(shape, bool)
    return ndi.binary_dilation(land, iterations=dilate)


def tiles(shape, size: int = 256, overlap: int = 32):
    step = size - overlap
    for r0 in range(0, max(shape[0] - overlap, 1), step):
        for c0 in range(0, max(shape[1] - overlap, 1), step):
            yield r0, c0, min(r0 + size, shape[0]), min(c0 + size, shape[1])
