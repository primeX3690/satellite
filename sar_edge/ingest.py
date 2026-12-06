"""SAR scene sources: synthetic maritime scenes with ground truth, and a Sentinel-1 GRD reader.

Synthetic model (statistical, not electromagnetic):
  * sea clutter  : multilook gamma intensity (L looks), wind-patch modulation, range falloff
  * sea spikes   : heavy-tailed bright bursts (breaking waves) -> CFAR false alarms
  * land         : brighter, heavy-textured (K-like) region with a coastline
  * platforms    : fixed bright offshore structures (non-ship decoys)
  * ships        : small bright elongated targets with sidelobe cross, contrast 3-24 dB over clutter
Sentinel-1 (GRD) loading is provided through rasterio when installed; it is exercised only on
synthetic data in the test-suite (no Copernicus access from the build environment).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi

PIXEL_M = 10.0
AMP_SCALE = 3000.0     # DN = amplitude * AMP_SCALE, uint16


@dataclass
class Scene:
    dn: np.ndarray                     # uint16 amplitude DN (GRD-like)
    ships: list = field(default_factory=list)      # dicts: r, c, len_px, contrast_db
    decoys: list = field(default_factory=list)
    land: np.ndarray | None = None
    pixel_m: float = PIXEL_M

    @property
    def intensity(self):
        return (self.dn.astype(np.float32) / AMP_SCALE) ** 2


def _smooth_field(shape, sigma, rng):
    f = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="reflect")
    return (f - f.mean()) / (f.std() + 1e-9)


def synth_scene(size: int = 1024, n_ships: int = 8, seed: int = 0, looks: int = 4, wind: float | None = None,
                land_fraction: float = 0.15, n_decoys: int = 2, spike_density: float = 4e-5) -> Scene:
    rng = np.random.default_rng(seed)
    H = W = size
    wind = rng.uniform(3, 12) if wind is None else wind              # m/s
    sig_db = -23.0 + 1.6 * (wind - 5.0)                               # sea sigma0 (dB), crude GMF-like trend
    base = 10 ** (sig_db / 10)
    rows = np.arange(H)[:, None]
    near_far = 1.0 - 0.25 * (np.arange(W)[None, :] / W)               # range falloff (incidence angle)
    patch = np.exp(0.18 * _smooth_field((H, W), 60, rng))
    mean = base * near_far * patch
    img = mean * rng.gamma(looks, 1.0 / looks, (H, W)).astype(np.float32)

    # sea spikes: sparse bursts with exponential contrast
    n_sp = int(spike_density * H * W * (0.6 + wind / 10))
    for _ in range(n_sp):
        r, c = rng.integers(3, H - 3), rng.integers(3, W - 3)
        s = rng.choice([1, 2, 3])
        amp = 10 ** (rng.exponential(4.0) / 10)
        img[r - s:r + s + 1, c - s:c + s + 1] += mean[r, c] * amp * rng.gamma(2.0, 0.5, (2 * s + 1, 2 * s + 1))

    # land (coastline at one side), K-like texture
    land = np.zeros((H, W), bool)
    if land_fraction > 0:
        edge = _smooth_field((H, W), 120, rng)
        thr = np.quantile(edge, 1 - land_fraction)
        land = edge > thr
        tex = rng.gamma(1.5, 1 / 1.5, (H, W)) * np.exp(0.7 * _smooth_field((H, W), 3, rng))
        img = np.where(land, 10 ** (-9.0 / 10) * tex * rng.gamma(looks, 1.0 / looks, (H, W)), img)

    # platforms (decoys, on sea)
    decoys = []
    for _ in range(n_decoys):
        for _try in range(50):
            r, c = rng.integers(20, H - 20), rng.integers(20, W - 20)
            if not land[max(r - 12, 0):r + 12, max(c - 12, 0):c + 12].any():
                img[r - 1:r + 2, c - 1:c + 2] += mean[r, c] * 10 ** (rng.uniform(18, 26) / 10)
                img[r, c - 8:c + 9] += mean[r, c] * 10 ** (rng.uniform(8, 12) / 10)   # sidelobe cross
                decoys.append({"r": int(r), "c": int(c)})
                break

    # ships
    ships = []
    sea = ~ndi.binary_dilation(land, iterations=8)
    for _ in range(n_ships):
        for _try in range(100):
            r, c = rng.integers(16, H - 16), rng.integers(16, W - 16)
            if sea[r, c] and all(abs(r - s["r"]) + abs(c - s["c"]) > 30 for s in ships + decoys):
                break
        else:
            continue
        length = int(rng.choice([2, 3, 4, 6, 8, 12], p=[0.15, 0.2, 0.2, 0.2, 0.15, 0.1]))
        contrast_db = float(np.clip(rng.normal(13.0, 4.5) + 0.35 * length, 3.5, 26))
        ang = rng.uniform(0, np.pi)
        t = np.linspace(-length / 2, length / 2, max(length * 2, 3))
        pr = np.round(r + np.sin(ang) * t).astype(int); pc = np.round(c + np.cos(ang) * t).astype(int)
        amp = mean[r, c] * 10 ** (contrast_db / 10) * rng.gamma(4.0, 0.25)
        for rr, cc in zip(pr, pc):
            img[rr, cc] += amp
        # cross-shaped sidelobes for strong targets
        if contrast_db > 15:
            img[r, c - 4:c + 5] += amp * 0.05
            img[r - 4:r + 5, c] += amp * 0.05
        # PSF blur (point spread)
        sl = (slice(r - 6, r + 7), slice(c - 6, c + 7))
        img[sl] = ndi.gaussian_filter(img[sl], 0.55)
        ships.append({"r": int(r), "c": int(c), "len_px": length, "contrast_db": contrast_db})

    amp = np.sqrt(np.maximum(img, 0))
    dn = np.clip(amp * AMP_SCALE, 0, 65535).astype(np.uint16)
    return Scene(dn=dn, ships=ships, decoys=decoys, land=land)


def load_sentinel1_grd(path: str):
    """Read a Sentinel-1 GRD measurement GeoTIFF (VV/VH) into uint16 DN. Needs rasterio."""
    try:
        import rasterio
    except ImportError as e:                                      # pragma: no cover
        raise RuntimeError("install rasterio to read Sentinel-1 GeoTIFFs") from e
    with rasterio.open(path) as ds:                               # pragma: no cover
        arr = ds.read(1)
    return Scene(dn=arr.astype(np.uint16))


# ---------------------------------------------------------------------------------------------------------------
# Time series for change detection: static scene structure, independent speckle per revisit, moving/new/departing ships
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Frame:
    scene: "Scene"
    t_s: float
    ships: list           # visible ships: dict(id, r, c, len_px, contrast_db)
    kind: str = "ok"      # ok | blank | rfi | saturated


def synth_series(size=768, n_frames=4, seed=0, n_ships=8, dt_s=90.0, looks=4, wind=6.0, land_fraction=0.15,
                 n_decoys=2, n_arrivals=2, anchored_frac=0.3):
    rng = np.random.default_rng(seed)
    H = W = size
    sig_db = -23.0 + 1.6 * (wind - 5.0)
    base = 10 ** (sig_db / 10)
    near_far = 1.0 - 0.25 * (np.arange(W)[None, :] / W)
    mean = base * near_far * np.exp(0.18 * _smooth_field((H, W), 60, rng))
    edge = _smooth_field((H, W), 120, rng)
    land = edge > np.quantile(edge, 1 - land_fraction)
    tex = np.exp(0.7 * _smooth_field((H, W), 3, rng))
    sea = ~ndi.binary_dilation(land, iterations=8)
    decoys = []
    for _ in range(n_decoys):
        for _try in range(50):
            r, c = int(rng.integers(20, H - 20)), int(rng.integers(20, W - 20))
            if sea[r, c]:
                decoys.append({"r": r, "c": c, "amp": 10 ** (rng.uniform(18, 26) / 10)}); break
    ships = []
    for i in range(n_ships + n_arrivals):
        arrival = i >= n_ships
        for _try in range(200):
            r, c = float(rng.integers(20, H - 20)), float(rng.integers(20, W - 20))
            if sea[int(r), int(c)] and all(abs(r - s["r0"]) + abs(c - s["c0"]) > 40 for s in ships) and all(abs(r - d["r"]) + abs(c - d["c"]) > 30 for d in decoys):
                break
        speed_px = 0.0 if (not arrival and rng.random() < anchored_frac) else rng.uniform(3, 10) / PIXEL_M
        ang = rng.uniform(0, 2 * np.pi)
        vr, vc = speed_px * np.sin(ang), speed_px * np.cos(ang)
        if arrival:                                            # enters from outside the scene during the series
            edge_side = int(rng.integers(0, 4))
            span = n_frames * dt_s
            r, c = {0: (-vr * dt_s * 1.5 if vr > 0 else H + vr * dt_s * 1.5, c), 1: (r, -vc * dt_s * 1.5 if vc > 0 else W + vc * dt_s * 1.5)}.get(edge_side % 2, (r, c))
            vr, vc = (abs(vr) * (1 if r < H / 2 else -1), abs(vc) * (1 if c < W / 2 else -1)) if speed_px > 0 else (0.0, 0.0)
            r = -20.0 if vr > 0 else (H + 20.0 if vr < 0 else r)
            speed_px = max(speed_px, 4 / PIXEL_M) if speed_px == 0 else speed_px
            if vr == 0:
                vr = speed_px
        ships.append(dict(id=i, r0=r, c0=c, vr=vr, vc=vc, len_px=int(rng.choice([3, 4, 6, 8])),
                          contrast_db=float(np.clip(rng.normal(15.0, 3.0), 9.0, 26.0)), arrival=arrival))
    frames = []
    for f in range(n_frames):
        t = f * dt_s
        frng = np.random.default_rng(seed * 7919 + f + 1)
        img = mean * frng.gamma(looks, 1.0 / looks, (H, W)).astype(np.float32)
        n_sp = int(4e-5 * H * W * (0.6 + wind / 10))
        for _ in range(n_sp):
            r, c = int(frng.integers(3, H - 3)), int(frng.integers(3, W - 3)); s = int(frng.choice([1, 2, 3]))
            img[r - s:r + s + 1, c - s:c + s + 1] += mean[r, c] * 10 ** (frng.exponential(4.0) / 10) * frng.gamma(2.0, 0.5, (2 * s + 1, 2 * s + 1))
        img = np.where(land, 10 ** (-9.0 / 10) * tex * frng.gamma(looks, 1.0 / looks, (H, W)), img)
        for d in decoys:
            r, c = d["r"], d["c"]
            img[r - 1:r + 2, c - 1:c + 2] += mean[r, c] * d["amp"]; img[r, c - 8:c + 9] += mean[r, c] * 10 ** (10 / 10)
        vis = []
        for s in ships:
            r, c = s["r0"] + s["vr"] * t, s["c0"] + s["vc"] * t
            ri, ci = int(round(r)), int(round(c))
            if not (16 <= ri < H - 16 and 16 <= ci < W - 16) or land[max(ri - 4, 0):ri + 5, max(ci - 4, 0):ci + 5].any():
                continue
            ang = np.arctan2(s["vr"], s["vc"]) if (s["vr"] or s["vc"]) else 0.0
            tt = np.linspace(-s["len_px"] / 2, s["len_px"] / 2, max(s["len_px"] * 2, 3))
            amp = mean[ri, ci] * 10 ** (s["contrast_db"] / 10) * frng.gamma(4.0, 0.25)
            for rr, cc in zip(np.round(r + np.sin(ang) * tt).astype(int), np.round(c + np.cos(ang) * tt).astype(int)):
                if 0 <= rr < H and 0 <= cc < W:
                    img[rr, cc] += amp
            sl = (slice(ri - 6, ri + 7), slice(ci - 6, ci + 7))
            img[sl] = ndi.gaussian_filter(img[sl], 0.55)
            vis.append(dict(id=s["id"], r=ri, c=ci, len_px=s["len_px"], contrast_db=s["contrast_db"]))
        dn = np.clip(np.sqrt(np.maximum(img, 0)) * AMP_SCALE, 0, 65535).astype(np.uint16)
        frames.append(Frame(Scene(dn=dn, ships=[dict(r=v["r"], c=v["c"], len_px=v["len_px"], contrast_db=v["contrast_db"]) for v in vis],
                                  decoys=[dict(r=d["r"], c=d["c"]) for d in decoys], land=land), t, vis))
    return frames


def corrupt(frame: Frame, kind: str, seed: int = 0) -> Frame:
    """Inject a data-quality fault: blank (dropout block), rfi (bright range lines), saturated (clipped block)."""
    dn = frame.scene.dn.copy(); rng = np.random.default_rng(seed); H, W = dn.shape
    if kind == "blank":
        dn[:, int(W * 0.35):] = 0
    elif kind == "rfi":
        rows = rng.choice(H, int(0.06 * H), replace=False)
        dn[rows, :] = np.clip(dn[rows, :].astype(np.int64) * 6 + 4000, 0, 65535).astype(np.uint16)
    elif kind == "saturated":
        dn[: H // 3, : W // 2] = 65535
    elif kind == "noise":                                   # receiver noise floor swamps the signal: speckle -> few looks
        dn = np.clip(rng.exponential(1.0, dn.shape) * dn.mean() * 0.8, 0, 65535).astype(np.uint16)
    else:
        raise ValueError(kind)
    sc = Scene(dn=dn, ships=frame.scene.ships, decoys=frame.scene.decoys, land=frame.scene.land)
    return Frame(sc, frame.t_s, frame.ships, kind)
