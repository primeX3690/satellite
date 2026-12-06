"""Range-Doppler Algorithm (RDA) SAR focusing on simulated stripmap raw data.

Chain: range compression (matched filter) -> azimuth FFT -> RCMC -> azimuth matched filter -> IFFT.
Simulator parameters are C-band, spaceborne-class (scaled window to run on a laptop CPU).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

C = 299_792_458.0


@dataclass
class SarParams:
    fc: float = 5.405e9
    bw: float = 40e6
    tp: float = 10e-6
    fs: float = 48e6
    prf: float = 1400.0
    v: float = 7100.0
    r0: float = 850e3
    n_az: int = 2048
    n_rg: int = 1400
    ant_len: float = 10.0

    @property
    def lam(self): return C / self.fc
    @property
    def kr(self): return self.bw / self.tp
    @property
    def ka(self): return 2 * self.v ** 2 / (self.lam * self.r0)
    @property
    def ta(self): return 0.886 * self.lam * self.r0 / (self.ant_len * self.v)


def simulate_raw(p: SarParams, targets, noise_db: float = -30.0, seed: int = 0):
    """targets: list of (az_offset_m, rg_offset_m, amplitude). Returns raw (n_az, n_rg) complex64."""
    rng = np.random.default_rng(seed)
    eta = (np.arange(p.n_az) - p.n_az / 2) / p.prf
    tau = 2 * p.r0 / C + (np.arange(p.n_rg) - p.n_rg / 2) / p.fs
    raw = np.zeros((p.n_az, p.n_rg), np.complex64)
    for az_m, rg_m, a in targets:
        eta0 = az_m / p.v
        r_t = p.r0 + rg_m
        R = np.sqrt(r_t ** 2 + (p.v * (eta - eta0)) ** 2)                 # (n_az,)
        dly = 2 * R / C
        t = tau[None, :] - dly[:, None]
        env = (np.abs(t) < p.tp / 2)
        phase = np.pi * p.kr * t ** 2 - 4 * np.pi * R[:, None] / p.lam
        w_az = np.sinc((eta - eta0) / p.ta * 1.0) ** 2 * (np.abs(eta - eta0) < p.ta / 2)
        raw += (a * env * np.exp(1j * phase) * w_az[:, None]).astype(np.complex64)
    n = (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape)) * 10 ** (noise_db / 20) / np.sqrt(2)
    return raw + n.astype(np.complex64)


def range_compress(raw, p: SarParams):
    t = np.arange(-p.tp / 2, p.tp / 2, 1 / p.fs)
    ref = np.exp(1j * np.pi * p.kr * t ** 2) * np.hanning(len(t)) ** 0.5
    REF = np.conj(np.fft.fft(ref, raw.shape[1]))
    return np.fft.ifft(np.fft.fft(raw, axis=1) * REF[None, :], axis=1)


def rda_focus(raw, p: SarParams):
    rc = range_compress(raw, p)
    S = np.fft.fftshift(np.fft.fft(rc, axis=0), axes=0)
    f_eta = (np.arange(p.n_az) - p.n_az / 2) * p.prf / p.n_az
    # RCMC: shift each Doppler line back by dR(f) = lam^2 R0 f^2 / (8 v^2) via range-frequency phase ramp
    dR = p.lam ** 2 * p.r0 * f_eta ** 2 / (8 * p.v ** 2)
    f_r = np.fft.fftfreq(p.n_rg, 1 / p.fs)
    Sr = np.fft.fft(S, axis=1) * np.exp(1j * 4 * np.pi * f_r[None, :] * dR[:, None] / C)
    S = np.fft.ifft(Sr, axis=1)
    Haz = np.exp(-1j * np.pi * f_eta ** 2 / p.ka)[:, None]
    img = np.fft.ifft(np.fft.ifftshift(S * Haz, axes=0), axis=0)
    return img


def point_target_quality(img, p: SarParams):
    """Peak position, -3 dB resolution (m) in range/azimuth, and peak sidelobe ratio (dB)."""
    mag = np.abs(img)
    a, r = np.unravel_index(np.argmax(mag), mag.shape)
    pk = mag[a, r]

    def width(profile, dx):
        half = pk / np.sqrt(2)
        i = int(np.argmax(profile))
        lo = i
        while lo > 0 and profile[lo] > half: lo -= 1
        hi = i
        while hi < len(profile) - 1 and profile[hi] > half: hi += 1
        return (hi - lo) * dx

    rg_res = width(mag[a, :], C / (2 * p.fs))
    az_res = width(mag[:, r], p.v / p.prf)
    prof = mag[a, :] / pk
    i = int(np.argmax(prof)); m = prof.copy(); m[max(i - 4, 0):i + 5] = 0
    return {"peak_az": int(a), "peak_rg": int(r), "range_res_m": rg_res, "azimuth_res_m": az_res,
            "pslr_range_db": float(20 * np.log10(m.max() + 1e-12))}
