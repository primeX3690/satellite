"""NB-IoT-like random-access uplink to LEO: link budget, Doppler, slotted ALOHA with capture."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sim_common import link_budget as lb


@dataclass
class UplinkConfig:
    f_mhz: float = 1900.0
    bw_hz: float = 180e3
    dev_eirp_dbw: float = -7.0         # 23 dBm, 0 dBi
    sat_gain_dbi: float = 18.0
    t_sys_k: float = 500.0
    snr_req_db: float = -6.0           # with repetition coding
    snr_slope_db: float = 1.5
    capture_db: float = 6.0
    airtime_s: float = 2.0
    channels: int = 8
    dev_tx_power_w: float = 0.2
    doppler_precomp: bool = True
    precomp_err_frac: float = 0.02
    doppler_tol_hz: float = 2000.0
    min_elev_deg: float = 10.0


def slots_per_step(cfg: UplinkConfig, dt: float) -> int:
    return max(1, int(dt // cfg.airtime_s)) * cfg.channels


def doppler_residual_hz(range_rate_mps, cfg: UplinkConfig):
    d = np.abs(lb.doppler_hz(range_rate_mps, cfg.f_mhz * 1e6))
    return d * cfg.precomp_err_frac if cfg.doppler_precomp else d


def link_snr_db(slant_km, cfg: UplinkConfig):
    return lb.snr_db(cfg.dev_eirp_dbw, cfg.sat_gain_dbi, slant_km, cfg.f_mhz, cfg.bw_hz, cfg.t_sys_k)


def contend(dev_ids, sat_ids, slant_km, range_rate, n_slots, cfg: UplinkConfig, rng):
    """One contention round.

    Each attempting device picks a random slot on its serving satellite. Per (sat, slot) group:
    lone sender -> success w.p. logistic(SNR - req) and Doppler OK; multiple senders -> the
    strongest captures if it exceeds the sum of the rest by capture_db AND passes the SNR test.
    Returns boolean success array aligned with dev_ids, plus counts.
    """
    m = len(dev_ids)
    if m == 0:
        return np.zeros(0, bool), 0
    snr = link_snr_db(slant_km, cfg)
    dop_ok = doppler_residual_hz(range_rate, cfg) <= cfg.doppler_tol_hz
    p_ok = 1.0 / (1.0 + np.exp(-(snr - cfg.snr_req_db) / cfg.snr_slope_db))
    link_ok = (rng.random(m) < p_ok) & dop_ok
    slot = rng.integers(0, n_slots, m)
    key = sat_ids.astype(np.int64) * n_slots + slot
    order = np.argsort(key, kind="stable")
    ks = key[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    groups = np.split(order, bounds)
    ok = np.zeros(m, bool)
    collisions = 0
    pw = 10 ** (snr / 10.0)
    for g in groups:
        if len(g) == 1:
            ok[g[0]] = link_ok[g[0]]
        else:
            collisions += 1
            best = g[np.argmax(pw[g])]
            rest = pw[g].sum() - pw[best]
            if pw[best] >= rest * 10 ** (cfg.capture_db / 10.0):
                ok[best] = link_ok[best]
    return ok, collisions
