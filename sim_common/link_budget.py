"""RF link-budget primitives."""
from __future__ import annotations
import numpy as np

C = 299_792_458.0
K_DBW = -228.6          # Boltzmann, dBW/K/Hz


def fspl_db(d_km, f_mhz):
    return 32.44 + 20 * np.log10(np.maximum(d_km, 1e-6)) + 20 * np.log10(f_mhz)


def doppler_hz(range_rate_mps, f_hz):
    return -np.asarray(range_rate_mps) / C * f_hz


def noise_dbw(bw_hz, t_sys_k):
    return K_DBW + 10 * np.log10(t_sys_k) + 10 * np.log10(bw_hz)


def rx_power_dbw(eirp_dbw, g_rx_dbi, loss_db):
    return eirp_dbw + g_rx_dbi - loss_db


def snr_db(eirp_dbw, g_rx_dbi, d_km, f_mhz, bw_hz, t_sys_k, extra_loss_db=2.0):
    loss = fspl_db(d_km, f_mhz) + extra_loss_db
    return rx_power_dbw(eirp_dbw, g_rx_dbi, loss) - noise_dbw(bw_hz, t_sys_k)


def shannon_rate_bps(snr_db_, bw_hz, efficiency=0.6):
    return efficiency * bw_hz * np.log2(1 + 10 ** (np.asarray(snr_db_) / 10))


def range_rate_mps(sat_r, sat_v, site_r):
    """Range rate (m/s) from km, km/s vectors in a common rotating-consistent frame."""
    rho = sat_r - site_r
    return np.sum(rho * sat_v, axis=-1) / np.linalg.norm(rho, axis=-1) * 1000.0
