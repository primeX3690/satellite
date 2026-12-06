"""Kalman filtering for debris tracking and covariance-based collision probability.

* LinearKF   - generic linear Kalman filter (Joseph form) for constant-velocity tracks and sensor smoothing.
* DebrisEKF  - extended Kalman filter on the ECI state [r, v] with two-body + J2 dynamics (state transition matrix by
               central finite differences of the RK4 propagator), range / azimuth / elevation measurements of the debris
               relative to the host satellite. Fuses a (poor) catalogue prior with onboard sensor measurements.
* pc_foster  - 2-D encounter-plane collision probability (Foster) by Gauss-Legendre quadrature over the hard-body disc.
"""
from __future__ import annotations
import numpy as np
from . import maneuver as mv


# ------------------------------------------------------------------------------- generic linear KF
class LinearKF:
    def __init__(self, x0, P0, F, H, Q, R):
        self.x, self.P, self.F, self.H, self.Q, self.R = np.asarray(x0, float), np.asarray(P0, float), F, H, Q, R

    def predict(self, F=None, Q=None):
        F = self.F if F is None else F; Q = self.Q if Q is None else Q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x

    def update(self, z):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(len(self.x)); A = I - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T                  # Joseph form: stays symmetric positive-definite
        return float(y @ np.linalg.solve(S, y))                       # NIS


def cv_model(dt, q, r_pos, dim=2):
    """Constant-velocity model for `dim` position axes; q = acceleration noise PSD, r_pos = position meas. std."""
    F1 = np.array([[1, dt], [0, 1]]); Q1 = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    F = np.kron(np.eye(dim), F1); Q = np.kron(np.eye(dim), Q1)
    H = np.kron(np.eye(dim), np.array([[1.0, 0.0]])); R = np.eye(dim) * r_pos ** 2
    return F, H, Q, R


# ------------------------------------------------------------------------------- orbit EKF
def propagate_with_stm(x, dt, native=None):
    """Nominal state at t+dt and 6x6 state transition matrix (central differences on the RK4 propagator)."""
    dp, dv = 1e-3, 1e-6
    states = np.tile(x, (13, 1))
    for i in range(6):
        h = dp if i < 3 else dv
        states[1 + 2 * i, i] += h; states[2 + 2 * i, i] -= h
    n = max(int(np.ceil(dt / 2.0)), 1)                     # integer number of equal steps so that exactly dt is propagated
    traj = mv.rk4_batch(states, dt, dt=dt / n, native=native)[:, -1, :]
    Phi = np.zeros((6, 6))
    for i in range(6):
        h = dp if i < 3 else dv
        Phi[:, i] = (traj[1 + 2 * i] - traj[2 + 2 * i]) / (2 * h)
    return traj[0], Phi


def radec_range(d):
    rho = np.linalg.norm(d)
    return np.array([rho, np.arctan2(d[1], d[0]), np.arcsin(np.clip(d[2] / rho, -1, 1))])


def meas_jacobian(d):
    rho = np.linalg.norm(d); rxy2 = d[0] ** 2 + d[1] ** 2; rxy = np.sqrt(rxy2)
    H = np.zeros((3, 3))
    H[0] = d / rho
    H[1] = [-d[1] / rxy2, d[0] / rxy2, 0.0]
    H[2] = [-d[0] * d[2] / (rho ** 2 * rxy), -d[1] * d[2] / (rho ** 2 * rxy), rxy / rho ** 2]
    return H


class DebrisEKF:
    def __init__(self, x0, P0, t0, sigma_rho_km=0.03, sigma_ang_rad=8.7e-4, q_acc=4e-14, native=None):    # q_acc: (2e-7 km/s^2)^2, size of unmodelled acceleration (RK4+J2 vs SGP4)
        self.x, self.P, self.t = np.asarray(x0, float).copy(), np.asarray(P0, float).copy(), float(t0)
        self.R = np.diag([sigma_rho_km ** 2, sigma_ang_rad ** 2, sigma_ang_rad ** 2])
        self.q, self.native = q_acc, native
        self.nis: list[float] = []

    def predict_to(self, t):
        dt = t - self.t
        if abs(dt) < 1e-9:
            return
        xn, Phi = propagate_with_stm(self.x, dt, self.native) if dt > 0 else (None, None)
        if dt < 0:
            raise ValueError("EKF only propagates forward")
        G = np.zeros((6, 3)); G[:3] = 0.5 * dt ** 2 * np.eye(3); G[3:] = dt * np.eye(3)           # white acceleration noise
        self.x, self.P, self.t = xn, Phi @ self.P @ Phi.T + self.q * G @ G.T * 1.0, float(t)
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, t, host_state, z):
        """z = measured [range km, azimuth rad, elevation rad] of debris relative to the host (ECI-aligned sensor frame)."""
        self.predict_to(t)
        d = self.x[:3] - host_state[:3]
        zhat = radec_range(d)
        y = np.asarray(z) - zhat
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
        H = np.zeros((3, 6)); H[:, :3] = meas_jacobian(d)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        A = np.eye(6) - K @ H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        self.nis.append(float(y @ np.linalg.solve(S, y)))


def rtn_to_eci_cov(r, v, sig_r, sig_v):
    """Diagonal RTN position/velocity sigmas -> 6x6 ECI covariance."""
    R, T, N = mv.rtn_frame(r, v)
    M = np.stack([R, T, N], axis=1)
    P = np.zeros((6, 6)); P[:3, :3] = M @ np.diag(np.square(sig_r)) @ M.T; P[3:, 3:] = M @ np.diag(np.square(sig_v)) @ M.T
    return P


# ------------------------------------------------------------------------------- collision probability
def encounter_plane(v_rel, r_host):
    ev = v_rel / np.linalg.norm(v_rel)
    e1 = np.cross(ev, r_host); e1 /= np.linalg.norm(e1)
    e2 = np.cross(ev, e1)
    return np.stack([e1, e2])                                         # (2,3)


_GL = np.polynomial.legendre.leggauss(48)


def pc_foster(miss_xy, cov2, radius_km):
    """P(|X| <= radius) for X ~ N(miss_xy, cov2) in the encounter plane (2-D Gaussian integral over the hard-body disc)."""
    cov2 = np.asarray(cov2, float)
    Ci = np.linalg.inv(cov2); norm = 1.0 / (2 * np.pi * np.sqrt(np.linalg.det(cov2)))
    xr, wr = _GL
    r = 0.5 * radius_km * (xr + 1); w_r = 0.5 * radius_km * wr
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    X = r[:, None] * np.cos(th)[None, :] - miss_xy[0]; Y = r[:, None] * np.sin(th)[None, :] - miss_xy[1]
    q = Ci[0, 0] * X * X + 2 * Ci[0, 1] * X * Y + Ci[1, 1] * Y * Y
    f = norm * np.exp(-0.5 * q) * r[:, None]
    return float(np.sum(f.sum(axis=1) * (2 * np.pi / len(th))* w_r))


def equivalent_sigma(cov2):
    """Isotropic sigma with the same 2-D covariance determinant (feeds the scalar planner)."""
    return float(np.linalg.det(np.asarray(cov2)) ** 0.25)


def conjunction_geometry(x_deb, P_deb, x_host, P_host=None):
    """Miss vector, 2x2 encounter-plane covariance and relative speed from debris/host states at TCA."""
    d = x_deb[:3] - x_host[:3]; vrel = x_deb[3:] - x_host[3:]
    B = encounter_plane(vrel, x_host[:3])
    Pc_ = P_deb[:3, :3] + (P_host[:3, :3] if P_host is not None else 0.0)
    return B @ d, B @ Pc_ @ B.T, float(np.linalg.norm(vrel))


# ------------------------------------------------------------------------------- end-to-end encounter assessment
def assess_encounter(host_rec, deb_rec, tca, rng, prior_age_s=600.0, sig_prior_r=(0.2, 1.0, 0.2), sig_prior_v=(2e-4, 1e-3, 2e-4),
                     radar_range_km=300.0, meas_dt=5.0, sigma_rho_km=0.03, sigma_ang_rad=8.7e-4, hard_body_m=10.0, use_measurements=True):
    """Catalogue prior (age `prior_age_s`, RTN sigmas) optionally refined by onboard radar; returns estimate, covariance and Pc."""
    from sim_common.orbit import propagate

    def state(rec, t):
        r, v = propagate([rec], np.array([float(t)])); return np.hstack([r[0, 0], v[0, 0]])
    t0 = tca - prior_age_s
    truth0 = state(deb_rec, t0)
    P0 = rtn_to_eci_cov(truth0[:3], truth0[3:], sig_prior_r, sig_prior_v)
    x0 = truth0 + rng.multivariate_normal(np.zeros(6), P0)
    ekf = DebrisEKF(x0, P0, t0, sigma_rho_km, sigma_ang_rad)
    n_meas = 0
    if use_measurements:
        for t in np.arange(tca - 120.0, tca - 4.0, meas_dt):
            h, d = state(host_rec, t), state(deb_rec, t)
            rho = np.linalg.norm(d[:3] - h[:3])
            if rho > radar_range_km:
                continue
            z = radec_range(d[:3] - h[:3]) + rng.normal(0, [sigma_rho_km, sigma_ang_rad, sigma_ang_rad])
            ekf.update(t, h, z); n_meas += 1
    ekf.predict_to(tca)
    host_t, deb_t = state(host_rec, tca), state(deb_rec, tca)
    miss_est, cov2, vrel = conjunction_geometry(ekf.x, ekf.P, host_t)
    miss_true, _, _ = conjunction_geometry(deb_t, ekf.P, host_t)
    e6 = ekf.x - deb_t
    e2 = miss_est - miss_true
    return {"miss_est": miss_est, "miss_true": miss_true, "cov2": cov2, "pc": pc_foster(miss_est, cov2, hard_body_m / 1000.0),
            "sigma_eq_km": equivalent_sigma(cov2), "err_pos_km": float(np.linalg.norm(e6[:3])), "err_plane_km": float(np.linalg.norm(e2)),
            "nees6": float(e6 @ np.linalg.solve(ekf.P, e6)), "nees2": float(e2 @ np.linalg.solve(cov2, e2)), "n_meas": n_meas,
            "true_miss_km": float(np.linalg.norm(miss_true)), "vrel_kms": vrel,
            "x_deb": ekf.x.copy(), "P_deb": ekf.P.copy(), "x_host": host_t, "tca_s": float(tca)}


def monte_carlo(host_rec, deb_rec, tca, trials=30, seed=0, pc_threshold=1e-4, **kw):
    rng = np.random.default_rng(seed)
    out = {}
    for name, use in (("catalogue_only", False), ("catalogue_plus_radar", True)):
        rs = [assess_encounter(host_rec, deb_rec, tca, rng, use_measurements=use, **kw) for _ in range(trials)]
        out[name] = {"pc_median": float(np.median([r["pc"] for r in rs])), "pc_max": float(np.max([r["pc"] for r in rs])),
                     "err_plane_km_median": float(np.median([r["err_plane_km"] for r in rs])),
                     "sigma_eq_km_median": float(np.median([r["sigma_eq_km"] for r in rs])),
                     "mean_nees6": float(np.mean([r["nees6"] for r in rs])), "mean_nees2": float(np.mean([r["nees2"] for r in rs])),
                     "maneuver_rate": float(np.mean([r["pc"] > pc_threshold for r in rs])), "true_miss_km": rs[0]["true_miss_km"],
                     "n_meas": rs[0]["n_meas"]}
    return out
