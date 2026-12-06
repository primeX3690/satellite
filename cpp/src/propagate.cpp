#include "opc_dsp.h"

#include <cmath>

namespace {
constexpr double MU = 398600.4418;      // km^3/s^2
constexpr double RE_EQ = 6378.137;      // km, equatorial radius (J2 reference)
constexpr double J2 = 1.08262668e-3;

inline void accel(const double *r, bool j2, double *a) {
    const double rn2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const double rn = std::sqrt(rn2);
    const double k = -MU / (rn2 * rn);
    a[0] = k * r[0]; a[1] = k * r[1]; a[2] = k * r[2];
    if (j2) {
        const double z2 = (r[2] / rn) * (r[2] / rn);
        const double f = 1.5 * J2 * MU * RE_EQ * RE_EQ / (rn2 * rn2 * rn);
        a[0] += f * r[0] * (5.0 * z2 - 1.0);
        a[1] += f * r[1] * (5.0 * z2 - 1.0);
        a[2] += f * r[2] * (5.0 * z2 - 3.0);
    }
}

inline void deriv(const double *s, bool j2, double *d) {
    d[0] = s[3]; d[1] = s[4]; d[2] = s[5];
    accel(s, j2, d + 3);
}
}  // namespace

extern "C" void opc_rk4_batch(const double *x0, int K, int nsteps, double dt, int use_j2, double *out) {
    const bool j2 = use_j2 != 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < K; ++k) {
        double x[6], k1[6], k2[6], k3[6], k4[6], tmp[6];
        for (int i = 0; i < 6; ++i) { x[i] = x0[static_cast<size_t>(k) * 6 + i]; out[(static_cast<size_t>(k) * (nsteps + 1)) * 6 + i] = x[i]; }
        for (int n = 0; n < nsteps; ++n) {
            deriv(x, j2, k1);
            for (int i = 0; i < 6; ++i) tmp[i] = x[i] + 0.5 * dt * k1[i];
            deriv(tmp, j2, k2);
            for (int i = 0; i < 6; ++i) tmp[i] = x[i] + 0.5 * dt * k2[i];
            deriv(tmp, j2, k3);
            for (int i = 0; i < 6; ++i) tmp[i] = x[i] + dt * k3[i];
            deriv(tmp, j2, k4);
            for (int i = 0; i < 6; ++i) x[i] = x[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            double *o = out + (static_cast<size_t>(k) * (nsteps + 1) + (n + 1)) * 6;
            for (int i = 0; i < 6; ++i) o[i] = x[i];
        }
    }
}
