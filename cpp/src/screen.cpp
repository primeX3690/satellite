#include "opc_dsp.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" int64_t opc_screen_coarse(const double *rs, int S, const double *rd, int D, int T, double thr_km, int32_t *out_s,
                                     int32_t *out_d, int32_t *out_t, double *out_dist, int64_t cap) {
    if (!rs || !rd || S <= 0 || D <= 0 || T <= 0 || thr_km <= 0.0) return 0;
    const double thr2 = thr_km * thr_km;
    auto radius_range = [T](const double *p, int n, std::vector<double> &lo, std::vector<double> &hi) {
        lo.assign(static_cast<size_t>(n), INFINITY);
        hi.assign(static_cast<size_t>(n), 0.0);
        for (int i = 0; i < n; ++i)
            for (int t = 0; t < T; ++t) {
                const double *q = p + (static_cast<size_t>(i) * T + t) * 3;
                const double r = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                lo[static_cast<size_t>(i)] = std::min(lo[static_cast<size_t>(i)], r);
                hi[static_cast<size_t>(i)] = std::max(hi[static_cast<size_t>(i)], r);
            }
    };
    std::vector<double> slo, shi, dlo, dhi;
    radius_range(rs, S, slo, shi);
    radius_range(rd, D, dlo, dhi);

    int64_t count = 0;
    // Collect per-satellite results then merge, so output order is deterministic (s, d, t ascending).
    std::vector<std::vector<std::pair<std::pair<int32_t, int32_t>, double>>> per_s(static_cast<size_t>(S));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int s = 0; s < S; ++s) {
        auto &hits = per_s[static_cast<size_t>(s)];
        const double *ps = rs + static_cast<size_t>(s) * T * 3;
        for (int d = 0; d < D; ++d) {
            if (dlo[static_cast<size_t>(d)] > shi[static_cast<size_t>(s)] + thr_km || dhi[static_cast<size_t>(d)] < slo[static_cast<size_t>(s)] - thr_km)
                continue;                                    // apogee/perigee filter
            const double *pd = rd + static_cast<size_t>(d) * T * 3;
            for (int t = 0; t < T; ++t) {
                const double dx = ps[3 * t] - pd[3 * t], dy = ps[3 * t + 1] - pd[3 * t + 1], dz = ps[3 * t + 2] - pd[3 * t + 2];
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < thr2) hits.push_back({{d, t}, std::sqrt(d2)});
            }
        }
    }
    for (int s = 0; s < S; ++s) count += static_cast<int64_t>(per_s[static_cast<size_t>(s)].size());
    if (count > cap) return -count;
    int64_t k = 0;
    for (int s = 0; s < S; ++s)
        for (const auto &h : per_s[static_cast<size_t>(s)]) {
            out_s[k] = s; out_d[k] = h.first.first; out_t[k] = h.first.second; out_dist[k] = h.second;
            ++k;
        }
    return count;
}
