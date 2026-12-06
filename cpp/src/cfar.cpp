#include "opc_dsp.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {

// scipy 'reflect' (half-sample symmetric) index mapping; valid for |overshoot| < n.
inline int reflect(int i, int n) {
    if (i < 0) return -i - 1;
    if (i >= n) return 2 * n - i - 1;
    return i;
}

// Mean over a size x size window centred on each pixel via padded summed-area tables (double precision).
void box_mean(const std::vector<double> &src, int h, int w, int size, std::vector<double> &out) {
    const int m = size / 2;
    const int ph = h + 2 * m, pw = w + 2 * m;
    std::vector<double> sat(static_cast<size_t>(ph + 1) * (pw + 1), 0.0);
    for (int y = 0; y < ph; ++y) {
        const int sy = reflect(y - m, h);
        double row = 0.0;
        for (int x = 0; x < pw; ++x) {
            row += src[static_cast<size_t>(sy) * w + reflect(x - m, w)];
            sat[static_cast<size_t>(y + 1) * (pw + 1) + (x + 1)] = sat[static_cast<size_t>(y) * (pw + 1) + (x + 1)] + row;
        }
    }
    const double inv = 1.0 / (static_cast<double>(size) * size);
    out.resize(static_cast<size_t>(h) * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t a = static_cast<size_t>(y) * (pw + 1) + x;
            const size_t b = static_cast<size_t>(y + size) * (pw + 1) + x;
            const double s = sat[b + size] - sat[b] - sat[a + size] + sat[a];
            out[static_cast<size_t>(y) * w + x] = s * inv;
        }
    }
}

void max3(const float *img, int h, int w, std::vector<float> &out) {
    out.resize(static_cast<size_t>(h) * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float m = -INFINITY;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = reflect(y + dy, h);
                for (int dx = -1; dx <= 1; ++dx) m = std::max(m, img[static_cast<size_t>(yy) * w + reflect(x + dx, w)]);
            }
            out[static_cast<size_t>(y) * w + x] = m;
        }
    }
}

struct DSU {
    std::vector<int> p;
    explicit DSU(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int find(int a) {
        while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; }
        return a;
    }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a != b) p[std::max(a, b)] = std::min(a, b);   // smaller index (earlier raster pixel) becomes root
    }
};

}  // namespace

extern "C" {

int opc_cfar_statistic(const float *img, int h, int w, int guard, int bg, float *stat, float *mu, float *cv) {
    if (!img || !stat || !mu || !cv || h <= 0 || w <= 0 || guard < 1 || bg <= guard || (guard % 2) == 0 || (bg % 2) == 0 ||
        bg / 2 >= h || bg / 2 >= w)
        return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<double> x(n), x2(n);
    for (size_t i = 0; i < n; ++i) { x[i] = img[i]; x2[i] = static_cast<double>(img[i]) * img[i]; }
    std::vector<double> mo, mi, mo2, mi2;
    box_mean(x, h, w, bg, mo);
    box_mean(x, h, w, guard, mi);
    box_mean(x2, h, w, bg, mo2);
    box_mean(x2, h, w, guard, mi2);
    std::vector<float> pk;
    max3(img, h, w, pk);
    const double nb = static_cast<double>(bg) * bg, ng = static_cast<double>(guard) * guard, nr = nb - ng;
    for (size_t i = 0; i < n; ++i) {
        const double m = (mo[i] * nb - mi[i] * ng) / nr;
        const double ex2 = (mo2[i] * nb - mi2[i] * ng) / nr;
        const double var = std::max(ex2 - m * m, 0.0);
        mu[i] = static_cast<float>(m);
        cv[i] = static_cast<float>(std::sqrt(var) / std::max(m, 1e-12));
        stat[i] = static_cast<float>(pk[i] / std::max(m, 1e-12));
    }
    return 0;
}

int opc_cfar_candidates(const float *img, int h, int w, const float *stat, const float *mu, const float *cv, float thr,
                        const uint8_t *land_mask, int border, opc_candidate_t *out, int cap) {
    if (!img || !stat || !mu || !cv || !out || h <= 0 || w <= 0 || cap < 0 || border < 0) return -1;
    const size_t n = static_cast<size_t>(h) * w;
    std::vector<uint8_t> m(n, 0);
    for (int y = border; y < h - border; ++y)
        for (int x = border; x < w - border; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if (stat[i] > thr && !(land_mask && land_mask[i])) m[i] = 1;
        }
    DSU dsu(n);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if (!m[i]) continue;
            // 8-connectivity: unite with already-visited neighbours (W, NW, N, NE)
            if (x > 0 && m[i - 1]) dsu.unite(static_cast<int>(i), static_cast<int>(i - 1));
            if (y > 0) {
                const size_t u = i - w;
                if (m[u]) dsu.unite(static_cast<int>(i), static_cast<int>(u));
                if (x > 0 && m[u - 1]) dsu.unite(static_cast<int>(i), static_cast<int>(u - 1));
                if (x + 1 < w && m[u + 1]) dsu.unite(static_cast<int>(i), static_cast<int>(u + 1));
            }
        }
    // label in raster order of first pixel (matches scipy.ndimage.label)
    std::vector<int> lab_of_root(n, -1);
    std::vector<int> label(n, -1);
    int nlab = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!m[i]) continue;
        const int r = dsu.find(static_cast<int>(i));
        if (lab_of_root[r] < 0) lab_of_root[r] = nlab++;
        label[i] = lab_of_root[r];
    }
    struct Acc { double sum = 0, sy = 0, sx = 0, peak = -INFINITY, smax = -INFINITY; double cnt = 0; };
    std::vector<Acc> acc(static_cast<size_t>(nlab));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if (label[i] < 0) continue;
            Acc &a = acc[static_cast<size_t>(label[i])];
            const double v = img[i];
            a.sum += v; a.sy += v * y; a.sx += v * x; a.cnt += 1.0;
            a.peak = std::max(a.peak, v);
            a.smax = std::max(a.smax, static_cast<double>(stat[i]));
        }
    int written = 0;
    for (int k = 0; k < nlab && written < cap; ++k) {
        const Acc &a = acc[static_cast<size_t>(k)];
        // intensity-weighted centre of mass, rounded half-to-even exactly like Python's round()
        const int r = static_cast<int>(std::nearbyint(a.sy / a.sum));
        const int c = static_cast<int>(std::nearbyint(a.sx / a.sum));
        const size_t idx = static_cast<size_t>(r) * w + c;
        out[written++] = {r, c, static_cast<float>(a.cnt), static_cast<float>(a.peak), static_cast<float>(a.smax), mu[idx], cv[idx]};
    }
    return written;
}

}  // extern "C"
