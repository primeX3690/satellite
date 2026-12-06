// Self-contained unit tests for the C++ kernels (no framework dependency).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "opc_dsp.h"

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

static int reflect(int i, int n) { return i < 0 ? -i - 1 : (i >= n ? 2 * n - i - 1 : i); }

// verifies: REQ-SAR-05
static void test_cfar_vs_naive() {
    const int h = 40, w = 50, G = 5, B = 15;
    std::mt19937 g(1);
    std::exponential_distribution<float> ex(1.0f);
    std::vector<float> img(h * w), stat(h * w), mu(h * w), cv(h * w);
    for (auto &v : img) v = ex(g);
    CHECK(opc_cfar_statistic(img.data(), h, w, G, B, stat.data(), mu.data(), cv.data()) == 0);
    double worst = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double so = 0, si = 0, so2 = 0, si2 = 0;
            for (int dy = -B / 2; dy <= B / 2; ++dy)
                for (int dx = -B / 2; dx <= B / 2; ++dx) {
                    const double v = img[reflect(y + dy, h) * w + reflect(x + dx, w)];
                    so += v; so2 += v * v;
                    if (std::abs(dy) <= G / 2 && std::abs(dx) <= G / 2) { si += v; si2 += v * v; }
                }
            const double n = B * B - G * G, m = (so - si) / n, var = std::max((so2 - si2) / n - m * m, 0.0);
            float pk = -1e30f;
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) pk = std::max(pk, img[reflect(y + dy, h) * w + reflect(x + dx, w)]);
            worst = std::max(worst, std::abs(mu[y * w + x] - m) / m);
            worst = std::max(worst, std::abs(stat[y * w + x] - pk / m) / (pk / m));
            worst = std::max(worst, std::abs(cv[y * w + x] - std::sqrt(var) / m) / (std::sqrt(var) / m));
        }
    CHECK(worst < 1e-4);
    CHECK(opc_cfar_statistic(img.data(), h, w, 4, B, stat.data(), mu.data(), cv.data()) == -1);   // even guard rejected
}

// verifies: REQ-SAR-05
static void test_candidates() {
    const int h = 64, w = 64;
    std::vector<float> img(h * w, 1.0f), stat(h * w), mu(h * w), cv(h * w);
    img[30 * w + 30] = 200.0f; img[30 * w + 31] = 150.0f; img[31 * w + 31] = 100.0f;   // one 8-connected blob
    img[20 * w + 50] = 300.0f;                                                         // a second target
    opc_cfar_statistic(img.data(), h, w, 7, 21, stat.data(), mu.data(), cv.data());
    opc_candidate_t c[16];
    int n = opc_cfar_candidates(img.data(), h, w, stat.data(), mu.data(), cv.data(), 8.0f, nullptr, 12, c, 16);
    CHECK(n == 2);
    CHECK(c[0].r == 20 && c[0].c == 50);          // raster-order labelling: row 20 before row 30
    CHECK(std::abs(c[1].r - 30) <= 1 && std::abs(c[1].c - 31) <= 1 && c[1].area >= 3.0f);
    std::vector<uint8_t> land(h * w, 0);
    for (int x = 0; x < w; ++x) for (int y = 25; y < 35; ++y) land[y * w + x] = 1;
    n = opc_cfar_candidates(img.data(), h, w, stat.data(), mu.data(), cv.data(), 8.0f, land.data(), 12, c, 16);
    CHECK(n == 1);                                // blob masked by land
    CHECK(opc_cfar_candidates(nullptr, h, w, stat.data(), mu.data(), cv.data(), 8.0f, nullptr, 12, c, 16) == -1);
}

// verifies: REQ-GW-07
static void test_screen_vs_bruteforce() {
    const int S = 5, D = 40, T = 60;
    std::mt19937 g(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> rs(S * T * 3), rd(D * T * 3);
    for (int s = 0; s < S; ++s) for (int t = 0; t < T; ++t) { rs[(s * T + t) * 3] = 7000 + 5 * t; rs[(s * T + t) * 3 + 1] = 50.0 * s; rs[(s * T + t) * 3 + 2] = 0; }
    for (int d = 0; d < D; ++d) for (int t = 0; t < T; ++t) for (int k = 0; k < 3; ++k) rd[(d * T + t) * 3 + k] = (k == 0 ? 7000 + 5 * t : 0) + 60.0 * u(g) * (k == 1 ? 3 : 1) + (k == 1 ? 30.0 * d : 0);
    std::vector<int32_t> os(100000), od(100000), ot(100000);
    std::vector<double> dist(100000);
    const double thr = 120.0;
    int64_t n = opc_screen_coarse(rs.data(), S, rd.data(), D, T, thr, os.data(), od.data(), ot.data(), dist.data(), 100000);
    int64_t ref = 0;
    for (int s = 0; s < S; ++s) for (int d = 0; d < D; ++d) for (int t = 0; t < T; ++t) {
        double q = 0; for (int k = 0; k < 3; ++k) { double dd = rs[(s * T + t) * 3 + k] - rd[(d * T + t) * 3 + k]; q += dd * dd; }
        if (std::sqrt(q) < thr) ++ref;
    }
    CHECK(n == ref && n > 0);
    CHECK(opc_screen_coarse(rs.data(), S, rd.data(), D, T, thr, os.data(), od.data(), ot.data(), dist.data(), 3) == -ref);   // overflow signalled
}

// verifies: REQ-GW-07
static void test_rk4() {
    const double r0 = 6978.137, v0 = std::sqrt(398600.4418 / r0);
    double x0[6] = {r0, 0, 0, 0, v0, 0};
    const double period = 2 * M_PI * std::sqrt(r0 * r0 * r0 / 398600.4418);
    const int steps = static_cast<int>(period);
    std::vector<double> out(static_cast<size_t>(steps + 1) * 6);
    opc_rk4_batch(x0, 1, steps, 1.0, 0, out.data());
    auto energy = [](const double *s) { return 0.5 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]) - 398600.4418 / std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); };
    const double e0 = energy(out.data()), e1 = energy(&out[static_cast<size_t>(steps) * 6]);
    CHECK(std::abs((e1 - e0) / e0) < 1e-9);                                // two-body energy conserved
    CHECK(std::abs(out[static_cast<size_t>(steps) * 6] - r0) < 0.5);       // returns near start after one period
    // J2 on: equatorial orbit stays equatorial; inclined orbit gets out-of-plane acceleration
    double xi[6] = {r0, 0, 0, 0, v0 * std::cos(0.9), v0 * std::sin(0.9)};
    std::vector<double> o2(static_cast<size_t>(steps + 1) * 6);
    opc_rk4_batch(xi, 1, steps, 1.0, 1, o2.data());
    double h0[3] = {xi[1] * xi[5] - xi[2] * xi[4], xi[2] * xi[3] - xi[0] * xi[5], xi[0] * xi[4] - xi[1] * xi[3]};
    const double *s = &o2[static_cast<size_t>(steps) * 6];
    double h1[3] = {s[1] * s[5] - s[2] * s[4], s[2] * s[3] - s[0] * s[5], s[0] * s[4] - s[1] * s[3]};
    CHECK(std::abs(h1[0] - h0[0]) + std::abs(h1[1] - h0[1]) > 1.0);        // J2 precesses the orbit plane
    CHECK(std::abs(std::sqrt(h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]) / std::sqrt(h0[0]*h0[0]+h0[1]*h0[1]+h0[2]*h0[2]) - 1) < 1e-3);
}

int main() {
    test_cfar_vs_naive();
    test_candidates();
    test_screen_vs_bruteforce();
    test_rk4();
    std::printf("%d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
