// orbital-prime native kernels (C++17, C ABI). All arrays are caller-owned, row-major, contiguous.
#ifndef OPC_DSP_H
#define OPC_DSP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- CA-CFAR statistic: stat = max3x3(img) / mean(background ring); also ring mean and coefficient of variation.
// guard and bg must be odd, guard < bg. 'reflect' boundary handling (matches scipy.ndimage).
int opc_cfar_statistic(const float *img, int h, int w, int guard, int bg, float *stat, float *mu, float *cv);

// ---- thresholding + 8-connected components (labelled in raster order) + per-component descriptors.
// land_mask may be NULL. Returns number of candidates written (<= cap), or -1 on bad arguments.
typedef struct {
    int32_t r, c;
    float area, peak, cfar, mu, cv;
} opc_candidate_t;
int opc_cfar_candidates(const float *img, int h, int w, const float *stat, const float *mu, const float *cv,
                        float thr, const uint8_t *land_mask, int border, opc_candidate_t *out, int cap);

// ---- conjunction coarse screening. rs: (S,T,3), rd: (D,T,3) positions in km.
// Writes (s,d,t,dist) for every sample with dist < thr_km. An apogee/perigee filter skips pairs whose
// radius ranges cannot come within thr_km (exact: uses the ephemeris' own min/max radius).
// Returns hit count; if more than cap hits exist returns -(hit count) so the caller can retry with a larger cap.
int64_t opc_screen_coarse(const double *rs, int S, const double *rd, int D, int T, double thr_km,
                          int32_t *out_s, int32_t *out_d, int32_t *out_t, double *out_dist, int64_t cap);

// ---- batched RK4 propagator (two-body + optional J2). x0: (K,6) km, km/s -> out: (K,nsteps+1,6).
void opc_rk4_batch(const double *x0, int K, int nsteps, double dt, int use_j2, double *out);

#ifdef __cplusplus
}
#endif
#endif
