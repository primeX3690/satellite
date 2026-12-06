/* orbital-prime flight core: budgets, FDIR, scheduler, executive. Static allocation only, no libc heap. */
#ifndef OPC_CORE_H
#define OPC_CORE_H

#include <stddef.h>
#include <stdint.h>
#include "opc_bus.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPC_MAX_APPS 16u

/* ---------------------------------------------------------------- budgets */
typedef struct {
    double battery_wh, solar_w, base_load_w, cpu_ms_per_s, soc_reserve;
    double thermal_cap_j_per_k, thermal_rad_w_per_k, thermal_env_nom_k, thermal_limit_k, charge_eff;
} opc_budget_cfg_t;

typedef struct {
    opc_budget_cfg_t cfg;
    double energy_wh, temp_k, dt;
    int sunlit;
    double power_w, cpu_ms;
    uint64_t dl_bytes, dl_avail;
    int use_min_soc_override;
    double min_soc_override;
    double solar_scale, extra_load_w;
} opc_budgets_t;

void opc_budget_cfg_default(opc_budget_cfg_t *c);
void opc_budgets_init(opc_budgets_t *b, const opc_budget_cfg_t *cfg, double soc0);
void opc_budgets_begin_tick(opc_budgets_t *b, double dt, int sunlit, uint64_t dl_avail);
double opc_budgets_soc(const opc_budgets_t *b);
int opc_budgets_can_run(const opc_budgets_t *b, double power_w, double cpu_ms, uint64_t dl_bytes);
void opc_budgets_commit(opc_budgets_t *b, double power_w, double cpu_ms, uint64_t dl_bytes);
void opc_budgets_end_tick(opc_budgets_t *b);

/* ---------------------------------------------------------------- FDIR */
typedef enum { OPC_MODE_NOMINAL = 0, OPC_MODE_DEGRADED = 1, OPC_MODE_SAFE = 2 } opc_mode_t;

typedef struct {
    opc_mode_t mode;
    double soc_degraded, soc_safe, soc_recover_deg, soc_recover_nom, temp_degraded_k;
    double restart_delay_s;
    uint32_t mode_changes;
} opc_fdir_t;

void opc_fdir_init(opc_fdir_t *f);
void opc_fdir_update_mode(opc_fdir_t *f, opc_budgets_t *b);

/* ---------------------------------------------------------------- apps + scheduler */
typedef struct {
    double power_w, cpu_ms;
    uint64_t dl_bytes;
} opc_cost_t;

struct opc_app;
typedef struct {
    double t, dt;
    opc_mode_t mode;
    int sunlit;
    opc_budgets_t *budgets;
    opc_bus_t *bus;
} opc_ctx_t;

typedef void (*opc_cost_fn)(const struct opc_app *app, opc_cost_t *out);
typedef int (*opc_step_fn)(struct opc_app *app, const opc_ctx_t *ctx); /* returns 0 on success, nonzero = fault */

typedef struct opc_app {
    const char *name;
    int priority;
    double period_s;
    int essential, degradable;
    opc_cost_fn cost;
    opc_step_fn step;
    void *user;
    double max_step_s;     /* overrun watchdog; <= 0 disables */
    /* runtime state */
    int enabled;
    double last_run, restart_at;
    uint32_t restarts;
} opc_app_t;

typedef struct {
    uint32_t runs[OPC_MAX_APPS], deferred[OPC_MAX_APPS], deadline_miss[OPC_MAX_APPS], due[OPC_MAX_APPS];
} opc_sched_stats_t;

typedef double (*opc_clock_fn)(void *user);

typedef struct {
    opc_app_t *apps[OPC_MAX_APPS];
    uint32_t n_apps;
    opc_budgets_t budgets;
    opc_fdir_t fdir;
    opc_bus_t bus;
    opc_sched_stats_t stats;
    double time_in_mode[3];
    double t;
    opc_clock_fn clock;      /* optional monotonic clock for overrun detection */
    void *clock_user;
    uint32_t faults;
} opc_exec_t;

void opc_exec_init(opc_exec_t *e, const opc_budget_cfg_t *cfg, double soc0);
int opc_exec_add_app(opc_exec_t *e, opc_app_t *app);
void opc_exec_tick(opc_exec_t *e, double t, double dt, int sunlit, uint64_t dl_avail);
void opc_exec_report_fault(opc_exec_t *e, opc_app_t *app, double t);

/* ---------------------------------------------------------------- flat trace API (ctypes / HIL harness) */
typedef struct {
    int32_t priority;
    int32_t essential, degradable;
    double period_s, power_w, cpu_ms;
    uint32_t dl_bytes;
} opc_app_cfg_t;

/* Runs n ticks. Per-tick inputs: sunlit[i], dl_avail[i], solar_scale[i]. Outputs: soc[i], mode[i]; per-app stats. */
int opc_run_trace(const opc_app_cfg_t *apps, int n_apps, const opc_budget_cfg_t *cfg, double soc0,
                  const uint8_t *sunlit, const uint32_t *dl_avail, const double *solar_scale, int n, double dt,
                  double *out_soc, uint8_t *out_mode, uint32_t *out_runs, uint32_t *out_deferred,
                  uint32_t *out_deadline_miss, double *out_temp);

#ifdef __cplusplus
}
#endif
#endif
