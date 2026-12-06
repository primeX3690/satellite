#include "opc_core.h"

typedef struct {
    opc_app_cfg_t cfg;
} trace_app_t;

static void trace_cost(const opc_app_t *app, opc_cost_t *out)
{
    const trace_app_t *u = (const trace_app_t *)app->user;
    out->power_w = u->cfg.power_w;
    out->cpu_ms = u->cfg.cpu_ms;
    out->dl_bytes = u->cfg.dl_bytes;
}

static int trace_step(opc_app_t *app, const opc_ctx_t *ctx)
{
    (void)app;
    (void)ctx;
    return 0;
}

int opc_run_trace(const opc_app_cfg_t *apps, int n_apps, const opc_budget_cfg_t *cfg, double soc0,
                  const uint8_t *sunlit, const uint32_t *dl_avail, const double *solar_scale, int n, double dt,
                  double *out_soc, uint8_t *out_mode, uint32_t *out_runs, uint32_t *out_deferred,
                  uint32_t *out_deadline_miss, double *out_temp)
{
    static opc_exec_t ex;           /* static: keeps the large struct off the stack */
    static opc_app_t app[OPC_MAX_APPS];
    static trace_app_t ua[OPC_MAX_APPS];
    int i;

    if (apps == NULL || cfg == NULL || n_apps < 0 || n_apps > (int)OPC_MAX_APPS || n < 0) {
        return -1;
    }
    opc_exec_init(&ex, cfg, soc0);
    for (i = 0; i < n_apps; i++) {
        ua[i].cfg = apps[i];
        app[i].name = "app";
        app[i].priority = apps[i].priority;
        app[i].period_s = apps[i].period_s;
        app[i].essential = apps[i].essential;
        app[i].degradable = apps[i].degradable;
        app[i].cost = trace_cost;
        app[i].step = trace_step;
        app[i].user = &ua[i];
        app[i].max_step_s = 0.0;
        if (opc_exec_add_app(&ex, &app[i]) != 0) {
            return -2;
        }
    }
    for (i = 0; i < n; i++) {
        ex.budgets.solar_scale = (solar_scale != NULL) ? solar_scale[i] : 1.0;
        opc_exec_tick(&ex, (double)i * dt, dt, (int)sunlit[i], (dl_avail != NULL) ? (uint64_t)dl_avail[i] : 0u);
        out_soc[i] = opc_budgets_soc(&ex.budgets);
        out_mode[i] = (uint8_t)ex.fdir.mode;
        if (out_temp != NULL) {
            out_temp[i] = ex.budgets.temp_k;
        }
    }
    for (i = 0; i < n_apps; i++) {
        out_runs[i] = ex.stats.runs[i];
        out_deferred[i] = ex.stats.deferred[i];
        out_deadline_miss[i] = ex.stats.deadline_miss[i];
    }
    return 0;
}
