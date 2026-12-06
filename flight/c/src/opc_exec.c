#include "opc_core.h"

#define LAST_RUN_NEVER (-1.0e18)

void opc_exec_init(opc_exec_t *e, const opc_budget_cfg_t *cfg, double soc0)
{
    uint32_t i;
    e->n_apps = 0u;
    opc_budgets_init(&e->budgets, cfg, soc0);
    opc_fdir_init(&e->fdir);
    opc_bus_init(&e->bus);
    for (i = 0u; i < OPC_MAX_APPS; i++) {
        e->stats.runs[i] = e->stats.deferred[i] = e->stats.deadline_miss[i] = e->stats.due[i] = 0u;
        e->apps[i] = NULL;
    }
    e->time_in_mode[0] = e->time_in_mode[1] = e->time_in_mode[2] = 0.0;
    e->t = 0.0;
    e->clock = NULL;
    e->clock_user = NULL;
    e->faults = 0u;
}

int opc_exec_add_app(opc_exec_t *e, opc_app_t *app)
{
    if (e == NULL || app == NULL || e->n_apps >= OPC_MAX_APPS) {
        return -1;
    }
    app->enabled = 1;
    app->last_run = LAST_RUN_NEVER;
    app->restart_at = 0.0;
    app->restarts = 0u;
    e->apps[e->n_apps] = app;
    e->n_apps++;
    return 0;
}

void opc_exec_report_fault(opc_exec_t *e, opc_app_t *app, double t)
{
    app->enabled = 0;
    app->restart_at = t + e->fdir.restart_delay_s;
    e->faults++;
}

static void recover(opc_exec_t *e, double t)
{
    uint32_t i;
    for (i = 0u; i < e->n_apps; i++) {
        opc_app_t *a = e->apps[i];
        if (a->enabled == 0 && a->restart_at > 0.0 && t >= a->restart_at) {
            a->enabled = 1;
            a->restart_at = 0.0;
            a->restarts++;
        }
    }
}

void opc_exec_tick(opc_exec_t *e, double t, double dt, int sunlit, uint64_t dl_avail)
{
    uint32_t order[OPC_MAX_APPS];
    uint32_t n_due = 0u;
    uint32_t i;
    opc_ctx_t ctx;

    opc_budgets_begin_tick(&e->budgets, dt, sunlit, dl_avail);
    opc_fdir_update_mode(&e->fdir, &e->budgets);
    recover(e, t);

    /* collect due apps */
    for (i = 0u; i < e->n_apps; i++) {
        const opc_app_t *a = e->apps[i];
        double period;
        if (a->enabled == 0) {
            continue;
        }
        period = a->period_s * ((e->fdir.mode == OPC_MODE_DEGRADED && a->degradable != 0) ? 2.0 : 1.0);
        if (t - a->last_run + 1e-9 >= period) {
            order[n_due] = i;
            n_due++;
        }
    }
    /* stable insertion sort by (-priority, last_run) */
    for (i = 1u; i < n_due; i++) {
        uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u) {
            const opc_app_t *p = e->apps[order[j - 1u]];
            const opc_app_t *k = e->apps[key];
            int before = (k->priority > p->priority) || (k->priority == p->priority && k->last_run < p->last_run);
            if (before == 0) {
                break;
            }
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = key;
    }

    ctx.t = t;
    ctx.dt = dt;
    ctx.mode = e->fdir.mode;
    ctx.sunlit = sunlit;
    ctx.budgets = &e->budgets;
    ctx.bus = &e->bus;

    {
        uint32_t plan[OPC_MAX_APPS];
        uint32_t n_plan = 0u;
        for (i = 0u; i < n_due; i++) {
            const uint32_t idx = order[i];
            opc_app_t *a = e->apps[idx];
            opc_cost_t c;
            const double period = a->period_s * ((e->fdir.mode == OPC_MODE_DEGRADED && a->degradable != 0) ? 2.0 : 1.0);
            e->stats.due[idx]++;
            if (e->fdir.mode == OPC_MODE_SAFE && a->essential == 0) {
                e->stats.deferred[idx]++;
                continue;
            }
            a->cost(a, &c);
            if (opc_budgets_can_run(&e->budgets, c.power_w, c.cpu_ms, c.dl_bytes) != 0) {
                opc_budgets_commit(&e->budgets, c.power_w, c.cpu_ms, c.dl_bytes);
                plan[n_plan] = idx;
                n_plan++;
                e->stats.runs[idx]++;
            } else {
                e->stats.deferred[idx]++;
                if (t - a->last_run > 2.0 * period) {
                    e->stats.deadline_miss[idx]++;
                }
            }
        }
        for (i = 0u; i < n_plan; i++) {
            opc_app_t *a = e->apps[plan[i]];
            const double t0 = (e->clock != NULL) ? e->clock(e->clock_user) : 0.0;
            const int rc = a->step(a, &ctx);
            const double t1 = (e->clock != NULL) ? e->clock(e->clock_user) : 0.0;
            if (rc != 0 || (a->max_step_s > 0.0 && e->clock != NULL && (t1 - t0) > a->max_step_s)) {
                opc_exec_report_fault(e, a, t);   /* isolate: platform keeps running */
            } else {
                a->last_run = t;
            }
            (void)opc_bus_dispatch(&e->bus);
        }
    }
    (void)opc_bus_dispatch(&e->bus);
    opc_budgets_end_tick(&e->budgets);
    e->time_in_mode[(int)e->fdir.mode] += dt;
    e->t = t + dt;
}
