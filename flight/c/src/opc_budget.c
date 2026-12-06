#include "opc_core.h"

void opc_budget_cfg_default(opc_budget_cfg_t *c)
{
    c->battery_wh = 80.0;
    c->solar_w = 45.0;
    c->base_load_w = 6.0;
    c->cpu_ms_per_s = 800.0;
    c->soc_reserve = 0.15;
    c->thermal_cap_j_per_k = 4000.0;
    c->thermal_rad_w_per_k = 0.35;
    c->thermal_env_nom_k = 285.0;
    c->thermal_limit_k = 318.0;
    c->charge_eff = 0.92;
}

void opc_budgets_init(opc_budgets_t *b, const opc_budget_cfg_t *cfg, double soc0)
{
    b->cfg = *cfg;
    b->energy_wh = cfg->battery_wh * soc0;
    b->temp_k = cfg->thermal_env_nom_k;
    b->dt = 1.0;
    b->sunlit = 1;
    b->power_w = cfg->base_load_w;
    b->cpu_ms = 0.0;
    b->dl_bytes = 0u;
    b->dl_avail = 0u;
    b->use_min_soc_override = 0;
    b->min_soc_override = 0.0;
    b->solar_scale = 1.0;
    b->extra_load_w = 0.0;
}

void opc_budgets_begin_tick(opc_budgets_t *b, double dt, int sunlit, uint64_t dl_avail)
{
    b->dt = dt;
    b->sunlit = sunlit;
    b->power_w = b->cfg.base_load_w + b->extra_load_w;
    b->cpu_ms = 0.0;
    b->dl_bytes = 0u;
    b->dl_avail = dl_avail;
}

double opc_budgets_soc(const opc_budgets_t *b)
{
    return b->energy_wh / b->cfg.battery_wh;
}

static double generation_w(const opc_budgets_t *b)
{
    return (b->sunlit != 0) ? (b->cfg.solar_w * b->solar_scale) : 0.0;
}

int opc_budgets_can_run(const opc_budgets_t *b, double power_w, double cpu_ms, uint64_t dl_bytes)
{
    const opc_budget_cfg_t *c = &b->cfg;
    double net_w, soc_after, min_soc;

    if (b->cpu_ms + cpu_ms > c->cpu_ms_per_s * b->dt) {
        return 0;
    }
    if (b->dl_bytes + dl_bytes > b->dl_avail) {
        return 0;
    }
    net_w = generation_w(b) * c->charge_eff - (b->power_w + power_w);
    soc_after = (b->energy_wh + net_w * b->dt / 3600.0) / c->battery_wh;
    min_soc = (b->use_min_soc_override != 0) ? b->min_soc_override : c->soc_reserve;
    if (net_w < 0.0 && soc_after < min_soc) {
        return 0;
    }
    if (b->temp_k > c->thermal_limit_k && power_w > 1.0) {
        return 0;
    }
    return 1;
}

void opc_budgets_commit(opc_budgets_t *b, double power_w, double cpu_ms, uint64_t dl_bytes)
{
    b->power_w += power_w;
    b->cpu_ms += cpu_ms;
    b->dl_bytes += dl_bytes;
}

void opc_budgets_end_tick(opc_budgets_t *b)
{
    const opc_budget_cfg_t *c = &b->cfg;
    double net, heat, loss;

    net = generation_w(b) * c->charge_eff - b->power_w;
    b->energy_wh += net * b->dt / 3600.0;
    if (b->energy_wh > c->battery_wh) {
        b->energy_wh = c->battery_wh;
    }
    if (b->energy_wh < 0.0) {
        b->energy_wh = 0.0;
    }
    heat = 0.7 * b->power_w;
    loss = c->thermal_rad_w_per_k * (b->temp_k - c->thermal_env_nom_k + 20.0);
    b->temp_k += (heat - loss) * b->dt / c->thermal_cap_j_per_k;
    if (b->sunlit == 0) {
        b->temp_k -= 0.002 * b->dt / 60.0;
    }
}
