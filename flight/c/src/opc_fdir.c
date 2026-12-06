#include "opc_core.h"

void opc_fdir_init(opc_fdir_t *f)
{
    f->mode = OPC_MODE_NOMINAL;
    f->soc_degraded = 0.35;
    f->soc_safe = 0.18;
    f->soc_recover_deg = 0.45;
    f->soc_recover_nom = 0.60;
    f->temp_degraded_k = 312.0;
    f->restart_delay_s = 20.0;
    f->mode_changes = 0u;
}

void opc_fdir_update_mode(opc_fdir_t *f, opc_budgets_t *b)
{
    opc_mode_t prev = f->mode;
    double soc = opc_budgets_soc(b);
    double temp = b->temp_k;

    if (soc < f->soc_safe) {
        f->mode = OPC_MODE_SAFE;
    } else if (f->mode == OPC_MODE_SAFE) {
        if (soc > f->soc_recover_deg) {
            f->mode = OPC_MODE_DEGRADED;
        }
    } else {
        /* not SAFE: handled below */
    }
    if (f->mode != OPC_MODE_SAFE) {
        if (soc < f->soc_degraded || temp > f->temp_degraded_k) {
            f->mode = OPC_MODE_DEGRADED;
        } else if (f->mode == OPC_MODE_DEGRADED && soc > f->soc_recover_nom && temp < f->temp_degraded_k - 3.0) {
            f->mode = OPC_MODE_NOMINAL;
        } else {
            /* hold */
        }
    }
    /* SAFE relaxes the reserve so essential apps (e.g. collision avoidance) can still run */
    b->use_min_soc_override = (f->mode == OPC_MODE_SAFE) ? 1 : 0;
    b->min_soc_override = 0.02;
    if (f->mode != prev) {
        f->mode_changes++;
    }
}
