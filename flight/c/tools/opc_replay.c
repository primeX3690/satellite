/* opc_replay: replay a recorded power/orbit trace through the flight core on the target machine.
 * Host-side tool (uses stdio/malloc); the flight library itself is static-memory.
 *
 *   opc_replay apps.csv trace.csv dt soc0 [solar_w=..] [battery_wh=..]  > out.csv
 *   apps.csv : priority,essential,degradable,period_s,power_w,cpu_ms,dl_bytes
 *   trace.csv: sunlit,dl_avail,solar_scale        (one line per tick)
 *   out.csv  : tick,soc,mode,temp_k
 * Intended for hardware-in-the-loop timing/behaviour checks on Raspberry Pi / STM32-class Linux targets. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "opc_core.h"

int main(int argc, char **argv)
{
    FILE *fa, *ft;
    opc_app_cfg_t apps[OPC_MAX_APPS];
    opc_budget_cfg_t cfg;
    int n_apps = 0, n = 0, cap = 1024, i;
    uint8_t *sun;
    uint32_t *dl;
    double *scale, *soc, *temp;
    uint8_t *mode;
    uint32_t runs[OPC_MAX_APPS], dfr[OPC_MAX_APPS], miss[OPC_MAX_APPS];
    char line[256];
    double dt, soc0;

    if (argc < 5) {
        fprintf(stderr, "usage: opc_replay apps.csv trace.csv dt soc0 [solar_w=..] [battery_wh=..]\n");
        return 1;
    }
    opc_budget_cfg_default(&cfg);
    for (i = 5; i < argc; i++) {
        if (strncmp(argv[i], "solar_w=", 8) == 0) { cfg.solar_w = atof(argv[i] + 8); }
        else if (strncmp(argv[i], "battery_wh=", 11) == 0) { cfg.battery_wh = atof(argv[i] + 11); }
    }
    dt = atof(argv[3]);
    soc0 = atof(argv[4]);
    fa = fopen(argv[1], "r");
    ft = fopen(argv[2], "r");
    if (fa == NULL || ft == NULL) {
        fprintf(stderr, "cannot open input files\n");
        return 1;
    }
    while (n_apps < (int)OPC_MAX_APPS && fgets(line, sizeof line, fa) != NULL) {
        int pr, es, dg;
        double per, pw, cpu;
        unsigned dlb;
        if (sscanf(line, "%d,%d,%d,%lf,%lf,%lf,%u", &pr, &es, &dg, &per, &pw, &cpu, &dlb) == 7) {
            apps[n_apps].priority = pr; apps[n_apps].essential = es; apps[n_apps].degradable = dg;
            apps[n_apps].period_s = per; apps[n_apps].power_w = pw; apps[n_apps].cpu_ms = cpu; apps[n_apps].dl_bytes = dlb;
            n_apps++;
        }
    }
    sun = malloc((size_t)cap); dl = malloc((size_t)cap * sizeof *dl); scale = malloc((size_t)cap * sizeof *scale);
    if (sun == NULL || dl == NULL || scale == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    while (fgets(line, sizeof line, ft) != NULL) {
        int s; unsigned d; double sc;
        if (sscanf(line, "%d,%u,%lf", &s, &d, &sc) == 3) {
            if (n == cap) {
                uint8_t *sun2;
                uint32_t *dl2;
                double *scale2;
                cap *= 2;
                sun2 = realloc(sun, (size_t)cap);
                dl2 = realloc(dl, (size_t)cap * sizeof *dl);
                scale2 = realloc(scale, (size_t)cap * sizeof *scale);
                if (sun2 == NULL || dl2 == NULL || scale2 == NULL) {
                    fprintf(stderr, "out of memory\n");
                    return 1;
                }
                sun = sun2; dl = dl2; scale = scale2;
            }
            sun[n] = (uint8_t)s; dl[n] = d; scale[n] = sc; n++;
        }
    }
    soc = malloc((size_t)n * sizeof *soc); temp = malloc((size_t)n * sizeof *temp); mode = malloc((size_t)n);
    if (soc == NULL || temp == NULL || mode == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    if (opc_run_trace(apps, n_apps, &cfg, soc0, sun, dl, scale, n, dt, soc, mode, runs, dfr, miss, temp) != 0) {
        fprintf(stderr, "opc_run_trace failed\n");
        return 1;
    }
    printf("tick,soc,mode,temp_k\n");
    for (i = 0; i < n; i++) {
        printf("%d,%.12f,%u,%.9f\n", i, soc[i], (unsigned)mode[i], temp[i]);
    }
    for (i = 0; i < n_apps; i++) {
        fprintf(stderr, "app%d runs=%u deferred=%u deadline_miss=%u\n", i, runs[i], dfr[i], miss[i]);
    }
    fclose(fa); fclose(ft);
    free(sun); free(dl); free(scale); free(soc); free(temp); free(mode);
    return 0;
}
