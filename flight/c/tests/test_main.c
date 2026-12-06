/* Unit tests for the C flight core. Minimal harness: no external dependencies. */
#include <stdio.h>
#include <string.h>
#include "opc_ccsds.h"
#include "opc_core.h"

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        g_checks++;                                                                   \
        if (!(cond)) {                                                                \
            g_fail++;                                                                 \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
        }                                                                             \
    } while (0)

#define MKAPP(n, pr, per, es, dg, c, s, u, ms) {n, pr, per, es, dg, c, s, u, ms, 0, 0.0, 0.0, 0u}

static uint32_t lcg_state = 12345u;
static uint32_t lcg(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}

// verifies: REQ-CORE-07
static void test_crc(void)
{
    const uint8_t v[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    CHECK(opc_crc16_ccitt(v, sizeof v, 0xFFFFu) == 0x29B1u); /* CRC-16/CCITT-FALSE check value */
    CHECK(opc_crc16_ccitt(v, 0u, 0xFFFFu) == 0xFFFFu);
}

// verifies: REQ-CORE-07
static void test_ccsds(void)
{
    uint8_t buf[300], big[70000];
    const uint8_t pay[] = {1, 2, 3, 4, 5};
    opc_packet_t p;
    int n, i;

    n = opc_ccsds_pack(0x123u, 77u, 0u, pay, sizeof pay, buf, sizeof buf);
    CHECK(n == 6 + 5 + 2);
    CHECK(buf[0] == 0x01 && buf[1] == 0x23);               /* version 0, TM, no sec hdr, APID 0x123 */
    CHECK(buf[2] == 0xC0 && buf[3] == 77);                 /* unsegmented, seq 77 */
    CHECK(buf[4] == 0x00 && buf[5] == 6);                  /* data length - 1 (payload + CRC) */
    CHECK(opc_ccsds_unpack(buf, (size_t)n, &p) == OPC_OK);
    CHECK(p.apid == 0x123u && p.seq == 77u && p.payload_len == 5u && memcmp(p.payload, pay, 5) == 0);

    buf[8] ^= 1u;
    CHECK(opc_ccsds_unpack(buf, (size_t)n, &p) == OPC_ERR_CRC);
    buf[8] ^= 1u;
    CHECK(opc_ccsds_unpack(buf, (size_t)n - 1u, &p) == OPC_ERR_LEN);
    CHECK(opc_ccsds_unpack(buf, 4u, &p) == OPC_ERR_SHORT);
    CHECK(opc_ccsds_unpack(NULL, 10u, &p) == OPC_ERR_ARG);
    buf[0] |= 0x20u;                                       /* bad version */
    CHECK(opc_ccsds_unpack(buf, (size_t)n, &p) == OPC_ERR_VER);

    CHECK(opc_ccsds_pack(4096u, 0u, 0u, pay, 5u, buf, sizeof buf) == OPC_ERR_APID);
    CHECK(opc_ccsds_pack(1u, 0u, 0u, pay, 0u, buf, sizeof buf) == OPC_ERR_SIZE);
    CHECK(opc_ccsds_pack(1u, 0u, 0u, pay, 5u, buf, 8u) == OPC_ERR_FULL);
    memset(big, 0xA5, sizeof big);
    n = opc_ccsds_pack(7u, 1u, 1u, big, 65534u, big + 100, 0u);
    CHECK(n == OPC_ERR_FULL);

    /* roundtrip fuzz: random valid packets always decode; random garbage never crashes */
    for (i = 0; i < 3000; i++) {
        uint8_t pl[64], out[128];
        size_t len = (size_t)(lcg() % 63u) + 1u;
        size_t k;
        uint16_t apid = (uint16_t)(lcg() & 0x7FFu), seq = (uint16_t)(lcg() & 0x3FFFu);
        for (k = 0u; k < len; k++) {
            pl[k] = (uint8_t)lcg();
        }
        n = opc_ccsds_pack(apid, seq, (uint8_t)(lcg() & 1u), pl, len, out, sizeof out);
        CHECK(n > 0);
        CHECK(opc_ccsds_unpack(out, (size_t)n, &p) == OPC_OK && p.apid == apid && p.seq == seq &&
              p.payload_len == len && memcmp(p.payload, pl, len) == 0);
        out[lcg() % (uint32_t)n] ^= (uint8_t)(1u << (lcg() % 8u));   /* single-bit error must be detected */
        CHECK(opc_ccsds_unpack(out, (size_t)n, &p) != OPC_OK);
        for (k = 0u; k < sizeof out; k++) {
            out[k] = (uint8_t)lcg();
        }
        (void)opc_ccsds_unpack(out, (size_t)(lcg() % 128u), &p);
    }
}

static int g_seen[8], g_nseen;
static void on_msg(const opc_msg_t *m, void *user)
{
    (void)user;
    if (g_nseen < 8) {
        g_seen[g_nseen++] = (int)m->data[0];
    }
}

// verifies: REQ-CORE-11
static void test_bus(void)
{
    opc_bus_t b;
    uint8_t d;
    uint32_t i;
    int rc;

    opc_bus_init(&b);
    CHECK(opc_bus_subscribe(&b, 3u, on_msg, NULL) == 0);
    CHECK(opc_bus_subscribe(&b, 99u, on_msg, NULL) == OPC_ERR_ARG);
    g_nseen = 0;
    for (i = 0u; i < 4u; i++) {
        d = (uint8_t)(10u + i);
        CHECK(opc_bus_publish(&b, 3u, &d, 1u) == 0);
    }
    CHECK(opc_bus_dispatch(&b) == 4u);
    CHECK(g_nseen == 4 && g_seen[0] == 10 && g_seen[3] == 13);   /* FIFO order */
    for (i = 0u; i < OPC_BUS_QUEUE_LEN; i++) {
        d = 1u;
        CHECK(opc_bus_publish(&b, 3u, &d, 1u) == 0);
    }
    rc = opc_bus_publish(&b, 3u, &d, 1u);
    CHECK(rc == OPC_ERR_FULL && b.dropped == 1u);
    CHECK(opc_bus_publish(&b, 3u, &d, OPC_BUS_MAX_PAYLOAD + 1u) == OPC_ERR_ARG);
}

static void cost_fixed(const opc_app_t *a, opc_cost_t *o)
{
    const double *v = (const double *)a->user;
    o->power_w = v[0];
    o->cpu_ms = v[1];
    o->dl_bytes = 0u;
}
static int step_count(opc_app_t *a, const opc_ctx_t *c)
{
    (void)c;
    a->restarts += 0u;
    return 0;
}
static int step_fail_third(opc_app_t *a, const opc_ctx_t *c)
{
    static int calls = 0;
    (void)a;
    (void)c;
    calls++;
    return (calls == 3) ? 1 : 0;
}

// verifies: REQ-CORE-02
static void test_scheduler_priority_cpu(void)
{
    opc_budget_cfg_t cfg;
    static opc_exec_t ex;
    double cost_hi[2] = {1.0, 15000.0}, cost_lo[2] = {1.0, 15000.0};
    opc_app_t hi = MKAPP("hi", 9, 30.0, 0, 1, cost_fixed, step_count, cost_hi, 0.0);
    opc_app_t lo = MKAPP("lo", 1, 30.0, 0, 1, cost_fixed, step_count, cost_lo, 0.0);
    int k;

    opc_budget_cfg_default(&cfg);
    opc_exec_init(&ex, &cfg, 0.9);
    CHECK(opc_exec_add_app(&ex, &lo) == 0 && opc_exec_add_app(&ex, &hi) == 0);
    for (k = 0; k < 100; k++) {
        opc_exec_tick(&ex, (double)k * 30.0, 30.0, 1, 0u);
    }
    CHECK(ex.stats.runs[1] == 100u && ex.stats.runs[0] == 0u && ex.stats.deferred[0] == 100u);
}

// verifies: REQ-CORE-03
static void test_fdir_hysteresis(void)
{
    opc_budget_cfg_t cfg;
    static opc_exec_t ex;
    double c[2] = {2.0, 50.0};
    opc_app_t ess = MKAPP("ess", 9, 30.0, 1, 1, cost_fixed, step_count, c, 0.0);
    opc_app_t non = MKAPP("non", 5, 30.0, 0, 1, cost_fixed, step_count, c, 0.0);
    int k, seen_deg = 0, seen_safe = 0, order_ok = 1;

    opc_budget_cfg_default(&cfg);
    cfg.solar_w = 0.0;
    cfg.battery_wh = 20.0;
    opc_exec_init(&ex, &cfg, 0.5);
    opc_exec_add_app(&ex, &ess);
    opc_exec_add_app(&ex, &non);
    for (k = 0; k < 3000; k++) {
        opc_exec_tick(&ex, (double)k * 30.0, 30.0, 0, 0u);
        if (ex.fdir.mode == OPC_MODE_DEGRADED) { seen_deg = 1; }
        if (ex.fdir.mode == OPC_MODE_SAFE) {
            if (seen_deg == 0) { order_ok = 0; }
            seen_safe = 1;
        }
    }
    CHECK(seen_deg == 1 && seen_safe == 1 && order_ok == 1);
    {
        uint32_t before = ex.stats.runs[1];
        for (k = 0; k < 10; k++) {
            opc_exec_tick(&ex, 1.0e6 + (double)k * 30.0, 30.0, 0, 0u);
        }
        CHECK(ex.fdir.mode == OPC_MODE_SAFE && ex.stats.runs[1] == before && ex.stats.runs[0] > 0u);
    }
    /* recovery path: restore sunlight -> SAFE -> DEGRADED -> NOMINAL with hysteresis */
    {
        int nominal_reached = 0;
        for (k = 0; k < 6000; k++) {
            ex.budgets.solar_scale = 1.0;
            ex.budgets.cfg.solar_w = 60.0;
            opc_exec_tick(&ex, 2.0e6 + (double)k * 30.0, 30.0, 1, 0u);
            if (ex.fdir.mode == OPC_MODE_NOMINAL) { nominal_reached = 1; break; }
        }
        CHECK(nominal_reached == 1);
    }
}

// verifies: REQ-CORE-04
static void test_fault_isolation(void)
{
    opc_budget_cfg_t cfg;
    static opc_exec_t ex;
    double c[2] = {1.0, 10.0};
    opc_app_t bad = MKAPP("bad", 5, 30.0, 0, 1, cost_fixed, step_fail_third, c, 0.0);
    opc_app_t good = MKAPP("good", 5, 30.0, 0, 1, cost_fixed, step_count, c, 0.0);
    int k;

    opc_budget_cfg_default(&cfg);
    opc_exec_init(&ex, &cfg, 0.9);
    opc_exec_add_app(&ex, &bad);
    opc_exec_add_app(&ex, &good);
    for (k = 0; k < 60; k++) {
        opc_exec_tick(&ex, (double)k * 30.0, 30.0, 1, 0u);
    }
    CHECK(ex.stats.runs[1] == 60u);          /* healthy app unaffected */
    CHECK(bad.restarts >= 1u && bad.enabled == 1 && ex.faults >= 1u);
}

static double g_clock;
static double fake_clock(void *u) { (void)u; return g_clock; }
static int step_slow(opc_app_t *a, const opc_ctx_t *c) { (void)a; (void)c; g_clock += 5.0; return 0; }

// verifies: REQ-CORE-04, REQ-CORE-05
static void test_overrun_watchdog(void)
{
    opc_budget_cfg_t cfg;
    static opc_exec_t ex;
    double c[2] = {1.0, 10.0};
    opc_app_t slow = MKAPP("slow", 5, 30.0, 0, 1, cost_fixed, step_slow, c, 1.0);

    opc_budget_cfg_default(&cfg);
    opc_exec_init(&ex, &cfg, 0.9);
    ex.clock = fake_clock;
    g_clock = 0.0;
    opc_exec_add_app(&ex, &slow);
    opc_exec_tick(&ex, 0.0, 10.0, 1, 0u);
    CHECK(slow.enabled == 0 && ex.faults == 1u);          /* overrun detected -> isolated */
    opc_exec_tick(&ex, 10.0, 10.0, 1, 0u);
    CHECK(slow.enabled == 0 && slow.restarts == 0u);       /* still inside the 20 s restart delay */
    opc_exec_tick(&ex, 20.0, 10.0, 1, 0u);
    CHECK(slow.restarts == 1u);                            /* warm-restarted (then overruns again) */
}

// verifies: REQ-CORE-01
static void test_budgets(void)
{
    opc_budget_cfg_t cfg;
    opc_budgets_t b;
    opc_budget_cfg_default(&cfg);
    opc_budgets_init(&b, &cfg, 0.5);
    opc_budgets_begin_tick(&b, 60.0, 1, 0u);
    opc_budgets_end_tick(&b);
    CHECK(opc_budgets_soc(&b) > 0.5);                       /* sunlit idle tick charges */
    opc_budgets_init(&b, &cfg, 0.151);
    opc_budgets_begin_tick(&b, 60.0, 0, 0u);
    CHECK(opc_budgets_can_run(&b, 20.0, 1.0, 0u) == 0);     /* would dip below reserve in eclipse */
    CHECK(opc_budgets_can_run(&b, 0.0, 1.0, 10u) == 0);     /* downlink bytes unavailable */
    opc_budgets_init(&b, &cfg, 1.0);
    opc_budgets_begin_tick(&b, 60.0, 1, 100u);
    CHECK(opc_budgets_can_run(&b, 10.0, 1.0, 100u) == 1);
    opc_budgets_commit(&b, 10.0, 1.0, 100u);
    CHECK(opc_budgets_can_run(&b, 0.0, 1.0, 1u) == 0);      /* downlink budget consumed */
}

int main(void)
{
    test_crc();
    test_ccsds();
    test_bus();
    test_budgets();
    test_scheduler_priority_cpu();
    test_fdir_hysteresis();
    test_fault_isolation();
    test_overrun_watchdog();
    printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
