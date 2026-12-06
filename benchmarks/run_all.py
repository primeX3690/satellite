"""Run every mission benchmark; write results/summary.json and results/REPORT.md.

Every number quoted in a pitch must come from this file's output. Takes ~6 minutes on a Ryzen-3 class CPU.
usage: python -m benchmarks.run_all
"""
from __future__ import annotations
import json
import os
import platform
import time
import yaml

from core.budgets import BudgetConfig
from sat_iot import scenarios, uplink as ul
from sat_iot.run import simulate
from sat_iot import capacity
from leo_gateway import run as lg
from sar_edge import run as sr
from sar_edge.run import quick_pipeline
from demo import integrated_sat
import native
from benchmarks import native_bench, extra


def _strip(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def bench_sat_iot():
    out = {}
    base = scenarios.load("configs/sat_iot_arabian_sea.yaml")
    out["arabian_sea_24h"] = _strip(simulate(base))
    multi = scenarios.load("configs/sat_iot_multi.yaml")
    out["india_multi_sector_24h"] = _strip(simulate(multi))
    tight = BudgetConfig(solar_w=20.0, battery_wh=60.0)
    c12 = scenarios.load("configs/sat_iot_arabian_sea.yaml"); c12["duration_h"] = 12
    out["power_constrained_autonomy_on"] = _strip(simulate(c12, autonomy=True, budget_cfg=tight))
    out["power_constrained_autonomy_off"] = _strip(simulate(c12, autonomy=False, budget_cfg=tight))
    out["node_loss_2h"] = _strip(simulate(c12, faults=[{"kind": "node_loss", "t": 3600, "target": "SAT-00-01", "duration": 7200},
                                                       {"kind": "node_loss", "t": 3600, "target": "SAT-03-02", "duration": 7200}]))
    out["no_fault_12h"] = _strip(simulate(c12))
    out["no_doppler_precompensation_12h"] = _strip(simulate(c12, uplink_cfg=ul.UplinkConfig(doppler_precomp=False)))
    out["constellation_sweep"] = capacity.sweep_constellation(scenarios.load("configs/sat_iot_arabian_sea.yaml"))
    out["load_sweep"] = capacity.sweep_load(scenarios.load("configs/sat_iot_arabian_sea.yaml"))
    return out


def bench_leo():
    with open("configs/leo_gateway_demo.yaml") as f:
        cfg = yaml.safe_load(f)
    return {"network": lg.run_network(cfg), "conjunction": lg.run_conjunction(cfg)}


def bench_sar():
    return sr.evaluate()


def bench_integrated():
    pipe = quick_pipeline()
    return {"core": integrated_sat.run(False, pipe), "naive": integrated_sat.run(True, pipe)}


def bench_native():
    built = native.build()
    out = {"built": built}
    if all(built.values()):
        out.update(native_bench.run())
    return out


def pct(x): return f"{100 * x:.1f}%"


def write_report(S):
    L = []
    a = S["sat_iot"]["arabian_sea_24h"]; m = S["sat_iot"]["india_multi_sector_24h"]
    L += ["# orbital-prime benchmark report", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} on {platform.processor() or platform.machine()} "
          f"(Python {platform.python_version()}, CPU only). **All results are simulation results on synthetic data;** "
          "see 'Limits' at the end.", ""]
    L += ["## 1. Satellite IoT (NB-IoT over LEO)", "",
          "| scenario | sats | devices | delivery | latency p50 / p95 (min) | attempts/msg | device energy/msg (J) |", "|---|---|---|---|---|---|---|"]
    for name, r in (("Arabian Sea ships", a), ("India multi-sector", m)):
        L.append(f"| {name} | {r['satellites']} | {r['devices']} | {pct(r['delivery_ratio'])} | {r['latency_p50_min']:.0f} / {r['latency_p95_min']:.0f} | "
                 f"{r['attempts_per_delivered']:.1f} | {r['device_energy_per_delivered_j']:.2f} |")
    on, off = S["sat_iot"]["power_constrained_autonomy_on"], S["sat_iot"]["power_constrained_autonomy_off"]
    L += ["", "**Onboard autonomy (power-aware RX duty-cycling) under a tight power budget (20 W array, 12 h):**", "",
          "| | delivery | p95 latency (min) | min battery SoC | time in NOMINAL |", "|---|---|---|---|---|",
          f"| core autonomy ON | {pct(on['delivery_ratio'])} | {on['latency_p95_min']:.0f} | {on['min_soc']:.2f} | {pct(on['fraction_time_nominal'])} |",
          f"| always-on receiver | {pct(off['delivery_ratio'])} | {off['latency_p95_min']:.0f} | {off['min_soc']:.2f} | {pct(off['fraction_time_nominal'])} |", ""]
    nl, nf, nd = S["sat_iot"]["node_loss_2h"], S["sat_iot"]["no_fault_12h"], S["sat_iot"]["no_doppler_precompensation_12h"]
    L += [f"Two satellites lost for 2 h: delivery {pct(nl['delivery_ratio'])} vs {pct(nf['delivery_ratio'])} fault-free "
          f"({nl['lost_in_node_failure']} buffered messages lost with the failed nodes). "
          f"Without Doppler pre-compensation: delivery {pct(nd['delivery_ratio'])}.", "",
          "**Constellation size vs service (24 h, 400 ships):**", "", "| sats | delivery | p50 / p95 latency (min) | msgs/day | cost per message (USD, illustrative) |", "|---|---|---|---|---|"]
    for r in S["sat_iot"]["constellation_sweep"]:
        L.append(f"| {r['sats']} | {pct(r['delivery_ratio'])} | {r['latency_p50_min']:.0f} / {r['latency_p95_min']:.0f} | {r['msgs_per_day_delivered']:.0f} | {r['cost_per_msg_usd']:.2f} |")
    L += ["", "**Device load vs service (24-sat constellation):**", "", "| devices | delivery | p95 latency (min) | attempts/msg | energy/msg (J) |", "|---|---|---|---|---|"]
    for r in S["sat_iot"]["load_sweep"]:
        L.append(f"| {r['devices']} | {pct(r['delivery_ratio'])} | {r['latency_p95_min']:.0f} | {r['attempts_per_delivered']:.1f} | {r['energy_j_per_msg']:.2f} |")

    n, c = S["leo_gateway"]["network"], S["leo_gateway"]["conjunction"]
    L += ["", "## 2. Autonomous LEO gateway", "", f"Network: {n['constellation']}, worst-case failures (busiest ISL / busiest transit satellite) for 15 min.", "",
          "| failure | routing | demand delivered | worst step | time to reroute |", "|---|---|---|---|---|"]
    for kind in ("link", "node"):
        for nm, lab in (("autonomous", "onboard (2 s detect)"), ("ground_loop", "ground-in-loop (120 s)")):
            r = n[f"{kind}_failure_{nm}"]
            L.append(f"| {kind} | {lab} | {pct(r['availability'])} | {pct(r['worst_step_availability'])} | {r['reroute_s']:.0f} s |")
    L += ["", f"No-failure availability: {pct(n['no_failure_availability'])}. Under 4x demand: static shortest-path {pct(n['congested_static_availability'])} vs load-aware {pct(n['congested_load_aware_availability'])}.",
          "(Reroute time is quantised to the 5 s simulation step.)", "",
          f"Debris: {c['satellites']} satellites vs {c['debris_objects']} objects over {c['horizon_h']:.0f} h (screen time {c['screen_wall_s']} s). "
          f"Planted threats detected: {c['detected']}/{c['planted_threats']} (recall {pct(c['recall'])}); "
          f"background alarms with Pc>1e-6: {c['background_false_alarms_pc_gt_1e-6']}. "
          f"Avoidance plans: median dv {c['dv_mps_median']:.3f} m/s (max {c['dv_mps_max']:.3f}), median propellant {c['propellant_g_median']:.1f} g, "
          f"Pc {c['pc_before_median']:.1e} -> <= {c['pc_after_max']:.1e}."]

    s = S["sar_edge"]
    L += ["", "## 3. Edge-AI SAR processing", "",
          f"{s['scenes']} unseen synthetic scenes of {s['scene_px'] / 1e6:.1f} Mpx ({s['area_km2']:.0f} km2 total), {s['ground_truth_ships']} ships.", "",
          "| detector | recall @0.5 FA/100km2 | @1.0 | @2.0 |", "|---|---|---|---|"]
    for k, lab in (("cfar", "CFAR only"), ("fp32", "CFAR + NN (fp32)"), ("int8", "CFAR + NN (int8, deployed)")):
        r = s[k]
        L.append(f"| {lab} | {pct(r['recall@0.5FA/100km2'])} | {pct(r['recall@1.0FA/100km2'])} | {pct(r['recall@2.0FA/100km2'])} |")
    L += ["", f"False alarms per scene: CFAR {s['cfar_false_alarms_per_scene']:.1f} -> pipeline {s['pipeline_false_alarms_per_scene']:.1f}. "
          f"CFAR candidate recall (upper bound): {pct(s['cfar_candidate_recall'])}.",
          f"Downlink per scene: {s['downlink_bytes_mean'] / 1000:.1f} kB average = **{pct(s['data_reduction_vs_image_product_mean'])} reduction** vs the focused image product "
          f"(min {pct(s['data_reduction_vs_image_product_min'])}; raw data is larger still). Includes a 1/16 context thumbnail.",
          f"Compute: {s['latency_s_per_scene_mean']:.2f} s per Mpx-scene end to end, {s['throughput_Mpx_per_s']:.1f} Mpx/s detection throughput; int8 model {s['classifier_bytes_int8'] / 1000:.0f} kB.", "",
          "Recall by ship contrast over local clutter (pipeline): " + ", ".join(f"{k}: {pct(v[0]) if v[0] is not None else 'n/a'} (n={v[1]})" for k, v in s["pipeline_recall_by_contrast"].items()), ""]

    ic, inv = S["integrated"]["core"], S["integrated"]["naive"]
    L += ["## 4. One onboard brain, three missions (8 h, injected faults)", "",
          "Scenario: SEU at 1.5 h, array output cut to 5% from 2 h to 5 h, conjunction warning at 0.5 h (burn needed ~4.7 h), thermal spike at 5 h.", "",
          "| | min SoC | blackout | avoidance burn executed | SAR scenes processed | time DEGRADED |", "|---|---|---|---|---|---|",
          f"| core Executive | {ic['min_soc']:.2f} | none | {ic['avoidance_burn_executed']} | {ic['sar_scenes_processed']} | {ic['time_in_mode_h']['degraded']} h |",
          f"| naive (no budgets/FDIR) | {inv['min_soc']:.2f} | at {inv['blackout_at_h']} h | {inv['avoidance_burn_executed']} | {inv['sar_scenes_processed']} | n/a |", "",
          ]
    nb = S.get("native", {})
    if nb.get("scheduler_c_vs_python"):
        sc, rs, cp = nb["scheduler_c_vs_python"], nb["rust_native"], nb["cpp_kernels"]
        L += ["## 5. Native components (C flight core, C++ kernels, Rust store/codec)", "",
              "Each native component is cross-validated against the Python reference (see `docs/TRACEABILITY.md`).", "",
              "| component | reference | native | speed-up | equivalence |", "|---|---|---|---|---|",
              f"| C executive (scheduler+FDIR+budgets), {sc['ticks']} ticks | {sc['python_ticks_per_s']:,.0f} ticks/s | {sc['c_ticks_per_s']:,.0f} ticks/s | {sc['speedup']:.0f}x | max SoC error {sc['max_soc_error']:.1e}, mode mismatches {sc['mode_mismatches']}, stats equal: {sc['stats_equal']} |",
              f"| Rust DTN store | {rs['python_store_ops_per_s']:,.0f} ops/s | {rs['rust_store_ops_per_s']:,.0f} ops/s | {rs['store_speedup']:.0f}x | identical results/order/counters under randomised ops |",
              f"| Rust CCSDS codec (pack+unpack) | {rs['python_codec_roundtrips_per_s']:,.0f}/s | {rs['rust_codec_roundtrips_per_s']:,.0f}/s | {rs['codec_speedup']:.0f}x | byte-identical packets (Python = C = Rust) |",
              f"| C++ CFAR, 1 Mpx scene | {cp['cfar_1Mpx']['python_s'] * 1000:.0f} ms | {cp['cfar_1Mpx']['cpp_s'] * 1000:.0f} ms | {cp['cfar_1Mpx']['speedup']:.1f}x | identical candidates: {cp['cfar_1Mpx']['identical_positions']} |",
              f"| C++ coarse conjunction screen (48 sats x 1000 objects x 6 h) | {cp['coarse_screen_48sat_1000deb_6h']['numpy_s']:.2f} s | {cp['coarse_screen_48sat_1000deb_6h']['cpp_s']:.2f} s | {cp['coarse_screen_48sat_1000deb_6h']['speedup']:.0f}x | identical hit sets: {cp['coarse_screen_48sat_1000deb_6h']['identical_hits']} |",
              f"| C++ RK4+J2 (193 states, 6000 s) | {cp['rk4_j2_193_states_6000s']['numpy_s']:.2f} s | {cp['rk4_j2_193_states_6000s']['cpp_s']:.2f} s | {cp['rk4_j2_193_states_6000s']['speedup']:.0f}x | max position difference {cp['rk4_j2_193_states_6000s']['max_position_diff_km']:.1e} km |",
              "", "Speed-ups are measured on this machine (single core). The Python CCSDS CRC is bit-serial, which inflates the codec ratio; the scheduler and kernel ratios compare like with like.", ""]
    L += extra.report_extra(S)
    L += ["## Limits (read before quoting any number)", "",
          "* SAR data are **synthetic** (statistical clutter model). Real Sentinel-1 reading is implemented but was not exercised; real-data performance must be measured before any claim.",
          "* IoT uplink is a link-budget/ALOHA-with-capture model, not a PHY-level NB-IoT simulation. Cost-per-message uses illustrative cost parameters (see `sat_iot/capacity.py`).",
          "* Network model: +Grid ISLs, fluid flow with capacity limits; no packet-level queueing.",
          "* Conjunction Pc uses an isotropic 0.5 km combined covariance and 10 m hard-body radius; debris catalog is synthetic with planted threats. Avoidance burn effect is computed with a J2 RK4 differential on SGP4 geometry (validate against GMAT/Orekit before operational use).",
          "* The C flight core is built and tested on a host PC (x86-64, Linux) and is bit-equivalent to the Python reference on the tested scenarios; it has not been run on target flight hardware or an RTOS, and timing figures are host timings.",
          "* Native components equal their references on the scenarios in the test-suite; they are not a substitute for flight qualification (radiation, EDAC, hardware watchdog, certified toolchain).",
          "* Mesh/gRPC results use a +Grid ISL model with fluid-rate-free packet queues; handover is signalled instantly (ground plans it from ephemeris) while failures are silent. Hello/dead intervals and processing delays are modelled constants.",
          "* Insight, telemetry and CNN results use synthetic data; the tracker/detector were tuned on the same generator family, so real-data performance will be lower. NEW/DEPARTED precision is weak (see section 8).",
          "* Kalman results use SGP4 as truth and a synthetic catalogue error model; real catalogue covariances, sensor biases and manoeuvre execution errors are not modelled.",
          "* Docker/K3s artefacts are generated and structurally validated but were not executed (no container runtime in the build environment); Orekit/STK/GMAT were not run - OEM/CDM files are self-consistency tested only.",
          "* All figures are simulation outputs; none constitute flight-qualified performance.", ""]
    return "\n".join(L)


def main():
    """Runs all sections (resumable: finished sections are cached in results/summary.json; --fresh recomputes)."""
    import sys
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    path = "results/summary.json"
    S = {}
    if os.path.exists(path) and "--fresh" not in sys.argv:
        with open(path) as f:
            S = json.load(f)
    only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")]
    sections = (("native", bench_native), ("sat_iot", bench_sat_iot), ("leo_gateway", bench_leo),
                ("sar_edge", bench_sar), ("integrated", bench_integrated), ("mesh", extra.bench_mesh), ("telemetry", extra.bench_telemetry),
                ("insight", extra.bench_insight), ("tracking", extra.bench_tracking), ("beams", extra.bench_beams),
                ("nbiot", extra.bench_nbiot), ("comms", extra.bench_comms), ("cnn", extra.bench_cnn))
    for name, fn in sections:
        if (only and name not in only) or (name in S and not only):
            continue
        t = time.time()
        S[name] = fn()
        with open(path, "w") as f:
            json.dump(S, f, indent=2, default=float)
        print(f"[{name}] done in {time.time() - t:.0f}s", flush=True)
    if all(n in S for n, _ in sections):
        with open("results/REPORT.md", "w") as f:
            f.write(write_report(S))
        print(f"all done in {time.time() - t0:.0f}s -> results/REPORT.md")


if __name__ == "__main__":
    main()
