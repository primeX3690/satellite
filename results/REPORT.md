# orbital-prime benchmark report

Generated 2026-10-15 03:11 on x86_64 (Python 3.12.3, CPU only). **All results are simulation results on synthetic data;** see 'Limits' at the end.

## 1. Satellite IoT (NB-IoT over LEO)

| scenario | sats | devices | delivery | latency p50 / p95 (min) | attempts/msg | device energy/msg (J) |
|---|---|---|---|---|---|---|
| Arabian Sea ships | 24 | 400 | 99.8% | 66 / 205 | 3.1 | 1.23 |
| India multi-sector | 24 | 600 | 85.2% | 80 / 242 | 2.7 | 1.09 |

**Onboard autonomy (power-aware RX duty-cycling) under a tight power budget (20 W array, 12 h):**

| | delivery | p95 latency (min) | min battery SoC | time in NOMINAL |
|---|---|---|---|---|
| core autonomy ON | 99.8% | 156 | 0.79 | 100.0% |
| always-on receiver | 87.3% | 376 | 0.13 | 27.2% |

Two satellites lost for 2 h: delivery 99.9% vs 99.8% fault-free (6 buffered messages lost with the failed nodes). Without Doppler pre-compensation: delivery 2.8%.

**Constellation size vs service (24 h, 400 ships):**

| sats | delivery | p50 / p95 latency (min) | msgs/day | cost per message (USD, illustrative) |
|---|---|---|---|---|
| 9 | 64.8% | 285 / 712 | 24903 | 0.11 |
| 16 | 84.3% | 197 / 561 | 32417 | 0.16 |
| 24 | 99.8% | 66 / 205 | 38392 | 0.20 |
| 40 | 100.0% | 10 / 72 | 38443 | 0.33 |

**Device load vs service (24-sat constellation):**

| devices | delivery | p95 latency (min) | attempts/msg | energy/msg (J) |
|---|---|---|---|---|
| 200 | 99.9% | 113 | 2.8 | 1.13 |
| 400 | 99.9% | 183 | 3.6 | 1.44 |
| 800 | 81.1% | 546 | 4.2 | 1.69 |
| 1600 | 43.5% | 729 | 6.1 | 2.43 |

## 2. Autonomous LEO gateway

Network: 18x12=216 sats, worst-case failures (busiest ISL / busiest transit satellite) for 15 min.

| failure | routing | demand delivered | worst step | time to reroute |
|---|---|---|---|---|
| link | onboard (2 s detect) | 99.9% | 77.0% | 5 s |
| link | ground-in-loop (120 s) | 99.3% | 69.4% | 120 s |
| node | onboard (2 s detect) | 99.2% | 77.1% | 5 s |
| node | ground-in-loop (120 s) | 95.9% | 54.5% | 120 s |

No-failure availability: 100.0%. Under 4x demand: static shortest-path 89.1% vs load-aware 96.5%.
(Reroute time is quantised to the 5 s simulation step.)

Debris: 48 satellites vs 1006 objects over 6 h (screen time 1.6 s). Planted threats detected: 6/6 (recall 100.0%); background alarms with Pc>1e-6: 0. Avoidance plans: median dv 0.093 m/s (max 0.121), median propellant 5.1 g, Pc 1.8e-04 -> <= 9.9e-07.

## 3. Edge-AI SAR processing

16 unseen synthetic scenes of 1.0 Mpx (1678 km2 total), 122 ships.

| detector | recall @0.5 FA/100km2 | @1.0 | @2.0 |
|---|---|---|---|
| CFAR only | 0.0% | 0.0% | 10.7% |
| CFAR + NN (fp32) | 63.9% | 79.5% | 83.6% |
| CFAR + NN (int8, deployed) | 63.1% | 81.2% | 83.6% |

False alarms per scene: CFAR 35.7 -> pipeline 1.1. CFAR candidate recall (upper bound): 95.1%.
Downlink per scene: 13.5 kB average = **99.4% reduction** vs the focused image product (min 99.0%; raw data is larger still). Includes a 1/16 context thumbnail.
Compute: 0.09 s per Mpx-scene end to end, 14.0 Mpx/s detection throughput; int8 model 40 kB.

Recall by ship contrast over local clutter (pipeline): 0-8dB: 46.2% (n=13), 8-12dB: 72.4% (n=29), 12-16dB: 83.3% (n=42), 16-30dB: 97.4% (n=38)

## 4. One onboard brain, three missions (8 h, injected faults)

Scenario: SEU at 1.5 h, array output cut to 5% from 2 h to 5 h, conjunction warning at 0.5 h (burn needed ~4.7 h), thermal spike at 5 h.

| | min SoC | blackout | avoidance burn executed | SAR scenes processed | time DEGRADED |
|---|---|---|---|---|---|
| core Executive | 0.29 | none | True | 48 | 1.13 h |
| naive (no budgets/FDIR) | 0.00 | at 3.38 h | False | 9 | n/a |

## 5. Native components (C flight core, C++ kernels, Rust store/codec)

Each native component is cross-validated against the Python reference (see `docs/TRACEABILITY.md`).

| component | reference | native | speed-up | equivalence |
|---|---|---|---|---|
| C executive (scheduler+FDIR+budgets), 40000 ticks | 126,417 ticks/s | 16,099,501 ticks/s | 127x | max SoC error 0.0e+00, mode mismatches 0, stats equal: True |
| Rust DTN store | 388,959 ops/s | 7,922,675 ops/s | 20x | identical results/order/counters under randomised ops |
| Rust CCSDS codec (pack+unpack) | 8,257/s | 697,387/s | 84x | byte-identical packets (Python = C = Rust) |
| C++ CFAR, 1 Mpx scene | 251 ms | 64 ms | 3.9x | identical candidates: True |
| C++ coarse conjunction screen (48 sats x 1000 objects x 6 h) | 3.96 s | 0.18 s | 21x | identical hit sets: True |
| C++ RK4+J2 (193 states, 6000 s) | 1.01 s | 0.05 s | 19x | max position difference 2.7e-10 km |

Speed-ups are measured on this machine (single core). The Python CCSDS CRC is bit-serial, which inflates the codec ratio; the scheduler and kernel ratios compare like with like.

## 6. Decentralised mesh (packet-level, Python reference + Java engine)

216-satellite +Grid mesh, 16 CBR flows (48000 packets, 60 s). Every satellite runs hello, link-state flooding, SPF and hop-by-hop forwarding from locally learned state only. The busiest transit satellite (#158) is killed silently at 30 s for 20 s.

| scenario | delivered | dropped | worst service gap | time to converge | latency p95 |
|---|---|---|---|---|---|
| no failure | 100.0% | 3 | 0.35 s | - | 52.0 ms |
| failure, decentralised (3 s hello dead-interval) | 99.3% | 336 | 2.28 s | 2.22 s | 52.2 ms |
| failure, reported through ground loop (120 s) | 93.7% | 3004 | 20.29 s | never within the 20 s outage | 52.0 ms |

Java engine: metrics identical to Python on this scenario = **True** (13 metrics compared); wall time Python 10.1 s, Java 10.3 s (both single-threaded; the Java port is an equivalence proof, not a speed claim).

## 7. Zero-waste telemetry pipeline

12 housekeeping channels x 6 h at 1 Hz. Swinging-door compression with guaranteed per-channel error bounds, model-residual anomaly detector, delta/varint CCSDS packets.

* Raw send-everything frame: 2.07 MB -> on the wire: **5.0 kB (99.8% reduction)**, 8 packets.
* Worst reconstruction error / tolerance over every raw sample: **0.999** (bound is 1.0).
* Injected anomalies flagged: 4/4; false events: 0 (predicted eclipse/TX transitions are masked from the ephemeris).

## 8. SAR insight: frame gating, change detection, ship tracking

Revisit series of synthetic frames (new ships enter, others move or leave); detector + tracker trained on synthetic data (28.7 s).

| revisit | moved: recall / precision | speed MAE | new: recall / precision | departed: recall / precision | downlink reduction |
|---|---|---|---|---|---|
| 30 s | 92.0% / 94.7% | 0.11 m/s | 20.0% / 10.0% | 100.0% / 27.8% | 100.0% |
| 90 s | 87.9% / 83.1% | 0.37 m/s | 66.7% / 20.7% | 72.2% / 35.1% | 100.0% |

Quality gate: faults rejected {'blank': True, 'rfi': True, 'saturated': True, 'noise': True}, clean frames accepted 100.0%. Static-scene control decisions: ['baseline', 'discard_redundant', 'events', 'discard_redundant'].
NEW/DEPARTED events need a second sighting (one revisit of latency) to suppress false alarms; their precision is the weakest result here and is stated as measured.

| optical cloud cover | cloud-mask IoU | decision | clear tiles kept | bytes sent / raw |
|---|---|---|---|---|
| 0% | 1.000 | downlink_clear_tiles | 64 | 569,633 / 786,432 |
| 30% | 0.912 | downlink_clear_tiles | 21 | 192,413 / 786,432 |
| 60% | 0.958 | downlink_clear_tiles | 7 | 64,519 / 786,432 |
| 90% | 0.986 | discard_cloudy | 0 | 0 / 786,432 |

## 9. Kalman tracking and covariance-based collision probability

Catalogue prior (10 min old, sigma 1 km along-track) refined by onboard radar (30 m / 0.05 deg); EKF with RK4+J2 STM; Foster encounter-plane Pc, 10 m hard body, 60 Monte-Carlo trials, maneuver threshold Pc > 1e-4.

| encounter (true miss) | filter | plane error (median) | sigma_eq | Pc (median) | maneuver rate | mean NEES (6 dof, expect 6) |
|---|---|---|---|---|---|---|
| hazard (50 m) | catalogue only | 632 m | 524 m | 1.1e-04 | 56.7% | 4.5 |
| hazard (50 m) | catalogue + radar EKF | 36 m | 27 m | 1.2e-02 | 91.7% | 6.0 |
| benign (400 m) | catalogue only | 571 m | 524 m | 6.2e-05 | 21.7% | 4.5 |
| benign (400 m) | catalogue + radar EKF | 36 m | 27 m | 1.3e-36 | 0.0% | 5.9 |

## 10. Dynamic traffic load balancing (beams + frequency channels)

37-cell footprint, 14 beams, 12 channels x 60 Mbit/s, moving hotspots, 10 random scenarios. Static = reuse-3 plan from the base-load profile; dynamic = demand-driven steering (slew cost + hysteresis) and conflict-free channel reallocation.

| policy | demand served | Jain fairness | interference violations | beam re-points |
|---|---|---|---|---|
| static | 25.9% | 0.36 | 0 | 0 |
| dynamic | 33.1% | 0.58 | 0 | 32 |

Dynamic beat static in 10/10 scenarios.

## 11. NB-IoT protocol stack

Frame overhead 8 B (1 type/flags + 2 device id + 1 seq + 4 auth tag; +1 B when fragmented).

| reading | payload | on air (this stack) | IPv6/UDP/CoAP | saving |
|---|---|---|---|---|
| ship | 13 B | 21 B | 71 B | 70.4% |
| soil | 6 B | 14 B | 64 B | 78.1% |
| truck | 13 B | 21 B | 71 B | 70.4% |
| alert | 2 B | 10 B | 60 B | 83.3% |

120-byte message (3 fragments), 20% ACK loss, 200 messages per row:

| frame loss | delivered | frames/message (selective ACK) | frames/message (resend whole message) |
|---|---|---|---|
| 0% | 100.0% | 3.2 | 3.0 |
| 20% | 100.0% | 4.1 | 5.7 |
| 40% | 100.0% | 5.7 | 12.5 |

## 12. Distributed gRPC edge nodes

10 satellites + 2 gateways, each its own gRPC server hosting an Executive and a routing agent; a virtual-time orchestrator supplies clock, traffic and the failure (never routes).

| run | delivered | longest service gap | RPCs | wall |
|---|---|---|---|---|
| no failure | 1300/1300 | 0.02 s | 4799 | 3.8 s |
| node failure | 1196/1300 | 2.08 s | 5363 | 4.0 s |

Wire size for 100 telemetry points: CCSDS delta/varint 302 B, protobuf 882 B, JSON 4787 B (CCSDS for RF links, protobuf/gRPC for IP links between nodes and to ground).

## 13. CNN chip classifier (numpy-trained, ONNX Runtime, int8, pruned)

998 training chips (x8 augmentation), 559 unseen candidates; CNN has 1,265 parameters. ONNX vs numpy max difference 3.9e-07; int8 vs fp32 decision agreement 100.0%.

| model | recall @0.5 FA/100km2 | @1.0 | @2.0 | size | latency per chip |
|---|---|---|---|---|---|
| MLP int8 (numpy) | 71.9% | 76.4% | 78.6% | 40 kB | - |
| CNN fp32 (ONNX) | 94.4% | 94.4% | 94.4% | 5.5 kB | 9.2 us |
| CNN int8 (ONNX, QDQ) | 94.4% | 94.4% | 94.4% | 5.8 kB | 18.1 us |
| CNN pruned, keep 75% channels | 94.4% | 94.4% | 94.4% | 3.4 kB (733 params) | 7.3 us |
| CNN pruned, keep 50% channels | 91.0% | 93.3% | 93.3% | 1.9 kB (345 params) | 5.9 us |
| CNN pruned, keep 25% channels | 92.1% | 93.3% | 93.3% | 0.9 kB (101 params) | 4.6 us |

On this tiny model int8 QDQ adds quantise/dequantise nodes, so it is not smaller or faster than fp32 on x86 ONNX Runtime; structured pruning is what shrinks it. A YOLO-class detector could not be trained here (no PyTorch/Ultralytics in the build environment); the ONNX Runtime deployment path is the same for such a model.

## Limits (read before quoting any number)

* SAR data are **synthetic** (statistical clutter model). Real Sentinel-1 reading is implemented but was not exercised; real-data performance must be measured before any claim.
* IoT uplink is a link-budget/ALOHA-with-capture model, not a PHY-level NB-IoT simulation. Cost-per-message uses illustrative cost parameters (see `sat_iot/capacity.py`).
* Network model: +Grid ISLs, fluid flow with capacity limits; no packet-level queueing.
* Conjunction Pc uses an isotropic 0.5 km combined covariance and 10 m hard-body radius; debris catalog is synthetic with planted threats. Avoidance burn effect is computed with a J2 RK4 differential on SGP4 geometry (validate against GMAT/Orekit before operational use).
* The C flight core is built and tested on a host PC (x86-64, Linux) and is bit-equivalent to the Python reference on the tested scenarios; it has not been run on target flight hardware or an RTOS, and timing figures are host timings.
* Native components equal their references on the scenarios in the test-suite; they are not a substitute for flight qualification (radiation, EDAC, hardware watchdog, certified toolchain).
* Mesh/gRPC results use a +Grid ISL model with fluid-rate-free packet queues; handover is signalled instantly (ground plans it from ephemeris) while failures are silent. Hello/dead intervals and processing delays are modelled constants.
* Insight, telemetry and CNN results use synthetic data; the tracker/detector were tuned on the same generator family, so real-data performance will be lower. NEW/DEPARTED precision is weak (see section 8).
* Kalman results use SGP4 as truth and a synthetic catalogue error model; real catalogue covariances, sensor biases and manoeuvre execution errors are not modelled.
* Docker/K3s artefacts are generated and structurally validated but were not executed (no container runtime in the build environment); Orekit/STK/GMAT were not run - OEM/CDM files are self-consistency tested only.
* All figures are simulation outputs; none constitute flight-qualified performance.
