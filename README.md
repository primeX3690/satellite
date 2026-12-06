# orbital-prime

**A zero-LLM, CPU-only onboard autonomy and intelligence stack for small satellites** - decentralised mesh routing,
in-orbit data filtering, autonomous collision avoidance, NB-IoT store-and-forward - built as a Python reference model plus
native **C, C++, Rust and Java** components that are cross-validated against it, with gRPC/Protobuf edge nodes and
Docker/K3s deployment manifests.

> One idea: **send insight, not raw data, and let every satellite decide for itself** - so a small operator can offer
> maritime / agriculture / logistics / defence intelligence without Starlink-scale ground infrastructure.

## What is inside

| capability | where | headline result (simulation, see `results/REPORT.md`) |
|---|---|---|
| Shared onboard brain: budget-aware scheduler, FDIR, bus, CCSDS | `core/`, `flight/c/` | C flight core bit-identical to the Python executive; survives a 95% power loss and still performs the collision burn |
| **Decentralised ISL mesh** (hello, link-state flooding, SPF, store-carry-forward, congestion-aware) | `mesh/`, `java/` | 216 satellites: 99.3% delivered through a silent failure, 2.2 s reroute vs 93.7% / 20 s via ground loop; **Java engine identical to Python** |
| **Distributed edge nodes**: each satellite = its own gRPC server + Executive | `comms/` | independent OS processes reroute around a failed node with no controller |
| **Zero-waste telemetry** (error-bounded swinging-door compression + anomaly events) | `zerowaste/` | 99.8% fewer bytes, every sample within tolerance, 4/4 anomalies flagged |
| **SAR insight**: frame quality gate, registration, change detection, ship tracking, zone/border alerts, optical cloud screening | `sar_edge/` | moving ships 88-92% recall / 83-95% precision; event records instead of frames; cloud-mask IoU 0.91-0.99 |
| Edge-AI detector (CFAR + int8 NN) and **CNN -> ONNX Runtime**, int8, pruned | `sar_edge/` | 1.2k-parameter CNN, 0.9 kB after pruning |
| **Autonomous debris avoidance**: screening, **Kalman/EKF tracking**, covariance-based Pc, min-dv planner | `leo_gateway/` | radar fusion shrinks the miss uncertainty 20x, removes unnecessary burns (21.7% -> 0%) while flagging real threats (92%) |
| **Dynamic load balancer**: beam steering + conflict-free channel reassignment | `leo_gateway/beams.py` | +28% demand served vs static reuse-3, zero interference |
| **NB-IoT protocol stack**: 8 B frames, HMAC, fragmentation + selective ACK, DTN store-and-forward | `sat_iot/`, `rust/` | ship fix in 21 B vs 71 B over IPv6/UDP/CoAP; Rust codec byte-identical |
| Ground segment: telemetry service, authenticated commands, contact scheduling, TLE, **CCSDS OEM/CDM** | `comms/`, `ground_segment/`, `sim_common/` | OEM/CDM for Orekit/STK/GMAT interchange |
| Deployment: Dockerfile, Compose, K3s StatefulSets (hardened) | `docker/`, `deploy/` | generated + structurally validated; entrypoints run as real processes |

`docs/SPEC_COVERAGE.md` maps each requested capability to code, evidence and *what is not done*.

## Languages and roles
| language | role |
|---|---|
| Python | reference models, simulators, analysis, benchmarks (executable specification) |
| C11 | flight core: static memory, `-Werror`, ASan/UBSan/valgrind/cppcheck clean, bit-equivalent to Python |
| C++17 | CFAR + connected components, conjunction screening, RK4+J2 kernels (C ABI) |
| Rust | CCSDS codec, DTN store, NB-IoT frame codec with SHA-256/HMAC, `opc-ground` decoder CLI |
| Java 21 | high-fidelity mesh/packet-router engine, identical metrics to the Python reference |
| Protobuf/gRPC | telemetry, commands, ISL control/data between node processes |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# toolchains: gcc/g++/make, Rust (cargo), JDK 17+, optional cppcheck + valgrind
make check          # build C/C++/Rust/Java, quality gates, traceability, full pytest        (~10 min)
make bench          # every benchmark -> results/REPORT.md  (resumable; sections cached)      (~15 min)
make demo           # one-brain demo (power loss + collision avoidance)
make deploy         # generate topology + docker-compose.yml + K3s manifests
```
Python-only machine: `pip install -r requirements.txt && python -m pytest -q` runs everything except the native cross-checks (they skip without toolchains).

Run the distributed nodes as real processes on localhost (the same entrypoints the containers run):
```bash
python -m deploy.local_demo --sats 8 --seconds 30 --fail-at 12     # one OS process per satellite/gateway + orchestrator, silent node failure
```

## Repository map
```
core/ flight/c/        Python reference executive + C flight core (scheduler, budgets, FDIR, bus, CCSDS)
mesh/ java/            decentralised link-state mesh (agent, packet-level simulator, A*) + Java engine
comms/ proto/          gRPC node/ground/commands, orchestrator, node entrypoints, protobuf schema
zerowaste/             error-bounded telemetry compression + anomaly events + wire codec
sar_edge/              scenes, RDA focusing, CFAR + NN, CNN/ONNX, insight pipeline (gate/change/track/zones/optical)
leo_gateway/           topology, routing, recovery, conjunction, EKF tracking, planner, beams
sat_iot/               devices, uplink, DTN store, onboard apps, NB-IoT stack, capacity study
sim_common/            SGP4 constellations, geodesy, link budget, faults, TLE, CCSDS OEM/CDM
ground_segment/        contact windows + antenna scheduling
cpp/ rust/             native kernels and codecs (+ opc-ground CLI)
docker/ deploy/        Dockerfile, manifest generator (Compose, K3s)
native/ tests/ tools/  loaders + cross-validation harness, pytest suite, traceability checker
benchmarks/ docs/      run_all/extra/native_bench, REQUIREMENTS, TRACEABILITY, ICD, FMEA, SPEC_COVERAGE, ROADMAP ...
```

## Engineering evidence
* `docs/REQUIREMENTS.md`: 72 requirements, each verified by tagged automated tests (`docs/TRACEABILITY.md`; CI fails otherwise).
* Cross-validation: C == Python (SoC to 1e-9, identical modes/stats), CCSDS byte-identical Python = C = Rust, Rust DTN store and NB-IoT codec == Python, C++ kernels == numpy/scipy, **Java mesh == Python**, ONNX Runtime == numpy CNN.
* `docs/ICD.md` (packets, frames, gRPC), `docs/FMEA.md` (29 failure modes), `docs/CODING_STANDARD.md`, `results/REPORT.md` (every number, with a Limits section).

## Honest status
All of this runs and is tested on **simulated and synthetic data**: SAR scenes are statistical models (a Sentinel-1 reader exists but has not been exercised), the debris catalogue is synthetic, the C core has run on a host PC only, and nothing is flight-qualified.
v0.4/v0.5 added: AEAD NB-IoT frames with key rotation (Python + uncompiled Rust), antenna-pattern C/I beam allocation, tracker lost-track re-link, hard-negative SAR classifier training, OEM comparison harness + Orekit project, YOLOv8-format ONNX adapter + training script, container run script (see docs/V04_RESULTS.md).
Not done: **STK/Orekit were not run** (OEM/CDM interchange files are provided and round-trip tested); **PyTorch/YOLOv8 were not available** (a numpy-trained CNN exported to ONNX replaces them); Docker/K3s manifests are generated and validated but were not executed. `docs/ROADMAP.md` lists exactly what closes each gap.
