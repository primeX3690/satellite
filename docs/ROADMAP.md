# Roadmap: from validated simulation to flight heritage

Legend: **DONE** (in this repository, tested) - **NEXT** (bounded, no special hardware) - **LATER** (needs partners/funding/hardware).
Every milestone has an exit criterion a reviewer can check.

## Where we are (DONE)
| area | delivered | evidence |
|---|---|---|
| Onboard brain | scheduler + budgets + FDIR + bus + CCSDS in Python (reference), C (flight core), Rust (codecs) | cross-validation tests, REPORT s.5 |
| Decentralised mesh | link-state agents, packet-level DES, A*, congestion-aware costs; Python + **Java** engines identical | REPORT s.6, REQ-MESH-01..07 |
| Distributed edge nodes | each satellite a gRPC server with its own Executive; node/orchestrator/ground entrypoints; real-process failover test | REPORT s.12, REQ-COM-01..06 |
| Telemetry | error-bounded SDT compression, anomaly events, varint/CCSDS, protobuf comparison | REPORT s.7 |
| SAR | focusing, CFAR+NN, **CNN->ONNX/int8/pruned**, quality gate, change detection, tracker, zones, optical clouds | REPORT s.3, s.8, s.13 |
| Collision avoidance | screening, **EKF fusion**, covariance Pc, planner, burn gating by budgets | REPORT s.2, s.9 |
| Load balancing | beam steering + channel reassignment | REPORT s.10 |
| NB-IoT | 8 B authenticated frames, fragmentation/selective ACK, DTN store (Python+Rust) | REPORT s.11 |
| Interop + deployment | TLE, CCSDS OEM/CDM, Dockerfile, Compose, K3s manifests | REQ-INT, REQ-DEP |
| Process | 72 requirements / 146 tagged tests, ICD, FMEA (29 modes), CI, sanitizers | `docs/` |

## M1 - Validate against real data and reference tools (NEXT, 4-6 weeks, no hardware)
* **Orekit / STK / GMAT:** load our OEM and CDM files in Orekit (Java, Maven) and GMAT; compare SGP4 propagation, TCA, miss distance and Pc on >= 10 real conjunction events (public CDMs). *Exit:* differences within agreed tolerances, documented.
* **SAR on real data:** run `sar_edge` (detector, CNN, insight pipeline) on Sentinel-1 GRD with ship labels (xView3-SAR / SSDD), repeat-pass pairs for change detection. *Exit:* recall/FAR table on >= 200 real scenes; retrain the CNN on real chips; revisit tracker thresholds.
* **YOLO-class detector** (adapter, dataset exporter and training script exist since v0.4; weights do not): train a YOLOv8-nano on a GPU machine, export to ONNX, run it through the existing `OnnxChipClassifier`-style runtime; compare size/latency/recall with the 1.2k-parameter CNN. *Exit:* measured trade-off table.
* **NB-IoT PHY:** compare link model and frame sizes with 3GPP TR 36.763 NTN assumptions; AEAD (ChaCha20-Poly1305, per-device HKDF keys, epoch rekeying) exists in Python since v0.5; remaining: compile/run the Rust port, link-margin table. *Exit:* link-margin table reviewed.

## M2 - Run the deployment for real (NEXT, 2-3 weeks)
* Build the image and run the generated Compose and K3s manifests (3 planes x 4 satellites); inject node/link failures with chaos tooling; collect the same metrics as REPORT s.6/12. *Exit:* container results match the in-process cluster within tick quantisation.
* Replace the virtual-time tick with a message-timestamp scheduler to remove per-hop tick quantisation; add mTLS between nodes.

## M3 - Flight-software port (NEXT, 6-8 weeks)
* Wrap each `core.App` as a **cFS app** (or F Prime component) around `flight/c`; keep CCSDS formats/ICD. Add telecommand uplink with the same allow-list/auth logic as `comms.ground.CommandGateway`.
* FDIR retry caps and escalation (FMEA 2), memory scrubbing hooks (FMEA 5). *Exit:* cFS build reproduces the replay traces (`opc_replay`).

## M4 - Hardware-in-the-loop (NEXT, 4-6 weeks, one Raspberry Pi / STM32 / Zynq board)
* Run executive + one mission app on target; measure WCET, power, thermal; replace `Cost`/`BudgetConfig` assumptions with measurements; hardware watchdog (FMEA 3). *Exit:* measured WCET and power table.

## M5 - Pilot and funding (parallel from M1)
* Pilot offer to small EO/IoT operators: licence of `core/` + `mesh/` + one mission app, with REPORT, TRACEABILITY and FMEA as proof; only measured numbers quoted.
* Grants (IN-SPACe, iDEX, TDB, international fellowships) and investors use the integrated demo, REPORT and SPEC_COVERAGE. *Exit:* >= 1 signed LOI/pilot.

## M6 - Flight demonstration (LATER)
* CubeSat hosted payload or rideshare with the C core and one app; radiation / thermal-vacuum campaign via partner; EDAC and hardened toolchain; independent V&V.

## Known gaps we are not hiding
1. No real-data results yet (M1). 2. STK/Orekit not run; PyTorch/YOLOv8 unavailable here. 3. Containers not executed here (M2). 4. Insight NEW/DEPARTED precision is weak (20-35%); moved-ship tracking is good (83-95%). 5. Kalman results rely on a synthetic catalogue-error model. 6. Beam RF model is an envelope pattern + C/I (no array scan loss, noise or rain). 7. NB-IoT stack is not a 3GPP PHY/MAC; payload encryption + rekeying exist in Python, and the Rust port has never been compiled. 8. C core is MISRA-*inspired*, not certified; cooperative executive needs a hardware watchdog. 9. Network models are packet-queue level with instant, ephemeris-planned handover.

## How to use this roadmap with a professor
Ask them to review: the M1 exit criteria, the FMEA residual-risk column, `docs/SPEC_COVERAGE.md` (what is claimed vs not), and the cross-validation approach (Python as executable specification; C/C++/Rust/Java proven equivalent). Those are where expert feedback is most valuable.
