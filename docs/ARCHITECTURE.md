# Architecture

```
   sat_iot            leo_gateway             sar_edge          <- mission apps (core.App plug-ins)
 IoTReceiverApp      ConjunctionApp          SarProcessingApp
 DownlinkApp         RoutingApp
        \                 |                      /
         +----------- core.Executive ------------+
           Scheduler | Budgets | FDIR | Bus | Telemetry | CCSDS
                          |
                     sim_common  (SGP4, geodesy, link budget, faults)
```

## v0.3 additions
```
 ground segment:  comms.ground (gRPC telemetry + command gateway)  |  ground_segment (contact planning)  |  sim_common.ccsds_nav (OEM/CDM)
 per-satellite micro-server (comms.node, one gRPC endpoint each):
     core.Executive ->  MeshApp (mesh.agent: hello / LSA / SPF / forwarding / store-carry-forward)
                        TelemetryApp (zerowaste: SDT compression + events)       <- mission apps from earlier layers
     payload apps:  sar_edge.insight (gate, change, track, zones)  |  leo_gateway (EKF, Pc, planner, beams)  |  sat_iot.stack (NB-IoT)
 engines:  mesh.sim (Python)  <=>  java/.../Mesh.java (identical metrics)      deploy: docker/ + deploy.generate -> compose, K3s
```
See `docs/SPEC_COVERAGE.md` for the mapping from the requested capabilities to modules.

## core
* **App API** (`core/app.py`): every mission declares `cost()` (power W, CPU ms, downlink bytes), `priority`,
  `period_s`, `essential` (runs in SAFE mode) and `degradable` (half rate in DEGRADED).
* **Budgets** (`core/budgets.py`): battery with eclipse/solar, first-order thermal model, CPU ms/tick, downlink window bytes.
* **Scheduler** (`core/scheduler.py`): per tick, due apps ordered by priority; an app runs only if all budgets allow,
  otherwise it is deferred and counted (deadline-miss statistics).
* **FDIR** (`core/fdir.py`): SoC/temperature -> NOMINAL/DEGRADED/SAFE with hysteresis; app exceptions, injected SEUs and
  watchdog timeouts isolate the app and warm-restart it after a delay; recovery times recorded.
* **Bus / Telemetry / CCSDS**: apps communicate only through the bus; every downlink uses CCSDS Space Packets with CRC-16.

## Mission modules
**sat_iot** - devices (ships/farms/trucks) -> slotted-ALOHA-with-capture uplink with link budget and Doppler
pre-compensation -> priority DTN store (TTL, dedupe, overflow policy) -> aggregated CCSDS downlink over ground stations.
Receiver RX is duty-cycled by the autonomy layer (powered only when devices are in footprint).

**leo_gateway** - +Grid ISL topology from SGP4 geometry; static vs congestion-priced routing; failure model where only
*when the network learns of the failure* differs (2 s onboard vs 120 s ground loop); conjunction screening
(coarse screen -> exact segment-minimum TCA -> Pc) and a minimum-dv planner (RK4+J2 differential on SGP4 geometry).

**sar_edge** - synthetic maritime scenes with truth; RDA focusing (range compression, RCMC, azimuth compression);
CA-CFAR candidates -> int8 numpy MLP chip classifier -> value-density triage -> chip + CCSDS downlink.

## Rules
1. Apps never import each other; they use `core.bus`.
2. Every claim in a pitch maps to a number in `results/REPORT.md` produced by `benchmarks/run_all.py`.
3. Hardware phase: `core/` is plain Python with no heavy deps; port targets are cFS apps / F Prime components.
