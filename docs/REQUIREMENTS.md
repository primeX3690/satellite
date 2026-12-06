# System requirements and verification method

Every requirement has a stable ID. `tools/traceability.py` checks that each ID is verified by at least one automated
test (tagged `verifies:` in the test source) and regenerates `docs/TRACEABILITY.md`. A requirement without a test fails CI.

| ID | Requirement | Verification |
|---|---|---|
| REQ-CORE-01 | The scheduler shall never commit a load that drives the battery below the NOMINAL reserve (15% SoC), and shall never let SoC reach zero. | unit (Python, C) |
| REQ-CORE-02 | Under resource contention the higher-priority app shall run and the lower-priority app shall be deferred (not dropped). | unit (Python, C) |
| REQ-CORE-03 | FDIR shall move NOMINAL -> DEGRADED -> SAFE on low SoC / over-temperature with hysteresis on recovery; in SAFE only `essential` apps run. | unit (Python, C) |
| REQ-CORE-04 | An app exception, error return or step-time overrun shall isolate that app only, and the app shall be warm-restarted after the restart delay. | unit (Python, C) |
| REQ-CORE-05 | An app deferred by the scheduler (policy) shall not be treated as faulty. | unit (Python) |
| REQ-CORE-06 | Injected SEU, power-dip and thermal faults shall be handled and the platform restored afterwards. | unit (Python) |
| REQ-CORE-07 | CCSDS space packets shall round-trip, be rejected on any malformed header/length/CRC, and every single-bit error shall be detected. | unit + fuzz (Python, C, Rust) |
| REQ-CORE-08 | The C flight core shall reproduce the Python reference executive: SoC/temperature within 1e-9, identical modes and scheduler statistics, on fixed and randomised scenarios. | cross-validation |
| REQ-CORE-09 | Python, C and Rust CCSDS encoders shall produce byte-identical packets and agree on validity. | cross-validation |
| REQ-CORE-10 | Native code shall build warning-free with strict flags (`-Wall -Wextra -Wpedantic -Wconversion -Werror`), use no dynamic memory in the flight core, and be clean under ASan/UBSan, valgrind and cppcheck. | quality gates |
| REQ-CORE-11 | The software bus shall deliver in FIFO order, bound its queue, and count dropped messages instead of overflowing. | unit (C) |
| REQ-SIM-01 | Orbit, geodesy and link-budget primitives shall match closed-form values (Kepler speed, FSPL, Doppler sign, elevation geometry). | unit |
| REQ-IOT-01 | The DTN store shall serve alerts first and, on overflow, evict the lowest-priority newest bundle without exceeding capacity. | unit (Python, Rust) |
| REQ-IOT-02 | The store shall drop duplicates (bounded dedupe window) and expired bundles (TTL), and reject bundles that can never fit. | unit (Python, Rust) |
| REQ-IOT-03 | Uplink contention shall model collisions and capture: a lone strong sender succeeds, equal-power collisions fail. | unit |
| REQ-IOT-04 | Doppler pre-compensation shall be required for the link: residual shift without it exceeds the receiver tolerance. | unit |
| REQ-IOT-05 | In the nominal scenario end-to-end delivery shall exceed 90% with measured latency percentiles; loss of a node shall lose only its buffered data. | system simulation |
| REQ-IOT-06 | Power-aware receiver duty-cycling shall keep a higher minimum battery SoC than an always-on receiver without reducing delivery. | system simulation |
| REQ-IOT-07 | The Rust bundle store shall be behaviourally identical to the Python reference under randomised operation sequences (results, order, counters). | cross-validation |
| REQ-GW-01 | The ISL topology shall be a +Grid (one intra-plane and one inter-plane link per satellite) with physically valid line-of-sight and delay. | unit |
| REQ-GW-02 | After a worst-case node/link failure, autonomous onboard rerouting shall deliver more demand and reroute faster than ground-in-the-loop rerouting. | system simulation |
| REQ-GW-03 | Under congestion, load-aware routing shall deliver at least as much demand as static shortest-path routing. | system simulation |
| REQ-GW-04 | Conjunction screening shall find planted close approaches at the planted miss distance with no false high-Pc alarms from background objects, using exact segment-minimum TCA. | system simulation |
| REQ-GW-05 | The avoidance planner shall bring Pc to <= 1e-6 with dv < 1 m/s and < 50 g propellant, and shall return "no maneuver" when Pc is already acceptable. | system simulation |
| REQ-GW-06 | The planner shall report infeasibility when the lead time is too short. | unit |
| REQ-GW-07 | The C++ screening and RK4+J2 kernels shall equal the numpy references (identical hit sets; positions within 1e-6 km) and leave planner results unchanged. | cross-validation |
| REQ-SAR-01 | RDA focusing shall produce a point target at the correct position with range resolution < 8 m, azimuth resolution < 15 m and PSLR < -25 dB. | unit |
| REQ-SAR-02 | CFAR shall detect all strong ships and its calibrated threshold shall bound clutter false alarms. | unit |
| REQ-SAR-03 | The int8-quantised classifier shall agree with fp32 on > 93% of decisions and fit in < 100 kB. | unit |
| REQ-SAR-04 | Downlinked detections shall round-trip through CCSDS packets and triage shall respect the byte budget. | unit |
| REQ-SAR-05 | The C++ CFAR shall match scipy statistics (relative error < 2e-4) and produce identical candidate lists. | cross-validation |
| REQ-SAR-06 | Synthetic scenes shall be reproducible from the seed, speckle filtering shall reduce variance preserving the mean, and the recall-at-FAR metric shall be exact. | unit |
| REQ-GND-01 | TLE catalogues shall round-trip with < 0.5 km position error after 1 day, reject bad checksums, and feed the screening pipeline. | unit |
| REQ-GND-02 | The contact scheduler shall be optimal for a single antenna (vs brute force) and produce conflict-free multi-antenna plans. | unit |
| REQ-GND-03 | The Rust ground decoder shall decode clean streams, flag corrupted packets and sequence gaps, and return distinct exit codes. | integration |
| REQ-TLM-01 | Swinging-door compression shall bound the reconstruction error of every raw sample by the channel tolerance and archive at least one point per keep-alive interval. | unit + property tests |
| REQ-TLM-02 | The telemetry wire format (zig-zag varints, delta-coded points, CCSDS packets) shall round-trip exactly and reject truncated/oversized varints. | unit |
| REQ-TLM-03 | The zero-waste pipeline shall cut downlinked bytes by > 98% versus the send-everything frame while keeping all samples within tolerance and flagging injected anomalies with no false events. | system simulation |
| REQ-TLM-04 | Python and Rust varint/zig-zag primitives shall be identical. | cross-validation |
| REQ-MESH-01 | A satellite agent shall route hop-by-hop from locally learned state only, with exact expected latency on a reference topology, and TTL/expiry shall stop looping/stale packets. | unit |
| REQ-MESH-02 | Packets with no route (blind spot) shall be held and delivered once a route appears (store-carry-forward) with no loss. | unit |
| REQ-MESH-03 | After a silent node failure, hello-based local detection shall restore service within seconds and deliver more traffic than a ground-in-the-loop reaction. | system simulation |
| REQ-MESH-04 | Congestion-aware link costs (local queue delay in LSAs) shall spread load over parallel paths and increase delivery under overload. | system simulation |
| REQ-MESH-05 | The mesh scenario text format shall round-trip. | unit |
| REQ-MESH-06 | A* with the light-time heuristic shall return the same optimal cost as Dijkstra while expanding fewer nodes. | unit |
| REQ-MESH-07 | The Java mesh engine shall produce metrics identical to the Python reference on random and constellation scenarios (incl. failures and recoveries). | cross-validation |
| REQ-SAR-07 | The frame quality gate shall reject blank, saturated, RFI-contaminated and noise-dominated frames, accept clean frames, and registration shall recover platform shifts. | unit |
| REQ-SAR-08 | The multi-frame tracker shall coast through missed detections, declare departures only after consecutive misses, stay silent for static objects, and announce a new object only on a second sighting. | unit |
| REQ-SAR-09 | Zone/border alerts shall be geometrically exact and the event record format shall round-trip while omitting stationary un-alerted objects. | unit |
| REQ-SAR-10 | Optical cloud screening shall reach IoU > 0.85, discard cloudy frames, and never downlink a cloudy tile. | unit |
| REQ-SAR-11 | The insight pipeline shall report moving ships with useful recall/precision and reduce downlink bytes by > 99.99% versus raw frames. | system simulation |
| REQ-SAR-12 | CNN back-propagation shall match numerical gradients. | unit |
| REQ-SAR-13 | The CNN shall export to ONNX and reproduce numpy outputs in ONNX Runtime, int8 quantisation shall agree with fp32, structured pruning shall shrink the model keeping accuracy, and the ONNX model shall be a drop-in classifier for the SAR pipeline. | unit |
| REQ-SAR-14 | The tracker's optional lost-track hold shall re-link a re-appearing detection to its track (one MOVED event, same identity) instead of fabricating a DEPARTED + NEW pair, and shall still report a real departure once the hold expires. | unit |
| REQ-SAR-15 | The YOLOv8-format ONNX adapter shall decode the Ultralytics output layout, apply class-aware NMS, merge overlapping tiles into single detections and emit the pipeline's candidate schema; the synthetic YOLO dataset exporter shall write valid labels. | unit (stub network) |
| REQ-SAR-16 | The hard-negative miner shall exclude static platforms from the training negatives, add mined ghost candidates to retraining over several rounds, and expose ghost-rate/recall measurement on held-out series. | unit |
| REQ-GW-08 | The Kalman filters shall converge to the Riccati solution (linear) and be statistically consistent (NEES) in the orbit EKF, shrinking uncertainty by > 10x with onboard radar fusion. | unit + Monte Carlo |
| REQ-GW-09 | The encounter-plane collision probability shall match closed forms and, fed by the filtered covariance, shall flag real threats while not flagging benign passes. | unit + Monte Carlo |
| REQ-GW-10 | Beam/channel assignment shall never allow adjacent beams to share a channel and shall serve the busiest cells first. | unit |
| REQ-GW-11 | Dynamic beam steering plus channel reassignment shall serve more demand than the static reuse-3 plan without interference. | system simulation |
| REQ-GW-12 | With a modelled antenna pattern, the interference-aware channel allocator shall leave no allocated channel below the C/I threshold where adjacency-only colouring does, and shall serve more demand than it when beams overlap. | unit + system simulation |
| REQ-NB-01 | The NB-IoT frame shall have <= 9 B overhead, authenticate with a truncated HMAC, reject every single-bit error, replays and out-of-window counters. | unit + fuzz (Python, Rust) |
| REQ-NB-02 | SHA-256 and HMAC-SHA256 shall match the NIST/RFC 4231 vectors and Python hashlib. | unit + cross-validation |
| REQ-NB-03 | Sensor readings shall encode compactly (>60% fewer bytes on air than IPv6/UDP/CoAP) and round-trip. | unit |
| REQ-NB-04 | Fragmentation with selective-ACK retransmission shall deliver messages over lossy links and the receiver shall ignore forgeries, replays and duplicates. | unit |
| REQ-NB-05 | The Rust NB-IoT frame codec shall be byte-identical to the Python reference. | cross-validation |
| REQ-NB-06 | The AEAD NB-IoT frame mode shall use ChaCha20-Poly1305 (RFC 8439 vector), keep payloads confidential, reject every single-bit error, replays, forged device ids and cross-device keys, and derive per-device keys from a master key. | unit + test vector |
| REQ-NB-07 | The AEAD NB-IoT mode shall rotate keys by epoch (automatic before 32-bit counter exhaustion or on demand) without ever reusing a (key, nonce) pair, keep epoch 0 bit-compatible with the pre-rotation format, resynchronise after bounded lost rotations, and never let an unauthenticated frame change receiver state. | unit |
| REQ-NB-08 | The Rust AEAD module (`rust/src/aead.rs`) shall implement ChaCha20, Poly1305, AEAD and HKDF to RFC 8439/5869, produce frames byte-identical to the Python mode, rotate epochs without nonce reuse and resynchronise within the skip limit. | Rust integration tests with golden vectors (NOT compiled where this was written) |
| REQ-COM-01 | Each satellite shall be an independent gRPC endpoint hosting its own executive and routing agent and shall route with no central controller. | system simulation |
| REQ-COM-02 | A node failure shall be detected locally over RPC-connected nodes and traffic shall reroute. | system simulation |
| REQ-COM-03 | Compressed telemetry shall reach the ground over gRPC and reconstruct within tolerance. | system simulation |
| REQ-COM-04 | The command gateway shall accept only allow-listed, authenticated, strictly increasing-counter commands for the right satellite. | unit |
| REQ-COM-05 | The wire-size ordering CCSDS-delta < protobuf < JSON shall hold and protobuf shall round-trip losslessly. | unit |
| REQ-COM-06 | The container entrypoints shall run as independent OS processes driven by a remote orchestrator and survive a node failure. | integration |
| REQ-INT-01 | OEM ephemeris messages shall round-trip with required keywords validated. | unit |
| REQ-INT-02 | CDM conjunction messages shall round-trip with probability, relative state and valid RTN covariances. | unit |
| REQ-DEP-01 | Generated Docker Compose and K3s manifests shall be hardened (non-root, read-only rootfs, dropped capabilities, resource limits, restricted network) and complete for the constellation. | structural validation |
| REQ-VAL-01 | The OEM comparison harness shall report ~0 difference for identical ephemerides, localise an injected timing error as along-track, and parse the fractional-second formats of external tools. | unit |
| REQ-SYS-01 | With one executive hosting IoT, SAR, routing and conjunction apps, the platform shall survive a 95% array power loss without blackout and still execute the avoidance burn. | system simulation |
