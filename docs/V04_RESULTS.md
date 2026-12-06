# v0.4 / v0.5 measured results (synthetic data)

Everything below was produced by the code in this repository on simulated scenes, and re-measured on the final build.
Event counts are small (tens), so a difference of a few points is within sampling noise: read direction, not verdict.
Not operational performance.

## 1. Tracker lost-track hold (REQ-SAR-14) and hard-negative training (REQ-SAR-16)
Held-out data: 16 revisit series x 5 frames (seeds 100+); training seeds 4000+, mining seeds 9000+ (disjoint).
`hold=0` is the original tracker; `hold=2` keeps a lost track re-linkable one extra revisit (DEPARTED is delayed; the evaluator's
DEPARTED matching slack is widened by `hold`). "previous" = classifier from `insight_pipeline()`; "hard-neg" =
`train_with_hard_negatives(n_scene=200, n_series=60, n_mine=100, rounds=3)` (~7.3 k training candidates, ~190 s on one CPU core).

Detector level (40 held-out frames, p >= 0.6):
| model | ghost detections / frame | ship recall |
|---|---|---|
| previous | 1.20 | 0.930 |
| hard-neg | 0.35 | 0.970 |

Event level, recall R / precision P (tp, fp in brackets where small):
| revisit | hold | model | NEW R / P | DEPARTED R / P | MOVED R / P |
|---|---|---|---|---|---|
| 30 s | 0 | previous | 0.50 / 0.39 | 0.64 / 0.24 | 0.92 / 0.97 |
| 30 s | 2 | previous | 0.50 / 0.41 | 0.64 / 0.32 | 0.93 / 0.97 |
| 30 s | 0 | hard-neg | 0.71 / 0.91 (10 tp, 1 fp) | 0.73 / 0.44 | 0.96 / 0.99 |
| 30 s | 2 | hard-neg | 0.71 / 0.91 | 0.73 / 0.53 | 0.96 / 0.99 |
| 90 s | 0 | previous | 0.48 / 0.23 | 0.61 / 0.38 | 0.88 / 0.88 |
| 90 s | 2 | previous | 0.36 / 0.18 | 0.55 / 0.46 | 0.88 / 0.86 |
| 90 s | 0 | hard-neg | 0.68 / 0.47 (17 tp, 19 fp) | 0.76 / 0.52 | 0.91 / 0.93 |
| 90 s | 2 | hard-neg | 0.64 / 0.47 | 0.71 / 0.63 | 0.91 / 0.93 |

Reading
* Diagnosis before the fix (36 false NEW/DEPARTED events, 8 series): 23 were lost-track identity switches, 12 were detector ghosts that
  persisted two frames. The hold targets the first group, hard negatives the second.
* Hold alone: DEPARTED precision +8 points at both revisit times, NEW precision unchanged, at the cost of delay and (90 s) some recall.
* Hard negatives: ghosts per frame 1.20 -> 0.35 and recall up; NEW precision 0.23-0.39 -> 0.47-0.91, DEPARTED 0.24-0.38 -> 0.44-0.63 together
  with the hold. At 90 s revisits NEW (0.47) and DEPARTED (0.52-0.63) are still weak: only 25-36 events exist per row, and a single event moves a
  precision by 2-4 points.
* Only 11-36 of ~1500 mined negatives per round scored above 0.3: the classifier already rejects almost all clutter; what remains looks
  like a ship to the features used (a feature the simulator may not even contain, e.g. wakes or polarimetry, or real data is needed).
* Run-to-run spread is real: a first run of the same configuration in an earlier session gave 0.55 ghosts/frame and NEW P 0.82 at 30 s
  (9 tp, 2 fp); two clean reruns of the final build agree exactly with each other (0.35, 10 tp / 1 fp). Quote a range, not a point.
* `hold=0` stays the default so earlier benchmark numbers remain reproducible.

## 2. RF-aware beam allocation (REQ-GW-12)
45 km cells, satellite at 550 km, 14 beams, 12 channels, C/I threshold 12 dB, 600 s demand trace with hotspots.
| 3 dB beamwidth | static reuse-3 / dynamic adjacency / dynamic C/I-aware: served fraction | channels below 12 dB C/I |
|---|---|---|
| 4 deg (narrow) | 0.276 / 0.377 / 0.372 | 0% / 0% / 0% |
| 8 deg (overlapping) | 0.025 / 0.112 / 0.278 | 93% / 68% / 0% |
| 10 deg | 0.025 / 0.019 / 0.196 | 93% / 94% / 0% |

With narrow beams the earlier abstract model was fine (the C/I-aware allocator even serves slightly less); once beams overlap,
adjacency-only colouring and the static plan silently produce unusable channels, which the earlier model could not show.

## 3. NB-IoT AEAD, key rotation and the Rust port
* Ship fix: 13 B reading -> 25 B on air (4 B header + 8 B Poly1305 tag), versus 21 B with the integrity-only HMAC frame and ~71 B for IPv6/UDP/CoAP.
* Rotation (REQ-NB-07): epoch-keyed HKDF, automatic before the 32-bit counter wraps, 6 tests (no nonce reuse over 4 rotations, stale epoch
  and replay rejected, resync after <= `max_epoch_skip` lost rotations, forged frames never move receiver state). Epoch-0 frames are
  bit-identical to the pre-rotation format.
* Rust (`rust/src/aead.rs`, `rust/tests/aead_tests.rs`, REQ-NB-08): **never compiled or run - there is no Rust toolchain in the build
  sandbox.** Verified instead: the exact limb/carry arithmetic of Poly1305 and ChaCha20 was mirrored line-by-line in Python (explicit u32
  wrapping, u64-overflow assertion) and matched the `cryptography` library on 1187 checks (AEAD seal and Poly1305 over lengths 0-500 plus
  all-0xFF edge cases) with 0 mismatches; the Rust tests carry golden vectors (RFC 8439 sections 2.3.2 / 2.5.2 / 2.8.2, HKDF keys, two complete
  frames including an epoch-3 fragment) generated from the Python implementation. Expect at most small compile fixes; if a golden vector
  fails, the Rust code (not the vector) is wrong.

## 4. What could not be measured here
`sgp4`, `grpcio`, `pytest`, `cargo`, a JDK compiler, Docker and PyTorch are not installable in the build sandbox (no network), so tests needing them
(`test_comms`, `test_integration`, `test_interop`, `test_leo_gateway`, Rust, Java mesh, deployment-process tests, `validation.export_ours`) were
not run for these revisions. The changes touch existing modules only in `sar_edge/tracker.py`, `sar_edge/insight.py` and `sar_edge/run.py`
(defaults unchanged) and `rust/src/nbstack.rs` (one function made `pub(crate)`) - run `make check` / `cargo test` on a full machine to confirm.
