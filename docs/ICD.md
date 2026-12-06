# Interface Control Document (v0.2)

All multi-byte fields are **big-endian**. Time is seconds from the mission epoch (2026-01-01 00:00 UTC in simulation).
Packets follow CCSDS 133.0-B-2 (Space Packet Protocol) with a project-specific CRC trailer.

## 1. Space packet (all downlinks)
| bytes | field | notes |
|---|---|---|
| 0-1 | `version(3)=0 | type(1) | sec_hdr(1)=0 | APID(11)` | type 0 = telemetry, 1 = telecommand |
| 2-3 | `seq_flags(2)=0b11 | seq_count(14)` | unsegmented, wraps at 16384 |
| 4-5 | `data_length` | (payload length + 2 CRC bytes) - 1 |
| 6.. | payload | 1 .. 65 534 bytes |
| last 2 | CRC-16/CCITT-FALSE | poly 0x1021, init 0xFFFF, over header + payload; check value of "123456789" = 0x29B1 |

Implementations: `core/ccsds.py`, `flight/c/src/opc_ccsds.c`, `rust/src/ccsds.rs` (byte-identical, REQ-CORE-09).

## 2. APIDs
| APID | content | producer | consumer |
|---|---|---|---|
| 0x101 | IoT bundle aggregate | `sat_iot.protocol.aggregate` | `opc-ground`, ground IoT gateway |
| 0x201 | SAR detection chip | `sar_edge.downlink.packetize` | ground analyst tools |

### 2.1 APID 0x101 payload: repeated records
`dev:u32 | mid:u32 | prio:u16 (0=alert,1=normal) | size:u16 | filler: min(size,4) bytes`
(record length = 12 + min(size,4)).

### 2.2 APID 0x201 payload
`scene:u16 | row:u16 | col:u16 | chip_len:u16 | p_ship:u8 (p*255) | area_px:f32 | zlib(chip 48x48 u8, log-amplitude)`.
Chip scaling: `u8 = clip((20*log10(DN/3000) + 40) * 255/70)`.

## 2b. Additional APIDs and the NB-IoT frame
| APID | content | producer |
|---|---|---|
| 0x202 | SAR event record(s): `scene:u16 kind:u8 row:u16 col:u16 area:u16 speed_dm_s:u16 flags:u8 conf:u8` (14 B each; kinds 1 new, 2 moved, 3 departed, 4 static, 5 zone, 6 frame-rejected; flags bit0 in-zone, bit1 border crossed) | `sar_edge.change.encode_events` |
| 0x301 | compressed telemetry points per channel (`channel n t0 v0 (dt dv)*`, zig-zag varints) | `zerowaste.codec.encode_points` |
| 0x302 | telemetry event records (`channel t_ms kind magnitude`) | `zerowaste.codec.encode_event` |

**NB-IoT frame** (`sat_iot/stack.py`, `rust/src/nbstack.rs`; big-endian): `b0 = ver(2)=1 | type(2) | flags(4)` (type 0 data, 1 ack, 2 beacon, 3 join; flags bit0 FRAG, bit1 ACKREQ, bit2 ALERT) - `dev:u16` - `seq:u8` - [`frag_idx(4)|frag_total-1(4)` if FRAG] - payload (<= 40 B) - `tag:4 B = HMAC-SHA256(key, header|payload|counter_u32)[:4]`. The 32-bit frame counter is not transmitted; the receiver searches (last, last+16] (replay protection). ACK payload: `seq:u8 | bitmap:u16`.
Sensor TLV: `kind:u8` then zig-zag varints (ship: lat 1e-5 deg, lon, sog 0.1 kn, cog deg; soil: moisture 0.1 %, temp 0.1 C, pH 0.01; truck: lat, lon, speed 0.1 km/h, fuel %, door; alert: code).

## 2c. gRPC services (`proto/opc.proto`, package `opc.v1`)
`Ground`: `StreamTelemetry(stream TelemetryBatch) -> Ack`, `SendCommand(Command) -> CommandResult` (satellite-side gateway: allow-list, `auth_tag = HMAC-SHA256(key, "sat|name|counter")[:8]`, strictly increasing counter).
`Isl`: `Control(IslCtl: hello | lsa)`, `Forward(IslPacket)`, `Inject`, `SetLinkState`, `Tick(TickMsg)`, `SetAlive`, `GetStats`. Handlers only enqueue; processing happens on the node's own tick.
Navigation messages: CCSDS OEM 2.0 (TEME state vectors, Lagrange degree 7) and CDM 1.0 (TCA, miss distance, relative RTN state, Pc, RTN position covariance per object) from `sim_common/ccsds_nav.py`.

## 3. Core executive API (C: `flight/c/include/opc_core.h`; Python: `core/`)
| item | meaning |
|---|---|
| `Cost{power_w, cpu_ms, downlink_bytes}` | per-execution resource claim declared by every app |
| `App{priority, period_s, essential, degradable, max_step_s}` | scheduling attributes; `essential` apps run in SAFE; `max_step_s` arms the overrun watchdog |
| `step(ctx) -> 0/ok` | non-zero return (C) or exception (Python) = fault; the app is isolated and warm-restarted after `restart_delay_s` (20 s) |
| modes | 0 NOMINAL, 1 DEGRADED (degradable apps at half rate), 2 SAFE (essential only, reserve relaxed to 2%) |
| thresholds | DEGRADED < 35% SoC or > 312 K; SAFE < 18% SoC; recover SAFE->DEG > 45%; DEG->NOM > 60% and T < 309 K |

## 4. Software bus topics
Python: free-form strings (`maneuver.plan`, `sar.detections`). C: numeric topic ids `< OPC_BUS_MAX_TOPICS (16)`, payload <= 32 bytes, queue depth 32 (drops counted).

## 5. Units
km, km/s, seconds, watts, watt-hours, kelvin, dB. Positions TEME (propagation) / ECEF (visibility); Earth radius 6371 km (mean) for altitude convention, 6378.137 km (equatorial) in the J2 term.

## 6. Replay / HIL file formats (`flight/c/tools/opc_replay`)
`apps.csv`: `priority,essential,degradable,period_s,power_w,cpu_ms,dl_bytes`; `trace.csv`: `sunlit,dl_avail_bytes,solar_scale`; output `tick,soc,mode,temp_k`.
