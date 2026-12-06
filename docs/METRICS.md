# Metrics we publish (and how each is measured)

| area | metric | definition |
|---|---|---|
| sat_iot | delivery ratio | unique messages reaching ground / messages generated (excluding a 6 h tail still in flight) |
| sat_iot | latency p50/p95 | ground-receive time minus generation time |
| sat_iot | attempts/msg, energy/msg | uplink transmissions per delivered message; x airtime x TX power |
| sat_iot | cost/msg | amortised constellation cost / delivered messages (parameters in `capacity.py`) |
| leo_gateway | demand delivered | delivered Gbps-seconds / offered Gbps-seconds for flows with access, under failure |
| leo_gateway | time to reroute | failure onset -> routes reflect it (quantised to sim step) |
| leo_gateway | conjunction recall | planted threats found / planted, with zero high-Pc background alarms |
| leo_gateway | dv / propellant | minimum burn that brings Pc <= 1e-6 (Isp 220 s, 120 kg) |
| sar_edge | recall @ FAR | ship recall at <= N false alarms per 100 km2 (threshold swept on pooled scores) |
| sar_edge | data reduction | 1 - downlinked bytes / focused image bytes (2 B/px) |
| sar_edge | throughput | Mpx/s through CFAR + NN on one CPU core |
| core | deadline-miss rate, time in mode, FDIR recovery | from Executive statistics |

| mesh | delivered %, worst service gap, time to converge | gap = largest interval between deliveries of a flow (incl. start and end); convergence = first time no live node routes via the failed element |
| telemetry | byte reduction, worst error / tolerance | 1 - wire bytes / (8 B x samples); max |reconstruction - raw| / tolerance over every raw sample |
| insight | event precision/recall per kind | match by kind and position (8 px); NEW/DEPARTED may be one revisit late |
| tracking | plane error, sigma_eq, NEES, maneuver rate | NEES = e^T P^-1 e (expect dimension 6); maneuver when Pc > 1e-4 |
| beams | demand served, Jain fairness, interference violations | served = sum min(demand, capacity) over lit cells |
| nbiot | bytes on air, frames per message | frame bytes incl. 4 B tag vs IPv6/UDP/CoAP estimate |

Never quote "100%" anything. Quote the measured number and its scenario.
