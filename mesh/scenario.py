"""Scenario text format shared by the Python and Java engines.

    N <sats> <gateways>
    PARAM <name> <int>
    END <t_us>
    TOPO <t_us>                         (snapshot; applies from t until the next snapshot)
    L <a> <b> <delay_us> <cap_Bps>      (satellite-satellite link)
    G <sat> <gateway_id> <delay_us> <cap_Bps>
    FLOW <src> <dst|-1> <start_us> <interval_us> <count> <size_bytes>
    FAIL <t_us> <dur_us> node <a>   |   FAIL <t_us> <dur_us> link <a> <b>
"""
from __future__ import annotations
import numpy as np


def dumps(sc: dict) -> str:
    L = [f"N {sc['n']} {sc['g']}", f"END {sc['end']}"]
    for k, v in sorted(sc.get("params", {}).items()):
        L.append(f"PARAM {k} {v}")
    for s in sc["topo"]:
        L.append(f"TOPO {s['t']}")
        L += [f"L {a} {b} {d} {c}" for a, b, d, c in s["isl"]]
        L += [f"G {a} {g} {d} {c}" for a, g, d, c in s["gw"]]
    for f in sc["flows"]:
        L.append(f"FLOW {f['src']} {f['dst']} {f['start']} {f['interval']} {f['count']} {f['size']}")
    for fl in sc["fails"]:
        L.append(f"FAIL {fl['t']} {fl['dur']} {fl['kind']} {fl['a']}" + (f" {fl['b']}" if fl["kind"] == "link" else ""))
    return "\n".join(L) + "\n"


def loads(text: str) -> dict:
    sc = {"n": 0, "g": 0, "end": 0, "params": {}, "topo": [], "flows": [], "fails": []}
    cur = None
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "N":
            sc["n"], sc["g"] = int(w[1]), int(w[2])
        elif w[0] == "END":
            sc["end"] = int(w[1])
        elif w[0] == "PARAM":
            sc["params"][w[1]] = int(w[2])
        elif w[0] == "TOPO":
            cur = {"t": int(w[1]), "isl": [], "gw": []}; sc["topo"].append(cur)
        elif w[0] == "L":
            cur["isl"].append(tuple(map(int, w[1:5])))
        elif w[0] == "G":
            cur["gw"].append(tuple(map(int, w[1:5])))
        elif w[0] == "FLOW":
            a = list(map(int, w[1:7]))
            sc["flows"].append(dict(src=a[0], dst=a[1], start=a[2], interval=a[3], count=a[4], size=a[5]))
        elif w[0] == "FAIL":
            d = dict(t=int(w[1]), dur=int(w[2]), kind=w[3], a=int(w[4]))
            if w[3] == "link":
                d["b"] = int(w[5])
            sc["fails"].append(d)
    return sc


def from_constellation(const, k0: int, steps: int, gw_ecef, flows_src, isl_cap=125_000_000, acc_cap=125_000_000,
                       topo_dt_steps: int = 1, params=None, flow_interval_us=20_000, flow_size=1000, fails=(), min_elev=15.0):
    """Build a scenario from an SGP4 constellation (+Grid ISLs, gateway access links)."""
    from leo_gateway.topology import Topology
    from leo_gateway import traffic
    cities, _, _ = traffic.city_arrays()
    topo = Topology(const, gw_ecef, cities, min_elev=min_elev)
    n, g = const.n, len(gw_ecef)
    t0 = int(round(const.t[k0] * 1e6))
    snaps = []
    from sim_common.geo import elevation_deg, slant_range_km
    for k in range(k0, k0 + steps, topo_dt_steps):
        edges, up, delay = topo.isl_state(k)
        isl = [(int(a), int(b), max(int(round(d * 1e6)), 1), isl_cap) for (a, b), u, d in zip(edges, up, delay) if u]
        r = const.r_ecef[:, k, :]
        el = elevation_deg(gw_ecef[:, None, :], r[None, :, :])               # (G,S)
        rng = slant_range_km(gw_ecef[:, None, :], r[None, :, :])
        gw = [(int(s), n + int(gi), max(int(round(rng[gi, s] / 299792.458 * 1e6)), 1), acc_cap)
              for gi in range(g) for s in range(n) if el[gi, s] >= min_elev]
        snaps.append({"t": int(round(const.t[k] * 1e6)) - t0, "isl": sorted(isl), "gw": sorted(gw)})
    end = snaps[-1]["t"] + int(round((const.t[1] - const.t[0]) * 1e6) * topo_dt_steps)
    flows = [dict(src=int(s), dst=-1, start=1000 * i % flow_interval_us, interval=flow_interval_us,
                  count=end // flow_interval_us, size=flow_size) for i, s in enumerate(flows_src)]
    return {"n": n, "g": g, "end": end, "params": dict(params or {}), "topo": snaps, "flows": flows, "fails": list(fails)}
