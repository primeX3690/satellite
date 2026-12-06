"""Capacity / cost trade studies: constellation size vs service level; device load vs delivery."""
from __future__ import annotations
import copy
from .run import simulate

# Illustrative commercial parameters (editable; stated explicitly in every report)
SAT_UNIT_COST_USD = 450_000       # build + launch share, 6U IoT payload
SAT_LIFETIME_YR = 5
OPS_COST_PER_SAT_YR = 25_000


def cost_per_message_usd(n_sat: int, delivered_per_day: float) -> float:
    annual = n_sat * (SAT_UNIT_COST_USD / SAT_LIFETIME_YR + OPS_COST_PER_SAT_YR)
    msgs = delivered_per_day * 365
    return annual / msgs if msgs > 0 else float("inf")


def sweep_constellation(cfg: dict, shapes=((3, 3), (4, 4), (6, 4), (8, 5)), duration_h=24):
    rows = []
    for planes, per in shapes:
        c = copy.deepcopy(cfg)
        c["constellation"]["planes"], c["constellation"]["per_plane"] = planes, per
        c["duration_h"] = duration_h
        r = simulate(c)
        r.pop("_execs")
        per_day = r["delivered"] / max(duration_h - 6, 1) * 24
        rows.append({"sats": planes * per, "delivery_ratio": r["delivery_ratio"],
                     "latency_p50_min": r["latency_p50_min"], "latency_p95_min": r["latency_p95_min"],
                     "msgs_per_day_delivered": per_day,
                     "cost_per_msg_usd": cost_per_message_usd(planes * per, per_day)})
    return rows


def sweep_load(cfg: dict, scales=(0.5, 1, 2, 4), duration_h=18):
    rows = []
    for s in scales:
        c = copy.deepcopy(cfg)
        for fs in c["fleets"]:
            fs.count = max(1, int(fs.count * s))
        c["duration_h"] = duration_h
        r = simulate(c, grace_h=6.0)
        r.pop("_execs")
        rows.append({"devices": r["devices"], "delivery_ratio": r["delivery_ratio"],
                     "latency_p95_min": r["latency_p95_min"],
                     "attempts_per_delivered": r["attempts_per_delivered"],
                     "energy_j_per_msg": r["device_energy_per_delivered_j"]})
    return rows
