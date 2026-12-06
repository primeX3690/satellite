"""CCSDS navigation messages for interoperability with Orekit, STK, GMAT and conjunction-assessment services.

* OEM (Orbit Ephemeris Message, CCSDS 502.0-B) - KVN writer/parser; TEME state vectors from the SGP4 constellation.
* CDM (Conjunction Data Message, CCSDS 508.0-B-1) - KVN writer/parser carrying TCA, miss distance, relative state in RTN,
  collision probability and per-object covariance.

The writer follows the published KVN layouts; round-trip tests guarantee self-consistency. Validation against Orekit/STK
themselves was not possible in this build environment (see docs/ROADMAP.md, milestone M1).
"""
from __future__ import annotations
import datetime as dt
import numpy as np

EPOCH = dt.datetime(2026, 1, 1, 0, 0, 0)
ORIGINATOR = "ORBITAL-PRIME"


def iso(t_s: float) -> str:
    return (EPOCH + dt.timedelta(seconds=float(t_s))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


def from_iso(s: str) -> float:
    return (dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f") - EPOCH).total_seconds()


def export_oem(r_teme, v_teme, t_s, object_name="SAT-00-00", object_id="2026-001A", created=None) -> str:
    """r (T,3) km, v (T,3) km/s, t (T,) seconds from the mission epoch."""
    created = created or "2026-01-01T00:00:00"
    L = ["CCSDS_OEM_VERS = 2.0", f"CREATION_DATE = {created}", f"ORIGINATOR = {ORIGINATOR}", "",
         "META_START", f"OBJECT_NAME = {object_name}", f"OBJECT_ID = {object_id}", "CENTER_NAME = EARTH", "REF_FRAME = TEME",
         "TIME_SYSTEM = UTC", f"START_TIME = {iso(t_s[0])}", f"STOP_TIME = {iso(t_s[-1])}", "INTERPOLATION = LAGRANGE",
         "INTERPOLATION_DEGREE = 7", "META_STOP", ""]
    for t, r, v in zip(t_s, r_teme, v_teme):
        L.append(f"{iso(t)} " + " ".join(f"{x:.6f}" for x in r) + " " + " ".join(f"{x:.9f}" for x in v))
    return "\n".join(L) + "\n"


def parse_oem(text: str) -> dict:
    meta, rows = {}, []
    in_meta = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("COMMENT"):
            continue
        if s == "META_START":
            in_meta = True; continue
        if s == "META_STOP":
            in_meta = False; continue
        if "=" in s and (in_meta or not s[0].isdigit()):
            k, v = s.split("=", 1); meta[k.strip()] = v.strip(); continue
        p = s.split()
        if len(p) != 7:
            raise ValueError(f"bad ephemeris line: {s!r}")
        rows.append((from_iso(p[0]), *map(float, p[1:])))
    for key in ("CCSDS_OEM_VERS", "OBJECT_NAME", "CENTER_NAME", "REF_FRAME", "TIME_SYSTEM", "START_TIME", "STOP_TIME"):
        if key not in meta:
            raise ValueError(f"missing required keyword {key}")
    a = np.array(rows)
    return {"meta": meta, "t": a[:, 0], "r": a[:, 1:4], "v": a[:, 4:7]}


def _rtn_matrix(r, v):
    R = r / np.linalg.norm(r); N = np.cross(r, v); N /= np.linalg.norm(N); T = np.cross(N, R)
    return np.stack([R, T, N])


def export_cdm(tca_s, host, deb, miss_m, rel_speed_ms, pc, pc_method="FOSTER-1992", host_name="SAT-00-03", deb_name="DEBRIS-60001",
               message_id="OPC-0001", created="2026-01-01T00:00:00", hard_body_m=10.0) -> str:
    """host/deb: dict(x=6-vector ECI km & km/s at TCA, P=6x6 ECI covariance km^2 / (km,km/s) blocks)."""
    Mh = _rtn_matrix(host["x"][:3], host["x"][3:])
    rel_r = host["x"][:3] - deb["x"][:3]; rel_v = host["x"][3:] - deb["x"][3:]
    rr, rv = Mh @ rel_r * 1000.0, Mh @ rel_v * 1000.0
    L = ["CCSDS_CDM_VERS = 1.0", f"CREATION_DATE = {created}", f"ORIGINATOR = {ORIGINATOR}", f"MESSAGE_FOR = {host_name}", f"MESSAGE_ID = {message_id}", "",
         f"TCA = {iso(tca_s)}", f"MISS_DISTANCE = {miss_m:.3f} [m]", f"RELATIVE_SPEED = {rel_speed_ms:.3f} [m/s]",
         f"RELATIVE_POSITION_R = {rr[0]:.3f} [m]", f"RELATIVE_POSITION_T = {rr[1]:.3f} [m]", f"RELATIVE_POSITION_N = {rr[2]:.3f} [m]",
         f"RELATIVE_VELOCITY_R = {rv[0]:.3f} [m/s]", f"RELATIVE_VELOCITY_T = {rv[1]:.3f} [m/s]", f"RELATIVE_VELOCITY_N = {rv[2]:.3f} [m/s]",
         f"COLLISION_PROBABILITY = {pc:.6e}", f"COLLISION_PROBABILITY_METHOD = {pc_method}", ""]
    for tag, name, o, maneuverable in (("OBJECT1", host_name, host, "YES"), ("OBJECT2", deb_name, deb, "NO")):
        M = _rtn_matrix(o["x"][:3], o["x"][3:])
        C = (M @ o["P"][:3, :3] @ M.T) * 1e6                                      # km^2 -> m^2, in own RTN
        L += [f"OBJECT = {tag}", f"OBJECT_DESIGNATOR = {name}", "CATALOG_NAME = ORBITAL-PRIME-SIM", f"OBJECT_NAME = {name}",
              f"OBJECT_TYPE = {'PAYLOAD' if tag == 'OBJECT1' else 'DEBRIS'}", f"MANEUVERABLE = {maneuverable}", "REF_FRAME = TEME",
              f"X = {o['x'][0]:.6f} [km]", f"Y = {o['x'][1]:.6f} [km]", f"Z = {o['x'][2]:.6f} [km]",
              f"X_DOT = {o['x'][3]:.9f} [km/s]", f"Y_DOT = {o['x'][4]:.9f} [km/s]", f"Z_DOT = {o['x'][5]:.9f} [km/s]",
              f"CR_R = {C[0, 0]:.6e} [m**2]", f"CT_R = {C[1, 0]:.6e} [m**2]", f"CT_T = {C[1, 1]:.6e} [m**2]",
              f"CN_R = {C[2, 0]:.6e} [m**2]", f"CN_T = {C[2, 1]:.6e} [m**2]", f"CN_N = {C[2, 2]:.6e} [m**2]", ""]
    return "\n".join(L)


def parse_cdm(text: str) -> dict:
    out = {"objects": []}
    cur = out
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("COMMENT") or "=" not in s:
            continue
        k, v = (x.strip() for x in s.split("=", 1))
        if k == "OBJECT":
            cur = {"OBJECT": v}; out["objects"].append(cur); continue
        val = v.split("[")[0].strip()
        try:
            cur[k] = float(val)
        except ValueError:
            cur[k] = val
    for key in ("CCSDS_CDM_VERS", "TCA", "MISS_DISTANCE", "RELATIVE_SPEED", "COLLISION_PROBABILITY"):
        if key not in out:
            raise ValueError(f"missing required keyword {key}")
    if len(out["objects"]) != 2:
        raise ValueError("a CDM carries exactly two objects")
    return out
