"""Write the files an external tool needs, from OUR constellation, so both sides propagate the SAME elements.

usage:  python -m validation.export_ours --out validation/work [--hours 24] [--step 60]
  produces  constellation.tle     (what Orekit/STK/GMAT ingest)
            <sat-id>.oem          (our SGP4/TEME ephemeris, one per satellite, first 3 satellites by default)
Then run the reference tool on constellation.tle (validation/orekit/README.md) and compare with validation.compare_oem.
Requires the `sgp4` package (as does the rest of sim_common.orbit).
"""
from __future__ import annotations
import argparse, pathlib
import numpy as np
from sim_common.orbit import walker, propagate
from sim_common import tle, ccsds_nav as nav


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="validation/work"); ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--step", type=float, default=60.0); ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs, ids, *_ = walker(3, 4, 600, 97.8)
    (out / "constellation.tle").write_text(tle.export_catalog(recs, ids))
    t = np.arange(0.0, a.hours * 3600.0 + 1e-9, a.step)
    r, v = propagate(recs[: a.n], t)
    for k in range(a.n):
        (out / f"{ids[k]}.oem").write_text(nav.export_oem(r[k], v[k], t, object_name=ids[k]))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
