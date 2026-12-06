"""Two-line-element (TLE) catalogue I/O: export synthetic constellations and ingest real catalogues.

Real data: download a catalogue from CelesTrak / Space-Track and call `parse_catalog(text)`; the result plugs
straight into `Constellation(recs, ids, t_grid)` and `leo_gateway.conjunction.screen`.
usage: python -m sim_common.tle walker 6 4 600 97.8 > data/sample_walker.tle
"""
from __future__ import annotations
import sys
from sgp4.api import Satrec
from sgp4.exporter import export_tle
from .orbit import walker


def export_catalog(recs, names=None) -> str:
    out = []
    for i, r in enumerate(recs):
        l1, l2 = export_tle(r)
        out += [(names[i] if names else f"OBJ-{r.satnum}"), l1, l2]
    return "\n".join(out) + "\n"


def parse_catalog(text: str):
    """Parse 3-line (name + 2 lines) or 2-line TLE text. Returns (satrecs, names). Rejects bad checksums."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    recs, names, i = [], [], 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name, l1, l2, i = f"OBJ-{lines[i][2:7].strip()}", lines[i], lines[i + 1], i + 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name, l1, l2, i = lines[i].strip(), lines[i + 1], lines[i + 2], i + 3
        else:
            raise ValueError(f"malformed TLE block near line {i + 1}")
        for ln in (l1, l2):
            if _checksum(ln[:68]) != int(ln[68]):
                raise ValueError(f"TLE checksum mismatch for {name}")
        recs.append(Satrec.twoline2rv(l1, l2))
        names.append(name)
    return recs, names


def _checksum(line: str) -> int:
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line) % 10


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "walker":
        planes, per, alt, inc = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
        recs, ids, *_ = walker(planes, per, alt, inc)
        sys.stdout.write(export_catalog(recs, ids))
    else:
        sys.exit("usage: python -m sim_common.tle walker <planes> <per_plane> <alt_km> <inc_deg>")
