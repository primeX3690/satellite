"""Scenario loader (YAML) -> fleets + constellation + ground stations."""
from __future__ import annotations
import yaml
from .devices import FleetSpec

GROUND = {
    "bengaluru": (13.03, 77.57), "svalbard": (78.23, 15.41), "fairbanks": (64.84, -147.72),
    "mauritius": (-20.3, 57.5), "punta_arenas": (-53.0, -70.9),
}


def load(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["fleets"] = [FleetSpec(**fs) for fs in cfg["fleets"]]
    return cfg
