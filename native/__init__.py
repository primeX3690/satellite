"""Loaders and build helpers for the native (C / C++ / Rust) components.

The Python implementations remain the reference models; every native component is cross-validated
against them (tests/test_native_*.py). Build everything with `python -m native.build`.
"""
from __future__ import annotations
import ctypes
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
C_BUILD = ROOT / "flight" / "c" / "build"
CPP_BUILD = ROOT / "cpp" / "build"
RUST_DIR = ROOT / "rust"
RUST_TARGET = RUST_DIR / "target" / "release"

_EXT = ".dll" if sys.platform.startswith("win") else (".dylib" if sys.platform == "darwin" else ".so")


def have(tool: str) -> bool:
    return shutil.which(tool) is not None


def build(verbose: bool = False) -> dict:
    """Build all native components that have a toolchain available. Returns {name: ok}."""
    out = {}
    run = lambda cmd, cwd: subprocess.run(cmd, cwd=cwd, check=True, capture_output=not verbose)
    if have("make") and have("gcc"):
        run(["make", "-s", "all"], ROOT / "flight" / "c"); out["c"] = True
    else:
        out["c"] = False
    if have("make") and have("g++"):
        run(["make", "-s", "all"], ROOT / "cpp"); out["cpp"] = True
    else:
        out["cpp"] = False
    if have("cargo"):
        run(["cargo", "build", "--release", "--offline", "-q"], RUST_DIR); out["rust"] = True
    else:
        out["rust"] = False
    if have("javac"):
        run(["make", "-s", "all"], ROOT / "java"); out["java"] = True
    else:
        out["java"] = False
    return out


def load(path: pathlib.Path) -> ctypes.CDLL:
    return ctypes.CDLL(str(path))


def libopc() -> ctypes.CDLL:
    return load(C_BUILD / f"libopc{_EXT}")


def libdsp() -> ctypes.CDLL:
    return load(CPP_BUILD / f"libopc_dsp{_EXT}")


def librust() -> ctypes.CDLL:
    return load(RUST_TARGET / f"libopc_dtn{_EXT}")
