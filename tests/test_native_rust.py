"""Cross-validation of the Rust components against the Python reference models."""
import json
import subprocess
import numpy as np
import pytest
import native
from core import ccsds
from sat_iot.protocol import Bundle, BundleStore, aggregate

pytestmark = pytest.mark.skipif(not native.have("cargo"), reason="no Rust toolchain")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["cargo", "build", "--release", "--offline", "-q"], cwd=native.RUST_DIR, check=True)


# verifies: REQ-CORE-10
def test_cargo_tests_pass():
    r = subprocess.run(["cargo", "test", "--release", "--offline", "-q"], cwd=native.RUST_DIR, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


# verifies: REQ-CORE-09
def test_codec_identical_to_python_and_c():
    from native import opc_rs
    rng = np.random.default_rng(5)
    assert opc_rs.crc16(b"123456789") == 0x29B1
    for _ in range(500):
        apid, seq, pt = int(rng.integers(0, 2048)), int(rng.integers(0, 1 << 14)), int(rng.integers(0, 2))
        pl = bytes(rng.integers(0, 256, int(rng.integers(1, 150)), dtype=np.uint8))
        p = ccsds.pack(apid, seq, pl, pt)
        assert opc_rs.pack(apid, seq, pl, pt) == p
        assert opc_rs.unpack(p) == (apid, seq, pt, pl)
        bad = bytearray(p); i = int(rng.integers(0, len(bad))); bad[i] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(ValueError):
            opc_rs.unpack(bytes(bad))


@pytest.mark.parametrize("seed", range(8))
# verifies: REQ-IOT-07
def test_bundle_store_matches_python_under_random_operations(seed):
    from native import opc_rs
    rng = np.random.default_rng(seed)
    cap, seen_cap = int(rng.integers(100, 700)), int(rng.integers(3, 60))
    py, rs = BundleStore(cap, seen_cap), opc_rs.RustStore(cap, seen_cap)
    t = 0.0
    for _ in range(2500):
        op = rng.integers(0, 10)
        if op <= 6:
            t += float(rng.integers(0, 5)) * 0.5
            prio, tg = int(rng.integers(0, 3)), t - float(rng.integers(0, 4))
            dev, mid, size, ttl = int(rng.integers(0, 30)), int(rng.integers(0, 60)), int(rng.integers(1, 121)), 20.0 + float(rng.integers(0, 60))
            dup_before = py.duplicates
            a = py.add(Bundle(prio, tg, dev, mid, size, ttl))
            r = rs.add(prio, tg, dev, mid, size, ttl)
            assert (1 if a else (0 if py.duplicates > dup_before else -1)) == r
        elif op <= 8:
            n = int(rng.integers(0, 400))
            assert [(b.dev, b.mid) for b in py.pop_up_to(n)] == rs.pop_up_to(n)
        else:
            py.purge(t); rs.purge(t)
        s = rs.stats()
        assert s["used"] == py.used <= cap and s["len"] == len(py)
    s = rs.stats()
    assert (s["dropped_overflow"], s["dropped_ttl"], s["duplicates"]) == (py.dropped_overflow, py.dropped_ttl, py.duplicates)


def _stream(n_packets=40, corrupt_at=None):
    out = bytearray()
    for i in range(n_packets):
        bundles = [Bundle(1, float(i), 100 + i, k, 32) for k in range(3)]
        out += aggregate(bundles, i)
    if corrupt_at is not None:
        out[corrupt_at] ^= 0xFF
    return bytes(out)


# verifies: REQ-GND-03
def test_ground_decoder_clean_and_corrupted(tmp_path):
    exe = native.RUST_TARGET / "opc-ground"
    good = tmp_path / "good.bin"; good.write_bytes(_stream())
    r = subprocess.run([str(exe), str(good), "--json"], capture_output=True, text=True)
    j = json.loads(r.stdout)
    assert r.returncode == 0 and j["packets"] == 40 and j["crc_errors"] == 0 and j["iot_records"] == 120 and j["sequence_gaps"] == 0
    assert j["apids"][0]["apid"] == 0x101
    bad = tmp_path / "bad.bin"; bad.write_bytes(_stream(corrupt_at=100))
    r = subprocess.run([str(exe), str(bad), "--json"], capture_output=True, text=True)
    j = json.loads(r.stdout)
    assert r.returncode == 2 and j["crc_errors"] == 1 and j["packets"] == 39 and j["sequence_gaps"] == 1
    r = subprocess.run([str(exe), "--json"], capture_output=True, text=True)
    assert r.returncode == 1                                       # usage error
    r = subprocess.run([str(exe), str(tmp_path / "missing.bin")], capture_output=True, text=True)
    assert r.returncode == 1
