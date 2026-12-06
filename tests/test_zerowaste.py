import numpy as np
import pytest
from core import ccsds
from zerowaste import codec, pipeline as P
from zerowaste.sdt import SDT, reconstruct


def _run_sdt(x, tol, gap=600.0):
    s = SDT(tol, gap); pts = []
    for k, v in enumerate(x):
        pts += s.push(float(k), float(v))
    pts += s.flush()
    return pts


@pytest.mark.parametrize("seed", range(10))
def test_sdt_error_bound_holds_for_random_signals(seed):
    # verifies: REQ-TLM-01
    rng = np.random.default_rng(seed)
    n = 3000
    kind = seed % 5
    t = np.arange(n)
    x = [np.cumsum(rng.normal(0, 0.3, n)), np.sin(t / 50.0) * 5 + rng.normal(0, 0.1, n), rng.normal(0, 1, n),
         np.where((t // 400) % 2 == 0, 0.0, 10.0) + rng.normal(0, 0.05, n), t * 0.01 + rng.normal(0, 0.02, n)][kind]
    tol = float(rng.choice([0.05, 0.3, 1.0]))
    pts = _run_sdt(x, tol)
    err = np.abs(reconstruct(pts, t) - x).max()
    assert err <= tol + 1e-9
    assert pts[0][0] == 0 and pts[-1][0] == n - 1
    assert all(b[0] > a[0] for a, b in zip(pts, pts[1:]))


def test_sdt_keepalive_bounds_staleness_and_compresses_constant_signal():
    # verifies: REQ-TLM-01
    pts = _run_sdt(np.full(5000, 3.0), 0.1, gap=300.0)
    assert max(b[0] - a[0] for a, b in zip(pts, pts[1:])) <= 301
    assert len(pts) < 5000 / 100


def test_varint_zigzag_roundtrip_and_malformed_input():
    # verifies: REQ-TLM-02
    rng = np.random.default_rng(1)
    for _ in range(2000):
        n = int(rng.integers(-(1 << 40), 1 << 40))
        assert codec.unzigzag(codec.zigzag(n)) == n
        buf = bytearray(); u = int(rng.integers(0, 1 << 56)); codec.put_varint(buf, u)
        assert codec.get_varint(bytes(buf), 0) == (u, len(buf))
    with pytest.raises(ValueError):
        codec.get_varint(b"\x80\x80", 0)                          # truncated
    with pytest.raises(ValueError):
        codec.get_varint(b"\xff" * 12, 0)                         # oversized
    with pytest.raises(ValueError):
        codec.put_varint(bytearray(), -1)


def test_point_stream_and_event_roundtrip_through_ccsds():
    # verifies: REQ-TLM-02
    pts = [(0, 100), (1500, 98), (4000, -5), (4001, 7)]
    assert codec.decode_points(codec.encode_points(3, pts)) == (3, pts, len(codec.encode_points(3, pts)))
    assert codec.decode_event(codec.encode_event(2, 123456, 1, -42)) == (2, 123456, 1, -42)
    blobs = [codec.encode_points(i, [(k * 1000, k * i) for k in range(50)]) for i in range(30)]
    pk = codec.packetize(blobs, codec.APID_TM)
    assert len(pk) > 1 and all(ccsds.unpack(p).apid == codec.APID_TM for p in pk)
    assert sum(len(ccsds.unpack(p).payload) for p in pk) == sum(map(len, blobs))


def test_pipeline_end_to_end_reduction_bound_and_anomalies():
    # verifies: REQ-TLM-03
    ch, sig, t, an = P.synthetic_housekeeping(hours=3.0)
    r = P.evaluate(ch, sig, t, an)
    assert r["worst_err_over_tol"] <= 1.0 + 1e-9                     # every raw sample reconstructable within tolerance
    assert r["byte_reduction"] > 0.98                                # >98% fewer bytes than the send-everything frame
    assert r["anomalies_flagged"] >= r["anomalies"] - 1 and r["false_events"] <= 2
    assert r["wire_bytes"] < r["raw_bytes"] / 50
