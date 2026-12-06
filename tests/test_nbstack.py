import hashlib
import hmac as pyhmac
import random
import numpy as np
import pytest
import native
from sat_iot import stack as S

KEY = b"k" * 16


def test_frame_roundtrip_tamper_replay_and_window():
    # verifies: REQ-NB-01
    f = S.Frame(S.T_DATA, 0x1234, 7, b"hello", flags=S.F_ALERT)
    raw = S.encode(f, KEY, 5)
    g, c = S.decode(raw, KEY, 4)
    assert (g.dev, g.seq, g.payload, g.flags, c) == (0x1234, 7, b"hello", S.F_ALERT, 5)
    assert len(raw) == 4 + 5 + S.TAG_LEN                                      # 8 B overhead (incl. auth tag)
    for last in (5, 40):
        with pytest.raises(S.FrameError):
            S.decode(raw, KEY, last)                                          # replay / outside window
    bad = bytearray(raw); bad[5] ^= 1
    with pytest.raises(S.FrameError):
        S.decode(bytes(bad), KEY, 4)
    with pytest.raises(S.FrameError):
        S.decode(raw, b"x" * 16, 4)
    with pytest.raises(S.FrameError):
        S.encode(S.Frame(S.T_DATA, 1, 1, bytes(41)), KEY, 1)
    assert S.decode(raw, KEY, 1, window=4)[1] == 5                            # accepted within the window


def test_every_single_bit_flip_is_rejected():
    # verifies: REQ-NB-01
    raw = S.encode(S.Frame(S.T_DATA, 77, 3, bytes(range(30)), frag_idx=1, frag_total=3), KEY, 9)
    for bit in range(len(raw) * 8):
        b = bytearray(raw); b[bit // 8] ^= 1 << (bit % 8)
        with pytest.raises(S.FrameError):
            S.decode(bytes(b), KEY, 8)


def test_sensor_tlv_roundtrip_and_overhead_vs_conventional_stack():
    # verifies: REQ-NB-03
    ship = S.encode_reading(S.S_SHIP, lat=19.07612, lon=72.87766, sog_kn=12.3, cog_deg=245)
    d = S.decode_reading(ship)
    assert (d["lat"], d["lon"], d["sog_kn"], d["cog_deg"]) == (19.07612, 72.87766, 12.3, 245)
    soil = S.encode_reading(S.S_SOIL, moisture_pct=23.4, temp_c=-3.2, ph=6.85)
    assert S.decode_reading(soil)["temp_c"] == -3.2
    truck = S.encode_reading(S.S_TRUCK, lat=-23.55052, lon=-46.63331, speed_kmh=87.5, fuel_pct=61, door_open=True)
    assert S.decode_reading(truck)["door_open"] is True and S.decode_reading(truck)["lon"] == -46.63331
    assert S.decode_reading(S.encode_reading(S.S_ALERT, code=-5))["code"] == -5
    cmp_ = S.overhead_comparison(ship)
    assert cmp_["this_stack"] <= 24 and cmp_["saving_vs_coap"] > 0.6          # >60% fewer bytes on air than IPv6/UDP/CoAP


@pytest.mark.parametrize("loss,ack_loss,seed", [(0.0, 0.0, 0), (0.3, 0.2, 1), (0.5, 0.4, 2)])
def test_fragmentation_and_selective_ack_over_lossy_link(loss, ack_loss, seed):
    # verifies: REQ-NB-04
    rnd = random.Random(seed)
    snd, rcv = S.Sender(0x0101, KEY, max_rounds=40), S.Receiver(KEY)
    payload = bytes(rnd.randrange(256) for _ in range(200))               # 5 fragments
    seq = snd.send(payload); got = None; frames = 0; rounds = 0
    while not snd.done(seq) and rounds < 40:
        rounds += 1
        for fr in snd.frames_to_send(seq):
            frames += 1
            if rnd.random() < loss:
                continue
            res = rcv.on_frame(fr)
            if res:
                bm, sq, comp = res
                got = comp or got
                if rnd.random() >= ack_loss:
                    snd.on_ack(sq, bm)
    assert got == payload
    if loss == 0.0:
        assert frames == 5 and rounds == 1
    assert frames <= 5 * (1 + 3 * loss / (1 - loss) + 2)                  # selective retransmission, not whole-message resend


def test_receiver_ignores_forgery_replay_and_duplicates():
    # verifies: REQ-NB-04
    snd, rcv = S.Sender(5, KEY), S.Receiver(KEY)
    seq = snd.send(b"x" * 10)
    raw = snd.frames_to_send(seq)[0]
    assert rcv.on_frame(raw)[2] == b"x" * 10
    assert rcv.on_frame(raw) is None and rcv.rejected == 1                # replayed frame counter rejected
    forged = bytearray(S.encode(S.Frame(S.T_DATA, 5, 9, b"evil"), b"z" * 16, rcv.last_counter + 1))
    assert rcv.on_frame(bytes(forged)) is None and rcv.rejected == 2
    snd.counter = 100                                                     # outside window: out-of-sync sender is not accepted
    seq2 = snd.send(b"y"); assert rcv.on_frame(snd.frames_to_send(seq2)[0]) is None


pytestmark_rust = pytest.mark.skipif(not native.have("cargo"), reason="no Rust toolchain")


@pytestmark_rust
def test_rust_hmac_and_frames_identical_to_python():
    # verifies: REQ-NB-02, REQ-NB-05
    import subprocess
    subprocess.run(["cargo", "build", "--release", "--offline", "-q"], cwd=native.RUST_DIR, check=True)
    from native import opc_rs
    rng = np.random.default_rng(0)
    for _ in range(300):
        key = bytes(rng.integers(0, 256, int(rng.integers(1, 100)), dtype=np.uint8)); msg = bytes(rng.integers(0, 256, int(rng.integers(0, 300)), dtype=np.uint8))
        assert opc_rs.hmac_sha256(key, msg) == pyhmac.new(key, msg, hashlib.sha256).digest()
    for _ in range(500):
        ftot = int(rng.integers(1, 17)); f = S.Frame(int(rng.integers(0, 4)), int(rng.integers(0, 65536)), int(rng.integers(0, 256)),
                                                       bytes(rng.integers(0, 256, int(rng.integers(0, 41)), dtype=np.uint8)),
                                                       flags=int(rng.integers(0, 4)) * 2, frag_idx=int(rng.integers(0, ftot)), frag_total=ftot)
        k = bytes(rng.integers(0, 256, 16, dtype=np.uint8)); c = int(rng.integers(1, 1 << 30))
        py = S.encode(f, k, c)
        assert opc_rs.nb_encode(f.ftype, f.dev, f.seq, f.payload, k, c, f.flags, f.frag_idx, f.frag_total) == py
        d = opc_rs.nb_decode(py, k, c - 1)
        g, cc = S.decode(py, k, c - 1)
        assert (d["dev"], d["seq"], d["payload"], d["frag_idx"], d["frag_total"], d["counter"]) == (g.dev, g.seq, g.payload, g.frag_idx, g.frag_total, cc)
        with pytest.raises(ValueError):
            opc_rs.nb_decode(py, k, c)                                     # replay rejected by both implementations
        with pytest.raises(S.FrameError):
            S.decode(py, k, c)


@pytestmark_rust
def test_rust_varints_identical_to_telemetry_codec():
    # verifies: REQ-TLM-04
    from native import opc_rs
    from zerowaste import codec
    rng = np.random.default_rng(1)
    for _ in range(1000):
        u = int(rng.integers(0, 1 << 62)) >> int(rng.integers(0, 60))
        buf = bytearray(); codec.put_varint(buf, u)
        assert opc_rs.varint_encode(u) == bytes(buf) and opc_rs.varint_decode(bytes(buf)) == (u, len(buf))
        n = int(rng.integers(-(1 << 50), 1 << 50))
        assert opc_rs.zigzag(n) == codec.zigzag(n)
    with pytest.raises(ValueError):
        opc_rs.varint_decode(b"\x80\x80")
