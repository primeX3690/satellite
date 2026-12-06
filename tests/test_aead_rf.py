"""v0.4/v0.5 additions: NB-IoT AEAD (+rotation), RF-aware beam allocation, tracker re-link, OEM comparison harness,
YOLOv8-format ONNX adapter and hard-negative mining."""
import numpy as np
from sat_iot import aead, stack
from leo_gateway import beams_rf as rf
from leo_gateway.beams import hex_cells, Resources, adjacent

MASTER = bytes(range(32))


def test_chacha20poly1305_matches_rfc8439_vector():
    # verifies: REQ-NB-06
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    key = bytes(range(0x80, 0xA0)); nonce = bytes.fromhex("070000004041424344454647")
    aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
    pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."
    ct = ChaCha20Poly1305(key).encrypt(nonce, pt, aad)
    assert ct[-16:].hex() == "1ae10b594f09e26a7e902ecbd0600691"
    # our keystream-XOR path used for truncated-tag verification must equal the cipher's own ciphertext
    assert aead._xor_keystream(key, nonce, pt) == ct[:-16]


def test_sealed_frames_are_confidential_authentic_and_replay_safe():
    # verifies: REQ-NB-06
    tx = aead.SecureSender(0x0102, MASTER); rx = aead.SecureReceiver(MASTER)
    reading = stack.encode_reading(stack.S_SHIP, lat=12.34567, lon=71.2, sog_kn=12.5, cog_deg=90)
    fr = tx.send(reading)
    assert len(fr) == 1 and len(fr[0]) == len(reading) + 4 + aead.TAG_LEN
    assert reading not in fr[0] and reading[1:6] not in fr[0]                    # ciphertext, not plaintext
    bm, seq, msg = rx.on_frame(fr[0])
    assert msg == reading
    assert rx.on_frame(fr[0]) is None                                            # replay rejected
    # every single-bit flip anywhere (header, ciphertext, tag) must be rejected
    tx2 = aead.SecureSender(0x0102, MASTER, counter=100); rx2 = aead.SecureReceiver(MASTER)
    rx2._last[0x0102] = 100
    good = tx2.send(reading)[0]
    for byte in range(len(good)):
        for bit in range(8):
            bad = bytearray(good); bad[byte] ^= 1 << bit
            assert rx2.on_frame(bytes(bad)) is None, (byte, bit)
    assert rx2.on_frame(good)[2] == reading                                      # the untouched frame still works


def test_device_keys_are_isolated_and_nonce_is_never_reused():
    # verifies: REQ-NB-06
    k1, k2 = aead.derive_device_key(MASTER, 1), aead.derive_device_key(MASTER, 2)
    assert k1 != k2 and len(k1) == 32
    tx1 = aead.SecureSender(1, MASTER); tx2 = aead.SecureSender(2, MASTER)
    a = tx1.send(b"same payload")[0]; b = tx2.send(b"same payload")[0]
    assert a[4:-8] != b[4:-8]                                                    # different device key -> different ciphertext
    c1 = tx1.send(b"same payload")[0]
    assert c1[4:-8] != a[4:-8]                                                   # counter advances -> fresh keystream
    rx = aead.SecureReceiver(MASTER)
    forged = bytearray(a); forged[1:3] = (2).to_bytes(2, "big")                  # device id is in the nonce, key and AAD
    assert rx.on_frame(bytes(forged)) is None


def test_fragmented_message_with_aead_in_order_and_strict_replay_semantics():
    # verifies: REQ-NB-06
    tx = aead.SecureSender(7, MASTER); rx = aead.SecureReceiver(MASTER)
    payload = bytes(range(150))
    frames = tx.send(payload)
    assert len(frames) > 1
    out = None
    for f in frames:
        r = rx.on_frame(f)
        out = r[2] if r and r[2] else out
    assert out == payload
    # same strict-monotonic counter rule as the HMAC stack: a frame older than one already accepted is dropped, not reordered
    rx2 = aead.SecureReceiver(MASTER)
    got = [rx2.on_frame(f) for f in reversed(tx.send(payload))]
    assert got[0] is not None and all(g is None for g in got[1:])


def test_antenna_pattern_shape():
    # verifies: REQ-GW-12
    p = rf.Pattern(theta3_deg=4.0)
    assert float(p.gain_db(0.0)) == 0.0
    assert abs(float(p.gain_db(2.0)) + 3.0) < 1e-9                                # -3 dB at half the 3 dB beamwidth
    g = [float(p.gain_db(x)) for x in (0.5, 1, 2, 4, 8, 16, 40)]
    assert all(a >= b for a, b in zip(g, g[1:]))                                  # monotone non-increasing
    assert float(p.gain_db(60.0)) == p.floor_db


def test_ci_aware_allocation_has_no_channel_below_threshold_where_adjacency_colouring_fails():
    # verifies: REQ-GW-12
    from leo_gateway.beams import assign_channels
    cells = hex_cells(3); res = Resources()
    model = rf.RFModel(cells, rf.Pattern(theta3_deg=8.0), spacing_km=45.0, ci_min_db=12.0)       # wide, overlapping beams
    rng = np.random.default_rng(3)
    bad_adj = bad_ci = total = 0
    for trial in range(10):
        lit = [cells[i] for i in rng.choice(len(cells), res.beams, replace=False)]
        dem = {c: float(rng.uniform(20, 400)) for c in cells}
        a1 = assign_channels(lit, dem, res)
        a2 = rf.assign_channels_ci(lit, dem, res, model)
        for a, name in ((a1, "adj"), (a2, "ci")):
            ci = model.ci_db(lit, a)
            nbad = sum(v < model.ci_min_db for v in ci.values())
            if name == "adj": bad_adj += nbad; total += len(ci)
            else: bad_ci += nbad
        for x in lit:                                                               # adjacency rule of REQ-GW-10 still holds
            for y in lit:
                if x < y and adjacent(x, y):
                    assert not (a2[x] & a2[y])
    assert bad_ci == 0
    assert bad_adj > 0.2 * total                                                    # the abstract model really was optimistic here


def test_rf_aware_dynamic_plan_serves_more_than_adjacency_only_when_beams_overlap():
    # verifies: REQ-GW-12
    r = rf.compare_rf(theta3=8.0, horizon=300.0)
    assert r["dynamic_ci_aware"]["channels_below_threshold_frac"] == 0.0
    assert r["dynamic_ci_aware"]["served_fraction"] > 1.5 * r["dynamic_adjacency_only"]["served_fraction"]
    assert r["dynamic_ci_aware"]["served_fraction"] > r["static_reuse3"]["served_fraction"]


# ----------------------------------------------------------------------------------------- tracker lost-track re-link
def _obj(r, c, p=0.95):
    return dict(r=r, c=c, p=p, area=4.0)


def _run_gap(hold, gap=2):
    from sar_edge.tracker import Tracker, KIND_DEPARTED, KIND_NEW, KIND_MOVED
    tk = Tracker(hold=hold); shape = (768, 768); ev = []
    tk.update([_obj(300, 100)], 0.0, shape, first=True)
    tk.update([_obj(300, 140)], 60.0, shape)
    tk.update([_obj(300, 180)], 120.0, shape)
    t = 120.0
    for _ in range(gap):                                                       # detector misses the ship `gap` revisits in a row
        t += 60.0; ev += tk.update([], t, shape)
    t += 60.0; ev += tk.update([_obj(300, 180 + 40 * (gap + 1))], t, shape)    # ship reappears where its velocity predicts
    for _ in range(3):
        t += 60.0; ev += tk.update([_obj(300, 180 + 40 * (gap + 1 + _ + 1))], t, shape)
    return ev, (KIND_DEPARTED, KIND_NEW, KIND_MOVED)


def test_relink_turns_a_fabricated_departure_plus_arrival_into_one_moved_event():
    # verifies: REQ-SAR-14
    ev0, (DEP, NEW, MOV) = _run_gap(hold=0)
    assert any(e["kind"] == DEP for e in ev0)                                  # original behaviour: false departure ...
    ev2, _ = _run_gap(hold=3)
    assert not any(e["kind"] == DEP for e in ev2)                              # ... gone with re-linking
    assert not any(e["kind"] == NEW for e in ev2)
    assert any(e["kind"] == MOV and e.get("relinked") for e in ev2)
    assert len({e["tid"] for e in ev2 if "tid" in e}) == 1                     # one identity throughout


def test_relink_still_reports_a_real_departure_after_the_hold_expires():
    # verifies: REQ-SAR-14
    from sar_edge.tracker import Tracker, KIND_DEPARTED
    tk = Tracker(hold=2); shape = (768, 768); ev = []
    tk.update([_obj(300, 300)], 0.0, shape, first=True)
    tk.update([_obj(300, 301)], 60.0, shape)
    for k in range(2, 8):
        ev += tk.update([], 60.0 * k, shape)
    dep = [e for e in ev if e["kind"] == KIND_DEPARTED]
    assert len(dep) == 1 and abs(dep[0]["r"] - 300) < 2                        # exactly one, and delayed by the hold


# ----------------------------------------------------------------------------------------- reference-tool comparison harness
def _circ(alt_km=550.0, inc_deg=97.8, t0=0.0, n=181, step=60.0, dtheta=0.0):
    mu, re_ = 398600.4418, 6378.137
    a = re_ + alt_km; w = np.sqrt(mu / a**3); inc = np.radians(inc_deg)
    t = t0 + step * np.arange(n); th = w * t + dtheta
    r = a * np.stack([np.cos(th), np.sin(th) * np.cos(inc), np.sin(th) * np.sin(inc)], 1)
    v = a * w * np.stack([-np.sin(th), np.cos(th) * np.cos(inc), np.cos(th) * np.sin(inc)], 1)
    return t, r, v


def test_oem_comparison_harness_detects_along_track_error_and_accepts_identical_ephemerides():
    # verifies: REQ-VAL-01
    from sim_common import ccsds_nav as nav
    from validation import compare_oem as cmp
    t, r, v = _circ()
    ours = nav.export_oem(r, v, t)
    same = cmp.compare(cmp._states(ours), cmp._states(ours))
    assert same["pos_max_km"] < 1e-6 and same["vel_max_ms"] < 1e-6
    # a 1.0 s phase error is ~7.6 km along-track at LEO speed
    t2, r2, v2 = _circ(dtheta=np.sqrt(398600.4418 / (6378.137 + 550.0) ** 3) * 1.0)
    rep = cmp.compare(cmp._states(ours), cmp._states(nav.export_oem(r2, v2, t2)))
    assert 7.0 < rep["pos_max_km"] < 8.2 and rep["along_max_km"] > 0.95 * rep["pos_max_km"]
    assert rep["radial_max_km"] < 0.1 * rep["pos_max_km"]
    # reference writers use other fractional-second precisions: must still parse
    ref_text = nav.export_oem(r, v, t).replace(".000 ", ".000000 ").replace(".000\n", ".0\n")
    assert cmp.compare(cmp._states(ours), cmp._states(ref_text))["pos_max_km"] < 1e-6


# ----------------------------------------------------------------------------------------- YOLOv8-format ONNX adapter
class _FakeSession:
    """Stands in for onnxruntime.InferenceSession: 'detects' bright blobs in the normalised tile like a trained net would."""
    def __init__(self):
        self.calls = []
    class _I:
        name = "images"
    def get_inputs(self): return [self._I()]
    def run(self, _, feed):
        x = feed["images"]; assert x.shape[1] == 3 and x.dtype == np.float32
        t = x[0, 0]; self.calls.append(t.shape)
        from scipy import ndimage as ndi
        lab, n = ndi.label(t > 0.8)
        rows = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            rows.append([xs.mean(), ys.mean(), np.ptp(xs) + 3, np.ptp(ys) + 3, 0.9])
        rows += [[r[0] + 1.0, r[1] + 1.0, 8, 8, 0.4] for r in list(rows)]       # duplicate lower-score boxes for NMS
        a = np.array(rows, np.float32).T if rows else np.zeros((5, 0), np.float32)
        return [a[None]]


def test_yolo_decode_nms_and_tile_merge():
    # verifies: REQ-SAR-15
    from sar_edge import yolo_onnx as y
    from sar_edge.ingest import Scene
    out = np.zeros((1, 5, 12), np.float32)                                          # real heads have N in the thousands; N > 4+nc
    out[0, :, 0] = [100, 100, 20, 10, 0.9]; out[0, :, 1] = [102, 101, 20, 10, 0.6]; out[0, :, 2] = [300, 50, 12, 12, 0.3]; out[0, :, 3] = [10, 10, 5, 5, 0.1]
    b, s, c = y.decode(out, conf=0.25)
    assert len(b) == 3 and np.allclose(b[0], [90, 95, 110, 105])
    assert y.nms(b, s, c, 0.5) == [0, 2]                                         # near-duplicate suppressed, distant box kept
    assert np.allclose(y.decode(np.transpose(out, (0, 2, 1)), 0.25)[0], b)       # [1,N,5] layout accepted too
    assert y.tile_origins(768, 640, 64) == [0, 128] and y.tile_origins(512, 640, 64) == [0]
    dn = np.full((768, 768), 400, np.uint16)
    ship = (300, 650)                                                            # column 650 is inside tiles starting at 0 and 128
    dn[ship[0] - 2:ship[0] + 3, ship[1] - 2:ship[1] + 3] = 60000
    det = y.OnnxYoloDetector(_FakeSession(), tile=640, overlap=64, conf=0.25)
    _, cands = det.detect(Scene(dn=dn))
    near = [d for d in cands if abs(d["r"] - ship[0]) < 6 and abs(d["c"] - ship[1]) < 6]
    assert len(near) == 1 and near[0]["p"] >= 0.89 and set(near[0]) == {"r", "c", "area", "p"}


def test_yolo_dataset_export_writes_valid_labels():
    # verifies: REQ-SAR-15
    import tempfile, pathlib
    from sar_edge import yolo_onnx as y
    d = pathlib.Path(tempfile.mkdtemp())
    n = y.export_yolo_dataset(str(d), n_series=2, size=384, val_every=2)
    assert n == 6 and (d / "data.yaml").exists()
    labels = list((d / "labels").rglob("*.txt")); assert len(labels) == 6
    for f in labels:
        for ln in f.read_text().splitlines():
            cl, cx, cy, w, h = ln.split(); assert cl == "0" and all(0 <= float(v) <= 1 for v in (cx, cy, w, h))
    assert len(list((d / "images").rglob("*.png"))) == 6


# ----------------------------------------------------------------------------------------- AEAD key rotation
def test_epoch_zero_is_bit_identical_to_the_pre_rotation_format_and_epochs_give_independent_keys():
    # verifies: REQ-NB-07
    assert aead.derive_device_key(MASTER, 5, 0) == aead.derive_device_key(MASTER, 5)
    ks = {aead.derive_device_key(MASTER, 5, e) for e in range(50)}
    assert len(ks) == 50
    assert aead._nonce(0, 5, 9, 0) == b"\x00\x00\x00\x05\x00\x00\x00\x09\x00\x00\x00\x00"       # unchanged layout for epoch 0


def test_automatic_rotation_keeps_the_link_alive_and_never_reuses_a_nonce():
    # verifies: REQ-NB-07
    tx = aead.SecureSender(9, MASTER, rotate_at=5); rx = aead.SecureReceiver(MASTER)
    nonces = set(); got = []
    for i in range(23):
        msg = bytes([i]) * 7
        for fr in tx.send(msg):
            r = rx.on_frame(fr)
            assert r is not None and r[2] == msg, i
            got.append(r[2])
        nonces.add((tx.epoch, tx.counter))
    assert tx.epoch == 4 and tx.rotations == 4 and rx.epoch_advances == 4
    assert len(nonces) == 23 and len(got) == 23                                    # (epoch, counter) never repeats


def test_old_epoch_frames_and_cross_epoch_replays_are_rejected_after_rotation():
    # verifies: REQ-NB-07
    tx = aead.SecureSender(9, MASTER); rx = aead.SecureReceiver(MASTER)
    old = tx.send(b"before")[0]
    assert rx.on_frame(old) is not None
    tx.rotate(); new = tx.send(b"after")[0]
    assert rx.on_frame(new)[2] == b"after"
    assert rx.on_frame(old) is None and rx.on_frame(new) is None                   # stale epoch and replay both dropped
    tx3 = aead.SecureSender(9, MASTER); tx3.rotate(); tx3.rotate()
    assert aead.SecureReceiver(MASTER).on_frame(tx3.send(b"x")[0]) is not None     # fresh receiver can still jump 2 epochs (<= max skip)


def test_receiver_resynchronises_after_lost_rotations_but_not_beyond_the_skip_limit():
    # verifies: REQ-NB-07
    tx = aead.SecureSender(9, MASTER); rx = aead.SecureReceiver(MASTER, max_epoch_skip=3)
    assert rx.on_frame(tx.send(b"a")[0]) is not None
    for _ in range(3):
        tx.rotate()                                                                # three rotations whose frames were all lost
    assert rx.on_frame(tx.send(b"b")[0])[2] == b"b"
    for _ in range(4):
        tx.rotate()
    assert rx.on_frame(tx.send(b"c")[0]) is None                                   # beyond the skip: needs an out-of-band resync


def test_forged_epoch_cannot_desynchronise_the_receiver():
    # verifies: REQ-NB-07
    tx = aead.SecureSender(9, MASTER); rx = aead.SecureReceiver(MASTER)
    good = tx.send(b"ok")[0]
    junk = bytearray(good); junk[-1] ^= 0xFF
    assert rx.on_frame(bytes(junk)) is None and rx._epoch.get(9, 0) == 0           # failed auth never moves state
    assert rx.on_frame(good)[2] == b"ok"


def test_counter_exhaustion_without_rotation_is_an_error_not_a_nonce_wrap():
    # verifies: REQ-NB-07
    key = aead.derive_device_key(MASTER, 3)
    f = stack.Frame(0, 3, 0, b"x", 0, 0, 1)
    aead.seal(f, key, aead.COUNTER_MAX)                                           # last legal counter
    import pytest
    with pytest.raises(stack.FrameError):
        aead.seal(f, key, aead.COUNTER_MAX + 1)
    tx = aead.SecureSender(3, MASTER, counter=aead.COUNTER_MAX)                    # default rotate_at = COUNTER_MAX -> auto-rotates
    rx = aead.SecureReceiver(MASTER); rx._last[3] = aead.COUNTER_MAX - 1
    assert rx.on_frame(tx.send(b"y")[0])[2] == b"y" and tx.epoch == 1


# ----------------------------------------------------------------------------------------- hard-negative mining
def test_hard_negative_mining_pipeline_runs_and_keeps_decoys_out_of_the_negatives():
    # verifies: REQ-SAR-16
    from sar_edge import hardneg
    from sar_edge.ingest import synth_scene
    from sar_edge import detector as dt, preprocess as pp
    sc = synth_scene(384, 6, seed=31, n_decoys=3)
    img = pp.calibrate_sigma0(sc.dn)
    cl = [synth_scene(384, 0, seed=930, n_decoys=0, land_fraction=0.0, spike_density=0)]
    thr = dt.calibrate_threshold(np.concatenate([dt.cfar_statistic(pp.calibrate_sigma0(s.dn))[0].ravel() for s in cl]), 1e-5)
    c = dt.cfar_candidates(img, thr, pp.land_mask_from_prior(sc.land, img.shape))
    ship, dec = hardneg._label(sc, c)
    assert dec.sum() >= 1 and not np.any(ship[dec])                          # decoys are flagged and never counted as ships
    X, y = hardneg._harvest([sc], thr)
    assert len(y) == len(c) - int(dec.sum())                                  # ... and excluded from the training harvest
    sp, log = hardneg.train_with_hard_negatives(n_scene=6, n_series=2, n_mine=4, size=384, rounds=1)
    assert len(log) == 2 and log[1]["n_train"] >= log[0]["n_train"]
    g = hardneg.ghost_and_recall(sp, n_series=1, size=384)
    assert 0.0 <= g["recall"] <= 1.0 and g["ghosts_per_frame"] >= 0.0
