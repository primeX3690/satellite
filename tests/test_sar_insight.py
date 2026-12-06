import numpy as np
import pytest
from sar_edge import change as ch, optical, ingest, insight
from sar_edge.tracker import Tracker, KIND_NEW, KIND_MOVED, KIND_DEPARTED, KIND_STATIC


def obj(r, c, p=0.95):
    return dict(r=r, c=c, p=p, area=4.0)


def test_quality_gate_rejects_faults_and_accepts_clean_frames():
    # verifies: REQ-SAR-07
    frames = [f for s in range(4) for f in ingest.synth_series(512, 2, seed=300 + s)]
    assert all(ch.quality(f.scene.dn)["accept"] for f in frames)
    f = frames[1]
    for kind, reason in (("blank", "blank"), ("rfi", "rfi"), ("saturated", "saturated"), ("noise", "noise")):
        q = ch.quality(ingest.corrupt(f, kind, 3).scene.dn)
        assert not q["accept"] and reason in q["reasons"], (kind, q)


def test_registration_recovers_platform_shift():
    # verifies: REQ-SAR-07
    f = ingest.synth_series(512, 2, seed=5)[0].scene.dn
    for shift in ((7, -5), (-12, 9), (0, 15)):
        (dr, dc), peak = ch.register(f, np.roll(f, shift, axis=(0, 1)))
        assert (dr, dc) == shift and peak > 8


def test_tracker_coasts_through_a_missed_detection():
    # verifies: REQ-SAR-08
    tk = Tracker(); shape = (768, 768)
    tk.update([obj(300, 300)], 0.0, shape, first=True)
    ev1 = tk.update([obj(300, 340)], 60.0, shape)
    assert [e["kind"] for e in ev1] == [KIND_MOVED, KIND_NEW][:len([e for e in ev1])] or any(e["kind"] == KIND_MOVED for e in ev1)
    ev2 = tk.update([], 120.0, shape)                                        # detector misses the ship once
    assert not any(e["kind"] in (KIND_DEPARTED, KIND_NEW) for e in ev2)       # no fabricated departure
    ev3 = tk.update([obj(300, 420)], 180.0, shape)                            # re-detected where it was predicted
    assert any(e["kind"] == KIND_MOVED for e in ev3) and not any(e["kind"] == KIND_NEW for e in ev3)


def test_tracker_departure_after_consecutive_misses_and_static_objects_silent():
    # verifies: REQ-SAR-08
    tk = Tracker(); shape = (768, 768)
    tk.update([obj(100, 100), obj(500, 500)], 0.0, shape, first=True)
    tk.update([obj(100, 101), obj(500, 500)], 60.0, shape)                     # both static (<= 3 px)
    ev = tk.update([obj(100, 101)], 120.0, shape)                              # second ship gone: 1 miss -> coasting
    assert not any(e["kind"] == KIND_DEPARTED for e in ev)
    ev = tk.update([obj(100, 100)], 180.0, shape)
    assert [e for e in ev if e["kind"] == KIND_DEPARTED and abs(e["r"] - 500) < 2]
    assert all(e["kind"] == KIND_STATIC for e in ev if e.get("tid") == 1)


def test_tracker_new_object_needs_second_sighting_and_ignores_one_frame_flicker():
    # verifies: REQ-SAR-08
    tk = Tracker(); shape = (768, 768)
    tk.update([obj(100, 100)], 0.0, shape, first=True)
    assert not any(e["kind"] == KIND_NEW for e in tk.update([obj(100, 100), obj(400, 400)], 60.0, shape))     # first sighting: silent
    ev = tk.update([obj(100, 100), obj(405, 410)], 120.0, shape)                                              # persists -> announced
    new = [e for e in ev if e["kind"] == KIND_NEW]
    assert len(new) == 1 and (new[0]["first_r"], new[0]["first_c"]) == (400, 400) and new[0]["speed_ms"] > 0
    tk2 = Tracker(); tk2.update([], 0.0, shape, first=True); tk2.update([obj(50, 50)], 60.0, shape)
    assert not any(e["kind"] == KIND_NEW for e in tk2.update([obj(600, 600)], 120.0, shape))                 # spike at a random spot


def test_zone_border_and_event_codec():
    # verifies: REQ-SAR-09
    poly = [(100, 100), (100, 400), (400, 400), (400, 100)]
    assert ch.point_in_polygon((250, 250), poly) and not ch.point_in_polygon((50, 250), poly) and not ch.point_in_polygon((250, 450), poly)
    tri = [(0, 0), (0, 10), (10, 0)]
    assert ch.point_in_polygon((2, 2), tri) and not ch.point_in_polygon((8, 8), tri)
    border = ((0, 384), (767, 384))
    assert ch.crossed_line((300, 370), (310, 400), *border) and not ch.crossed_line((300, 300), (310, 350), *border)
    evs = [dict(kind=KIND_MOVED, r=250, c=250, pr=250, pc=200, speed_ms=6.3, area=5.0, p=0.9),
           dict(kind=KIND_MOVED, r=300, c=380, pr=300, pc=350, speed_ms=2.0, area=3.0, p=0.8),
           dict(kind=KIND_STATIC, r=10, c=10, pr=10, pc=10, speed_ms=0.0, area=3.0, p=0.9)]
    evs = ch.zone_alerts(evs, poly, border)
    assert evs[0]["in_zone"] and evs[1]["in_zone"] and not evs[2]["in_zone"]
    pk = ch.encode_events(7, evs)
    dec = ch.decode_events(pk)
    assert len(dec) == 3 - 1 + 0 or len(dec) == 2                      # stationary, un-alerted object is not downlinked
    assert dec[0]["scene"] == 7 and abs(dec[0]["speed_ms"] - 6.3) < 0.06 and dec[0]["in_zone"]
    assert ch.encode_events(1, [evs[2]]) == []


def test_optical_cloud_mask_and_triage():
    # verifies: REQ-SAR-10
    for cc in (0.2, 0.5):
        rgb, nir, truth = optical.synth_optical(384, cc, seed=2)
        assert optical.iou(optical.cloud_mask(rgb, nir), truth) > 0.85
    rgb, nir, _ = optical.synth_optical(384, 0.9, seed=3)
    assert optical.triage(rgb, nir)["decision"] == "discard_cloudy"
    rgb, nir, truth = optical.synth_optical(384, 0.35, seed=4)
    t = optical.triage(rgb, nir)
    assert t["decision"] == "downlink_clear_tiles" and t["tiles"] and t["bytes"] < t["raw_bytes"] * 0.7
    m = optical.cloud_mask(rgb, nir)
    assert all(m[r:r + 64, c:c + 64].mean() <= 0.1 for r, c, _ in t["tiles"])        # no cloudy tile is ever downlinked


@pytest.fixture(scope="module")
def trained():
    from sar_edge.run import insight_pipeline
    return insight_pipeline(n_scene=14, n_series=8)


def test_insight_pipeline_moved_ships_and_bandwidth(trained):
    # verifies: REQ-SAR-11
    mk = lambda: insight.InsightPipeline(trained, dt_s=60.0, p_obj=0.3)
    r = insight.evaluate(mk, n_series=4, dt_s=60.0)
    assert r["moved"]["recall"] > 0.6 and r["moved"]["precision"] > 0.75
    assert r["reduction"] > 0.9999                                   # 99.99% fewer bytes than the raw frames
    assert all(r["quality_faults_rejected"].values()) and r["clean_frames_accepted"] == 1.0
