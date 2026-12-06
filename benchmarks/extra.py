"""Benchmarks for the v0.3 modules: decentralised mesh (Python + Java), zero-waste telemetry, SAR insight, Kalman tracking,
dynamic beams, NB-IoT stack, gRPC cluster, CNN/ONNX."""
from __future__ import annotations
import copy
import json
import random
import subprocess
import time
import numpy as np
import native


def _pct(x): return f"{100 * x:.1f}%"


def bench_mesh():
    from mesh import experiments as E, scenario as S
    from mesh.sim import Sim
    sc, _ = E.build()
    t0 = time.time(); base = Sim(sc).run(); t_base = time.time() - t0
    node = E.busiest_transit(sc)
    res = E.compare_reaction(sc, node)
    fail_sc = E.with_failure(sc, node)
    fail_sc["params"] = dict(fail_sc.get("params", {}), dead_us=3_000_000)
    text = S.dumps(fail_sc)
    path = "/tmp/opc_mesh_bench.txt"; open(path, "w").write(text)
    t0 = time.time(); py = Sim(S.loads(text)).run(); t_py = time.time() - t0
    t0 = time.time(); r = subprocess.run(["java", "-cp", str(native.ROOT / "java" / "build"), "prime.mesh.Mesh", path], capture_output=True, text=True); t_java = time.time() - t0
    jv = {l.split()[0]: int(l.split()[1]) for l in r.stdout.strip().splitlines()}
    return {"satellites": sc["n"], "flows": len(sc["flows"]), "sent": base["sent"], "no_failure": base, "failed_node": int(node),
            "decentralised": res["decentralised"], "ground_in_loop": res["ground_in_loop"],
            "java_identical": py == jv, "python_s": round(t_py, 1), "java_s": round(t_java, 1), "java_metrics_checked": len(jv)}


def bench_telemetry():
    from zerowaste import pipeline as P
    ch, sig, t, an = P.synthetic_housekeeping(hours=6.0)
    r = P.evaluate(ch, sig, t, an)
    return {k: v for k, v in r.items() if k != "per_channel"} | {"channels": len(ch), "hours": 6.0,
                                                                  "per_channel": [(p["channel"], round(p["reduction"], 4), round(p["max_err"], 4), p["tol"]) for p in r["per_channel"]]}


def bench_insight():
    from sar_edge.run import insight_pipeline
    from sar_edge import insight, optical
    t0 = time.time(); sp = insight_pipeline(); t_train = time.time() - t0
    out = {"train_s": round(t_train, 1), "by_revisit": {}}
    for dt in (30.0, 90.0):
        mk = lambda: insight.InsightPipeline(sp, dt_s=dt, p_obj=0.3, restricted=[(100, 100), (100, 400), (400, 400), (400, 100)], border=((0, 384), (767, 384)))
        r = insight.evaluate(mk, n_series=8, dt_s=dt)
        out["by_revisit"][str(int(dt))] = r
    opt = []
    for cc in (0.0, 0.3, 0.6, 0.9):
        rgb, nir, truth = optical.synth_optical(512, cc, seed=1)
        tri = optical.triage(rgb, nir)
        opt.append({"cloud_cover": cc, "iou": optical.iou(optical.cloud_mask(rgb, nir), truth), "decision": tri["decision"], "tiles_kept": len(tri["tiles"]),
                    "bytes": tri["bytes"], "raw_bytes": tri["raw_bytes"]})
    out["optical"] = opt
    return out


def bench_tracking():
    from sim_common.orbit import walker
    from leo_gateway import conjunction as cj, tracking as tk
    recs, *_ = walker(4, 4, 600, 97.8)
    out = {}
    for name, target in (("hazard", 0.05), ("benign", 0.4)):
        deb, miss, tca = cj.craft_conjunction(recs[3], 8000.0, target, 70.0, 60001)
        out[name] = tk.monte_carlo(recs[3], deb, tca, trials=60, seed=1)
    return out


def bench_beams():
    from leo_gateway import beams
    rs = [beams.compare(seed=s) for s in range(10)]
    agg = lambda pol, k: float(np.mean([r[pol][k] for r in rs]))
    return {"seeds": 10, **{pol: {k: agg(pol, k) for k in ("served_fraction", "jain_fairness", "interference_violations", "reconfigurations")} for pol in ("static", "dynamic")},
            "dynamic_wins": int(sum(r["dynamic"]["served_fraction"] > r["static"]["served_fraction"] for r in rs))}


def bench_nbiot():
    from sat_iot import stack as S
    key = b"k" * 16
    readings = {"ship": S.encode_reading(S.S_SHIP, lat=19.07612, lon=72.87766, sog_kn=12.3, cog_deg=245),
                "soil": S.encode_reading(S.S_SOIL, moisture_pct=23.4, temp_c=-3.2, ph=6.85),
                "truck": S.encode_reading(S.S_TRUCK, lat=-23.55052, lon=-46.63331, speed_kmh=87.5, fuel_pct=61, door_open=True),
                "alert": S.encode_reading(S.S_ALERT, code=7)}
    overhead = {k: S.overhead_comparison(v) for k, v in readings.items()}
    loss_study = []
    for loss in (0.0, 0.2, 0.4):
        rnd = random.Random(7); frames_sel = frames_naive = delivered = 0; n_msg = 200
        for m in range(n_msg):
            payload = bytes(rnd.randrange(256) for _ in range(120))                      # 3 fragments
            snd, rcv = S.Sender(1, key, max_rounds=30), S.Receiver(key)
            seq = snd.send(payload); got = None
            for _ in range(30):
                if snd.done(seq):
                    break
                for fr in snd.frames_to_send(seq):
                    frames_sel += 1
                    if rnd.random() < loss:
                        continue
                    res = rcv.on_frame(fr)
                    if res:
                        got = res[2] or got
                        if rnd.random() >= 0.2:
                            snd.on_ack(res[1], res[0])
            delivered += got == payload
            # baseline: no fragment-level ACK; resend all 3 fragments until the whole message arrived
            ok = False
            while not ok:
                frames_naive += 3
                ok = all(rnd.random() >= loss for _ in range(3))
        loss_study.append({"frame_loss": loss, "delivered": delivered / n_msg, "frames_per_message_selective_ack": frames_sel / n_msg, "frames_per_message_resend_all": frames_naive / n_msg})
    return {"overhead": overhead, "loss_study": loss_study, "frame_overhead_bytes": 4 + S.TAG_LEN}


def bench_comms():
    from comms.cluster import Cluster
    from comms import opc_pb2 as pb
    from mesh.agent import Params
    from zerowaste import codec
    n = 10; edges = [(i, (i + 1) % n) for i in range(n)]
    res = {}
    for name, fail in (("no_failure", False), ("node_failure", True)):
        cl = Cluster(n, edges, [(0, 0), (5, 1)], Params(), delay_us=5000, telemetry=False)
        cl.add_flow(2, -1, 4_000_000, 20_000, 1300)
        t0 = time.time()
        cl.run(32_000_000, events=[(12_000_000, lambda c: c.fail_node(1))] if fail else [])
        t = np.array(sorted(x for g in cl.gws for x in g.times))
        res[name] = {"sent": cl.sent, "delivered": cl.delivered(), "max_gap_s": float(np.diff(t).max() / 1e6), "rpcs": int(sum(nd.rpc_out for nd in cl.nodes)), "wall_s": round(time.time() - t0, 1)}
        cl.close()
    pts = [(0, 1000 * k, 5600 + (k % 7)) for k in range(100)]
    res["wire_bytes_100_points"] = {"ccsds_delta_varint": len(codec.encode_points(0, [(t, v) for _, t, v in pts])),
                                    "protobuf": len(pb.TelemetryBatch(sat_id=3, points=[pb.Point(channel=c, t_ms=t, value_q=v) for c, t, v in pts]).SerializeToString()),
                                    "json": len(json.dumps([{"channel": c, "t_ms": t, "value_q": v} for c, t, v in pts]))}
    return res


def bench_cnn():
    from sar_edge import cnn_eval
    return cnn_eval.evaluate(n_train=50, n_test=12, size=1024, epochs=16)


def report_extra(S) -> list[str]:
    L = []
    m = S["mesh"]
    d, g, b = m["decentralised"], m["ground_in_loop"], m["no_failure"]
    L += ["## 6. Decentralised mesh (packet-level, Python reference + Java engine)", "",
          f"{m['satellites']}-satellite +Grid mesh, {m['flows']} CBR flows ({m['sent']} packets, 60 s). Every satellite runs hello, link-state flooding, SPF and hop-by-hop forwarding from locally learned state only. "
          f"The busiest transit satellite (#{m['failed_node']}) is killed silently at 30 s for 20 s.", "",
          "| scenario | delivered | dropped | worst service gap | time to converge | latency p95 |", "|---|---|---|---|---|---|",
          f"| no failure | {_pct(b['delivered'] / b['sent'])} | {b['dropped']} | {b['max_delivery_gap_us'] / 1e6:.2f} s | - | {b['latency_p95_us'] / 1000:.1f} ms |",
          f"| failure, decentralised (3 s hello dead-interval) | {_pct(d['delivered'] / d['sent'])} | {d['dropped']} | {d['max_delivery_gap_us'] / 1e6:.2f} s | {d['convergence_us'] / 1e6:.2f} s | {d['latency_p95_us'] / 1000:.1f} ms |",
          f"| failure, reported through ground loop (120 s) | {_pct(g['delivered'] / g['sent'])} | {g['dropped']} | {g['max_delivery_gap_us'] / 1e6:.2f} s | never within the 20 s outage | {g['latency_p95_us'] / 1000:.1f} ms |", "",
          f"Java engine: metrics identical to Python on this scenario = **{m['java_identical']}** ({m['java_metrics_checked']} metrics compared); wall time Python {m['python_s']} s, Java {m['java_s']} s (both single-threaded; the Java port is an equivalence proof, not a speed claim).", ""]
    t = S["telemetry"]
    L += ["## 7. Zero-waste telemetry pipeline", "",
          f"{t['channels']} housekeeping channels x {t['hours']:.0f} h at 1 Hz. Swinging-door compression with guaranteed per-channel error bounds, model-residual anomaly detector, delta/varint CCSDS packets.", "",
          f"* Raw send-everything frame: {t['raw_bytes'] / 1e6:.2f} MB -> on the wire: **{t['wire_bytes'] / 1e3:.1f} kB ({_pct(t['byte_reduction'])} reduction)**, {t['packets']} packets.",
          f"* Worst reconstruction error / tolerance over every raw sample: **{t['worst_err_over_tol']:.3f}** (bound is 1.0).",
          f"* Injected anomalies flagged: {t['anomalies_flagged']}/{t['anomalies']}; false events: {t['false_events']} (predicted eclipse/TX transitions are masked from the ephemeris).", ""]
    i = S["insight"]
    L += ["## 8. SAR insight: frame gating, change detection, ship tracking", "",
          f"Revisit series of synthetic frames (new ships enter, others move or leave); detector + tracker trained on synthetic data ({i['train_s']} s).", "",
          "| revisit | moved: recall / precision | speed MAE | new: recall / precision | departed: recall / precision | downlink reduction |", "|---|---|---|---|---|---|"]
    for dt, r in i["by_revisit"].items():
        L.append(f"| {dt} s | {_pct(r['moved']['recall'])} / {_pct(r['moved']['precision'])} | {r['moved_speed_mae_ms']:.2f} m/s | {_pct(r['new']['recall'])} / {_pct(r['new']['precision'])} | "
                 f"{_pct(r['departed']['recall'])} / {_pct(r['departed']['precision'])} | {_pct(r['reduction'])} |")
    r90 = i["by_revisit"]["90"]
    L += ["", f"Quality gate: faults rejected {r90['quality_faults_rejected']}, clean frames accepted {_pct(r90['clean_frames_accepted'])}. Static-scene control decisions: {r90['static_control_decisions']}.",
          "NEW/DEPARTED events need a second sighting (one revisit of latency) to suppress false alarms; their precision is the weakest result here and is stated as measured.", "",
          "| optical cloud cover | cloud-mask IoU | decision | clear tiles kept | bytes sent / raw |", "|---|---|---|---|---|"]
    for o in i["optical"]:
        L.append(f"| {o['cloud_cover']:.0%} | {o['iou']:.3f} | {o['decision']} | {o['tiles_kept']} | {o['bytes']:,} / {o['raw_bytes']:,} |")
    k = S["tracking"]
    L += ["", "## 9. Kalman tracking and covariance-based collision probability", "",
          "Catalogue prior (10 min old, sigma 1 km along-track) refined by onboard radar (30 m / 0.05 deg); EKF with RK4+J2 STM; Foster encounter-plane Pc, 10 m hard body, 60 Monte-Carlo trials, maneuver threshold Pc > 1e-4.", "",
          "| encounter (true miss) | filter | plane error (median) | sigma_eq | Pc (median) | maneuver rate | mean NEES (6 dof, expect 6) |", "|---|---|---|---|---|---|---|"]
    for nm in ("hazard", "benign"):
        for mode, lab in (("catalogue_only", "catalogue only"), ("catalogue_plus_radar", "catalogue + radar EKF")):
            r = k[nm][mode]
            L.append(f"| {nm} ({r['true_miss_km'] * 1000:.0f} m) | {lab} | {r['err_plane_km_median'] * 1000:.0f} m | {r['sigma_eq_km_median'] * 1000:.0f} m | {r['pc_median']:.1e} | {_pct(r['maneuver_rate'])} | {r['mean_nees6']:.1f} |")
    bm = S["beams"]
    L += ["", "## 10. Dynamic traffic load balancing (beams + frequency channels)", "",
          f"37-cell footprint, 14 beams, 12 channels x 60 Mbit/s, moving hotspots, {bm['seeds']} random scenarios. Static = reuse-3 plan from the base-load profile; dynamic = demand-driven steering (slew cost + hysteresis) and conflict-free channel reallocation.", "",
          "| policy | demand served | Jain fairness | interference violations | beam re-points |", "|---|---|---|---|---|"]
    for pol in ("static", "dynamic"):
        r = bm[pol]
        L.append(f"| {pol} | {_pct(r['served_fraction'])} | {r['jain_fairness']:.2f} | {r['interference_violations']:.0f} | {r['reconfigurations']:.0f} |")
    L += [f"", f"Dynamic beat static in {bm['dynamic_wins']}/{bm['seeds']} scenarios.", ""]
    nb = S["nbiot"]
    L += ["## 11. NB-IoT protocol stack", "", f"Frame overhead {nb['frame_overhead_bytes']} B (1 type/flags + 2 device id + 1 seq + 4 auth tag; +1 B when fragmented).", "",
          "| reading | payload | on air (this stack) | IPv6/UDP/CoAP | saving |", "|---|---|---|---|---|"]
    for kname, o in nb["overhead"].items():
        L.append(f"| {kname} | {o['payload']} B | {o['this_stack']} B | {o['ipv6_udp_coap']} B | {_pct(o['saving_vs_coap'])} |")
    L += ["", "120-byte message (3 fragments), 20% ACK loss, 200 messages per row:", "", "| frame loss | delivered | frames/message (selective ACK) | frames/message (resend whole message) |", "|---|---|---|---|"]
    for r in nb["loss_study"]:
        L.append(f"| {r['frame_loss']:.0%} | {_pct(r['delivered'])} | {r['frames_per_message_selective_ack']:.1f} | {r['frames_per_message_resend_all']:.1f} |")
    cm = S["comms"]
    L += ["", "## 12. Distributed gRPC edge nodes", "",
          "10 satellites + 2 gateways, each its own gRPC server hosting an Executive and a routing agent; a virtual-time orchestrator supplies clock, traffic and the failure (never routes).", "",
          "| run | delivered | longest service gap | RPCs | wall |", "|---|---|---|---|---|"]
    for nm in ("no_failure", "node_failure"):
        r = cm[nm]
        L.append(f"| {nm.replace('_', ' ')} | {r['delivered']}/{r['sent']} | {r['max_gap_s']:.2f} s | {r['rpcs']} | {r['wall_s']} s |")
    w = cm["wire_bytes_100_points"]
    L += ["", f"Wire size for 100 telemetry points: CCSDS delta/varint {w['ccsds_delta_varint']} B, protobuf {w['protobuf']} B, JSON {w['json']} B (CCSDS for RF links, protobuf/gRPC for IP links between nodes and to ground).", ""]
    c = S["cnn"]
    L += ["## 13. CNN chip classifier (numpy-trained, ONNX Runtime, int8, pruned)", "",
          f"{c['train_chips']:,} training chips (x8 augmentation), {c['test_candidates']} unseen candidates; CNN has {c['cnn_params']:,} parameters. ONNX vs numpy max difference {c['onnx_vs_numpy_max_abs_diff']:.1e}; int8 vs fp32 decision agreement {_pct(c['int8_decision_agreement'])}.", "",
          "| model | recall @0.5 FA/100km2 | @1.0 | @2.0 | size | latency per chip |", "|---|---|---|---|---|---|",
          f"| MLP int8 (numpy) | {_pct(c['mlp_int8_numpy']['recall@0.5FA/100km2'])} | {_pct(c['mlp_int8_numpy']['recall@1.0FA/100km2'])} | {_pct(c['mlp_int8_numpy']['recall@2.0FA/100km2'])} | {c['mlp_bytes_int8'] / 1000:.0f} kB | - |",
          f"| CNN fp32 (ONNX) | {_pct(c['cnn_fp32_onnx']['recall@0.5FA/100km2'])} | {_pct(c['cnn_fp32_onnx']['recall@1.0FA/100km2'])} | {_pct(c['cnn_fp32_onnx']['recall@2.0FA/100km2'])} | {c['onnx_bytes_fp32'] / 1000:.1f} kB | {c['latency_ms_per_chip_fp32'] * 1000:.1f} us |",
          f"| CNN int8 (ONNX, QDQ) | {_pct(c['cnn_int8_onnx']['recall@0.5FA/100km2'])} | {_pct(c['cnn_int8_onnx']['recall@1.0FA/100km2'])} | {_pct(c['cnn_int8_onnx']['recall@2.0FA/100km2'])} | {c['onnx_bytes_int8'] / 1000:.1f} kB | {c['latency_ms_per_chip_int8'] * 1000:.1f} us |"]
    for p in c["pruned"]:
        L.append(f"| CNN pruned, keep {p['keep']:.0%} channels | {_pct(p['recall@0.5FA/100km2'])} | {_pct(p['recall@1.0FA/100km2'])} | {_pct(p['recall@2.0FA/100km2'])} | {p['onnx_bytes'] / 1000:.1f} kB ({p['params']} params) | {p['latency_ms_per_chip'] * 1000:.1f} us |")
    L += ["", "On this tiny model int8 QDQ adds quantise/dequantise nodes, so it is not smaller or faster than fp32 on x86 ONNX Runtime; structured pruning is what shrinks it. "
          "A YOLO-class detector could not be trained here (no PyTorch/Ultralytics in the build environment); the ONNX Runtime deployment path is the same for such a model.", ""]
    return L
