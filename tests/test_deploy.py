import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import pathlib
import pytest
import yaml
import native
from deploy import generate as gen


def test_generated_compose_is_hardened_and_complete(tmp_path):
    # verifies: REQ-DEP-01
    topo = gen.write(tmp_path, 3, 4, 2)
    dc = yaml.safe_load((tmp_path / "docker-compose.yml").read_text())
    svc = dc["services"]
    assert len(svc) == 12 + 2 + 2                                              # sats + gateways + ground + orchestrator
    for name, s in svc.items():
        assert s["image"] == gen.IMAGE and not s["image"].endswith(":latest")
        assert s["read_only"] is True and s["cap_drop"] == ["ALL"] and "no-new-privileges:true" in s["security_opt"]
        assert float(s["deploy"]["resources"]["limits"]["cpus"]) <= 0.5
    assert dc["networks"]["isl"]["internal"] is True                           # no external connectivity for the space segment
    ct = json.loads((tmp_path / "topology.json").read_text())
    assert all("." not in h.split(":")[0] for h in ct["hosts"].values())       # compose service names resolve directly
    assert len(ct["hosts"]) == topo["n_sats"] + 2


def test_generated_k3s_manifests_follow_restricted_pod_security(tmp_path):
    # verifies: REQ-DEP-01
    topo = gen.write(tmp_path, 3, 4, 2)
    docs = list(yaml.safe_load_all((tmp_path / "k3s.yaml").read_text()))
    kinds = [d["kind"] for d in docs]
    assert kinds.count("StatefulSet") == 2 and {"Namespace", "ConfigMap", "Deployment", "Job", "NetworkPolicy", "Service"} <= set(kinds)
    ss = {d["metadata"]["name"]: d for d in docs if d["kind"] == "StatefulSet"}
    assert ss["sat"]["spec"]["replicas"] == 12 and ss["gw"]["spec"]["replicas"] == 2
    for d in docs:
        if d["kind"] in ("StatefulSet", "Deployment", "Job"):
            spec = d["spec"]["template"]["spec"]
            assert spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
            for c in spec["containers"]:
                sc = c["securityContext"]
                assert sc["runAsNonRoot"] and sc["readOnlyRootFilesystem"] and not sc["allowPrivilegeEscalation"] and sc["capabilities"]["drop"] == ["ALL"]
                assert "limits" in c["resources"] and "requests" in c["resources"]
    cm = next(d for d in docs if d["kind"] == "ConfigMap")
    t = json.loads(cm["data"]["topology.json"])
    assert t["n_sats"] == 12 and t["hosts"]["0"] == "sat-0.sat:5000" and t["hosts"]["12"] == "gw-0.gw:5000"
    np_ = next(d for d in docs if d["kind"] == "NetworkPolicy")
    assert np_["spec"]["policyTypes"] == ["Ingress"] and np_["spec"]["podSelector"]["matchLabels"] == {"tier": "space"}


def test_topology_is_a_connected_grid_with_gateway_access():
    # verifies: REQ-DEP-01
    t = gen.topology(4, 5, 3)
    n = t["n_sats"]; adj = {i: set() for i in range(n)}
    for a, b in t["isl_edges"]:
        adj[a].add(b); adj[b].add(a)
    seen, stack = {0}, [0]
    while stack:
        for v in adj[stack.pop()]:
            if v not in seen:
                seen.add(v); stack.append(v)
    assert len(seen) == n and all(len(a) >= 3 for a in adj.values())
    assert {g for _, g in t["gw_links"]} == {0, 1, 2}


def test_dockerfile_is_multistage_nonroot_and_pinned():
    # verifies: REQ-DEP-01
    text = (native.ROOT / "docker" / "Dockerfile").read_text()
    assert text.count("FROM ") == 2 and "AS build" in text and "USER 10001" in text and "HEALTHCHECK" in text
    assert ":latest" not in text and "python:3.12-slim-bookworm" in text


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_container_entrypoints_run_as_independent_processes_and_survive_a_node_failure():
    # verifies: REQ-COM-06
    n = 8
    edges = [[i, (i + 1) % n] for i in range(n)]
    ports = {i: _free_port() for i in range(n + 2)}
    topo = {"n_sats": n, "isl_edges": edges, "gw_links": [[0, 0], [4, 1]], "delay_us": 5000, "hosts": {str(i): f"127.0.0.1:{p}" for i, p in ports.items()}}
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "topo.json"); json.dump(topo, open(tp, "w"))
        procs = []
        try:
            for i in range(n + 2):
                role = "sat" if i < n else "gateway"
                procs.append(subprocess.Popen([sys.executable, "-m", "comms.node_main", "--role", role, "--id", str(i), "--topology", tp, "--port", str(ports[i]),
                                               "--bind", "127.0.0.1", "--no-telemetry"], cwd=native.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            from comms import orchestrator_main as om
            r = om.run(topo, 30.0, [(2, -1, 4.0, 0.05, 500, 500)], fails=[(12.0, 1)], dt_us=100_000)
            assert r["sent"] == 500 and r["delivered"] > 0.75 * 500
            arr = r["arrivals_us"]
            assert max(b - a for a, b in zip(arr, arr[1:])) > 2_000_000                      # an outage ...
            assert arr[-1] > 24_000_000                                                       # ... followed by recovery over the other route
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                p.wait(timeout=10)


def test_local_demo_wrapper_runs_end_to_end():
    # verifies: REQ-COM-06
    from deploy import local_demo
    out = local_demo.main(["--sats", "6", "--seconds", "16", "--fail-at", "9"])
    assert out["sent"] > 150 and out["delivered"] > 0.6 * out["sent"] and out["longest_gap_s"] > 1.5
