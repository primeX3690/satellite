"""Generate topology.json, docker-compose.yml and K3s/Kubernetes manifests for a simulated constellation.

  python -m deploy.generate --planes 3 --per-plane 4 --gateways 2 --out deploy/generated
Each satellite is one container/pod (an autonomous micro-server); resource limits mirror an onboard computer
(0.25 vCPU, 128 MiB); containers run non-root, read-only root filesystem, no capabilities. Not executed in the build
environment (no container runtime) - validated structurally by tests/test_deploy.py.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import yaml

IMAGE = "orbital-prime:0.3.0"
PORT, GPORT = 5000, 6000
LIMITS = {"cpu": "250m", "memory": "128Mi"}


def topology(planes: int, per_plane: int, gateways: int, delay_us: int = 5000) -> dict:
    n = planes * per_plane
    idx = lambda p, k: (p % planes) * per_plane + (k % per_plane)
    edges = set()
    for p in range(planes):
        for k in range(per_plane):
            for b in (idx(p, k + 1), idx(p + 1, k)):
                if b != idx(p, k):
                    edges.add(tuple(sorted((idx(p, k), b))))
    gw_links = [[(g * n // max(gateways, 1)) % n, g] for g in range(gateways)] + [[(g * n // max(gateways, 1) + 1) % n, g] for g in range(gateways)]
    hosts = {str(i): f"sat-{i}.sat:{PORT}" for i in range(n)}
    hosts.update({str(n + g): f"gw-{g}.gw:{PORT}" for g in range(gateways)})
    return {"n_sats": n, "isl_edges": sorted(map(list, edges)), "gw_links": gw_links, "delay_us": delay_us, "hosts": hosts}


def compose(topo: dict) -> dict:
    n = topo["n_sats"]; G = len(set(g for _, g in topo["gw_links"]))
    common = {"image": IMAGE, "networks": ["isl"], "read_only": True, "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"], "restart": "unless-stopped",
              "deploy": {"resources": {"limits": {"cpus": "0.25", "memory": "128M"}}}, "volumes": ["./topology.json:/etc/opc/topology.json:ro"]}
    svc = {"ground": dict(common, command=["python", "-m", "comms.ground_main", "--port", str(GPORT)], deploy={"resources": {"limits": {"cpus": "0.5", "memory": "256M"}}})}
    # compose resolves service names: use per-service host names in the generated topology
    for i in range(n):
        svc[f"sat-{i}"] = dict(common, hostname=f"sat-{i}", command=["python", "-m", "comms.node_main", "--role", "sat", "--id", str(i), "--topology", "/etc/opc/topology.json",
                                                                     "--port", str(PORT), "--ground", f"ground:{GPORT}"], depends_on=["ground"])
    for g in range(G):
        svc[f"gw-{g}"] = dict(common, hostname=f"gw-{g}", command=["python", "-m", "comms.node_main", "--role", "gateway", "--id", str(n + g), "--topology", "/etc/opc/topology.json",
                                                                  "--port", str(PORT)])
    svc["orchestrator"] = dict(common, command=["python", "-m", "comms.orchestrator_main", "--topology", "/etc/opc/topology.json", "--seconds", "60",
                                                "--flow", "0:-1:4:0.05:1000:500"], depends_on=[f"sat-{i}" for i in range(n)] + [f"gw-{g}" for g in range(G)], restart="no")
    return {"services": svc, "networks": {"isl": {"driver": "bridge", "internal": True}}}


def compose_topology(topo: dict) -> dict:
    t = json.loads(json.dumps(topo)); n = t["n_sats"]
    for k, v in list(t["hosts"].items()):
        t["hosts"][k] = v.replace(".sat:", ":").replace(".gw:", ":")        # compose DNS: service name == host name
    return t


def k8s(topo: dict, namespace: str = "opc") -> list[dict]:
    n = topo["n_sats"]; G = len(set(g for _, g in topo["gw_links"]))
    sc = {"runAsNonRoot": True, "runAsUser": 10001, "readOnlyRootFilesystem": True, "allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    pod_sc = {"seccompProfile": {"type": "RuntimeDefault"}}
    vol = [{"name": "topology", "configMap": {"name": "opc-topology"}}, {"name": "tmp", "emptyDir": {}}]
    mounts = [{"name": "topology", "mountPath": "/etc/opc", "readOnly": True}, {"name": "tmp", "mountPath": "/tmp"}]
    res = {"limits": dict(LIMITS), "requests": {"cpu": "100m", "memory": "64Mi"}}
    meta = lambda name, **kw: {"name": name, "namespace": namespace, **kw}
    docs = [{"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": namespace, "labels": {"pod-security.kubernetes.io/enforce": "restricted"}}},
            {"apiVersion": "v1", "kind": "ConfigMap", "metadata": meta("opc-topology"), "data": {"topology.json": json.dumps(topo)}}]
    for name, role, count, extra in (("sat", "sat", n, ["--ground", f"ground.{namespace}:{GPORT}"]), ("gw", "gateway", G, [])):
        docs.append({"apiVersion": "v1", "kind": "Service", "metadata": meta(name), "spec": {"clusterIP": "None", "selector": {"app": name}, "ports": [{"port": PORT, "name": "isl"}]}})
        docs.append({"apiVersion": "apps/v1", "kind": "StatefulSet", "metadata": meta(name),
                     "spec": {"serviceName": name, "replicas": count, "podManagementPolicy": "Parallel", "selector": {"matchLabels": {"app": name}},
                              "template": {"metadata": {"labels": {"app": name, "tier": "space"}},
                                           "spec": {"securityContext": pod_sc, "volumes": vol,
                                                    "containers": [{"name": name, "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                                                                    "command": ["python", "-m", "comms.node_main", "--role", role, "--topology", "/etc/opc/topology.json", "--port", str(PORT)] + extra,
                                                                    "ports": [{"containerPort": PORT}], "securityContext": sc, "resources": res, "volumeMounts": mounts,
                                                                    "readinessProbe": {"tcpSocket": {"port": PORT}, "periodSeconds": 5},
                                                                    "livenessProbe": {"tcpSocket": {"port": PORT}, "periodSeconds": 10}}]}}}})
    docs += [{"apiVersion": "v1", "kind": "Service", "metadata": meta("ground"), "spec": {"selector": {"app": "ground"}, "ports": [{"port": GPORT}]}},
             {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": meta("ground"),
              "spec": {"replicas": 1, "selector": {"matchLabels": {"app": "ground"}},
                       "template": {"metadata": {"labels": {"app": "ground", "tier": "ground"}},
                                    "spec": {"securityContext": pod_sc, "containers": [{"name": "ground", "image": IMAGE, "command": ["python", "-m", "comms.ground_main", "--port", str(GPORT)],
                                                                                         "ports": [{"containerPort": GPORT}], "securityContext": sc,
                                                                                         "resources": {"limits": {"cpu": "500m", "memory": "256Mi"}, "requests": {"cpu": "100m", "memory": "64Mi"}}}]}}}},
             {"apiVersion": "batch/v1", "kind": "Job", "metadata": meta("orchestrator"),
              "spec": {"backoffLimit": 0, "template": {"spec": {"restartPolicy": "Never", "securityContext": pod_sc, "volumes": vol,
                                                                 "containers": [{"name": "orchestrator", "image": IMAGE, "securityContext": sc, "resources": res, "volumeMounts": mounts,
                                                                                 "command": ["python", "-m", "comms.orchestrator_main", "--topology", "/etc/opc/topology.json", "--seconds", "60",
                                                                                             "--flow", "0:-1:4:0.05:1000:500"]}]}}}},
             {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", "metadata": meta("space-segment-only"),
              "spec": {"podSelector": {"matchLabels": {"tier": "space"}}, "policyTypes": ["Ingress"],
                       "ingress": [{"from": [{"podSelector": {"matchLabels": {"tier": "space"}}}, {"podSelector": {"matchLabels": {"job-name": "orchestrator"}}}], "ports": [{"port": PORT}]}]}}]
    return docs


def write(out: pathlib.Path, planes, per_plane, gateways):
    out.mkdir(parents=True, exist_ok=True)
    topo = topology(planes, per_plane, gateways)
    (out / "topology.json").write_text(json.dumps(compose_topology(topo), indent=1))
    (out / "topology.k8s.json").write_text(json.dumps(topo, indent=1))
    (out / "docker-compose.yml").write_text(yaml.safe_dump(compose(topo), sort_keys=False))
    (out / "k3s.yaml").write_text("---\n".join(yaml.safe_dump(d, sort_keys=False) for d in k8s(topo)))
    return topo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--planes", type=int, default=3); ap.add_argument("--per-plane", type=int, default=4)
    ap.add_argument("--gateways", type=int, default=2); ap.add_argument("--out", default="deploy/generated")
    a = ap.parse_args()
    t = write(pathlib.Path(a.out), a.planes, a.per_plane, a.gateways)
    print(f"wrote {a.out}: {t['n_sats']} satellites, {a.gateways} gateways")
