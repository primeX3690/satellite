#!/usr/bin/env bash
# Run the generated constellation in real containers and inject a failure (roadmap M2).
# NOT executed by the repository authors (no container runtime in the build environment) - this is the exact procedure to run.
# Needs: docker (with compose v2) for part A;  k3s/k3d + kubectl for part B.
set -euo pipefail
cd "$(dirname "$0")/.."
PLANES=${PLANES:-3}; PER=${PER:-4}; GW=${GW:-2}

echo "== generate manifests =="
python -m deploy.generate --planes "$PLANES" --per-plane "$PER" --gateways "$GW" --out deploy/generated
ls deploy/generated

echo "== A. Docker Compose =="
docker build -f docker/Dockerfile -t orbital-prime:0.3.0 .
docker compose -f deploy/generated/docker-compose.yml up -d
sleep 20
docker compose -f deploy/generated/docker-compose.yml ps
echo "-- inject failure: stop one transit satellite (silent loss)"
docker compose -f deploy/generated/docker-compose.yml stop sat-5
sleep 20
echo "-- orchestrator output (delivery statistics) --"
docker compose -f deploy/generated/docker-compose.yml logs orchestrator | tail -40
echo "Compare against REPORT.md s.12: delivery ratio and reroute time must match the in-process cluster within tick quantisation."
docker compose -f deploy/generated/docker-compose.yml down

echo "== B. K3s (k3d shown; any k3s works) =="
if command -v k3d >/dev/null && command -v kubectl >/dev/null; then
  k3d cluster create opc --agents 2
  k3d image import orbital-prime:0.3.0 -c opc
  kubectl apply -f deploy/generated/k3s.yaml
  kubectl -n opc rollout status statefulset/sat --timeout=180s || true
  kubectl -n opc get pods -o wide
  echo "-- chaos: delete one satellite pod (StatefulSet recreates it; mesh must reroute meanwhile)"
  kubectl -n opc delete pod sat-5 --wait=false
  sleep 30
  kubectl -n opc logs job/orchestrator | tail -40 || true
  k3d cluster delete opc
else
  echo "k3d/kubectl not found: skipping K3s part"
fi
