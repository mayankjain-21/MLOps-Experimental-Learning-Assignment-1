#!/usr/bin/env bash
# Build the image, deploy to Minikube and smoke-test the API.
# Intended for GitHub Codespaces (see .devcontainer/) or any machine with Docker + Minikube.
set -euo pipefail
cd "$(dirname "$0")/.."

NS=heart-disease
IMAGE=heart-disease-api:latest

[ -f models/model.joblib ] || { python scripts/download_data.py && python -m heart_disease.train; }

minikube status >/dev/null 2>&1 || minikube start --cpus=2 --memory=4096
minikube addons enable metrics-server >/dev/null

echo "==> Building $IMAGE"
docker build -t "$IMAGE" .
minikube image load "$IMAGE"

echo "==> Applying manifests"
kubectl apply -f k8s/namespace.yaml
kubectl -n "$NS" create configmap grafana-dashboards \
  --from-file=monitoring/grafana/dashboards/ --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml -f k8s/monitoring.yaml
kubectl -n "$NS" rollout status deploy/heart-disease-api --timeout=180s
kubectl -n "$NS" get pods,svc,hpa -o wide

echo "==> Smoke test via port-forward"
kubectl -n "$NS" port-forward svc/heart-disease-api 8080:80 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT
sleep 4
curl -fs localhost:8080/health; echo
curl -fs -X POST localhost:8080/predict -H "Content-Type: application/json" -d @sample_request.json; echo

cat <<MSG

Deployed. Useful commands:
  kubectl -n $NS port-forward svc/heart-disease-api 8000:80   # API  -> forwarded port 8000
  kubectl -n $NS port-forward svc/prometheus 9090:9090         # Prometheus
  kubectl -n $NS port-forward svc/grafana 3000:3000            # Grafana (admin/admin)
  kubectl -n $NS logs -l app=heart-disease-api -f              # JSON request logs
  python scripts/load_test.py --url http://localhost:8000 -n 300
MSG
