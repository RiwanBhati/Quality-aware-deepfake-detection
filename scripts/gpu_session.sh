#!/usr/bin/env bash
# Helper to start, check, or stop the dedicated H200 MIG GPU pod.
set -euo pipefail

POD_NAME="qad-sd-gpu-worker"
NAMESPACE="dgx-s-bmu-soet-240611-restricted"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAML_PATH="${SCRIPT_DIR}/gpu_pod.yaml"

cmd="${1:-start}"

case "$cmd" in
  start)
    status=$(kubectl get pod "$POD_NAME" -n "$NAMESPACE" --no-headers 2>/dev/null | awk '{print $3}' || true)
    if [ -z "$status" ]; then
      echo "[INFO] Creating GPU pod $POD_NAME..."
      kubectl apply -f "$YAML_PATH"
      kubectl wait --for=condition=Ready "pod/$POD_NAME" -n "$NAMESPACE" --timeout=120s
    elif [ "$status" != "Running" ]; then
      echo "[INFO] Pod status is '$status'; recreating..."
      kubectl delete pod "$POD_NAME" -n "$NAMESPACE" --wait=true
      kubectl apply -f "$YAML_PATH"
      kubectl wait --for=condition=Ready "pod/$POD_NAME" -n "$NAMESPACE" --timeout=120s
    else
      echo "[INFO] GPU pod $POD_NAME is already Running."
    fi
    ;;
  stop)
    kubectl delete pod "$POD_NAME" -n "$NAMESPACE" --ignore-not-found=true
    ;;
  status)
    kubectl get pod "$POD_NAME" -n "$NAMESPACE" || true
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac
