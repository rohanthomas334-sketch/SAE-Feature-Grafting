#!/usr/bin/env bash
# Provision a RunPod GPU pod for the SAE feature-grafting experiments.
#
# Requires:  RUNPOD_API_KEY  (and HF_TOKEN for the run, injected later)
# Usage:     source ../.env && bash runpod/launch_pod.sh
set -euo pipefail

GPU_ID="${GPU_ID:-NVIDIA A100-SXM4-80GB}"
IMAGE="${IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}"
POD_NAME="${POD_NAME:-sae-feature-grafting}"
CONTAINER_DISK="${CONTAINER_DISK:-40}"
VOLUME_GB="${VOLUME_GB:-80}"
# Auto-terminate after 12h as a cost safeguard (override with TERMINATE_AFTER).
TERMINATE_AFTER="${TERMINATE_AFTER:-$(date -u -v+12H +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -d '+12 hours' +%Y-%m-%dT%H:%M:%SZ)}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${RUNPOD_API_KEY:?set RUNPOD_API_KEY (source .env)}"

echo "Registering local SSH key with RunPod (idempotent)..."
PUBKEY="$(cat ~/.ssh/id_ed25519.pub)"
runpodctl ssh add-key --key "$PUBKEY" >/dev/null 2>&1 || true

echo "Creating pod '$POD_NAME' on '$GPU_ID'..."
CREATE_JSON="$(runpodctl pod create \
  --name "$POD_NAME" \
  --gpu-id "$GPU_ID" \
  --gpu-count 1 \
  --image "$IMAGE" \
  --container-disk-in-gb "$CONTAINER_DISK" \
  --volume-in-gb "$VOLUME_GB" \
  --volume-mount-path /workspace \
  --ports "22/tcp" \
  --ssh \
  --env '{"HF_HOME":"/workspace/hf","HF_HUB_ENABLE_HF_TRANSFER":"1"}' \
  --terminate-after "$TERMINATE_AFTER" \
  -o json)"

echo "$CREATE_JSON"
POD_ID="$(echo "$CREATE_JSON" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")"
echo "$POD_ID" > "$HERE/.pod_id"
echo "Pod id: $POD_ID (saved to runpod/.pod_id)"

echo "Waiting for pod to reach RUNNING and expose SSH..."
for i in $(seq 1 60); do
  sleep 10
  INFO="$(runpodctl ssh info "$POD_ID" -o json 2>/dev/null || true)"
  IP="$(echo "$INFO" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('ip',''))" 2>/dev/null || true)"
  PORT="$(echo "$INFO" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('port',''))" 2>/dev/null || true)"
  if [[ -n "$IP" && -n "$PORT" ]]; then
    echo "$IP" > "$HERE/.pod_ip"
    echo "$PORT" > "$HERE/.pod_port"
    echo "SSH ready: root@$IP -p $PORT"
    exit 0
  fi
  echo "  ...still provisioning ($i)"
done
echo "Timed out waiting for SSH. Check: runpodctl pod get $POD_ID"
exit 1
