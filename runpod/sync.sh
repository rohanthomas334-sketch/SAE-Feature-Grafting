#!/usr/bin/env bash
# Push the local working tree to the pod (excludes secrets, git, caches, artifacts).
# Also writes a pod-side .env containing ONLY HF_TOKEN (not the rest of local .env).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/_ssh.sh"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
DEST="/workspace/SAE-Feature-Grafting"

: "${POD_IP:?run launch_pod.sh first}"

podssh "mkdir -p $DEST results"
podrsync \
  --exclude '.git' --exclude '.env' --exclude '.env.*' \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'results' --exclude '*.pth' --exclude '*.pkl' \
  --exclude 'runpod/.pod_*' \
  "$REPO_ROOT/" "root@$POD_IP:$DEST/"

# Ship only HF_TOKEN to the pod (keep other secrets local).
if [[ -n "${HF_TOKEN:-}" ]]; then
  podssh "printf 'HF_TOKEN=%s\nHF_HOME=/workspace/hf\nHF_HUB_ENABLE_HF_TRANSFER=1\n' '$HF_TOKEN' > $DEST/.env"
  echo "Wrote pod-side .env with HF_TOKEN."
else
  echo "WARNING: HF_TOKEN not set locally; pod .env not written."
fi
echo "Synced to root@$POD_IP:$DEST"
