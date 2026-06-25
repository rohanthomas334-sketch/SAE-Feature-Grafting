#!/usr/bin/env bash
# Runs ON the pod. Orchestrates baselines (vLLM) + grafted sweep (HF).
# Pass --lite for a fast end-to-end smoke test.
set -euo pipefail
cd /workspace/SAE-Feature-Grafting
set -a; source .env 2>/dev/null || true; set +a
export PYTHONUNBUFFERED=1   # stream print() to logs under nohup/tee
export VLLM_USE_FLASHINFER_SAMPLER=0   # greedy-only; avoid fragile JIT sampler

LITE=""
if [[ "${1:-}" == "--lite" ]]; then LITE="--lite"; fi
mkdir -p results logs

echo "=== vLLM baselines ==="
/opt/venv-vllm/bin/python run_baselines.py $LITE \
  --out results/baselines.json 2>&1 | tee logs/baselines.log

echo "=== Grafted oracle sweep ==="
python graft_eval.py $LITE --eval-batch-size 24 --out results/graft_eval.json 2>&1 | tee logs/graft_eval.log

echo "=== DONE. Results in results/ ==="
ls -la results/
