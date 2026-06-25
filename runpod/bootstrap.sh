#!/usr/bin/env bash
# Runs ON the pod. Sets up two Python environments:
#   - base image python  -> graft eval (reuses preinstalled torch + cu128)
#   - /workspace/venv-vllm -> vLLM baselines (isolated; vLLM brings its own torch)
set -euo pipefail
cd /workspace/SAE-Feature-Grafting

export DEBIAN_FRONTEND=noninteractive
command -v rsync >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq rsync)

echo "=== [1/3] graft env (base python; reuses preinstalled torch) ==="
# Base image python is PEP 668 externally-managed; install alongside system torch.
pip install --no-cache-dir -q --break-system-packages -r requirements-graft.txt
python -c "import torch, transformers, sae_lens, bitsandbytes; print('graft env OK, torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== [2/3] vLLM env (isolated venv on LOCAL disk) ==="
# Must live on the container overlay disk, not the MooseFS /workspace volume:
# pip venv installs trigger [Errno 5] I/O errors on the network FS.
VLLM_VENV=/opt/venv-vllm
if [[ ! -d $VLLM_VENV ]]; then
  python -m venv $VLLM_VENV
fi
$VLLM_VENV/bin/pip install --no-cache-dir -q --upgrade pip
$VLLM_VENV/bin/pip install --no-cache-dir -q -r requirements-vllm.txt
# FlashInfer JIT-compiles kernels at startup via `ninja`; put it on PATH.
ln -sf $VLLM_VENV/bin/ninja /usr/local/bin/ninja
$VLLM_VENV/bin/python -c "import vllm; print('vllm env OK', vllm.__version__)"

echo "=== [3/3] HF auth ==="
set -a; source .env 2>/dev/null || true; set +a
python -c "import os;from huggingface_hub import login; login(token=os.environ['HF_TOKEN']) if os.environ.get('HF_TOKEN') else print('no HF_TOKEN')"
echo "Bootstrap complete."

# Notes:
#  - graft eval runs with system `python`
#  - vLLM baselines run with /workspace/venv-vllm/bin/python
