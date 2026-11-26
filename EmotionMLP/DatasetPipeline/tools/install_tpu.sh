#!/usr/bin/env bash
set -euo pipefail
python3.12 -m venv .venv-tpu
. .venv-tpu/bin/activate
python -m pip install --upgrade pip
# The vLLM-TorchTPU installer selects CPU PyTorch wheels and installs the matching
# torch-tpu/libtpu/tpu-sync-torch stack. Do not share this environment with CUDA.
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-tpu.txt
python - <<'PY'
import ctypes.util
import importlib.metadata
for name in ("torch", "torch-tpu", "vllm", "vllm-torchtpu"):
    print(name, importlib.metadata.version(name))
if not ctypes.util.find_library("ibverbs"):
    raise SystemExit("libibverbs.so.1 is missing; install the Kaggle runtime's libibverbs1 package before TPU activation.")
PY
echo "Package checks are CPU-only. Run TPU preflight only after selecting the Kaggle TPU runtime."
