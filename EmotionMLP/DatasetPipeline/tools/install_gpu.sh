#!/usr/bin/env bash
set -euo pipefail
python3.12 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1; then
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
  if [[ -n "$driver" ]]; then
    python - "$driver" <<'PY'
import sys
parts = tuple(int(x) for x in sys.argv[1].split(".")[:3])
if parts < (575, 51, 3):
    raise SystemExit(f"NVIDIA driver {sys.argv[1]} is below CUDA 12.9's documented Linux driver 575.51.03. vLLM 0.32.0 cu129 is not a safe install on this runtime.")
print("NVIDIA driver", sys.argv[1], "meets the CUDA 12.9 baseline")
PY
  else
    echo "No NVIDIA device is exposed; package installation is CPU-only. Run GPU preflight in Kaggle."
  fi
else
  echo "No NVIDIA driver detected; package installation is CPU-only. Run GPU preflight after selecting the Kaggle GPU runtime."
fi
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 -r requirements-gpu.txt
python - <<'PY'
import importlib.metadata
print("vLLM", importlib.metadata.version("vllm"))
PY
