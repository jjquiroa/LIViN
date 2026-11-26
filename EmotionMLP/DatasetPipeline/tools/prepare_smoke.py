#!/usr/bin/env python3
"""CPU-only preparation for a later, separately activated accelerator smoke test."""
import argparse
import importlib.metadata
import ctypes.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

TEST_MODEL = "Qwen/Qwen3-0.6B"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", choices=("GPU", "TPU"), required=True)
    parser.add_argument("--model", default=TEST_MODEL)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HOME", "~/.cache/huggingface"))
    parser.add_argument("--report", default="smoke-preparation.json")
    parser.add_argument("--skip-dotnet-build", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    report = {"mode": "cpu-only-preparation", "processor": args.processor, "model": args.model,
              "python": sys.version, "platform": platform.platform(), "acceleratorAllocated": False,
              "steps": [], "errors": []}
    if sys.version_info[:2] != (3, 12):
        report["errors"].append(f"Pinned accelerator wheels require Python 3.12; found {sys.version_info.major}.{sys.version_info.minor}.")
    expected = {"GPU": {"vllm": "0.32.0"}, "TPU": {"vllm-torchtpu": "0.33.0"}}[args.processor]
    for package, version in expected.items():
        try:
            found = importlib.metadata.version(package)
            report["steps"].append({"check": package, "installed": found, "expected": version, "passed": found == version})
            if found != version:
                report["errors"].append(f"{package}=={version} required by this smoke profile; found {found}.")
        except importlib.metadata.PackageNotFoundError:
            report["errors"].append(f"{package} is not installed in {sys.executable}.")
    try:
        import torch
        report["torch"] = {"version": torch.__version__, "cudaBuild": torch.version.cuda,
                           "ncclBuildAvailable": bool(torch.distributed.is_nccl_available()) if hasattr(torch, "distributed") else False}
        if args.processor == "GPU" and not str(torch.version.cuda or "").startswith("12.9"):
            report["errors"].append(f"GPU environment requires a CUDA 12.9 PyTorch build; found {torch.version.cuda}.")
        if args.processor == "TPU":
            report["torchTpuVersion"] = importlib.metadata.version("torch-tpu")
            if not ctypes.util.find_library("ibverbs"):
                report["errors"].append("libibverbs.so.1 is not discoverable in this runtime.")
    except Exception as exc:
        report["errors"].append(f"Torch runtime dependency check failed: {type(exc).__name__}: {exc}")
    try:
        from huggingface_hub import snapshot_download
        cache = Path(args.cache_dir).expanduser().resolve()
        local = snapshot_download(repo_id=args.model, cache_dir=str(cache), local_files_only=False)
        model_path = Path(local)
        config = json.loads((model_path / "config.json").read_text())
        architectures = config.get("architectures", [])
        tokenizer_files = [name for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model") if (model_path / name).exists()]
        report["model"] = {"path": str(model_path), "resolved_revision": model_path.name, "architectures": architectures,
                           "model_type": config.get("model_type"), "max_position_embeddings": config.get("max_position_embeddings"),
                           "tokenizer_files": tokenizer_files,
                           "weight_files": [p.name for p in model_path.glob("*.safetensors")],
                           "index_present": (model_path / "model.safetensors.index.json").exists()}
        report["steps"].append({"check": "model-cache", "passed": bool(architectures and tokenizer_files), "path": str(model_path)})
        if not tokenizer_files:
            report["errors"].append("Model cache does not include a recognized tokenizer configuration or vocabulary file.")
    except Exception as exc:
        report["errors"].append(f"Model cache/config preparation failed: {type(exc).__name__}: {exc}")
    if not args.skip_dotnet_build:
        pipeline = Path(__file__).resolve().parents[1]
        project = pipeline / "src" / "EmotionMLPCorpus"
        result = subprocess.run(["dotnet", "build", str(project), "-c", "Release"], text=True, capture_output=True)
        report["steps"].append({"check": "dotnet-release-build", "passed": result.returncode == 0,
                                "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]})
        if result.returncode:
            report["errors"].append(".NET Release build failed.")
        else:
            tests = subprocess.run(["dotnet", "test", str(pipeline / "tests" / "EmotionMLPCorpus.Tests"), "-c", "Release"],
                                   text=True, capture_output=True)
            report["steps"].append({"check": "cpu-unit-tests-and-schema-validation", "passed": tests.returncode == 0,
                                    "stdout": tests.stdout[-4000:], "stderr": tests.stderr[-4000:]})
            if tests.returncode:
                report["errors"].append("CPU .NET tests failed.")
    report["elapsedSeconds"] = round(time.monotonic() - started, 2)
    report["status"] = "prepared" if not report["errors"] else "failed"
    output = Path(args.report).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not report["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
