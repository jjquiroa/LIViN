# PromptCurator

PromptCurator is a resumable JSONL translation and narrative-curation pipeline. It uses a local vLLM OpenAI-compatible server by default, can use externally managed endpoints, and stores durable output shards/manifests in a Hugging Face dataset repository.

## Requirements

- .NET SDK 10.
- A Hugging Face account/token with write permission to the configured dataset repository.
- Python available for `huggingface_hub` operations. The default is `python`; install the helper dependencies with `python -m pip install -r requirements-hf.txt`.
- For local inference, run `PromptCurator setup-vllm` to inspect the machine and print the backend-specific installation plan. Use `PromptCurator setup-vllm --install` only when the plan says automated installation is supported.
- Two prompt files in `prompts/`: `translation_prompt_data.txt` and `curation_prompt_data.txt`.

Set the token without putting it into source control:

```bash
export HF_TOKEN="hf_..."
```

On PowerShell:

```powershell
$env:HF_TOKEN = "hf_..."
```

## Build

```bash
dotnet restore
dotnet build -c Release
```

## Hardware and vLLM setup

```bash
dotnet run -c Release -- hardware
dotnet run -c Release -- setup-vllm
```

If the generated route is supported, explicitly execute the installation with `setup-vllm --install`. The project does not install large inference packages without this opt-in. After installation, `translate`, `curate` or `run-all` automatically starts the needed model server and stops only the process it started.

Review the generated commands. For supported Linux backends (NVIDIA CUDA, TPU, and supported CPU wheels), installation can be executed explicitly:

```bash
dotnet run -c Release -- setup-vllm --install
```

Backend notes:

- NVIDIA CUDA: uses `uv` and lets it select the compatible PyTorch backend, then downloads vLLM kernels as a best-effort warm-up.
- CPU: resolves the official `cp38-abi3` CPU wheel matching the detected Linux architecture. The stable ABI wheel is usable by supported newer CPython versions. CPU inference for 8B/35B-class models may be very slow and memory intensive. The official CPU wheels may require TCMalloc and Intel OpenMP libraries in `LD_PRELOAD`; inspect `ldconfig -p` and the vLLM CPU guide if import/server startup reports missing libraries.
- TPU (JAX): installs `vllm-tpu`; vLLM/JAX model and TPU topology support must still be verified at server startup.
- TPU (PyTorch-native): when the probe detects TorchTPU, installs `vllm-torchtpu` on Linux x86_64 + Python 3.12; install `libibverbs1` on Debian/Ubuntu when required by the TPU runtime.
- AMD ROCm and Intel XPU: prints version-sensitive commands but does not guess a wheel variant or install it automatically.
- Apple Silicon: prints the separate vLLM-Metal/Homebrew route. vLLM-Metal requires a compatible macOS release and MLX-compatible model; the configured AWQ/Qwen model names are not assumed to work on Metal.
- Windows: upstream vLLM is not native; run PromptCurator in WSL2/Linux for local inference.

The vLLM environment and model cache are kept under `.promptcurator/` and are not removed with temporary workspaces.

## Run

```bash
# Translation only
dotnet run -c Release -- translate --hardware auto

# Curation only (requires a completed translation checkpoint)
dotnet run -c Release -- curate --hardware auto

# Translation followed by curation; the server is stopped between stages
dotnet run -c Release -- run-all --hardware auto

# Small test run
dotnet run -c Release -- run-all --test

# Resume safely; checkpoints are remote and immutable
dotnet run -c Release -- run-all --limit 10000
```

The default `ManageLocalServer=true` makes PromptCurator start the relevant local vLLM model, wait for `/v1/models`, keep it alive for the entire stage, and stop only the process it owns. Translation and curation run sequentially, so the first server is stopped before the second model is loaded. If you manage servers yourself, set `Vllm:ManageLocalServer=false`; the application then validates and uses the configured endpoints without starting or stopping their processes.

## Performance behavior

- vLLM performs continuous batching. PromptCurator intentionally submits independent requests concurrently rather than sending one giant HTTP batch; the server scheduler forms batches dynamically.
- Prefix caching is enabled by default. Keep the system prompt byte-for-byte stable within each phase; user-specific record data belongs in the user message.
- Chunked prefill is enabled by default.
- `MaxNumSeqs` and `MaxNumBatchedTokens` configure server scheduling. `MaxConcurrentRequests` caps application-side in-flight requests.
- The performance monitor reads `/metrics`. It reduces client concurrency when KV-cache utilization is high and cautiously restores it when the queue is non-empty and cache pressure is low. It cannot change engine-level scheduler parameters after startup.
- CPU remains available for JSONL reading, serialization, hashing, checkpoint publishing, HTTP handling, and tokenization while accelerator inference runs. CPU model offload is opt-in and is not automatically enabled because it can slow inference substantially.
- GPU tensor parallelism defaults to the detected number of CUDA/ROCm devices; set `TensorParallelSize` explicitly when the model, hardware mix, or topology requires it. TPU defaults to one until a topology is explicitly configured.

## Configuration

`appsettings.json` contains dataset/repository identity, prompts, per-phase model IDs, server URLs, scheduler tuning, hardware concurrency caps, and checkpoint settings. Environment variables with the `PROMPTCURATOR_` prefix override configuration. Standard nested-key separators use `__`, for example:

```bash
export PROMPTCURATOR_Vllm__ManageLocalServer=false
export PROMPTCURATOR_Vllm__Translation__MaxConcurrentRequests=48
# Keep API keys outside appsettings.json:
export PROMPTCURATOR_Vllm__Translation__ApiKey="change-me"
```

`--hardware auto|cpu|gpu|tpu` selects a configured concurrency profile. It does not install drivers, allocate devices, or forcibly disable a physically detected accelerator.

## Checkpoint semantics

Each checkpoint commit adds an immutable JSONL shard and updates its manifest in the same Hugging Face commit. A failed/uncertain commit is checked against the remote manifest before a retry. Output ordering follows source record ordering even though inference requests execute concurrently.

A change to model identity, model revision, prompt contents, sampling settings, response format, or reasoning settings creates a distinct run identity. Translation retains the original schema-1 run fingerprint so existing translation checkpoints remain resumable when its result-affecting options are unchanged.

## Security

- Never commit `HF_TOKEN` or model API keys.
- The local server binds to the loopback address from `BaseUrl`.
- The manager only stops vLLM processes it started; existing endpoints are treated as externally owned.
- The Hugging Face worker receives its token through an environment variable, not command-line arguments or temporary request files.
