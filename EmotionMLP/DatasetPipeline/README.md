# EmotionMLPCorpus Dataset Pipeline

This .NET 10/C# pipeline generates, validates, classifies, deduplicates, checkpoints, exports, and optionally backs up the corpus. The canonical 65 labels and existing Parquet/CSV formats are unchanged. C# continues to own generation, validation, quota accounting, and durable persistence. Python is used only for ML runtime preflight and serving.

## Current status

The CPU data pipeline remains the normal default. Production generation is gated on the model benchmark and a consolidated `production-readiness-report.json` with `production_approved: true`. No accelerator is activated automatically and detecting hardware never means that inference is running.

The implementation includes per-device discovery, GPU/TPU strategy planning, vLLM replica/tensor-parallel launch paths, and one vLLM-TorchTPU distributed engine for TPU. Generation, classification, verification, and persistence use bounded queues in `GenerationEngine`; classifier and verifier provider gates are adjusted by the adaptive scheduler, while downstream queue capacity applies backpressure. Queue capacities are fixed for each run. The SQLite request ledger stores prompts and completed stage responses for same-ID replay, and persists permanent engine initialization quarantine with an explicit operator reset. Local Parquet record IDs are stable and checkpoint insertion is idempotent. The Python router assigns requests to the least-loaded healthy GPU replica, rejects submissions at its configured cap, and quarantines workers after five consecutive failed restarts.

## Hardware states and memory

The runtime reports configured resources separately from detected resources. Device records separately indicate initialization and active inference. `--processor-count` is an expectation/request; it cannot create devices. Actual discovery controls effective device count. `--processor-memory` is memory per device. Reported aggregate memory is informational and is never treated as one contiguous allocation.

The planner reserves runtime and safety headroom on every device before comparing model weights and expected KV cache. GPU T4 selects FP16; it does not assume BF16, FP8, FlashAttention, FlashInfer, or newer-architecture kernels. vLLM tensor parallelism shards weights and cache through its backend rather than sharing a device allocation. TPU memory is eight separate 16 GiB HBM budgets (128 GiB physical aggregate), not a single memory pool.

## Backend status matrix

| Component | NVIDIA T4 x2 | TPU v5e-8 |
|---|---|---|
| Hardware discovery | Implemented with per-device `nvidia-smi` and PyTorch CUDA details; physical hardware not tested here | Implemented through TorchTPU runtime probe; Kaggle visibility not tested |
| PyTorch inference | Single-device CUDA helper implemented; FP16; not hardware tested | Direct Transformers helper refuses TPU; PyTorch/XLA is not used |
| vLLM serving | vLLM 0.32.0 CUDA 12.9 profile, isolated replicas or TP; not hardware tested | vLLM-TorchTPU 0.33.0 one-engine TP launch; v5e marked experimental upstream; not hardware tested |
| Distributed execution | vLLM owns TP workers; NCCL is inspected by preflight; not hardware tested | vLLM-TorchTPU owns TP ranks; offline trace analysis reports rank artifacts and host/device events, but chip mapping remains unavailable |
| Independent replicas | Supervisor launches one CUDA-visible device per child for replica mode | Not implemented by the serving supervisor; use 8-chip TP for this profile |
| Memory monitoring | Per-device total/free memory reported; peak worker allocation is unavailable | Per-device capacity and preflight free memory are reported; current, peak, reserved and runtime-overhead metrics are unavailable |
| OOM and worker recovery | Exited child workers are removed from routing and restarted with bounded backoff; requests preserve their IDs and completed outputs | The complete vLLM process group is restarted together; rank-local failures and TPU OOM codes remain unknown unless the backend sends a structured code |
| Dynamic batching | Bounded C# submissions; vLLM owns continuous batching within each server | Bounded C# submissions; the single distributed vLLM engine owns scheduling |
| Physical accelerator test | Not yet tested | Not yet tested; Kaggle compatibility not established |

## GPU: two NVIDIA T4 devices

The expected profile is two independent T4 devices, compute capability 7.5 and 16 GiB each. `nvidia-smi` gives physical device IDs, name, compute capability, total/free VRAM, and driver version. Python preflight additionally checks CUDA availability, each PyTorch-visible device, CUDA runtime, and NCCL. An NVIDIA device that is visible but below vLLM's supported compute capability is rejected by the managed plan.

The GPU environment pins vLLM 0.32.0, the last release with CUDA 12.9 binaries. Its installer requires NVIDIA driver 575.51.03 or newer and preflight checks Python 3.12, CUDA 12.9, vLLM version, device compute capability, and NCCL. If Kaggle supplies an older driver, stop before installing; the current Kaggle driver is not known here. vLLM 0.33.0 is not the default because its published CUDA 13.0 binaries require driver 580+. T4 uses FP16; BF16 is not assumed.

For models whose weights plus KV estimate fit safely on one T4, replica mode starts one independent vLLM process per selected GPU using `CUDA_VISIBLE_DEVICES`. A small local router distributes requests across those servers. For larger models, select tensor-parallel mode; one vLLM process sees both devices and owns weight/KV sharding and NCCL setup. The managed Python launcher chooses replicas when the model fits one device and TP when it does not, subject to its per-device memory estimates and backend capability reports. Model config and repository shard metadata are inspected automatically; explicit estimates remain available as overrides.

Ollama remains supported as an explicit provider, but its server controls device assignment and multi-GPU behavior. The managed accelerator launcher does not treat Ollama as an interchangeable substitute for vLLM. `--provider auto` selects vLLM for GPU/TPU and Ollama for CPU.

## TPU: v5e-8

The expected Kaggle profile is a single-host v5e-8 with eight TPU chips and 16 GiB HBM per chip. New TPU workloads use TorchTPU (`torch_tpu`). The recommended serving route is the `vllm-torchtpu` plugin. A single `vllm serve` process is started with tensor parallel size eight; the plugin owns process creation, ranks, collectives, and teardown. The supervisor does not launch eight competing servers.

The upstream vLLM-TorchTPU project documents Python 3.12, `libibverbs.so.1`, CPU-build PyTorch wheels, `torch-tpu`, `libtpu`, and `tpu-sync-torch`; its pinned vLLM pairing is 0.33.0. Upstream lists TPU v5e as experimental. Kaggle's managed TPU notebook environment is a separate compatibility target: Cloud TPU VM instructions do not prove that Kaggle exposes TorchTPU's required runtime or libraries. Preflight reports this unresolved condition and stops before model loading if required packages or `libibverbs` are missing.

Before serving a Hugging Face model on TPU, pass or inspect its `architectures` value and verify it against the installed release's supported-model matrix. This worker uses a conservative architecture allowlist. Model-family support on CPU/GPU does not imply TPU support. Qwen3 is included in the current allowlist; the exact checkpoint, quantization, operators, and generation path still require the smoke test.

## Isolated Python environments

Keep GPU and TPU Python environments separate. Do not install a CUDA PyTorch environment into the TPU environment. These scripts do not alter the system Python:

```bash
cd DatasetPipeline
tools/install_gpu.sh
tools/install_tpu.sh
```

The scripts create `.venv-gpu` and `.venv-tpu`. Package installation and dependency checks do not discover or allocate accelerator devices; run the documented preflight only after selecting the corresponding Kaggle accelerator. The TPU installer selects the official PyTorch CPU wheel index as required by vLLM-TorchTPU. Model downloads happen separately in `prepare_smoke.py` so they can be completed and cached before accelerator activation.

## CPU preparation and accelerator smoke tests

Run preparation inside each isolated environment while accelerator use is disabled. The command verifies pinned dependency versions, downloads and caches the selected checkpoint and tokenizer files (including weights), inspects `config.json`, and builds the .NET Release application. Preserve `.venv-gpu` or `.venv-tpu` and `~/.cache/huggingface` between Kaggle sessions, or repeat preparation after the session resets.

The first smoke checkpoint is `Qwen/Qwen3-0.6B`. It is an infrastructure check, not a production-model benchmark. The vLLM-TorchTPU supported-model page lists this checkpoint in its test coverage for structured output; TPU support and the simple chat path still require the real smoke.

```bash
cd DatasetPipeline
. .venv-gpu/bin/activate
python tools/prepare_smoke.py --processor GPU --model Qwen/Qwen3-0.6B --report /tmp/gpu-preparation.json
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --preflight-only --python .venv-gpu/bin/python --generator-model Qwen/Qwen3-0.6B
```

Activate only the GPU in that Kaggle session. This managed test starts one vLLM server per detected T4, sends two concurrent structured requests, and checks that both workers completed work. The temporary output location is separate from dataset storage.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --provider vllm \
  --manage-backend --parallelism-mode replica --max-inflight-per-worker 2 \
  --model-memory-gb 1.5 --kv-cache-memory-gb 0.5 --max-model-len 2048 --max-num-seqs 2 \
  --generator-model Qwen/Qwen3-0.6B --classifier-model Qwen/Qwen3-0.6B --verifier-model Qwen/Qwen3-0.6B \
  --generator-concurrency 2 --output /tmp/emotionmlp-gpu-smoke --startup-timeout 1200 --hardware-smoke-test
```

For TPU, install in its separate Python 3.12 environment and prepare the same checkpoint without activating the TPU. The script reads the model architecture locally. Keep the compilation cache between sessions; first compilation can take several minutes and is reported as backend startup, separately from the two requests.

```bash
cd DatasetPipeline
. .venv-tpu/bin/activate
export VLLM_XLA_CACHE_PATH="$PWD/.cache/vllm-xla"
python tools/prepare_smoke.py --processor TPU --model Qwen/Qwen3-0.6B --report /tmp/tpu-preparation.json
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --preflight-only --python .venv-tpu/bin/python \
  --generator-model Qwen/Qwen3-0.6B --model-architecture Qwen3ForCausalLM
```

Activate only the TPU in the separate Kaggle session. The managed vLLM-TorchTPU engine owns the eight-chip tensor-parallel execution; no independent TPU replicas are launched.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --provider vllm \
  --manage-backend --parallelism-mode tensor-parallel --model-architecture Qwen3ForCausalLM \
  --model-memory-gb 1.5 --kv-cache-memory-gb 0.5 --max-model-len 2048 --max-num-seqs 2 \
  --generator-model Qwen/Qwen3-0.6B --classifier-model Qwen/Qwen3-0.6B --verifier-model Qwen/Qwen3-0.6B \
  --generator-concurrency 2 --output /tmp/emotionmlp-tpu-smoke --startup-timeout 3600 --hardware-smoke-test
```

To collect opt-in worker profiler traces during the same two-request smoke, append `--tpu-profile-smoke` to the TPU hardware smoke command in [HARDWARE_SMOKE.md](HARDWARE_SMOKE.md). It configures the pinned vLLM TorchTPU server profiler, calls `/start_profile`, sends the two smoke requests, calls `/stop_profile`, waits for the worker's trace flush, and preserves XPlane and Chrome traces with content analysis under `diagnostics/`. This command activates TPU and must only be run in a hardware validation session. The analyzer reports each expected rank independently. Stable physical-chip IDs and model-process per-chip peak HBM remain unavailable unless the runtime exposes them.

Both tests use two small requests, validate response JSON, record model reuse, and ask the supervisor to shut down. They do not write dataset rows, touch quotas, or upload backups. TPU first compilation may take several minutes; its startup and steady-state request timing are not yet separated in the report. Neither accelerator has been physically tested here.

## Command-line options

Existing options and misspelled historical aliases remain supported. Relevant options include `--processor CPU|GPU|TPU`, `--provider`, `--preflight-only`, `--hardware-smoke-test`, `--manage-backend`, `--parallelism-mode`, `--device-ids`, `--model-memory-gb`, `--kv-cache-memory-gb`, `--max-model-len`, `--max-num-seqs`, `--max-inflight-per-worker`, per-role concurrency options, `--pilot`, and `--endpoint`. When memory overrides are omitted, the server inspects model config and shard metadata, estimates weights and KV cache, and prints the estimate and uncertainty. Metadata failure requires manual overrides. Per-device budgets and headroom still gate launch. TPU uses the complete detected topology in tensor-parallel mode; independent TPU replicas are not enabled.

The .NET host can either connect to an externally managed OpenAI-compatible router or start and supervise the Python vLLM process with `--manage-backend`. Managed mode requires one model for generator/classifier/verifier; memory estimates are automatic when model metadata is available and can be overridden. It waits for backend health, performs the requested smoke test or pipeline work, then asks the local supervisor to shut down and waits for child cleanup. Production generation still requires a separately reviewed benchmark report.

Managed GPU startup example (memory values are estimates and must fit the detected devices):

```bash
cd DatasetPipeline
. .venv-gpu/bin/activate
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --provider vllm \
  --manage-backend --parallelism-mode auto --model-memory-gb 8 --kv-cache-memory-gb 2 \
  --generator-model Qwen/Qwen3-4B --classifier-model Qwen/Qwen3-4B \
  --verifier-model Qwen/Qwen3-4B --hardware-smoke-test
```

## Existing data and safety behavior

The pipeline maintains the stable 65-label schema, validates phrase and conversation data, classifies only the final target turn, applies comprehension profiles, persists Parquet checkpoints, recovers quota counts, deduplicates records, exports consumer CSV, and supports Hugging Face backup. Bounded generation, classification, and verification queues propagate backpressure; classifier and verifier providers keep role limits, and the feedback controller adjusts those limits and the shared provider submission window. Queue capacities and vLLM `--max-num-seqs` remain fixed during a run. Request payloads and completed generation/stage responses are journaled and reused with the same IDs. This gives bounded at-least-once inference and effectively-once local row commitment, not exactly-once inference.

The consuming MLP uses `nomic-ai/modernbert-embed-base` and pins its tokenizer revision to `d556a88e332558790b210f7bdbe87da2fa94a8d8`. Model quality is not inferred from hardware compatibility. Run `--benchmark-only`, inspect `benchmark.json`, complete the human-review evaluation, and obtain a production-approved consolidated readiness report before a production run.

## Isolated pilot

Pilot runs use a separate `output/pilots/<id>` directory, default to 100 phrases and 100 conversations, do not upload backups, and write `pilot-report.json` with metrics and up to ten representative records. Run the benchmark into the same pilot directory first, review it, then start the pilot. Reuse the same `--pilot-id` with `--resume` to continue that test run.

```bash
cd DatasetPipeline
dotnet run -c Release --project src/EmotionMLPCorpus -- --pilot --pilot-id readiness-01 --output data \
  --processor GPU --provider vllm --endpoint http://localhost:8000/v1 --benchmark-only
dotnet run -c Release --project src/EmotionMLPCorpus -- --pilot --pilot-id readiness-01 --output data \
  --processor GPU --provider vllm --endpoint http://localhost:8000/v1 --resume
```

The current benchmark has one phrase per canonical label and a small set of model-generated conversation checks. It covers all 65 IDs but is not the balanced, multi-condition human-annotated evaluation suite requested for production quality claims. Its metrics must not be treated as reliable per-label precision/recall estimates.

## Tests and verification

CPU unit tests use fake hardware inventories and do not initialize accelerators. They exercise two T4 devices, eight TPU devices, independent memory budgets, strategy selection, FP16 selection, unsupported TPU architectures, feedback-driven live gate changes, bounded queue backpressure, structured error parsing, and TPU report honesty. These tests are mocks, not hardware evidence.

The workspace has no `.git` directory, so source-control status is unavailable. Latest closure verification totals are recorded in [production-readiness-report.json](production-readiness-report.json) and [failure-injection-report.json](failure-injection-report.json).

Official compatibility references: [vLLM CUDA release/wheel matrix](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html), [CUDA 12.9 minimum driver](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html), [CUDA 13.0 minimum driver](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html), [vLLM-TorchTPU installation](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/installation/), [supported models](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/), [parallelism](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/parallelism/), and the [profiling overview](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/profiling/), [server flow](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/profiling/server/), and [output layout](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/profiling/output/). The [pinned v0.33.0 worker source](https://github.com/vllm-project/vllm-torchtpu/blob/releases/v0.33.0/src/vllm_torchtpu/worker/tpu_worker.py) and [rank trace merge source](https://github.com/vllm-project/vllm-torchtpu/blob/releases/v0.33.0/src/vllm_torchtpu/profiler_trace.py) show worker-local profiler sessions, rank capture sandboxes, XPlane output, and flush-on-stop behavior. These references do not establish Kaggle managed-runtime compatibility.

## Closure work and current evidence

The request ledger is `request-ledger.sqlite` under each run output root. Its `requests` table contains run/request/record IDs, stage/type, prompt hash and recoverable payload, model identity, request state, retries, worker identity, timestamps, response hash and payload, validation/persistence states, and error details. Existing ledgers receive an additive `response_payload` column migration. The default provider uses the operating system SQLite library through `Microsoft.Data.Sqlite.Core`; no bundled SQLite binary is required. Recovery requeues unpersisted requests with the same ID, capped at five retries. Parquet record IDs are loaded on startup, manifest orphans are reconciled, and repeated IDs are ignored. Hugging Face backup remains independently retryable after local commit.

Model engine reuse uses a canonical identity including provider/backend, repository and revision, architecture, tokenizer and revision, quantization, dtype, context length, tensor-parallel size, device assignment, KV-cache configuration, runtime settings, and endpoint. Role-specific concurrency wrappers remain separate. The identity API has CPU unit coverage for compatible role sharing and incompatible quantization/revision/device configurations.

The adaptive controller is connected to the actual role gates and shared submission gate. It uses accepted records, stage waiters, rejections, retries and bounded observation windows. Classification and verification have separate worker pools and capacities (`--classification-queue-capacity`, `--verification-queue-capacity`); persistence has its own bounded queue (`--persistence-queue-capacity`) with one writer preserving deterministic quota and checkpoint updates. Remote sync runs behind a bounded background queue and drains at shutdown; local files remain available when upload fails. The effective submission window influences when vLLM can form continuous batches; the engine's configured `--max-num-seqs` remains fixed at startup. Cancellation stops the producer, drains active stage queues up to `--shutdown-drain-seconds` (default 30), flushes completed local work, and leaves unfinished request IDs recoverable from SQLite.

The independent evaluation seed and metric tools are documented in [QUALITY_EVALUATION.md](QUALITY_EVALUATION.md). The blind review export hides model predictions and the import validates stable IDs, labels, duplicate rows, and reviewer provenance. Metrics remain split between provisional machine labels and human ground truth. The initial 92 examples do not meet the requested 20 reviewed positives per label. No human quality results exist yet.

GPU smoke routes record unique request markers, successful worker responses, GPU UUID/name when `nvidia-smi` exposes them, per-replica counts, and token usage. Failed forwarding no longer counts as execution. TPU trace reports separately count configured devices, expected world size, rank artifacts, host events, TPU device events, and any physical identifiers explicitly present in trace metadata. `torch.accelerator.get_memory_info` provides free/total inventory, not process peak allocation. GPU peak allocated/reserved memory is also unavailable from current vLLM worker telemetry. See [HARDWARE_SMOKE.md](HARDWARE_SMOKE.md) for commands and pending physical measurements.

The readiness evaluator and production-generation gate fail closed when test, hardware, intended-model, human-quality, pilot, or backup evidence is missing. It currently reports `NOT_PRODUCTION_READY`. No physical accelerator was activated, no production model was benchmarked, and no dataset-scale generation was started.

Latest CPU verification for this closure: Release build passed with zero warnings/errors; 59 .NET tests passed; 23 Python tests passed. Five Parquet crash points were exercised in separate child processes. CPU mocks verified permanent backend startup quarantine and remote backup restart recovery across separate application processes. Software readiness is `SOFTWARE_READY`; production approval remains blocked on physical GPU/TPU validation for the selected backend, intended production-model validation, human review, pilot approval and verification against the actual remote backup repository. No accelerator was activated, no production model was benchmarked, and no dataset-scale generation was started. A system SQLite library must be present on the host.
