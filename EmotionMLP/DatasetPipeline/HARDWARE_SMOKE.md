# Hardware smoke and benchmark procedure

The infrastructure checkpoint `Qwen/Qwen3-0.6B` is separate from the configured production checkpoint (`Qwen/Qwen3-32B`). Smoke commands validate JSON responses and routing only. Never use a smoke result as production-model quality evidence. Run GPU and TPU in separate Kaggle sessions. No accelerator was activated while preparing this procedure.

Set `MODEL_REVISION` to the immutable Hugging Face commit reported by CPU preparation. Set `PROD_MODEL` and `PROD_REVISION` to the intended production checkpoint and immutable revision, and set `PROD_ARCH` to its actual Transformers architecture (for example `Qwen3ForCausalLM`). The current configuration names Qwen3-32B; verify the memory planner and backend support for the selected device before loading it.

## CPU-only preparation

```bash
cd DatasetPipeline
dotnet build src/EmotionMLPCorpus -c Release
dotnet test tests/EmotionMLPCorpus.Tests -c Release
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m py_compile tools/backend_runtime.py tools/prepare_smoke.py tools/production_readiness.py tools/quality_evaluation.py tools/torch_worker.py
bash -n tools/install_gpu.sh tools/install_tpu.sh
dotnet run -c Release --project src/EmotionMLPCorpus -- --help
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor CPU --dry-run --output reports/cpu-dry-run
python3 tools/production_readiness.py --root . --tests-passed --mock-tests-passed --release-build-passed --dotnet-test-count 59 --python-test-count 23 --production-backend GPU --report production-readiness-report.json
```

Offline TPU trace analysis runs on CPU. It reads worker rank directories and parses Chrome trace event contents. The optional TensorFlow XSpace protobuf parser reads XPlane contents when installed; synthetic fixtures are marked synthetic and never count as physical hardware evidence.

```bash
python3 tools/backend_runtime.py analyze-tpu-traces --trace-dir reports/tpu-smoke/diagnostics/tpu-profile-YYYYMMDD-HHMMSS \
  --expected-world-size 8 --device-count 0 --report reports/tpu-trace-analysis.json
```

For XPlane parsing, use a separate Python 3.12 diagnostic environment; these packages are not inference dependencies.

```bash
python3 -m venv .venv-tpu-diagnostics
. .venv-tpu-diagnostics/bin/activate
python -m pip install -r requirements-tpu-diagnostics.txt
python tools/backend_runtime.py analyze-tpu-traces --trace-dir reports/tpu-smoke/diagnostics/tpu-profile-YYYYMMDD-HHMMSS \
  --expected-world-size 8 --device-count 8 --report reports/tpu-trace-analysis.json
```

For a later Kaggle accelerator session, prepare its isolated dependency environment and cache before enabling that accelerator:

```bash
python tools/prepare_smoke.py --processor GPU --model Qwen/Qwen3-0.6B --report reports/gpu-preparation.json
```

## GPU T4 x2

```bash
cd DatasetPipeline
. .venv-gpu/bin/activate
python tools/prepare_smoke.py --processor GPU --model Qwen/Qwen3-0.6B --report reports/gpu-preparation.json
export MODEL_REVISION="$(python -c 'import json; print(json.load(open("reports/gpu-preparation.json"))["model"]["resolved_revision"])')"
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --preflight-only --python .venv-gpu/bin/python --generator-model Qwen/Qwen3-0.6B
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --provider vllm --manage-backend --parallelism-mode replica --max-inflight-per-worker 2 --model-memory-gb 1.5 --kv-cache-memory-gb 0.5 --max-model-len 2048 --max-num-seqs 2 --model-revision "$MODEL_REVISION" --generator-model Qwen/Qwen3-0.6B --classifier-model Qwen/Qwen3-0.6B --verifier-model Qwen/Qwen3-0.6B --generator-concurrency 2 --output reports/gpu-smoke --startup-timeout 1200 --hardware-smoke-test
```

After the infrastructure smoke passes, run the intended model separately. This produces `benchmark.json` under `reports/gpu-production-benchmark`; it does not produce dataset rows.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor GPU --provider vllm --manage-backend --parallelism-mode auto --model-revision "$PROD_REVISION" --generator-model "$PROD_MODEL" --classifier-model "$PROD_MODEL" --verifier-model "$PROD_MODEL" --benchmark-only --output reports/gpu-production-benchmark
```

## TPU v5e-8

```bash
cd DatasetPipeline
. .venv-tpu/bin/activate
export VLLM_XLA_CACHE_PATH="$PWD/.cache/vllm-xla"
python tools/prepare_smoke.py --processor TPU --model Qwen/Qwen3-0.6B --report reports/tpu-preparation.json
export MODEL_REVISION="$(python -c 'import json; print(json.load(open("reports/tpu-preparation.json"))["model"]["resolved_revision"])')"
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --preflight-only --python .venv-tpu/bin/python --generator-model Qwen/Qwen3-0.6B --model-architecture Qwen3ForCausalLM
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --provider vllm --manage-backend --parallelism-mode tensor-parallel --model-architecture Qwen3ForCausalLM --model-revision "$MODEL_REVISION" --model-memory-gb 1.5 --kv-cache-memory-gb 0.5 --max-model-len 2048 --max-num-seqs 2 --generator-model Qwen/Qwen3-0.6B --classifier-model Qwen/Qwen3-0.6B --verifier-model Qwen/Qwen3-0.6B --generator-concurrency 2 --output reports/tpu-smoke --startup-timeout 3600 --hardware-smoke-test
```

To capture traces during that same two-request smoke, use this exact command in the TPU session. It configures the pinned profiler, arms and stops capture, and writes trace-content analysis. Do not use its profile-enabled timing as a steady-state benchmark.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --provider vllm --manage-backend --parallelism-mode tensor-parallel --model-architecture Qwen3ForCausalLM --model-revision "$MODEL_REVISION" --model-memory-gb 1.5 --kv-cache-memory-gb 0.5 --max-model-len 2048 --max-num-seqs 2 --generator-model Qwen/Qwen3-0.6B --classifier-model Qwen/Qwen3-0.6B --verifier-model Qwen/Qwen3-0.6B --generator-concurrency 2 --output reports/tpu-smoke-profiled --startup-timeout 3600 --hardware-smoke-test --tpu-profile-smoke
```

Then benchmark the intended production checkpoint in the TPU session:

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --processor TPU --provider vllm --manage-backend --parallelism-mode tensor-parallel --model-architecture Qwen3ForCausalLM --model-revision "$PROD_REVISION" --generator-model "$PROD_MODEL" --classifier-model "$PROD_MODEL" --verifier-model "$PROD_MODEL" --benchmark-only --output reports/tpu-production-benchmark
```

## Isolated pilot and readiness

Run a pilot only after its matching model benchmark has been reviewed. Pilot output stays under the selected root's `pilots/<id>` folder, and pilot mode refuses Hugging Face backup upload. Both counts are at least 100 by default; the explicit values below make that target visible.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --pilot --pilot-id readiness-01 --target-phrases 100 --target-conversations 100 --output reports/pilot --processor TPU --provider vllm --manage-backend --parallelism-mode tensor-parallel --model-architecture "$PROD_ARCH" --model-revision "$PROD_REVISION" --generator-model "$PROD_MODEL" --classifier-model "$PROD_MODEL" --verifier-model "$PROD_MODEL"
dotnet run -c Release --project src/EmotionMLPCorpus -- --pilot --pilot-id readiness-01 --target-phrases 100 --target-conversations 100 --output reports/pilot --processor TPU --provider vllm --manage-backend --parallelism-mode tensor-parallel --model-architecture "$PROD_ARCH" --model-revision "$PROD_REVISION" --generator-model "$PROD_MODEL" --classifier-model "$PROD_MODEL" --verifier-model "$PROD_MODEL" --resume
```

Readiness evidence remains separate from this pilot output. Use the matching GPU managed-backend options only in a GPU session; never run GPU and TPU together.

```bash
python3 tools/production_readiness.py --root . --tests-passed --release-build-passed \
  --mock-tests-passed \
  --hardware-report reports/gpu-smoke/hardware-smoke-report.json \
  --quality-report evaluation/quality-report.json \
  --model-compatibility-report reports/model-compatibility.json \
  --pilot-report reports/pilot/pilots/readiness-01/pilot-report.json \
  --backup-report reports/backup-integrity.json \
  --report production-readiness-report.json
```

The TPU report distinguishes detected devices, expected world size, ranks with trace artifacts, ranks with parsed host events, and ranks with device events. The pinned vLLM-TorchTPU 0.33.0 worker captures each rank into `rank_<N>/`, then moves Chrome traces and rank-prefixed XPlane artifacts into `plugins/profile/<timestamp>/`; profiling is configured at server start and armed/disarmed using `/start_profile` and `/stop_profile`. Initialization and host-only traces do not count as TPU operation evidence. Rank IDs and device ordinals are not physical chip IDs. `torch.accelerator.get_memory_info` provides capacity/free inventory only; process current/peak HBM remains unavailable unless a supported trace/runtime measurement explicitly provides it. Profile-enabled throughput is diagnostic and is not a production benchmark.

## Human review, backup verification, and final readiness

Create the next blind review batch after preparing independent candidate predictions. Reviewers annotate at least 20 positive examples for each of the 65 labels, including negatives, ambiguous examples, difficult cases, and conversations. Use `QUALITY_EVALUATION.md` for the review schema and import validation.

```bash
python3 tools/quality_evaluation.py evaluation/independent-seed-cases.jsonl \
  --endpoint http://localhost:8000/v1 --model "$PROD_MODEL" \
  --model-identity "$PROD_MODEL@$PROD_REVISION" \
  --predictions-output evaluation/predictions.jsonl \
  --human-review-export evaluation/human-review.jsonl --report evaluation/quality-report.json
python3 tools/quality_evaluation.py evaluation/predictions.jsonl \
  --review-import evaluation/human-review-completed.jsonl \
  --merged-output evaluation/human-reviewed-cases.jsonl
python3 tools/quality_evaluation.py evaluation/human-reviewed-cases.jsonl \
  --acceptance-thresholds evaluation/approved-thresholds.json \
  --report evaluation/quality-report.json
```

To verify a populated local checkpoint against Hugging Face, provide `HF_TOKEN` or the configured Kaggle secret. This confirms remote manifest and batch checksums and writes `backup-integrity.json` in the selected output root.

```bash
dotnet run -c Release --project src/EmotionMLPCorpus -- --backup-verify --output data
```

Final evaluation is fail-closed. Supply separate GPU and TPU smoke reports, the intended-model compatibility report, the independent human-quality report, passing pilot report, backup report and failure-injection report. The trace analyzer can establish rank-level device events from parsed contents when present, but it cannot map ranks to physical chip identifiers through the current supervisor API. Per-process peak HBM remains unavailable unless the runtime provides a supported measurement.

```bash
python3 tools/production_readiness.py --root . --tests-passed --mock-tests-passed --release-build-passed --dotnet-test-count 59 --python-test-count 23 --production-backend GPU \
  --gpu-report reports/gpu-smoke/hardware-smoke-report.json \
  --tpu-report reports/tpu-smoke/hardware-smoke-report.json \
  --quality-report evaluation/quality-report.json \
  --model-compatibility-report reports/model-compatibility.json \
  --pilot-report reports/pilot/pilots/readiness-01/pilot-report.json \
  --backup-report data/backup-integrity.json \
  --failure-injection-report failure-injection-report.json \
  --report production-readiness-report.json
```

The readiness report always lists GPU and TPU status independently. `--production-backend GPU` makes GPU the selected hardware gate, so missing TPU evidence does not block an otherwise validated GPU configuration. Select `TPU` only after the report includes actual rank-level device events and the required TPU physical validation. Classification and verification queues are already independent bounded stages. Software readiness remains fail-closed on the CPU/mock test report and failure-injection report; physical, intended-model, quality, pilot and remote-backup evidence remain separate requirements.
