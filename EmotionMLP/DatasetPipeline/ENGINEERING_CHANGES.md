# Engineering closure record

Workspace: `DatasetPipeline/`. No Git repository was present, so this list is the explicit change record.

## Files changed

- `src/EmotionMLPCorpus/Persistence/RequestLedger.cs` — additive SQLite response-payload migration and durable completed-response storage/recovery.
- `src/EmotionMLPCorpus/Generation/GenerationEngine.cs` — reuse completed generation responses on restart and validation retry; refine failure category names.
- `src/EmotionMLPCorpus/Generation/AdaptiveExecutionScheduler.cs` — bounded feedback controller for role concurrency and shared submission window.
- `src/EmotionMLPCorpus/Inference/ChatProvider.cs` — adjustable role and shared-engine gates, request context headers, typed network/timeout conversion.
- `src/EmotionMLPCorpus/Inference/BackendErrors.cs` — structured backend error envelope, explicit error taxonomy, and unknown-code handling.
- `src/EmotionMLPCorpus/Program.cs` — GPU smoke proof requires successful requests on separate physical UUIDs; TPU smoke no longer equates configured devices with initialized ranks; add CLI help.
- `tools/backend_runtime.py` — collect NVIDIA UUID/name inventory, successful replica routes, token counts, structured proxy errors, bounded worker quarantine, full process-group restart, and explicit unavailable TPU rank/memory evidence.
- `tools/production_readiness.py` — independent GPU/TPU statuses and selected `--production-backend` gate.
- `tools/quality_evaluation.py` — optional predictions JSONL output so blind review import retains model outputs for human-ground-truth evaluation.
- `tests/EmotionMLPCorpus.Tests/SchedulerTests.cs` — feedback, actual role gate adaptation, backpressure, bounded limits, and error parsing tests.
- `tests/EmotionMLPCorpus.Tests/ReadinessTests.cs` — verify durable ledger response payload replay.
- `tests/test_backend_runtime.py` — test successful/failed replica evidence, token telemetry, structured errors, and that TPU request completion does not claim rank activity.
- `tests/test_production_readiness.py` — verify independent backend gates and fail-closed status.
- `README.md`, `HARDWARE_SMOKE.md`, `QUALITY_EVALUATION.md` — correct implementation status and CPU/GPU/TPU/readiness commands.
- `production-readiness-report.json` — refreshed evidence and outstanding gates.
- `ENGINEERING_CHANGES.md` — this change record.

## Remaining software and external validation

- Live role concurrency and shared submission limits respond to accepted throughput and observed role waiters. vLLM still controls continuous batch formation and `--max-num-seqs` is fixed at startup. Bounded generation, classification, verification and persistence stages remain independent; record validation, dedupe, atomic commitment and checkpoint work stay grouped at the durable commit boundary.
- Backend errors now carry typed fields and explicit unknown categories across the managed HTTP proxy. vLLM errors without structured codes remain `UNKNOWN_BACKEND_ERROR`. Structured permanent initialization failures are stored against the canonical engine identity; separate application processes verify refusal, revision isolation, pending request retention and explicit operator reset. A first process triggering a permanent backend initialization failure remains unverified on this CPU-only host.
- Worker restart is bounded and TPU restarts the complete vLLM process group. Same-ID completed generation and stage responses are stored and replayed. Additional crash-injection coverage for interrupted SQLite commits, Parquet writes, distributed workers, and remote backup remains incomplete.
- TPU trace analysis parses worker-local Chrome event JSON and uses TensorFlow's generated XSpace protobuf parser when the separate diagnostics dependencies are installed. The pinned 0.33.0 source confirms `rank_<N>` capture sandboxes, rank-prefixed XPlane output, per-worker `torch.profiler` sessions, and flush-on-stop behavior. Physical chip mapping and model-process per-chip peak HBM remain unavailable from the supervisor interface.
- Checkpoint startup validates manifest-listed batch paths and SHA-256 values, reconstructs absent/corrupt manifests from readable local Parquet batches, reconciles committed orphan batches and writes a recovery note explaining that files missing from disk cannot be reconstructed. Five Parquet interruption points are tested by separate child-process termination. Remote backup is covered by a mocked failure matrix, but retry after an application restart and a true network timeout remain pending.
- GPU current inventory and successful replica route evidence are prepared, but peak allocated/reserved VRAM and physical runtime validation remain pending.
- Human review import is implemented, but the 92 candidate examples still have zero human-reviewed ground truth and do not meet 20 positives for each of 65 labels.
- Full production-model benchmark telemetry and a quality-reviewed pilot were not run.

## Safety and validation

- No `labels.py` or files outside `DatasetPipeline/` were modified.
- No GPU/TPU was activated, no accelerator quota was consumed, and no dataset-scale generation was run.
- Release build and automated suites: 59 .NET tests passed; 23 Python tests passed. They include persistent quarantine cases, child-process Parquet/SQLite interruption, manifest reconciliation, synthetic trace parsing, bounded transient backend retry, and graceful/deadline shutdown recovery. `production-readiness-report.json` remains fail-closed.
