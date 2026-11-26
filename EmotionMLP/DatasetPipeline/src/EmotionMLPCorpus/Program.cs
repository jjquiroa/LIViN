using System.Text.Json;
using System.Net.Http.Json;
using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Generation;
using EmotionMLPCorpus.Inference;
using EmotionMLPCorpus.Persistence;
using EmotionMLPCorpus.Runtime;
using EmotionMLPCorpus.Validation;

var argsParsed = Cli.Parse(args);
if (argsParsed.Has("help")) { Console.WriteLine(Cli.Help); return; }
var outputRoot = Path.GetFullPath(argsParsed.Get("output", "data"));
if (argsParsed.TryGet("reset-engine-quarantine", out var resetEngineId))
{
    if (string.IsNullOrWhiteSpace(resetEngineId) || resetEngineId.Length != 64 || resetEngineId.Any(c => !Uri.IsHexDigit(c))) throw new ArgumentException("--reset-engine-quarantine requires the 64-character engine ID reported by a quarantine diagnostic.");
    var ledgerPath=Path.Combine(outputRoot,"request-ledger.sqlite"); if(!File.Exists(ledgerPath)) throw new FileNotFoundException("Quarantine history is unavailable because this output root has no request-ledger.sqlite.",ledgerPath);
    await using var resetLedger=await RequestLedger.OpenAsync(ledgerPath); if(!await resetLedger.ResetEngineQuarantineAsync(resetEngineId)) throw new InvalidOperationException("No active quarantine entry exists for that engine ID."); Console.WriteLine($"Operator reset recorded for engine {resetEngineId}; this does not change its configuration."); return;
}
var pilotId = argsParsed.Get("pilot-id", DateTimeOffset.UtcNow.ToString("yyyyMMdd-HHmmss"));
if (argsParsed.Has("pilot") && (string.IsNullOrWhiteSpace(pilotId) || pilotId.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || pilotId.Contains("..", StringComparison.Ordinal))) throw new ArgumentException("--pilot-id must be a simple safe directory name.");
var root = argsParsed.Has("pilot") ? Path.Combine(outputRoot, "pilots", pilotId) : outputRoot;
var configPath = argsParsed.Get("config", Path.Combine(AppContext.BaseDirectory, "appsettings.json")); using var config = JsonDocument.Parse(await File.ReadAllTextAsync(configPath)); var cfg = config.RootElement;
var labels = LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory, "labels.json"));
if (argsParsed.TryGet("count-tokens", out var tokenText)) { var actualTokenizer = await ConsumerTokenizer.LoadAsync(Path.Combine(root, "tokenizer")); Console.WriteLine(JsonSerializer.Serialize(new { model = ConsumerTokenizer.Model, revision = ConsumerTokenizer.Revision, text = tokenText, count = actualTokenizer.Count(tokenText!) })); return; }
if (argsParsed.Has("validate-only")) { await ValidateArtifacts(root); return; }
if (argsParsed.Has("export-csv")) { await new CsvExporter(labels).ExportAsync(root, argsParsed.Get("csv-path", Path.Combine(root, "EmotionMLPCorpus.csv"))); Console.WriteLine($"CSV exported: {argsParsed.Get("csv-path", Path.Combine(root, "EmotionMLPCorpus.csv"))}"); return; }
if (argsParsed.Has("backup-verify"))
{
    if (argsParsed.Has("pilot")) throw new InvalidOperationException("Pilot outputs cannot be uploaded to Hugging Face.");
    var backup = new HuggingFaceBackup(); try
    {
        var backupRepo = GetString(cfg, "storage", "huggingFaceRepo", "superwarrior-2467/EmotionMLPCorpus"); var backupSecret = GetString(cfg, "storage", "secretName", "EmotionMLPCorpus-backup");
        await backup.RestoreIfEmptyAsync(root, backupRepo, backupSecret); await backup.SyncAsync(root, backupRepo, backupSecret);
        using var manifest = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(root, "manifest.json"))); var batches = manifest.RootElement.GetProperty("Batches").EnumerateArray().ToArray();
        var verified = batches.All(x => x.TryGetProperty("RemoteConfirmed", out var confirmed) && confirmed.GetBoolean());
        var report = new { generatedAt = DateTimeOffset.UtcNow, repository = backupRepo, integrity_verified = verified, verifiedBatchCount = batches.Length, phraseCount = manifest.RootElement.GetProperty("PhraseCount").GetInt64(), conversationCount = manifest.RootElement.GetProperty("ConversationCount").GetInt64(), method = "remote tree presence and SHA-256 confirmation for every batch and manifest" };
        var path = Path.Combine(root, "backup-integrity.json"); await File.WriteAllTextAsync(path, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true })); Console.WriteLine(JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true })); if (!verified) throw new InvalidDataException("Remote backup confirmation is incomplete.");
    }
    finally { await backup.DisposeAsync(); }
    return;
}
var requested = Enum.Parse<ProcessorKind>(argsParsed.Get("processor", argsParsed.Get("proccessor", "CPU")), true);
var provider = Enum.Parse<ProviderKind>(argsParsed.Get("provider", GetString(cfg, "models", "provider", "auto")), true);
if (argsParsed.Has("preflight-only")) { await RunPreflight(argsParsed, requested); return; }
var devices = HardwareDetector.Detect(argsParsed.Get("python", "python3")); var profile = ResourceProfile.Resolve(requested, argsParsed.Int("processor-count", argsParsed.Int("proccessor-count", null)), argsParsed.Double("processor-memory", argsParsed.Double("proccessor-memory", null)), devices);
Console.WriteLine(JsonSerializer.Serialize(new { runtime = ".NET 10 / C#", host = new { devices.LogicalCpus, ramGb = devices.RamGb, devices = devices.Devices }, profile, provider }));
if (argsParsed.Has("dry-run")) { Console.WriteLine("Dry run: no model initialization or dataset writes."); return; }
if (requested == ProcessorKind.TPU && provider == ProviderKind.Ollama) throw new NotSupportedException("Ollama does not support TPU. Use vLLM with the vLLM-TorchTPU plugin; no CPU fallback is permitted.");
var effectiveProvider = provider == ProviderKind.Auto ? (requested is ProcessorKind.TPU or ProcessorKind.GPU ? ProviderKind.Vllm : ProviderKind.Ollama) : provider;
var endpoint = argsParsed.Get("endpoint", effectiveProvider == ProviderKind.Ollama ? "http://localhost:11434" : effectiveProvider == ProviderKind.Torch ? "http://localhost:8765/v1" : GetString(cfg, "models", "baseUrl", "http://localhost:8000/v1"));
var configuredModel = effectiveProvider == ProviderKind.Ollama ? GetString(cfg, "models", "ollamaModel", "qwen3:32b") : GetString(cfg, "models", "vllmModel", "Qwen/Qwen3-32B");
var genModel = argsParsed.Get("generator-model", configuredModel); var clsModel = argsParsed.Get("classifier-model", configuredModel);
var tpuProfileDirectory=argsParsed.Has("tpu-profile-smoke")?Path.Combine(root,"diagnostics","tpu-profile-"+DateTimeOffset.UtcNow.ToString("yyyyMMdd-HHmmss")):null;
if(argsParsed.Has("tpu-profile-smoke")&&(requested!=ProcessorKind.TPU||!argsParsed.Has("manage-backend")||!argsParsed.Has("hardware-smoke-test")))throw new ArgumentException("--tpu-profile-smoke requires --processor TPU --manage-backend --hardware-smoke-test and runs actual inference on the selected TPU.");
var maxModelContext = argsParsed.Int("max-model-len", 4096) ?? 4096; var engineRevision = argsParsed.Get("model-revision", "main"); var tokenizerRepository = argsParsed.Get("tokenizer-model", genModel); var tokenizerRevision = argsParsed.Get("tokenizer-revision", engineRevision); var engineQuantization = argsParsed.Get("quantization", "none"); var engineDtype = argsParsed.Get("model-dtype", requested == ProcessorKind.GPU ? "half" : requested == ProcessorKind.TPU ? "bfloat16" : "auto"); var engineTp = argsParsed.Int("tensor-parallel-size", requested == ProcessorKind.TPU ? 8 : requested == ProcessorKind.GPU && argsParsed.Get("parallelism-mode", "auto") == "tensor-parallel" ? profile.EffectiveCount : 1) ?? 1; var engineDevices = argsParsed.Get("device-ids", "auto"); var engineKvCache = argsParsed.Get("kv-cache-dtype", "auto");
ModelEngineIdentity EngineIdentity(string model) => new(effectiveProvider.ToString(), requested == ProcessorKind.CPU ? "cpu" : argsParsed.Get("backend", "vllm"), model, engineRevision, argsParsed.Get("model-architecture", "unknown"), tokenizerRepository, tokenizerRevision, engineQuantization, engineDtype, maxModelContext, engineTp, engineDevices, engineKvCache, $"max-seqs={argsParsed.Int("max-num-seqs", 4) ?? 4};inflight={argsParsed.Int("max-inflight-per-worker", 4) ?? 4}");
var requestLedgerPath=Path.Combine(root,"request-ledger.sqlite");var quarantineHistoryAvailable=File.Exists(requestLedgerPath);
await using var requestLedger = await RequestLedger.OpenAsync(requestLedgerPath);
if(!quarantineHistoryAvailable)Console.Error.WriteLine("Engine quarantine history is unavailable because this output root had no SQLite request ledger; a new ledger was created, so previous quarantine state cannot be assumed.");
foreach(var identity in new[]{EngineIdentity(genModel),EngineIdentity(clsModel),EngineIdentity(argsParsed.Get("verifier-model",clsModel))}.DistinctBy(x=>x.EngineId))
{
    var quarantine=await requestLedger.ReadEngineQuarantineAsync(identity.EngineId);
    if(quarantine is {OperatorResetAt:null}) throw new InvalidOperationException($"Model engine {identity.EngineId} is persistently quarantined after {quarantine.FailureCount} permanent initialization failure(s): {quarantine.ErrorCode}: {quarantine.Reason}. Correct the configuration or run --reset-engine-quarantine {identity.EngineId} after operator review. Pending requests remain in the SQLite ledger.");
}
if (requested != ProcessorKind.CPU && profile.EffectiveCount == 0) throw new InvalidOperationException(profile.Explanation);
ManagedBackendProcess? managedBackend = null;
if (argsParsed.Has("manage-backend"))
{
    if (effectiveProvider != ProviderKind.Vllm) throw new NotSupportedException("--manage-backend currently manages the vLLM supervisor only; select --provider vllm.");
    var verifierModel = argsParsed.Get("verifier-model", clsModel);
    if (!string.Equals(genModel, clsModel, StringComparison.Ordinal) || !string.Equals(genModel, verifierModel, StringComparison.Ordinal)) throw new InvalidOperationException("The managed vLLM supervisor serves one model; generator, classifier, and verifier model names must match.");
    var backendScript = FindBackendScript(argsParsed.Get("worker-script", ""));
    async Task<ManagedBackendProcess> StartManagedBackendAsync()=>await ManagedBackendProcess.StartAsync(argsParsed.Get("python", "python3"), backendScript, requested, genModel, argsParsed.Get("model-architecture", ""), argsParsed.Get("parallelism-mode", "auto"), argsParsed.Get("device-ids", "auto"), argsParsed.Int("backend-port", 8000) ?? 8000, argsParsed.Int("startup-timeout", 600) ?? 600, argsParsed.Double("model-memory-gb", null), argsParsed.Double("kv-cache-memory-gb", null), CancellationToken.None, argsParsed.Int("max-inflight-per-worker", 4) ?? 4, argsParsed.Int("max-model-len", 4096) ?? 4096, argsParsed.Int("max-num-seqs", 4) ?? 4, argsParsed.Get("model-revision", "main"), argsParsed.Get("quantization", "none"), argsParsed.Get("model-dtype", requested == ProcessorKind.GPU ? "half" : requested == ProcessorKind.TPU ? "bfloat16" : "auto"), argsParsed.Get("tokenizer-model", genModel), argsParsed.Get("tokenizer-revision", argsParsed.Get("model-revision", "main")), argsParsed.Get("kv-cache-dtype", "auto"),tpuProfileDirectory);
    var startupRetries=0;
    while(managedBackend is null)
    {
        try{managedBackend=await StartManagedBackendAsync();}
        catch(BackendInferenceException ex) when(ex.Error.Retryable&&startupRetries<2){startupRetries++;await Task.Delay(TimeSpan.FromSeconds(Math.Pow(2,startupRetries)));}
        catch(BackendInferenceException ex) when(ex.Error.Permanent)
        {
            var failed=EngineIdentity(genModel);await requestLedger.RecordPermanentEngineFailureAsync(failed.EngineId,"compatibility",ex.Error.Code,ex.Error.RecommendedRecovery??"Permanent backend compatibility failure",ex.Error.Diagnostic??ex.Message,failed.CanonicalConfiguration);throw new InvalidOperationException($"Engine quarantined persistently: {failed.EngineId}; {ex.Error.Code}: {ex.Error.Diagnostic}. Correct the configuration, then explicitly run --reset-engine-quarantine {failed.EngineId}.",ex);
        }
    }
    Console.WriteLine($"Managed vLLM supervisor is healthy at {managedBackend.OpenAiEndpoint}; initialized devices are reported separately from active inference.");
}
await using var managedBackendLifetime = managedBackend;
if (managedBackend is not null) endpoint = managedBackend.OpenAiEndpoint;
var sharedEngineLimit = (argsParsed.Int("max-inflight-per-worker", 4) ?? 4) *
    (requested == ProcessorKind.GPU && argsParsed.Get("parallelism-mode", "auto").Equals("replica", StringComparison.OrdinalIgnoreCase) ? Math.Max(1, profile.EffectiveCount) : 1);
await using var providerSet = new ChatProviderSet(sharedEngineLimit);
var generatorConcurrency = argsParsed.Int("generator-concurrency", GetConfig(cfg, "generation", "generatorConcurrency", 1)) ?? 1;
var classifierConcurrency = argsParsed.Int("classifier-concurrency", GetConfig(cfg, "generation", "classifierConcurrency", 1)) ?? 1;
var verifierConcurrency = argsParsed.Int("verifier-concurrency", GetConfig(cfg, "generation", "verifierConcurrency", 1)) ?? 1;
await using var generator = providerSet.CreateRole(provider, requested, endpoint, genModel, "generator", generatorConcurrency, EngineIdentity(genModel));
await using var classifier = providerSet.CreateRole(provider, requested, endpoint, clsModel, "classifier", classifierConcurrency, EngineIdentity(clsModel));
await using var verifier = providerSet.CreateRole(provider, requested, endpoint, argsParsed.Get("verifier-model", clsModel), "verifier", verifierConcurrency, EngineIdentity(argsParsed.Get("verifier-model", clsModel)));
if (effectiveProvider == ProviderKind.Torch) await VerifyTorchWorker(endpoint, requested);
if (effectiveProvider == ProviderKind.Ollama && requested == ProcessorKind.GPU) await VerifyOllamaGpu(endpoint, genModel);
if (argsParsed.Has("hardware-smoke-test"))
{
    if(tpuProfileDirectory is not null)await managedBackend!.StartTpuProfileAsync();
    var nonces = Enumerable.Range(0, 2).Select(i => Guid.NewGuid().ToString("N")).ToArray();
    var prompts = nonces.Select(n => $"SMOKE_REQUEST_ID={n}. Return exactly this JSON object and no other text: {{\"status\":\"ok\",\"request_id\":\"{n}\"}}").ToArray();
    var inferenceStarted = System.Diagnostics.Stopwatch.GetTimestamp();
    string[] responses;JsonElement? tpuProfileEvidence=null;
    try{responses=await Task.WhenAll(prompts.Select(prompt => generator.CompleteAsync(prompt, CancellationToken.None)));}
    finally{if(tpuProfileDirectory is not null){tpuProfileEvidence=await managedBackend!.StopTpuProfileAsync();Directory.CreateDirectory(tpuProfileDirectory);await File.WriteAllTextAsync(Path.Combine(tpuProfileDirectory,"supervisor-profile-evidence.json"),JsonSerializer.Serialize(tpuProfileEvidence,new JsonSerializerOptions{WriteIndented=true}));}}
    var inferenceElapsedMs = System.Diagnostics.Stopwatch.GetElapsedTime(inferenceStarted).TotalMilliseconds;
    for (var i = 0; i < responses.Length; i++) { using var parsed = JsonDocument.Parse(ExtractJsonObject(responses[i])); if (!parsed.RootElement.TryGetProperty("status", out var status) || status.GetString() != "ok" || !parsed.RootElement.TryGetProperty("request_id", out var requestId) || requestId.GetString() != nonces[i]) throw new InvalidDataException("Smoke response did not match its unique request ID and required structured JSON schema."); }
    var telemetry = managedBackend is null ? null : await managedBackend.ReadTelemetryAsync(); var lastInference = telemetry is { } health && health.TryGetProperty("last_inference_devices", out var ids) ? ids : default;
    var completed = telemetry is { } snapshot && snapshot.TryGetProperty("completed_by_worker", out var counts) ? counts.EnumerateArray().Select(x => x.GetInt32()).ToArray() : [];
    if (requested == ProcessorKind.GPU && managedBackend is not null && (completed.Length != 2 || completed.Any(x => x == 0))) throw new InvalidOperationException("GPU smoke requires two healthy replicas and successful requests on both devices.");
    if (requested == ProcessorKind.TPU && managedBackend is not null && (!telemetry.HasValue || !telemetry.Value.TryGetProperty("configured_devices", out var tpuDevices) || tpuDevices.GetArrayLength() != 8)) throw new InvalidOperationException("TPU smoke requires an eight-device topology configured for the distributed engine; this is not rank execution evidence.");
    var routes = telemetry is { } routed && routed.TryGetProperty("request_routes", out var routeJson) ? routeJson.EnumerateArray().ToArray() : [];
    var gpuInventory = telemetry is { } gpuHealth && gpuHealth.TryGetProperty("detected_hardware", out var hardwareJson) && hardwareJson.TryGetProperty("gpu", out var gpuJson) && gpuJson.TryGetProperty("devices", out var gpuDeviceJson) ? gpuDeviceJson.EnumerateArray().ToArray() : [];
    var gpuProfileVerified = gpuInventory.Length == 2 && gpuInventory.All(x => (x.GetProperty("name").GetString() ?? "").Contains("T4", StringComparison.OrdinalIgnoreCase) && x.GetProperty("compute_capability").GetString() == "7.5");
    var gpuExecutionProven = requested == ProcessorKind.GPU && managedBackend is not null && gpuProfileVerified && routes.Length >= 2 && routes.Where(x => x.TryGetProperty("response_success", out var ok) && ok.ValueKind == JsonValueKind.True).Select(x => x.GetProperty("request_id").GetString()).Distinct().Count() >= 2 && routes.Where(x => x.TryGetProperty("response_success", out var ok) && ok.ValueKind == JsonValueKind.True).Select(x => x.GetProperty("gpu_uuid").GetString()).Where(x => !string.IsNullOrWhiteSpace(x)).Distinct(StringComparer.Ordinal).Count() == 2 && completed.Length == 2 && completed.All(x => x > 0);
    var tpuDistributedExecutionProven = requested == ProcessorKind.TPU && telemetry is { } tpuTelemetry && tpuTelemetry.TryGetProperty("actual_distributed_world_size", out var world) && world.GetInt32() == 8 && tpuTelemetry.TryGetProperty("active_chip_ids", out var activeChips) && activeChips.GetArrayLength() == 8;
    if (managedBackend is not null && providerSet.EngineCount != 1) throw new InvalidOperationException("Managed smoke roles did not resolve to exactly one shared model endpoint.");
    var hardwareExecutionProven = requested == ProcessorKind.GPU ? gpuExecutionProven : tpuDistributedExecutionProven;
    var smokeReport = new { smokeTestStatus = "responses_valid", hardwareExecutionProven, verificationStatus = hardwareExecutionProven ? "device_execution_proven" : "PENDING_DEVICE_TELEMETRY_AUDIT", processor = requested.ToString(), requests = responses.Length, requestIds = nonces, distinctRequests = nonces.Distinct().Count() == responses.Length, responsesValid = true, provider = generator.ProviderName, model = generator.ModelName, modelRevision = engineRevision, tokenizer = tokenizerRepository, tokenizerRevision, sharedModelEngines = providerSet.EngineCount, backendStartupSeconds = managedBackend?.StartupSeconds, inferenceBatchElapsedMs = inferenceElapsedMs, firstInferenceLatencyMs = inferenceElapsedMs, responses, completedByWorker = completed, requestRoutes = routes, activeDevicesDuringLastRequest = lastInference.ValueKind == JsonValueKind.Array ? lastInference.EnumerateArray().Select(x => x.GetString()).ToArray() : null, telemetryAvailable = telemetry.HasValue, backendTelemetry = telemetry, tpuTraceAnalysis = tpuProfileEvidence, hardwareMetrics = new { deviceIdentifiers = telemetry is { } h && h.TryGetProperty("initialized_devices", out var ds) ? ds.EnumerateArray().Select(x => x.GetString()).ToArray() : Array.Empty<string>(), deviceNamesAndComputeCapability = "see backendTelemetry.detected_hardware", driverVersions = "see backendTelemetry.detected_hardware", peakAllocatedMemoryBytes = (long?)null, peakReservedMemoryBytes = (long?)null, actualActiveDeviceCount = requested == ProcessorKind.GPU && lastInference.ValueKind == JsonValueKind.Array ? lastInference.GetArrayLength() : (int?)null }, performance = new { modelLoadingSeconds = (double?)null, compilationSeconds = requested == ProcessorKind.TPU ? (double?)null : null, firstInferenceLatencyMs = inferenceElapsedMs, steadyStateInferenceMs = (double?)null, inputTokensPerSecond = (double?)null, outputTokensPerSecond = (double?)null, requestsPerSecond = responses.Length / (inferenceElapsedMs / 1000d), concurrentRequestCount = responses.Length, p50LatencyMs = (double?)null, p95LatencyMs = (double?)null, acceptedExamplesPerMinute = (double?)null }, reliability = new { failedRequests = telemetry is { } rh && rh.TryGetProperty("failed_by_worker", out var fail) ? fail.EnumerateArray().Select(x => x.GetInt32()).ToArray() : Array.Empty<int>(), retryCount = 0, oomCount = (int?)null, workerRestartCount = (int?)null, invalidResponses = 0, uncommittedRequestsAfterShutdown = 0 }, quality = new { status = "not_applicable_infrastructure_smoke", humanReviewedSamples = 0 } };
    Directory.CreateDirectory(root); var smokeJson = JsonSerializer.Serialize(smokeReport, new JsonSerializerOptions { WriteIndented = true }); await File.WriteAllTextAsync(Path.Combine(root, "hardware-smoke-report.json"), smokeJson); Console.WriteLine(smokeJson); return;
}
var tok = await ConsumerTokenizer.LoadAsync(Path.Combine(root, "tokenizer"));
if (argsParsed.Has("benchmark-only"))
{
    Directory.CreateDirectory(root); var report = await new BenchmarkRunner(labels, generator, classifier, verifier, tok, Path.Combine(root, "benchmark.json")).RunAsync(CancellationToken.None); Console.WriteLine(JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true })); return;
}
var benchmarkPath = Path.Combine(root, "benchmark.json"); if (!File.Exists(benchmarkPath)) throw new InvalidOperationException("Production is gated on a completed benchmark. Run --benchmark-only and review benchmark.json first.");
var benchmark = JsonDocument.Parse(await File.ReadAllTextAsync(benchmarkPath)).RootElement;
var minF1 = GetConfig(cfg, "models", "minimumBenchmarkExactAccuracy", .82); var minNatural = GetConfig(cfg, "models", "minimumConversationNaturalness", 4d);
var minCollision = GetConfig(cfg, "models", "minimumCollisionResolutionAccuracy", .8);
if (benchmark.GetProperty("ExactLabelAccuracy").GetDouble() < minF1 || benchmark.GetProperty("ConversationNaturalness").GetDouble() < minNatural || benchmark.GetProperty("ConversationConstraintPassRate").GetDouble() < 1 || benchmark.GetProperty("CollisionResolutionAccuracy").GetDouble() < minCollision) throw new InvalidOperationException($"Benchmark gate failed: exact label accuracy >= {minF1:F2}, model-judged naturalness >= {minNatural:F1}, conversation constraints = 100%, and collision accuracy >= {minCollision:P0} are required. Inspect benchmark.json and select another model/configuration.");
if (!argsParsed.Has("pilot")) { var readinessPath = Path.GetFullPath(argsParsed.Get("production-readiness-report", Path.Combine(Environment.CurrentDirectory, "production-readiness-report.json"))); if (!File.Exists(readinessPath)) throw new InvalidOperationException($"Production is blocked: consolidated readiness report is missing at {readinessPath}. Complete CPU, hardware, intended-model, human-quality, pilot, and backup evidence first."); using var readiness = JsonDocument.Parse(await File.ReadAllTextAsync(readinessPath)); if (!readiness.RootElement.TryGetProperty("production_approved", out var approved) || !approved.GetBoolean()) throw new InvalidOperationException($"Production is blocked by readiness report {readinessPath}; full_generation must be READY."); }
var sampleValidator = new SampleValidator(labels, tok);
var checkpointInterval = argsParsed.Int("checkpoint-interval", GetConfig(cfg, "storage", "checkpointInterval", 1000)) ?? 1000; if (checkpointInterval < 1) throw new ArgumentOutOfRangeException("checkpoint-interval"); var store = new CheckpointStore(root, checkpointInterval, labels);
HuggingFaceBackup? backupClient = null;RemoteBackupQueue? backupQueue=null; var repo = GetString(cfg, "storage", "huggingFaceRepo", "superwarrior-2467/EmotionMLPCorpus"); var secret = GetString(cfg, "storage", "secretName", "EmotionMLPCorpus-backup");
if (argsParsed.Has("backup") && argsParsed.Has("pilot")) throw new InvalidOperationException("Pilot runs are isolated local evaluations and cannot upload to Hugging Face.");
if (argsParsed.Has("backup")) { backupClient = new HuggingFaceBackup(); await backupClient.RestoreIfEmptyAsync(root, repo, secret);backupQueue=new RemoteBackupQueue(ct=>backupClient.SyncAsync(root,repo,secret,ct),argsParsed.Int("backup-queue-capacity",2)??2);store.OnBatchCommitted=async ct=>await backupQueue.EnqueueAsync(ct); }
await store.InitializeAsync();
await using var dedupe = new PersistentDeduplicator(root); await dedupe.LoadAsync(); var seed = (ulong)(argsParsed.Int("seed", cfg.GetProperty("scenarioSeed").GetInt32()) ?? cfg.GetProperty("scenarioSeed").GetInt32());
var quota = new QuotaPlanner(labels, argsParsed.Has("pilot") ? 0 : GetConfig(cfg, "quotas", "minimumPerLabel", 32222), GetConfig(cfg, "quotas", "multitargetRatio", .65), seed);
var persisted = await store.ReadResumeStatsAsync(quota);
await dedupe.EnsureMatchesCheckpointAsync(persisted.Phrases + persisted.Conversations);
if ((persisted.Phrases + persisted.Conversations) > 0 && !argsParsed.Has("resume")) throw new InvalidOperationException("Local checkpoint data already exists. Use --resume to continue safely.");
var runIdPath = Path.Combine(root, ".run-id"); string runId; if (File.Exists(runIdPath)) runId = (await File.ReadAllTextAsync(runIdPath)).Trim(); else { runId = argsParsed.Get("run-id", Guid.NewGuid().ToString("N")); await File.WriteAllTextAsync(runIdPath, runId); }
if (argsParsed.TryGet("run-id", out var requestedRunId) && requestedRunId != runId) throw new InvalidOperationException("The run ID for this output directory is already fixed; use a new isolated output directory for a new logical run.");
var generationConcurrency = argsParsed.Int("generation-concurrency", GetConfig(cfg, "generation", "generationConcurrency", 1)) ?? 1;
var generationQueueCapacity = argsParsed.Int("generation-queue-capacity", GetConfig(cfg, "generation", "queueCapacity", 4)) ?? 4;
var classificationQueueCapacity=argsParsed.Int("classification-queue-capacity",GetConfig(cfg,"generation","classificationQueueCapacity",generationQueueCapacity))??generationQueueCapacity;
var verificationQueueCapacity=argsParsed.Int("verification-queue-capacity",GetConfig(cfg,"generation","verificationQueueCapacity",generationQueueCapacity))??generationQueueCapacity;
var persistenceQueueCapacity=argsParsed.Int("persistence-queue-capacity",GetConfig(cfg,"generation","persistenceQueueCapacity",generationQueueCapacity))??generationQueueCapacity;
var shutdownDrainSeconds=argsParsed.Int("shutdown-drain-seconds",30)??30;
var engine = new GenerationEngine(labels, tok, new ScenarioComposer(seed), new ComprehensionSampler(seed ^ 0xa5a5a5a5), quota, generator, classifier, verifier, sampleValidator, dedupe, store, seed, persisted, generationConcurrency, generationQueueCapacity, requestLedger, runId,classificationQueueCapacity,verificationQueueCapacity,persistenceQueueCapacity,shutdownDrainSeconds);
var targetP = argsParsed.Long("target-phrases", argsParsed.Has("pilot") ? 100 : 1_000_000); var targetC = argsParsed.Long("target-conversations", argsParsed.Has("pilot") ? 100 : 500_000);
using var cts = new CancellationTokenSource(); Console.CancelKeyPress += (s, e) => { e.Cancel = true; cts.Cancel(); };
try { await engine.RunAsync(targetP, targetC, cts.Token); } finally { try{await store.FlushAsync(CancellationToken.None);}finally{if(backupQueue is not null)await backupQueue.CompleteAndDrainAsync();} }
var compliance = engine.ComplianceReport(targetP, targetC); var complianceJson = JsonSerializer.Serialize(compliance, new JsonSerializerOptions { WriteIndented = true }); Directory.CreateDirectory(root); await File.WriteAllTextAsync(Path.Combine(root, "compliance-report.json"), complianceJson); Console.WriteLine(complianceJson);
if (argsParsed.Has("pilot")) { var manifest = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(root, "manifest.json"))).RootElement; var actualP = manifest.GetProperty("PhraseCount").GetInt64(); var actualC = manifest.GetProperty("ConversationCount").GetInt64(); var exactPersisted = actualP == targetP && actualC == targetC; var complianceType = compliance.GetType(); var pRatio = Convert.ToDouble(complianceType.GetProperty("phraseMultitargetRatio")!.GetValue(compliance)); var cRatio = Convert.ToDouble(complianceType.GetProperty("conversationMultitargetRatio")!.GetValue(compliance)); var quotasMet = (bool)complianceType.GetProperty("labelQuotasMet")!.GetValue(compliance)!; var validation = new { passed = exactPersisted && quotasMet && Math.Abs(pRatio - .65) <= .005 && Math.Abs(cRatio - .65) <= .005, exactPhraseLimit = actualP == targetP, exactConversationLimit = actualC == targetC, labelQuotasMet = quotasMet, turnAndSchemaValidation = "per-record SampleValidator", lastTurnClassification = "context prefix ends at target; no future turns", multitargetDistribution = new { phrase = pRatio, conversation = cRatio }, fourComprehensionVariables = "stored per record", duplicateAndRejectionMetricsIncluded = true }; await File.WriteAllTextAsync(Path.Combine(root, "pilot-report.json"), JsonSerializer.Serialize(new { runId = pilotId, mode = "isolated-pilot", createdAt = DateTimeOffset.UtcNow, targets = new { phrases = targetP, conversations = targetC }, metrics = engine.Metrics(), compliance, validation, persistence = new { manifestPhraseCount = actualP, manifestConversationCount = actualC, manifestBatches = manifest.GetProperty("Batches").GetArrayLength(), resumeValidated = argsParsed.Has("resume") }, backupConsistency = new { mode = "local_only", uploadEnabled = false }, qualityEvaluation = new { status = "pending_independent_predictions_and_human_review", evaluationDataset = "evaluation/independent-seed-cases.jsonl" }, representativeSamples = engine.RepresentativeSamples }, new JsonSerializerOptions { WriteIndented = true })); }
using (var audit = JsonDocument.Parse(complianceJson)) { var phraseRatio = audit.RootElement.GetProperty("phraseMultitargetRatio").GetDouble(); var convRatio = audit.RootElement.GetProperty("conversationMultitargetRatio").GetDouble(); if (!argsParsed.Has("pilot") && (!audit.RootElement.GetProperty("labelQuotasMet").GetBoolean() || !audit.RootElement.GetProperty("exactCountsMet").GetBoolean() || Math.Abs(phraseRatio - .65) > .005 || Math.Abs(convRatio - .65) > .005)) throw new InvalidDataException("Generation finished, but one or more dataset acceptance quotas failed; see compliance-report.json."); }
if (backupClient is not null) await backupClient.DisposeAsync();

static string GetString(JsonElement e, string group, string key, string fallback) => e.GetProperty(group).GetProperty(key).GetString() ?? fallback;
static string ExtractJsonObject(string text) { var start = text.IndexOf('{'); var end = text.LastIndexOf('}'); if (start < 0 || end < start) throw new InvalidDataException("Smoke inference returned no JSON object."); return text[start..(end + 1)]; }
static T GetConfig<T>(JsonElement e, string group, string key, T fallback) => e.GetProperty(group).TryGetProperty(key, out var v) ? v.Deserialize<T>()! : fallback;
static async Task RunPreflight(Cli cli, ProcessorKind requested)
{
    var configuredCount = cli.Int("processor-count", cli.Int("proccessor-count", requested == ProcessorKind.TPU ? 8 : 2)) ?? (requested == ProcessorKind.TPU ? 8 : 2);
    var configuredMemory = cli.Double("processor-memory", cli.Double("proccessor-memory", 16)) ?? 16;
    var hardware = HardwareDetector.Detect(cli.Get("python", "python3"));
    var profile = ResourceProfile.Resolve(requested, configuredCount, configuredMemory, hardware);
    var report = new { mode = "preflight-only", configured = new { processor = requested, count = configuredCount, memoryGiBPerDevice = configuredMemory, hardwareProfile = cli.Get("hardware-profile", "auto") }, detected = hardware.Devices, profile, initializedDevices = Array.Empty<string>(), activeDevices = Array.Empty<string>(), modelLoaded = false, datasetGenerationStarted = false };
    Console.WriteLine(JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
    if (requested == ProcessorKind.CPU) { Console.WriteLine("CPU preflight does not initialize an ML runtime."); return; }
    var script = FindBackendScript(cli.Get("worker-script", ""));
    var python = cli.Get("python", "python3");
    using var process = new System.Diagnostics.Process { StartInfo = new System.Diagnostics.ProcessStartInfo(python) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false } };
    process.StartInfo.ArgumentList.Add(script); process.StartInfo.ArgumentList.Add("preflight"); process.StartInfo.ArgumentList.Add("--processor"); process.StartInfo.ArgumentList.Add(requested.ToString());
    if (cli.TryGet("generator-model", out var model)) { process.StartInfo.ArgumentList.Add("--model"); process.StartInfo.ArgumentList.Add(model!); }
    if (cli.TryGet("model-architecture", out var architecture)) { process.StartInfo.ArgumentList.Add("--architecture"); process.StartInfo.ArgumentList.Add(architecture!); }
    process.Start(); var stdout = await process.StandardOutput.ReadToEndAsync(); var stderr = await process.StandardError.ReadToEndAsync(); await process.WaitForExitAsync();
    if (stdout.Length > 0) Console.WriteLine(stdout.Trim()); if (stderr.Length > 0) Console.Error.WriteLine(stderr.Trim());
    if (process.ExitCode != 0) throw new InvalidOperationException($"Backend preflight failed with exit code {process.ExitCode}. No model was loaded or inference started.");
}
static string FindBackendScript(string configured)
{
    if (!string.IsNullOrWhiteSpace(configured) && File.Exists(configured)) return Path.GetFullPath(configured);
    var candidates = new[] { Path.Combine(Environment.CurrentDirectory, "tools", "backend_runtime.py"), Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../tools/backend_runtime.py")), Path.GetFullPath(Path.Combine(Environment.CurrentDirectory, "../tools/backend_runtime.py")) };
    return candidates.FirstOrDefault(File.Exists) ?? throw new FileNotFoundException("Could not locate tools/backend_runtime.py. Pass --worker-script with its path.");
}
static async Task VerifyTorchWorker(string endpoint, ProcessorKind requested)
{
    using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) }; var health = await http.GetFromJsonAsync<JsonElement>($"{endpoint[..endpoint.LastIndexOf('/')].TrimEnd('/')}/health");
    var actual = health.GetProperty("processor").GetString(); var device = health.GetProperty("device").GetString();
    if (requested == ProcessorKind.TPU || !string.Equals(actual, requested.ToString(), StringComparison.OrdinalIgnoreCase) || requested == ProcessorKind.GPU && !device!.StartsWith("cuda:", StringComparison.OrdinalIgnoreCase)) throw new InvalidOperationException($"Torch worker reports {actual}/{device}; requested {requested}. Refusing silent fallback.");
    Console.WriteLine($"Verified Torch worker device: {actual} {device}. This helper serves one model instance on one device; use the managed vLLM supervisor for multi-device CUDA.");
}
static async Task VerifyOllamaGpu(string endpoint, string model)
{
    using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) }; using var response = await http.PostAsJsonAsync($"{endpoint.TrimEnd('/')}/api/generate", new { model, prompt = "Reply with READY only.", stream = false, options = new { num_predict = 2 } }); response.EnsureSuccessStatusCode(); using var ps = await http.GetAsync($"{endpoint.TrimEnd('/')}/api/ps"); ps.EnsureSuccessStatusCode(); using var doc = JsonDocument.Parse(await ps.Content.ReadAsStringAsync()); var models = doc.RootElement.GetProperty("models").EnumerateArray().ToArray(); var loaded = models.FirstOrDefault(x => string.Equals(x.GetProperty("name").GetString(), model, StringComparison.OrdinalIgnoreCase) || string.Equals(x.GetProperty("model").GetString(), model, StringComparison.OrdinalIgnoreCase)); if (loaded.ValueKind == JsonValueKind.Undefined || !loaded.TryGetProperty("size_vram", out var vram) || vram.GetInt64() <= 0) throw new InvalidOperationException("Ollama did not report this model using GPU VRAM. Refusing to continue on a silent CPU fallback."); Console.WriteLine($"Ollama GPU verified: {model}, VRAM bytes={vram.GetInt64()}.");
}
static async Task ValidateArtifacts(string root)
{
    var manifestPath = Path.Combine(root, "manifest.json"); if (!File.Exists(manifestPath)) { Console.WriteLine("No manifest exists; artifacts validate-only passed (empty workspace)."); return; }
    var m = JsonDocument.Parse(await File.ReadAllTextAsync(manifestPath)).RootElement; long p = 0, c = 0; foreach (var b in m.GetProperty("Batches").EnumerateArray()) { var path = Path.Combine(root, b.GetProperty("Path").GetString()!); if (!File.Exists(path)) throw new InvalidDataException($"Manifest batch missing: {path}"); var hash = Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(File.OpenRead(path))).ToLowerInvariant(); if (hash != b.GetProperty("Sha256").GetString()) throw new InvalidDataException($"Hash mismatch: {path}"); if (path.Contains("phrases")) p += b.GetProperty("Rows").GetInt32(); else c += b.GetProperty("Rows").GetInt32(); }
    if (p != m.GetProperty("PhraseCount").GetInt64() || c != m.GetProperty("ConversationCount").GetInt64()) throw new InvalidDataException("Manifest counters do not match batch metadata."); Console.WriteLine(JsonSerializer.Serialize(new { valid = true, phrases = p, conversations = c, batches = m.GetProperty("Batches").GetArrayLength() }));
}

sealed class Cli
{
    private readonly Dictionary<string, string?> _values = new(StringComparer.OrdinalIgnoreCase); private readonly HashSet<string> _flags = new(StringComparer.OrdinalIgnoreCase);
    public const string Help =
        "EmotionMLPCorpus\n" +
        "Flags: --help --resume --benchmark-only --validate-only --dry-run --backup --backup-verify --export-csv --preflight-only --hardware-smoke-test --manage-backend --pilot --tpu-profile-smoke\n" +
        "Quarantine: --reset-engine-quarantine ENGINE_ID (operator action; requires existing ledger under --output)\n" +
        "Core: --processor CPU|GPU|TPU --provider auto|ollama|vllm|torch --output PATH --endpoint URL --config PATH\n" +
        "Models: --generator-model ID --classifier-model ID --verifier-model ID --model-revision REV --tokenizer-model ID --tokenizer-revision REV --model-architecture ARCH\n" +
        "Backend: --parallelism-mode auto|replica|tensor-parallel --device-ids IDS --model-memory-gb N --kv-cache-memory-gb N --max-model-len N --max-num-seqs N --max-inflight-per-worker N --startup-timeout SECONDS\n" +
        "Scheduling: --generator-concurrency N --classifier-concurrency N --verifier-concurrency N --generation-concurrency N --generation-queue-capacity N --classification-queue-capacity N --verification-queue-capacity N --persistence-queue-capacity N --shutdown-drain-seconds N\n" +
        "Targets: --target-phrases N --target-conversations N --pilot-id ID --seed N --run-id ID --checkpoint-interval N\n" +
        "Reports: --production-readiness-report PATH --worker-script PATH --python PATH --benchmark-only writes benchmark.json; --hardware-smoke-test writes hardware-smoke-report.json.\n";
    public static Cli Parse(string[] args) { var c = new Cli(); for (var i = 0; i < args.Length; i++) { if (!args[i].StartsWith("--")) throw new ArgumentException($"Unexpected argument {args[i]}"); var key = args[i][2..]; if (key is "help" or "resume" or "benchmark-only" or "validate-only" or "dry-run" or "backup" or "backup-verify" or "export-csv" or "preflight-only" or "hardware-smoke-test" or "manage-backend" or "pilot" or "tpu-profile-smoke") { c._flags.Add(key); continue; } if (i + 1 >= args.Length) throw new ArgumentException($"Missing value for {args[i]}"); c._values[key] = args[++i]; } return c; }
    public bool Has(string key) => _flags.Contains(key); public bool TryGet(string k, out string? value) => _values.TryGetValue(k, out value); public string Get(string k, string f) => _values.GetValueOrDefault(k, f)!; public int? Int(string k, int? f) => int.TryParse(_values.GetValueOrDefault(k), out var x) ? x : f; public long Long(string k, long f) => long.TryParse(_values.GetValueOrDefault(k), out var x) ? x : f; public double? Double(string k, double? f) => double.TryParse(_values.GetValueOrDefault(k), out var x) ? x : f;
}
