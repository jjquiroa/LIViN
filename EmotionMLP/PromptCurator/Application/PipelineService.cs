using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.Hardware;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;

namespace PromptCurator.Application;

public sealed class PipelineService(
    IOptions<DatasetOptions> datasetOptions,
    IOptions<PipelineOptions> pipelineOptions,
    IOptions<VllmOptions> vllmOptions,
    RuntimeSelection selection,
    RuntimeProfile profile,
    HuggingFaceHubClient hub,
    RemoteCheckpointStore checkpoints,
    CheckpointCoordinator publisher,
    PromptLoader promptLoader,
    PromptTranslationService translator,
    PromptCurationService curator,
    VllmServerManager serverManager,
    VllmPerformanceMonitor performanceMonitor,
    AdaptiveConcurrencyService concurrency,
    IHardwareRequirementValidator hardwareValidator,
    ILogger<PipelineService> logger)
{
    public async Task TranslateAsync(CancellationToken cancellationToken)
    {
        DateTimeOffset? deadline = GetDeadline();
        _ = await TranslateCoreAsync(deadline, cancellationToken);
    }

    public async Task CurateAsync(CancellationToken cancellationToken)
    {
        DateTimeOffset? deadline = GetDeadline();
        _ = await CurateCoreAsync(deadline, cancellationToken);
    }

    public async Task RunAllAsync(CancellationToken cancellationToken)
    {
        DateTimeOffset? deadline = GetDeadline();
        bool translationComplete = await TranslateCoreAsync(deadline, cancellationToken);
        if (!translationComplete)
        {
            logger.LogInformation("Translation paused at a durable checkpoint. Run 'run-all' or 'translate' again to continue.");
            return;
        }
        _ = await CurateCoreAsync(deadline, cancellationToken);
    }

    private async Task<bool> TranslateCoreAsync(DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        EnsureStageAllowed(PipelineStage.Translate);
        // Resolve the remote checkpoint first; do not download/load an 8B model for an already-finished run.
        return await TranslateWorkAsync(deadline, cancellationToken);
    }

    private async Task<bool> TranslateWorkAsync(DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        await using TemporaryWorkspace workspace = await TemporaryWorkspace.CreateAsync(
            datasetOptions.Value.TemporaryDirectory, cancellationToken);
        string systemPrompt = await promptLoader.LoadTranslationAsync(cancellationToken);
        HubFileInfo rawInfo = await hub.ResolveFileAsync(datasetOptions.Value.RepoId,
            datasetOptions.Value.FilePathInRepo, datasetOptions.Value.Revision, workspace, cancellationToken);
        (string runId, string fingerprint) = RunIdentity.ForTranslation(
            rawInfo, datasetOptions.Value, datasetOptions.Value.RepoId,
            vllmOptions.Value.Translation, systemPrompt, selection.Limit);
        string manifestPath = JoinRepoPath(datasetOptions.Value.CheckpointRoot, "translate", runId, "manifest.json");
        var template = new CheckpointManifest
        {
            Stage = "translate", RunId = runId, Fingerprint = fingerprint,
            Source = new SourceSnapshot("raw", datasetOptions.Value.RepoId,
                datasetOptions.Value.FilePathInRepo, rawInfo.RevisionSha, rawInfo.BlobId, rawInfo.SizeBytes),
            OutputRoot = datasetOptions.Value.TranslationOutputRoot.Trim('/'),
            Checkpoint = new StageCheckpoint(0, 0, 0, 1),
            CreatedUtc = DateTimeOffset.UtcNow, UpdatedUtc = DateTimeOffset.UtcNow
        };

        StageManifestSnapshot snapshot = await checkpoints.LoadAsync(manifestPath, workspace, cancellationToken);
        ValidateExistingManifest(snapshot.Manifest, template);
        CheckpointManifest state = snapshot.Manifest ?? template;
        logger.LogInformation("Translation run {RunId}. Persisted={Completed:N0}; next line={Line:N0}; offset={Offset:N0}; concurrency={Concurrency}.",
            runId, state.Checkpoint.CommittedRecords, state.Checkpoint.CommittedThroughSourceLine + 1,
            state.Checkpoint.NextSourceByteOffset, concurrency.Translation.Target);
        if (state.IsCompleted)
        {
            logger.LogInformation("Translation run is already complete.");
            return true;
        }
        if (IsDeadlineReached(deadline))
        {
            logger.LogInformation("Translation not started because the runtime budget is exhausted.");
            return false;
        }
        if (state.Checkpoint.CommittedRecords >= (selection.Limit ?? long.MaxValue) ||
            (rawInfo.SizeBytes > 0 && state.Checkpoint.NextSourceByteOffset >= rawInfo.SizeBytes))
        {
            await checkpoints.MarkCompletedAsync(snapshot, template, manifestPath, workspace, cancellationToken);
            logger.LogInformation("Translation was already at source end; completion marker repaired.");
            return true;
        }

        await hardwareValidator.ValidateForStageAsync(PipelineStage.Translate, cancellationToken);
        await using VllmServerLease server = await serverManager.EnsureStartedAsync(LlmPhase.Translation, cancellationToken);
        using var monitorCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task monitorTask = performanceMonitor.RunAsync(LlmPhase.Translation, monitorCts.Token);
        try
        {
            return await TranslateSourceAsync(snapshot, template, manifestPath, state, workspace, deadline, cancellationToken);
        }
        finally
        {
            await StopMonitorAsync(monitorCts, monitorTask);
        }
    }

    private async Task<bool> TranslateSourceAsync(StageManifestSnapshot snapshot, CheckpointManifest template,
        string manifestPath, CheckpointManifest initialState, TemporaryWorkspace workspace,
        DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        CheckpointManifest state = initialState;
        await using HubReadStream sourceStream = await hub.OpenReadStreamAsync(
            datasetOptions.Value.FilePathInRepo, state.Source.Revision,
            state.Checkpoint.NextSourceByteOffset, cancellationToken);
        var batch = new List<JsonlStreamRecord<RawPrompt>>(pipelineOptions.Value.CheckpointEveryRecords);
        bool stoppedForBudget = false;
        bool reachedLimit = false;
        DateTimeOffset nextCheckpointAt = DateTimeOffset.UtcNow.AddMinutes(pipelineOptions.Value.CheckpointIntervalMinutes);
        long newlyProcessed = 0;
        Stopwatch stopwatch = Stopwatch.StartNew();

        await foreach (JsonlStreamRecord<RawPrompt> record in JsonlStreamReader.ReadAsync<RawPrompt>(
            sourceStream.Content, state.Checkpoint.NextSourceByteOffset,
            state.Checkpoint.CommittedThroughSourceLine, state.Checkpoint.CommittedRecords, cancellationToken))
        {
            if (selection.Limit.HasValue && record.RecordNumber > selection.Limit.Value)
            {
                reachedLimit = true;
                break;
            }
            batch.Add(record);
            if (batch.Count < pipelineOptions.Value.CheckpointEveryRecords && DateTimeOffset.UtcNow < nextCheckpointAt)
                continue;

            snapshot = await TranslateBatchAsync(snapshot, template, manifestPath, batch, workspace, cancellationToken);
            newlyProcessed += batch.Count;
            batch.Clear();
            nextCheckpointAt = DateTimeOffset.UtcNow.AddMinutes(pipelineOptions.Value.CheckpointIntervalMinutes);
            state = snapshot.Manifest ?? template;
            LogProgress("translate", state.Checkpoint.CommittedRecords, newlyProcessed, stopwatch.Elapsed);
            if (selection.Limit.HasValue && state.Checkpoint.CommittedRecords >= selection.Limit.Value)
            {
                reachedLimit = true;
                break;
            }
            if (IsDeadlineReached(deadline))
            {
                stoppedForBudget = true;
                break;
            }
        }

        if (batch.Count > 0)
        {
            snapshot = await TranslateBatchAsync(snapshot, template, manifestPath, batch, workspace, cancellationToken);
            newlyProcessed += batch.Count;
            state = snapshot.Manifest ?? template;
            LogProgress("translate", state.Checkpoint.CommittedRecords, newlyProcessed, stopwatch.Elapsed);
        }

        bool complete = reachedLimit || !stoppedForBudget;
        if (complete)
        {
            snapshot = await checkpoints.MarkCompletedAsync(snapshot, template, manifestPath, workspace, cancellationToken);
            logger.LogInformation("Translation complete. Total={Total:N0}; this invocation={New:N0}; elapsed={Elapsed}.",
                snapshot.Manifest?.Checkpoint.CommittedRecords ?? 0, newlyProcessed, stopwatch.Elapsed);
            return true;
        }
        logger.LogInformation("Translation paused cleanly. Total={Total:N0}; this invocation={New:N0}; next line={NextLine:N0}; elapsed={Elapsed}.",
            state.Checkpoint.CommittedRecords, newlyProcessed, state.Checkpoint.CommittedThroughSourceLine + 1, stopwatch.Elapsed);
        return false;
    }

    private async Task<StageManifestSnapshot> TranslateBatchAsync(StageManifestSnapshot snapshot,
        CheckpointManifest template, string manifestPath, IReadOnlyList<JsonlStreamRecord<RawPrompt>> input,
        TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        var output = new CheckpointOutput<TranslatedPrompt>[input.Count];
        AdaptiveConcurrencyGate gate = concurrency.Translation;
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = gate.Maximum, CancellationToken = cancellationToken };
        await Parallel.ForEachAsync(Enumerable.Range(0, input.Count), parallel, async (index, token) =>
        {
            using IDisposable lease = await gate.EnterAsync(token);
            JsonlStreamRecord<RawPrompt> record = input[index];
            string translated = await translator.TranslateAsync(record.Value.Prompt, token);
            TranslatedPrompt result = TranslatedPrompt.FromRaw(record.Value, record.PhysicalLineNumber, translated);
            output[index] = new CheckpointOutput<TranslatedPrompt>(result, record.PhysicalLineNumber, record.EndByteOffset);
        });
        return await publisher.PublishAsync(snapshot, template, manifestPath, output, workspace, cancellationToken);
    }

    private async Task<bool> CurateCoreAsync(DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        EnsureStageAllowed(PipelineStage.Curate);
        if (profile.CurationConcurrency <= 0)
            throw new InvalidOperationException("Curation requires positive CurationConcurrency.");
        // Load and inspect the translated checkpoint before loading the much larger curation model.
        return await CurateWorkAsync(deadline, cancellationToken);
    }

    private async Task<bool> CurateWorkAsync(DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        await using TemporaryWorkspace workspace = await TemporaryWorkspace.CreateAsync(
            datasetOptions.Value.TemporaryDirectory, cancellationToken);
        string translationPrompt = await promptLoader.LoadTranslationAsync(cancellationToken);
        HubFileInfo rawInfo = await hub.ResolveFileAsync(datasetOptions.Value.RepoId,
            datasetOptions.Value.FilePathInRepo, datasetOptions.Value.Revision, workspace, cancellationToken);
        (string translationRunId, string translationFingerprint) = RunIdentity.ForTranslation(
            rawInfo, datasetOptions.Value, datasetOptions.Value.RepoId,
            vllmOptions.Value.Translation, translationPrompt, selection.Limit);
        string translationManifestPath = JoinRepoPath(datasetOptions.Value.CheckpointRoot,
            "translate", translationRunId, "manifest.json");
        StageManifestSnapshot translationSnapshot = await checkpoints.LoadAsync(
            translationManifestPath, workspace, cancellationToken);
        if (translationSnapshot.Manifest is null)
            throw new InvalidOperationException("No translated checkpoint exists. Run 'translate' first.");
        CheckpointManifest translatedManifest = translationSnapshot.Manifest;
        if (!translatedManifest.Fingerprint.Equals(translationFingerprint, StringComparison.Ordinal))
            throw new InvalidDataException("Translated manifest fingerprint does not match current translation configuration.");

        string curationPrompt = await promptLoader.LoadCurationAsync(cancellationToken);
        (string curationRunId, string curationFingerprint) = RunIdentity.ForCuration(
            translationRunId, vllmOptions.Value.Curation, curationPrompt,
            pipelineOptions.Value.MaxOutputRepairAttempts, selection.Limit);
        string curationManifestPath = JoinRepoPath(datasetOptions.Value.CheckpointRoot,
            "curate", curationRunId, "manifest.json");
        var template = new CheckpointManifest
        {
            Stage = "curate", RunId = curationRunId, Fingerprint = curationFingerprint,
            Source = new SourceSnapshot("translated", datasetOptions.Value.RepoId,
                translationManifestPath, translationSnapshot.HeadSha, translationRunId, 0, translationRunId),
            OutputRoot = datasetOptions.Value.CurationOutputRoot.Trim('/'),
            Checkpoint = new StageCheckpoint(0, 0, 0, 1),
            CreatedUtc = DateTimeOffset.UtcNow, UpdatedUtc = DateTimeOffset.UtcNow
        };
        StageManifestSnapshot snapshot = await checkpoints.LoadAsync(curationManifestPath, workspace, cancellationToken);
        ValidateExistingManifest(snapshot.Manifest, template);
        CheckpointManifest current = snapshot.Manifest ?? template;
        logger.LogInformation("Curation run {RunId}. Persisted={Completed:N0}; next source line={Line:N0}; input={Input:N0}; concurrency={Concurrency}.",
            curationRunId, current.Checkpoint.CommittedRecords, current.Checkpoint.CommittedThroughSourceLine + 1,
            translatedManifest.Checkpoint.CommittedRecords, concurrency.Curation.Target);
        if (current.IsCompleted)
        {
            logger.LogInformation("Curation run is already complete.");
            return true;
        }
        if (IsDeadlineReached(deadline))
        {
            logger.LogInformation("Curation not started because runtime budget is exhausted.");
            return false;
        }

        bool hasPendingInput = translatedManifest.Shards.Any(x =>
            x.LastSourceLine > current.Checkpoint.CommittedThroughSourceLine);
        bool caughtUpBeforeStart = current.Checkpoint.CommittedThroughSourceLine >=
            translatedManifest.Checkpoint.CommittedThroughSourceLine;
        if (!hasPendingInput)
        {
            if (translatedManifest.IsCompleted && caughtUpBeforeStart)
            {
                snapshot = await checkpoints.MarkCompletedAsync(snapshot, template, curationManifestPath, workspace, cancellationToken);
                logger.LogInformation("Curation complete; no pending translated shards. Total={Total:N0}.",
                    snapshot.Manifest?.Checkpoint.CommittedRecords ?? 0);
                return true;
            }
            logger.LogInformation("Curation is caught up with the current translation checkpoint; no inference server is needed yet.");
            return false;
        }

        await hardwareValidator.ValidateForStageAsync(PipelineStage.Curate, cancellationToken);
        await using VllmServerLease server = await serverManager.EnsureStartedAsync(LlmPhase.Curation, cancellationToken);
        using var monitorCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task monitorTask = performanceMonitor.RunAsync(LlmPhase.Curation, monitorCts.Token);
        try
        {
            return await CurateRecordsAsync(snapshot, template, curationManifestPath,
                translatedManifest, translationSnapshot, workspace, deadline, cancellationToken);
        }
        finally
        {
            await StopMonitorAsync(monitorCts, monitorTask);
        }
    }

    private async Task<bool> CurateRecordsAsync(StageManifestSnapshot snapshot, CheckpointManifest template,
        string curationManifestPath, CheckpointManifest translatedManifest,
        StageManifestSnapshot translationSnapshot, TemporaryWorkspace workspace,
        DateTimeOffset? deadline, CancellationToken cancellationToken)
    {
        CheckpointManifest current = snapshot.Manifest ?? template;
        Stopwatch stopwatch = Stopwatch.StartNew();
        long newlyProcessed = 0;
        var batch = new List<TranslatedPrompt>(pipelineOptions.Value.CheckpointEveryRecords);
        bool stoppedForBudget = false;
        DateTimeOffset nextCheckpointAt = DateTimeOffset.UtcNow.AddMinutes(pipelineOptions.Value.CheckpointIntervalMinutes);

        foreach (CheckpointShard inputShard in translatedManifest.Shards.OrderBy(x => x.Number))
        {
            current = snapshot.Manifest ?? template;
            if (inputShard.LastSourceLine <= current.Checkpoint.CommittedThroughSourceLine) continue;
            await using HubReadStream inputStream = await hub.OpenReadStreamAsync(
                inputShard.Path, translationSnapshot.HeadSha, null, cancellationToken);
            await foreach (JsonlStreamRecord<TranslatedPrompt> record in JsonlStreamReader.ReadAsync<TranslatedPrompt>(
                inputStream.Content, 0, 0, 0, cancellationToken))
            {
                TranslatedPrompt source = record.Value;
                current = snapshot.Manifest ?? template;
                if (source.SourceLine <= current.Checkpoint.CommittedThroughSourceLine) continue;
                batch.Add(source);
                if (batch.Count < pipelineOptions.Value.CheckpointEveryRecords && DateTimeOffset.UtcNow < nextCheckpointAt)
                    continue;
                snapshot = await CurateBatchAsync(snapshot, template, curationManifestPath, batch, workspace, cancellationToken);
                newlyProcessed += batch.Count;
                batch.Clear();
                nextCheckpointAt = DateTimeOffset.UtcNow.AddMinutes(pipelineOptions.Value.CheckpointIntervalMinutes);
                current = snapshot.Manifest ?? template;
                LogProgress("curate", current.Checkpoint.CommittedRecords, newlyProcessed, stopwatch.Elapsed);
                if (IsDeadlineReached(deadline)) { stoppedForBudget = true; break; }
            }
            if (stoppedForBudget) break;
        }
        if (batch.Count > 0)
        {
            snapshot = await CurateBatchAsync(snapshot, template, curationManifestPath, batch, workspace, cancellationToken);
            newlyProcessed += batch.Count;
            current = snapshot.Manifest ?? template;
            LogProgress("curate", current.Checkpoint.CommittedRecords, newlyProcessed, stopwatch.Elapsed);
        }
        current = snapshot.Manifest ?? template;
        bool caughtUp = current.Checkpoint.CommittedThroughSourceLine >= translatedManifest.Checkpoint.CommittedThroughSourceLine;
        bool sourceComplete = translatedManifest.IsCompleted;
        if (!stoppedForBudget && sourceComplete && caughtUp)
        {
            snapshot = await checkpoints.MarkCompletedAsync(snapshot, template, curationManifestPath, workspace, cancellationToken);
            logger.LogInformation("Curation complete. Total={Total:N0}; this invocation={New:N0}; elapsed={Elapsed}.",
                snapshot.Manifest?.Checkpoint.CommittedRecords ?? 0, newlyProcessed, stopwatch.Elapsed);
            return true;
        }
        logger.LogInformation("Curation checkpoint persisted. Total={Total:N0}; new={New:N0}; input complete={InputComplete}; caught up={CaughtUp}; paused={Paused}.",
            current.Checkpoint.CommittedRecords, newlyProcessed, sourceComplete, caughtUp, stoppedForBudget);
        return false;
    }

    private async Task<StageManifestSnapshot> CurateBatchAsync(StageManifestSnapshot snapshot,
        CheckpointManifest template, string manifestPath, IReadOnlyList<TranslatedPrompt> input,
        TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        var output = new CheckpointOutput<CuratedPrompt>[input.Count];
        AdaptiveConcurrencyGate gate = concurrency.Curation;
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = gate.Maximum, CancellationToken = cancellationToken };
        await Parallel.ForEachAsync(Enumerable.Range(0, input.Count), parallel, async (index, token) =>
        {
            using IDisposable lease = await gate.EnterAsync(token);
            TranslatedPrompt source = input[index];
            CurationDecision decision = await curator.CurateAsync(source, token);
            CuratedPrompt result = CuratedPrompt.FromTranslated(source, decision);
            output[index] = new CheckpointOutput<CuratedPrompt>(result, source.SourceLine, 0);
        });
        return await publisher.PublishAsync(snapshot, template, manifestPath, output, workspace, cancellationToken);
    }

    private async Task StopMonitorAsync(CancellationTokenSource source, Task monitorTask)
    {
        source.Cancel();
        try { await monitorTask; }
        catch (OperationCanceledException) { }
        finally { source.Dispose(); }
    }

    private DateTimeOffset? GetDeadline()
    {
        int minutes = selection.MaxRuntimeMinutes ?? pipelineOptions.Value.MaxRuntimeMinutes;
        return minutes > 0 ? DateTimeOffset.UtcNow.AddMinutes(minutes) : null;
    }
    private static bool IsDeadlineReached(DateTimeOffset? deadline) => deadline.HasValue && DateTimeOffset.UtcNow >= deadline.Value;

    private void EnsureStageAllowed(PipelineStage stage)
    {
        bool allowed = stage == PipelineStage.Translate
            ? profile.AllowTranslation && profile.TranslationConcurrency > 0
            : profile.AllowCuration && profile.CurationConcurrency > 0;
        if (!allowed)
            throw new InvalidOperationException($"Hardware profile '{profile.Name}' does not permit stage '{stage}'.");
    }

    private static void ValidateExistingManifest(CheckpointManifest? existing, CheckpointManifest expected)
    {
        if (existing is null) return;
        if (!existing.RunId.Equals(expected.RunId, StringComparison.Ordinal) ||
            !existing.Fingerprint.Equals(expected.Fingerprint, StringComparison.Ordinal) ||
            !existing.Stage.Equals(expected.Stage, StringComparison.Ordinal))
            throw new InvalidDataException("Remote manifest does not match requested run identity; refusing incompatible checkpoint reuse.");
    }

    private static string JoinRepoPath(params string[] parts) =>
        string.Join("/", parts.Where(x => !string.IsNullOrWhiteSpace(x)).Select(x => x.Trim('/')));

    private void LogProgress(string stage, long total, long added, TimeSpan elapsed) =>
        logger.LogInformation("{Stage}: {Total:N0} records persisted ({Added:N0} this invocation; elapsed {Elapsed}).",
            stage, total, added, elapsed);
}
