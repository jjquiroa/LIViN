using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.Checkpoints;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.HuggingFace;

namespace PromptCurator.Application;

public sealed class PipelineService(
    DatasetDownloader downloader,
    PromptTranslationService translator,
    PromptCurationService curator,
    CheckpointStore checkpoints,
    UploadCoordinator uploadCoordinator,
    RuntimeProfile profile,
    RuntimeSelection selection,
    RunPaths paths,
    ILogger<PipelineService> logger)
{
    private static readonly JsonSerializerOptions OutputJsonOptions = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.Never
    };

    public Task DownloadAsync(CancellationToken cancellationToken) =>
        downloader.DownloadAsync(selection.Limit, cancellationToken);

    public async Task TranslateAsync(CancellationToken cancellationToken)
    {
        await checkpoints.InitializeAsync(cancellationToken);
        if (!File.Exists(paths.RawPath))
            throw new FileNotFoundException("Raw dataset is missing. Run 'download' first.", paths.RawPath);

        HashSet<long> completed = await checkpoints.GetCompletedLinesAsync("translate", cancellationToken);
        long resumed = completed.Count;
        long savedThisRun = 0;
        var stopwatch = Stopwatch.StartNew();

        logger.LogInformation(
            "Translation started. Hardware={Hardware}; concurrency={Concurrency}; existing checkpoints={Completed:N0}; limit={Limit}.",
            profile.Name, profile.TranslationConcurrency, resumed, selection.Limit?.ToString() ?? "none");

        var parallelOptions = new ParallelOptions
        {
            MaxDegreeOfParallelism = profile.TranslationConcurrency,
            CancellationToken = cancellationToken
        };

        await Parallel.ForEachAsync(
            JsonlReader.ReadAsync<RawPrompt>(paths.RawPath, selection.Limit, cancellationToken),
            parallelOptions,
            async (record, token) =>
            {
                long sourceLine = record.PhysicalLineNumber;
                if (completed.Contains(sourceLine))
                    return;

                string translated = await translator.TranslateAsync(record.Value.Prompt, token);
                TranslatedPrompt output = TranslatedPrompt.FromRaw(record.Value, sourceLine, translated);
                string json = JsonSerializer.Serialize(output, OutputJsonOptions);

                await checkpoints.SaveAsync(
                    new StageResult("translate", sourceLine, record.Value.Id, json), token);

                long total = Interlocked.Increment(ref savedThisRun);
                if (total % 1000 == 0)
                    logger.LogInformation("Translated {Count:N0} new records ({Elapsed}).", total, stopwatch.Elapsed);
            });

        await checkpoints.ExportStageAsync("translate", paths.TranslatedPath, cancellationToken);
        long totalCompleted = await checkpoints.CountStageAsync("translate", cancellationToken);
        logger.LogInformation(
            "Translation phase complete. Total checkpointed={Total:N0}; new this run={New:N0}; elapsed={Elapsed}.",
            totalCompleted, savedThisRun, stopwatch.Elapsed);
    }

    public async Task CurateAsync(CancellationToken cancellationToken)
    {
        EnsureCurationAllowed();

        await checkpoints.InitializeAsync(cancellationToken);
        if (!File.Exists(paths.TranslatedPath))
            throw new FileNotFoundException("Translated JSONL is missing. Run 'translate' first.", paths.TranslatedPath);

        HashSet<long> completed = await checkpoints.GetCompletedLinesAsync("curate", cancellationToken);
        long resumed = completed.Count;
        long savedThisRun = 0;
        var stopwatch = Stopwatch.StartNew();

        logger.LogInformation(
            "Curation started. Hardware={Hardware}; concurrency={Concurrency}; existing checkpoints={Completed:N0}; limit={Limit}.",
            profile.Name, profile.CurationConcurrency, resumed, selection.Limit?.ToString() ?? "none");

        var parallelOptions = new ParallelOptions
        {
            MaxDegreeOfParallelism = profile.CurationConcurrency,
            CancellationToken = cancellationToken
        };

        await Parallel.ForEachAsync(
            JsonlReader.ReadAsync<TranslatedPrompt>(paths.TranslatedPath, selection.Limit, cancellationToken),
            parallelOptions,
            async (record, token) =>
            {
                TranslatedPrompt source = record.Value;
                long sourceLine = source.SourceLine;
                if (completed.Contains(sourceLine))
                    return;

                CurationDecision decision = await curator.CurateAsync(source, token);
                CuratedPrompt output = CuratedPrompt.FromTranslated(source, decision);
                string json = JsonSerializer.Serialize(output, OutputJsonOptions);

                await checkpoints.SaveAsync(
                    new StageResult("curate", sourceLine, source.Id, json), token);

                long total = Interlocked.Increment(ref savedThisRun);
                if (total % 1000 == 0)
                    logger.LogInformation("Curated {Count:N0} new records ({Elapsed}).", total, stopwatch.Elapsed);

                // Commits happen while curation is still running. The coordinator only uploads
                // complete, source-ordered prefixes and checkpoints each successful shard.
                await uploadCoordinator.OnCuratedRecordAsync(token);
            });

        await checkpoints.ExportStageAsync("curate", paths.CuratedPath, cancellationToken);
        await uploadCoordinator.FlushAvailableAsync(forcePartialShard: true, cancellationToken);

        long totalCompleted = await checkpoints.CountStageAsync("curate", cancellationToken);
        logger.LogInformation(
            "Curation phase complete. Total checkpointed={Total:N0}; new this run={New:N0}; elapsed={Elapsed}.",
            totalCompleted, savedThisRun, stopwatch.Elapsed);
    }

    public async Task UploadAsync(CancellationToken cancellationToken)
    {
        await checkpoints.InitializeAsync(cancellationToken);
        long curated = await checkpoints.CountStageAsync("curate", cancellationToken);
        if (curated == 0)
            throw new InvalidOperationException("There are no curated records to upload. Run 'curate' first.");

        await uploadCoordinator.FlushAvailableAsync(forcePartialShard: true, cancellationToken);
        logger.LogInformation("Upload phase finished. Curated records in checkpoint: {Count:N0}.", curated);
    }

    public async Task RunAllAsync(CancellationToken cancellationToken)
    {
        EnsureCurationAllowed();
        await DownloadAsync(cancellationToken);
        await TranslateAsync(cancellationToken);
        await CurateAsync(cancellationToken);
        await UploadAsync(cancellationToken);
    }

    private void EnsureCurationAllowed()
    {
        if (!profile.AllowCuration || profile.CurationConcurrency <= 0)
        {
            throw new InvalidOperationException(
                $"The '{profile.Name}' hardware profile does not allow curation. Select --hardware gpu or --hardware tpu.");
        }
    }
}
