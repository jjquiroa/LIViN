using System.Security.Cryptography;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.Checkpoints;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Application;

/// <summary>
/// Publishes only the contiguous, fully-curated prefix. A slow earlier inference therefore
/// cannot cause later records to be committed out of order. Shard paths and numbers are
/// deterministic, making a retry safe even if Kaggle disconnects after the Hub commit but
/// before the local SQLite upload marker is written. Medium-sized immutable shards keep retry
/// bandwidth bounded and avoid repeatedly re-uploading one multi-GiB JSONL file.
/// </summary>
public sealed class UploadCoordinator(
    CheckpointStore checkpoints,
    HuggingFaceUploader uploader,
    IOptions<PipelineOptions> options,
    RuntimeSelection selection,
    RunPaths paths,
    ILogger<UploadCoordinator> logger)
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private long _curatedCount;
    private long _nextCountTrigger = Math.Max(1, options.Value.UploadEveryRecords);
    private long _nextTimeTriggerTicks = DateTime.UtcNow.AddMinutes(Math.Max(1, options.Value.UploadIntervalMinutes)).Ticks;

    public async Task OnCuratedRecordAsync(CancellationToken cancellationToken)
    {
        long count = Interlocked.Increment(ref _curatedCount);
        bool countDue = count >= Volatile.Read(ref _nextCountTrigger);
        bool timeDue = DateTime.UtcNow.Ticks >= Volatile.Read(ref _nextTimeTriggerTicks);
        if (!countDue && !timeDue)
            return;

        await _gate.WaitAsync(cancellationToken);
        try
        {
            countDue = count >= _nextCountTrigger;
            timeDue = DateTime.UtcNow.Ticks >= Volatile.Read(ref _nextTimeTriggerTicks);
            if (!countDue && !timeDue)
                return;

            if (countDue)
                Interlocked.Add(ref _nextCountTrigger, Math.Max(1, options.Value.UploadEveryRecords));
            if (timeDue)
                Interlocked.Exchange(ref _nextTimeTriggerTicks, DateTime.UtcNow.AddMinutes(Math.Max(1, options.Value.UploadIntervalMinutes)).Ticks);

            await FlushCoreAsync(allowPartialShard: timeDue, cancellationToken);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>Flushes complete shards; forcePartialShard also publishes a final/time-based partial shard.</summary>
    public async Task FlushAvailableAsync(bool forcePartialShard, CancellationToken cancellationToken)
    {
        await _gate.WaitAsync(cancellationToken);
        try
        {
            await FlushCoreAsync(forcePartialShard, cancellationToken);
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task FlushCoreAsync(bool allowPartialShard, CancellationToken cancellationToken)
    {
        int shardSize = Math.Max(1, options.Value.UploadShardRecords);
        while (true)
        {
            UploadState state = await checkpoints.GetUploadStateAsync(cancellationToken);
            IReadOnlyList<UploadRow> rows = await checkpoints.GetContiguousCuratedRowsAsync(
                state.LastUploadedSourceLine, shardSize, cancellationToken);

            if (rows.Count == 0 || (rows.Count < shardSize && !allowPartialShard))
                return;

            string shardDirectory = Path.Combine(paths.WorkDirectory, "shards");
            Directory.CreateDirectory(shardDirectory);
            string fileName = $"part-{state.NextShardNumber:D5}.jsonl";
            string localPath = Path.Combine(shardDirectory, fileName);
            string temporaryPath = localPath + ".building";

            try
            {
                await using var file = new FileStream(
                    temporaryPath, FileMode.Create, FileAccess.Write, FileShare.None,
                    bufferSize: 128 * 1024, options: FileOptions.Asynchronous | FileOptions.SequentialScan);
                await using (var writer = new StreamWriter(file, new System.Text.UTF8Encoding(false), 128 * 1024, leaveOpen: true))
                {
                    foreach (var row in rows)
                        await writer.WriteLineAsync(row.PayloadJson);
                    await writer.FlushAsync(cancellationToken);
                }
                file.Flush(flushToDisk: true);
                await file.DisposeAsync();
                File.Move(temporaryPath, localPath, overwrite: true);

                string sha256;
                await using (var read = new FileStream(localPath, FileMode.Open, FileAccess.Read, FileShare.Read,
                    128 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
                {
                    byte[] hash = await SHA256.HashDataAsync(read, cancellationToken);
                    sha256 = Convert.ToHexString(hash).ToLowerInvariant();
                }

                string folder = selection.Limit is null
                    ? "data_cleaned"
                    : $"data_cleaned/test-{selection.RunId}";
                string remotePath = $"{folder}/{fileName}";
                string commitMessage = $"PromptCurator: {fileName} ({rows.Count:N0} curated records)";

                await uploader.UploadFileAsync(localPath, remotePath, commitMessage, cancellationToken);
                await checkpoints.MarkShardUploadedAsync(
                    state.NextShardNumber,
                    rows[0].SourceLine,
                    rows[^1].SourceLine,
                    rows.Count,
                    sha256,
                    remotePath,
                    cancellationToken);

                logger.LogInformation(
                    "Committed shard {ShardNumber}: {Count:N0} records, source lines {First}-{Last}.",
                    state.NextShardNumber, rows.Count, rows[0].SourceLine, rows[^1].SourceLine);

                if (rows.Count < shardSize)
                    return;
            }
            catch
            {
                TryDelete(temporaryPath);
                throw;
            }
        }
    }

    private static void TryDelete(string path)
    {
        try { if (File.Exists(path)) File.Delete(path); }
        catch { /* best-effort cleanup */ }
    }
}
