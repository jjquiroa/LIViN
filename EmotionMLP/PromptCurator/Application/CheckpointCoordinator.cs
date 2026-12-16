using Microsoft.Extensions.Logging;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Application;

public sealed record CheckpointOutput<T>(T Value, long SourceLine, long SourceByteOffset);

/// <summary>Builds ordered, bounded shards and delegates atomic persistence to the remote store.</summary>
public sealed class CheckpointCoordinator(
    RemoteCheckpointStore checkpointStore,
    IOptions<PipelineOptions> options,
    ILogger<CheckpointCoordinator> logger)
{
    public async Task<StageManifestSnapshot> PublishAsync<T>(
        StageManifestSnapshot snapshot,
        CheckpointManifest template,
        string manifestPath,
        IReadOnlyList<CheckpointOutput<T>> rows,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        if (rows.Count == 0)
            return snapshot;

        int maxRecords = Math.Max(1, options.Value.CheckpointEveryRecords);
        long maxBytes = Math.Max(1024, options.Value.MaxShardBytes);
        var chunk = new List<(CheckpointOutput<T> Row, string Json, int Bytes)>(Math.Min(rows.Count, maxRecords));
        long chunkBytes = 0;

        foreach (CheckpointOutput<T> row in rows)
        {
            string json = JsonSerializer.Serialize(row.Value, JsonDefaults.JsonlOptions);
            int lineBytes = Encoding.UTF8.GetByteCount(json) + 1;
            if (lineBytes > maxBytes)
                throw new InvalidDataException(
                    $"Record at source line {row.SourceLine} exceeds Pipeline:MaxShardBytes ({lineBytes:N0} bytes).");

            if (chunk.Count > 0 && (chunk.Count >= maxRecords || chunkBytes + lineBytes > maxBytes))
            {
                snapshot = await PublishChunkAsync(snapshot, template, manifestPath, chunk, workspace, cancellationToken);
                chunk.Clear();
                chunkBytes = 0;
            }

            chunk.Add((row, json, lineBytes));
            chunkBytes += lineBytes;
        }

        if (chunk.Count > 0)
            snapshot = await PublishChunkAsync(snapshot, template, manifestPath, chunk, workspace, cancellationToken);

        return snapshot;
    }

    private async Task<StageManifestSnapshot> PublishChunkAsync<T>(
        StageManifestSnapshot snapshot,
        CheckpointManifest template,
        string manifestPath,
        IReadOnlyList<(CheckpointOutput<T> Row, string Json, int Bytes)> chunk,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        int shardNumber = snapshot.Manifest?.Checkpoint.NextShardNumber ?? template.Checkpoint.NextShardNumber;
        string fileName = $"part-{shardNumber:D6}.jsonl";
        string localPath = workspace.CreateFilePath($"{template.Stage}-{fileName}");
        string remotePath = $"{template.OutputRoot.TrimEnd('/')}/{template.RunId}/{fileName}";
        long startByteOffset = snapshot.Manifest?.Checkpoint.NextSourceByteOffset ?? template.Checkpoint.NextSourceByteOffset;

        await using (var file = new FileStream(localPath, FileMode.Create, FileAccess.Write, FileShare.None,
            128 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
        await using (var writer = new StreamWriter(file, new UTF8Encoding(false), 128 * 1024, leaveOpen: true))
        {
            foreach (var item in chunk)
                await writer.WriteLineAsync(item.Json.AsMemory(), cancellationToken);
            await writer.FlushAsync(cancellationToken);
            await file.FlushAsync(cancellationToken);
        }

        long sizeBytes = new FileInfo(localPath).Length;
        if (sizeBytes > options.Value.MaxShardBytes)
            throw new InvalidDataException($"Generated shard exceeds configured maximum size ({sizeBytes:N0} bytes).");

        string sha256;
        await using (var input = new FileStream(localPath, FileMode.Open, FileAccess.Read, FileShare.Read,
            128 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            sha256 = Convert.ToHexString(await SHA256.HashDataAsync(input, cancellationToken)).ToLowerInvariant();
        }

        CheckpointOutput<T> first = chunk[0].Row;
        CheckpointOutput<T> last = chunk[^1].Row;
        var shard = new CheckpointShard(
            shardNumber,
            remotePath,
            first.SourceLine,
            last.SourceLine,
            chunk.Count,
            sizeBytes,
            startByteOffset,
            last.SourceByteOffset,
            sha256);

        StageManifestSnapshot updated = await checkpointStore.PublishShardAsync(
            snapshot, template, manifestPath, shard, localPath, workspace, cancellationToken);

        logger.LogInformation(
            "Published {Stage} shard {ShardNumber}: {Records:N0} records, source lines {First:N0}-{Last:N0}, {SizeMiB:F2} MiB.",
            template.Stage, shardNumber, chunk.Count, first.SourceLine, last.SourceLine, sizeBytes / 1024d / 1024d);
        return updated;
    }
}
