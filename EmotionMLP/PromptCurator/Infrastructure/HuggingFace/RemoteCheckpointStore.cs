using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>Publishes an immutable shard and the manifest cursor in one Hub commit.</summary>
public sealed class RemoteCheckpointStore(
    HuggingFaceHubClient hub,
    IOptions<HuggingFaceOptions> hfOptions,
    ILogger<RemoteCheckpointStore> logger)
{
    public async Task<StageManifestSnapshot> LoadAsync(string manifestPath,
        TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        string head = await hub.GetHeadAsync(workspace, cancellationToken);
        string? json = await hub.TryReadTextAsync(manifestPath, head, cancellationToken);
        if (json is null) return new StageManifestSnapshot(null, head);
        CheckpointManifest manifest;
        try
        {
            manifest = JsonSerializer.Deserialize<CheckpointManifest>(json, JsonDefaults.Options)
                ?? throw new InvalidDataException("Checkpoint manifest deserialized to null.");
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Remote checkpoint manifest '{manifestPath}' contains invalid JSON.", ex);
        }
        if (manifest.SchemaVersion != 1)
            throw new InvalidDataException($"Unsupported checkpoint schema version {manifest.SchemaVersion}.");
        ValidateManifest(manifest, manifestPath);
        return new StageManifestSnapshot(manifest, head);
    }

    public async Task<StageManifestSnapshot> PublishShardAsync(StageManifestSnapshot previous,
        CheckpointManifest template, string manifestPath, CheckpointShard shard,
        string localShardPath, TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        StageCheckpoint expected = previous.Manifest?.Checkpoint ?? template.Checkpoint;
        int retries = Math.Max(1, hfOptions.Value.CommitRetries);
        for (int attempt = 1; attempt <= retries; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            StageManifestSnapshot latest = await LoadAsync(manifestPath, workspace, cancellationToken);
            CheckpointManifest? current = latest.Manifest;
            CheckpointShard? existing = current?.Shards.FirstOrDefault(x => x.Number == shard.Number);
            if (existing is not null)
            {
                if (existing.Path == shard.Path && existing.Sha256.Equals(shard.Sha256, StringComparison.OrdinalIgnoreCase) &&
                    existing.RecordCount == shard.RecordCount && current!.Checkpoint.CommittedThroughSourceLine == shard.LastSourceLine)
                    return latest;
                throw new RemoteCheckpointConflictException($"Remote shard {shard.Number} already exists with different content or a later cursor.");
            }
            if ((current?.Checkpoint ?? template.Checkpoint) != expected)
                throw new RemoteCheckpointConflictException("Remote checkpoint advanced while this worker was processing. Restart to reload the authoritative cursor.");

            CheckpointManifest basis = current ?? template;
            if (shard.Number != basis.Checkpoint.NextShardNumber)
                throw new InvalidOperationException($"Expected shard {basis.Checkpoint.NextShardNumber}, received {shard.Number}.");
            if (shard.RecordCount <= 0 || shard.FirstSourceLine <= basis.Checkpoint.CommittedThroughSourceLine ||
                shard.LastSourceLine < shard.FirstSourceLine || shard.StartByteOffset != basis.Checkpoint.NextSourceByteOffset)
                throw new InvalidOperationException("Checkpoint shard has an invalid source range/cursor.");
            if (template.Stage == "translate" && shard.EndByteOffset <= shard.StartByteOffset)
                throw new InvalidOperationException("Translation checkpoint must advance its source byte cursor.");

            var next = basis with
            {
                Checkpoint = new StageCheckpoint(shard.LastSourceLine,
                    checked(basis.Checkpoint.CommittedRecords + shard.RecordCount), shard.EndByteOffset, shard.Number + 1),
                IsCompleted = false, UpdatedUtc = DateTimeOffset.UtcNow, Shards = [.. basis.Shards, shard]
            };
            string manifestLocal = await workspace.WriteJsonAsync($"manifest-{template.Stage}-{shard.Number:D8}.json", next, cancellationToken);
            try
            {
                string commit = await hub.CreateCommitAsync(
                    [new HubAddition(localShardPath, shard.Path), new HubAddition(manifestLocal, manifestPath)],
                    latest.HeadSha, $"PromptCurator {template.Stage}: shard {shard.Number:D6} ({shard.RecordCount:N0} records)",
                    workspace, cancellationToken);
                logger.LogInformation("Checkpoint committed: {Stage}; records={Count:N0}; sourceLine={Line:N0}; sha={Sha}.",
                    template.Stage, next.Checkpoint.CommittedRecords, next.Checkpoint.CommittedThroughSourceLine, commit);
                return new StageManifestSnapshot(next, commit);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                StageManifestSnapshot after = await LoadAsync(manifestPath, workspace, cancellationToken);
                CheckpointShard? accepted = after.Manifest?.Shards.FirstOrDefault(x => x.Number == shard.Number);
                if (accepted is not null && accepted.Sha256.Equals(shard.Sha256, StringComparison.OrdinalIgnoreCase) && accepted.Path == shard.Path)
                {
                    if (after.Manifest!.Checkpoint.CommittedThroughSourceLine != shard.LastSourceLine)
                        throw new RemoteCheckpointConflictException("Shard was accepted but another worker advanced the manifest further.", ex);
                    logger.LogWarning("Hub accepted shard {Shard}; response was lost, remote manifest confirms it.", shard.Number);
                    return after;
                }
                if ((after.Manifest?.Checkpoint ?? template.Checkpoint) != expected)
                    throw new RemoteCheckpointConflictException("Remote checkpoint changed during an uncertain commit.", ex);
                if (attempt == retries) throw;
                await Task.Delay(TimeSpan.FromSeconds(Math.Min(20, Math.Pow(2, attempt))), cancellationToken);
            }
        }
        throw new InvalidOperationException("Checkpoint publisher exhausted retries.");
    }

    public async Task<StageManifestSnapshot> MarkCompletedAsync(StageManifestSnapshot previous,
        CheckpointManifest template, string manifestPath, TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        StageCheckpoint expected = previous.Manifest?.Checkpoint ?? template.Checkpoint;
        int retries = Math.Max(1, hfOptions.Value.CommitRetries);
        for (int attempt = 1; attempt <= retries; attempt++)
        {
            StageManifestSnapshot latest = await LoadAsync(manifestPath, workspace, cancellationToken);
            CheckpointManifest? current = latest.Manifest;
            if (current?.IsCompleted == true) return latest;
            if ((current?.Checkpoint ?? template.Checkpoint) != expected)
                throw new RemoteCheckpointConflictException("Remote checkpoint changed before stage completion.");
            CheckpointManifest completed = (current ?? template) with { IsCompleted = true, UpdatedUtc = DateTimeOffset.UtcNow };
            string local = await workspace.WriteJsonAsync($"manifest-complete-{template.Stage}.json", completed, cancellationToken);
            try
            {
                string commit = await hub.CreateCommitAsync([new HubAddition(local, manifestPath)], latest.HeadSha,
                    $"PromptCurator {template.Stage}: mark run complete", workspace, cancellationToken);
                return new StageManifestSnapshot(completed, commit);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                StageManifestSnapshot after = await LoadAsync(manifestPath, workspace, cancellationToken);
                if (after.Manifest?.IsCompleted == true) return after;
                if ((after.Manifest?.Checkpoint ?? template.Checkpoint) != expected)
                    throw new RemoteCheckpointConflictException("Remote checkpoint changed while marking completion.", ex);
                if (attempt == retries) throw;
                await Task.Delay(TimeSpan.FromSeconds(Math.Min(20, Math.Pow(2, attempt))), cancellationToken);
            }
        }
        throw new InvalidOperationException("Could not persist stage completion.");
    }

    private static void ValidateManifest(CheckpointManifest manifest, string path)
    {
        if (manifest.Checkpoint is null || manifest.Shards is null || manifest.Source is null ||
            string.IsNullOrWhiteSpace(manifest.Stage) || manifest.Stage is not ("translate" or "curate") ||
            string.IsNullOrWhiteSpace(manifest.RunId) || string.IsNullOrWhiteSpace(manifest.Fingerprint) ||
            manifest.Checkpoint.NextShardNumber < 1)
            throw new InvalidDataException($"Checkpoint manifest '{path}' is missing required fields.");

        long records = 0, previousLine = 0, previousOffset = 0;
        int expected = 1;
        foreach (CheckpointShard shard in manifest.Shards.OrderBy(x => x.Number))
        {
            if (shard.Number != expected++ || shard.RecordCount <= 0 || shard.FirstSourceLine <= previousLine ||
                shard.LastSourceLine < shard.FirstSourceLine || string.IsNullOrWhiteSpace(shard.Path) ||
                string.IsNullOrWhiteSpace(shard.Sha256))
                throw new InvalidDataException($"Checkpoint manifest '{path}' has an invalid shard ledger.");
            if (manifest.Stage == "translate" && (shard.StartByteOffset != previousOffset || shard.EndByteOffset <= shard.StartByteOffset))
                throw new InvalidDataException($"Checkpoint manifest '{path}' has a discontinuous byte cursor.");
            previousLine = shard.LastSourceLine;
            previousOffset = shard.EndByteOffset;
            records = checked(records + shard.RecordCount);
        }
        if (manifest.Checkpoint.NextShardNumber != expected || manifest.Checkpoint.CommittedRecords != records ||
            manifest.Checkpoint.CommittedThroughSourceLine != previousLine ||
            (manifest.Stage == "translate" && manifest.Checkpoint.NextSourceByteOffset != previousOffset) ||
            (manifest.Stage == "curate" && manifest.Checkpoint.NextSourceByteOffset != 0))
            throw new InvalidDataException($"Checkpoint manifest '{path}' has a cursor inconsistent with its shard ledger.");
    }
}

public sealed class RemoteCheckpointConflictException(string message, Exception? innerException = null)
    : InvalidOperationException(message, innerException);
