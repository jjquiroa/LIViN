using Microsoft.Extensions.Logging;
using System.Text.Json;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>
/// Checkpoint state is stored exclusively in the dataset repository. A shard and the manifest
/// cursor that acknowledges it are written in the same Hub commit.
/// </summary>
public sealed class RemoteCheckpointStore(
    HuggingFaceHubClient hub,
    IOptions<HuggingFaceOptions> hfOptions,
    ILogger<RemoteCheckpointStore> logger)
{
    public async Task<StageManifestSnapshot> LoadAsync(
        string manifestPath,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        string head = await hub.GetHeadAsync(workspace, cancellationToken);
        string? json = await hub.TryReadTextAsync(manifestPath, head, cancellationToken);
        if (json is null)
            return new StageManifestSnapshot(null, head);

        CheckpointManifest manifest;
        try
        {
            manifest = JsonSerializer.Deserialize<CheckpointManifest>(json, JsonDefaults.Options)
                ?? throw new InvalidDataException("Checkpoint manifest deserialized to null.");
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException($"Remote checkpoint manifest '{manifestPath}' contains invalid JSON.", exception);
        }

        if (manifest.SchemaVersion != 1)
            throw new InvalidDataException($"Unsupported checkpoint schema version {manifest.SchemaVersion} in '{manifestPath}'.");
        ValidateManifest(manifest, manifestPath);
        return new StageManifestSnapshot(manifest, head);
    }

    public async Task<StageManifestSnapshot> PublishShardAsync(
        StageManifestSnapshot previous,
        CheckpointManifest template,
        string manifestPath,
        CheckpointShard shard,
        string localShardPath,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        StageCheckpoint expected = previous.Manifest?.Checkpoint ?? template.Checkpoint;
        int retryLimit = Math.Max(1, hfOptions.Value.CommitRetries);

        for (int attempt = 1; attempt <= retryLimit; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            StageManifestSnapshot latest = await LoadAsync(manifestPath, workspace, cancellationToken);
            CheckpointManifest? current = latest.Manifest;

            CheckpointShard? alreadyCommitted = current?.Shards.FirstOrDefault(x => x.Number == shard.Number);
            if (alreadyCommitted is not null)
            {
                if (string.Equals(alreadyCommitted.Path, shard.Path, StringComparison.Ordinal) &&
                    string.Equals(alreadyCommitted.Sha256, shard.Sha256, StringComparison.OrdinalIgnoreCase) &&
                    alreadyCommitted.RecordCount == shard.RecordCount)
                {
                    if (current!.Checkpoint.CommittedThroughSourceLine == shard.LastSourceLine)
                        return latest;
                    throw new RemoteCheckpointConflictException(
                        $"Another worker advanced beyond shard {shard.Number}. Restart this command to reload the latest source cursor.");
                }

                throw new RemoteCheckpointConflictException(
                    $"Shard {shard.Number} already exists remotely with different content. No data was overwritten.");
            }

            if (!CheckpointEquals(current?.Checkpoint ?? template.Checkpoint, expected))
            {
                throw new RemoteCheckpointConflictException(
                    $"Remote checkpoint advanced from {expected.CommittedRecords:N0} to " +
                    $"{current?.Checkpoint.CommittedRecords ?? 0:N0} records while this worker was processing. " +
                    "Restart the command to reload the authoritative cursor.");
            }

            CheckpointManifest basis = current ?? template;
            if (shard.Number != basis.Checkpoint.NextShardNumber)
                throw new InvalidOperationException(
                    $"Non-sequential shard number. Expected {basis.Checkpoint.NextShardNumber}, received {shard.Number}.");
            if (shard.RecordCount <= 0 || shard.FirstSourceLine <= basis.Checkpoint.CommittedThroughSourceLine ||
                shard.LastSourceLine < shard.FirstSourceLine)
                throw new InvalidOperationException("A checkpoint shard has an invalid record count or source-line range.");
            if (shard.StartByteOffset != basis.Checkpoint.NextSourceByteOffset)
                throw new InvalidOperationException("A checkpoint shard does not begin at the previously confirmed byte cursor.");
            if (template.Stage == "translate" && shard.EndByteOffset <= shard.StartByteOffset)
                throw new InvalidOperationException("A translation checkpoint must advance the source byte cursor.");

            var nextManifest = basis with
            {
                Checkpoint = new StageCheckpoint(
                    shard.LastSourceLine,
                    checked(basis.Checkpoint.CommittedRecords + shard.RecordCount),
                    shard.EndByteOffset,
                    shard.Number + 1),
                IsCompleted = false,
                UpdatedUtc = DateTimeOffset.UtcNow,
                Shards = [.. basis.Shards, shard]
            };

            string manifestLocalPath = await workspace.WriteJsonAsync(
                $"manifest-{template.Stage}-{shard.Number:D8}.json", nextManifest, cancellationToken);

            try
            {
                string commitSha = await hub.CreateCommitAsync(
                    [
                        new HubAddition(localShardPath, shard.Path),
                        new HubAddition(manifestLocalPath, manifestPath)
                    ],
                    latest.HeadSha,
                    $"PromptCurator {template.Stage}: shard {shard.Number:D6} ({shard.RecordCount:N0} records)",
                    workspace,
                    cancellationToken);

                logger.LogInformation(
                    "Checkpoint committed: stage={Stage}; records={Records:N0}; sourceLine={SourceLine:N0}; sha={Sha}.",
                    template.Stage, nextManifest.Checkpoint.CommittedRecords,
                    nextManifest.Checkpoint.CommittedThroughSourceLine, commitSha);
                return new StageManifestSnapshot(nextManifest, commitSha);
            }
            catch (Exception exception) when (exception is not OperationCanceledException)
            {
                // The commit may have reached the Hub even if the connection failed before the
                // response arrived. Always inspect remote state before retrying an upload.
                StageManifestSnapshot afterFailure = await LoadAsync(manifestPath, workspace, cancellationToken);
                CheckpointShard? accepted = afterFailure.Manifest?.Shards.FirstOrDefault(x => x.Number == shard.Number);
                if (accepted is not null &&
                    accepted.Sha256.Equals(shard.Sha256, StringComparison.OrdinalIgnoreCase) &&
                    accepted.Path.Equals(shard.Path, StringComparison.Ordinal))
                {
                    if (afterFailure.Manifest!.Checkpoint.CommittedThroughSourceLine != shard.LastSourceLine)
                        throw new RemoteCheckpointConflictException(
                            "The same shard was accepted, but another worker advanced the manifest further. Rerun to resume from the newest checkpoint.", exception);
                    logger.LogWarning("The Hub accepted shard {ShardNumber}, but its response was not received. Remote manifest confirms it.", shard.Number);
                    return afterFailure;
                }

                StageCheckpoint afterCheckpoint = afterFailure.Manifest?.Checkpoint ?? template.Checkpoint;
                if (!CheckpointEquals(afterCheckpoint, expected))
                    throw new RemoteCheckpointConflictException(
                        "Remote checkpoint changed during an uncertain commit. The worker stopped to avoid overwriting progress.", exception);

                if (attempt == retryLimit)
                    throw;

                TimeSpan delay = TimeSpan.FromSeconds(Math.Min(20, Math.Pow(2, attempt)));
                logger.LogWarning(exception,
                    "Hub commit attempt {Attempt}/{Total} did not complete; checkpoint is unchanged. Retrying in {DelaySeconds}s.",
                    attempt, retryLimit, delay.TotalSeconds);
                await Task.Delay(delay, cancellationToken);
            }
        }

        throw new InvalidOperationException("Checkpoint publisher exhausted its retry budget.");
    }

    public async Task<StageManifestSnapshot> MarkCompletedAsync(
        StageManifestSnapshot previous,
        CheckpointManifest template,
        string manifestPath,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        StageCheckpoint expected = previous.Manifest?.Checkpoint ?? template.Checkpoint;
        int retryLimit = Math.Max(1, hfOptions.Value.CommitRetries);

        for (int attempt = 1; attempt <= retryLimit; attempt++)
        {
            StageManifestSnapshot latest = await LoadAsync(manifestPath, workspace, cancellationToken);
            CheckpointManifest? current = latest.Manifest;
            if (current?.IsCompleted == true)
                return latest;

            if (!CheckpointEquals(current?.Checkpoint ?? template.Checkpoint, expected))
                throw new RemoteCheckpointConflictException("Remote checkpoint changed before stage completion could be published.");

            CheckpointManifest completed = (current ?? template) with
            {
                IsCompleted = true,
                UpdatedUtc = DateTimeOffset.UtcNow
            };
            string localManifest = await workspace.WriteJsonAsync(
                $"manifest-complete-{template.Stage}.json", completed, cancellationToken);

            try
            {
                string commitSha = await hub.CreateCommitAsync(
                    [new HubAddition(localManifest, manifestPath)],
                    latest.HeadSha,
                    $"PromptCurator {template.Stage}: mark run complete",
                    workspace,
                    cancellationToken);
                return new StageManifestSnapshot(completed, commitSha);
            }
            catch (Exception exception) when (exception is not OperationCanceledException)
            {
                StageManifestSnapshot afterFailure = await LoadAsync(manifestPath, workspace, cancellationToken);
                if (afterFailure.Manifest?.IsCompleted == true)
                    return afterFailure;

                if (!CheckpointEquals(afterFailure.Manifest?.Checkpoint ?? template.Checkpoint, expected))
                    throw new RemoteCheckpointConflictException("Remote checkpoint changed while marking the stage complete.", exception);

                if (attempt == retryLimit)
                    throw;
                await Task.Delay(TimeSpan.FromSeconds(Math.Min(20, Math.Pow(2, attempt))), cancellationToken);
            }
        }

        throw new InvalidOperationException("Could not persist stage completion.");
    }

    private static void ValidateManifest(CheckpointManifest manifest, string path)
    {
        if (manifest.Checkpoint is null || manifest.Shards is null || manifest.Source is null ||
            string.IsNullOrWhiteSpace(manifest.Stage) ||
            manifest.Stage is not ("translate" or "curate") ||
            string.IsNullOrWhiteSpace(manifest.RunId) ||
            string.IsNullOrWhiteSpace(manifest.Fingerprint) ||
            manifest.Checkpoint.NextShardNumber < 1)
            throw new InvalidDataException($"Checkpoint manifest '{path}' is missing required identity or cursor fields.");

        long totalRecords = 0;
        long previousSourceLine = 0;
        long previousByteOffset = 0;
        int expectedNumber = 1;
        foreach (CheckpointShard shard in manifest.Shards.OrderBy(x => x.Number))
        {
            if (shard.Number != expectedNumber++ || shard.RecordCount <= 0 ||
                shard.FirstSourceLine <= previousSourceLine || shard.LastSourceLine < shard.FirstSourceLine ||
                string.IsNullOrWhiteSpace(shard.Path) || string.IsNullOrWhiteSpace(shard.Sha256))
                throw new InvalidDataException($"Checkpoint manifest '{path}' contains an invalid shard ledger.");

            if (manifest.Stage == "translate" &&
                (shard.StartByteOffset != previousByteOffset || shard.EndByteOffset <= shard.StartByteOffset))
                throw new InvalidDataException($"Checkpoint manifest '{path}' contains a discontinuous source byte cursor.");

            previousSourceLine = shard.LastSourceLine;
            previousByteOffset = shard.EndByteOffset;
            totalRecords = checked(totalRecords + shard.RecordCount);
        }

        if (manifest.Checkpoint.NextShardNumber != expectedNumber ||
            manifest.Checkpoint.CommittedRecords != totalRecords ||
            manifest.Checkpoint.CommittedThroughSourceLine != previousSourceLine ||
            (manifest.Stage == "translate" && manifest.Checkpoint.NextSourceByteOffset != previousByteOffset) ||
            (manifest.Stage == "curate" && manifest.Checkpoint.NextSourceByteOffset != 0))
            throw new InvalidDataException($"Checkpoint manifest '{path}' has a cursor that does not match its shard ledger.");
    }

    private static bool CheckpointEquals(StageCheckpoint left, StageCheckpoint right) => left == right;
}

public sealed class RemoteCheckpointConflictException(string message, Exception? innerException = null)
    : InvalidOperationException(message, innerException);
