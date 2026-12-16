using System.Text.Json.Serialization;

namespace PromptCurator.Domain;

public sealed record RawPrompt
{
    [JsonPropertyName("id")] public string Id { get; init; } = "";
    [JsonPropertyName("seed")] public long Seed { get; init; }
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("mode")] public string Mode { get; init; } = "";
    [JsonPropertyName("primaryWorldId")] public string PrimaryWorldId { get; init; } = "";
    [JsonPropertyName("secondaryWorldId")] public string? SecondaryWorldId { get; init; }
    [JsonPropertyName("characterAId")] public string CharacterAId { get; init; } = "";
    [JsonPropertyName("characterBId")] public string CharacterBId { get; init; } = "";
    [JsonPropertyName("locationId")] public string LocationId { get; init; } = "";
    [JsonPropertyName("motiveId")] public string MotiveId { get; init; } = "";
    [JsonPropertyName("dynamicId")] public string DynamicId { get; init; } = "";
    [JsonPropertyName("prompt")] public string Prompt { get; init; } = "";
}

public sealed record TranslatedPrompt
{
    [JsonPropertyName("sourceLine")] public long SourceLine { get; init; }
    [JsonPropertyName("id")] public string Id { get; init; } = "";
    [JsonPropertyName("seed")] public long Seed { get; init; }
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("mode")] public string Mode { get; init; } = "";
    [JsonPropertyName("primaryWorldId")] public string PrimaryWorldId { get; init; } = "";
    [JsonPropertyName("secondaryWorldId")] public string? SecondaryWorldId { get; init; }
    [JsonPropertyName("characterAId")] public string CharacterAId { get; init; } = "";
    [JsonPropertyName("characterBId")] public string CharacterBId { get; init; } = "";
    [JsonPropertyName("locationId")] public string LocationId { get; init; } = "";
    [JsonPropertyName("motiveId")] public string MotiveId { get; init; } = "";
    [JsonPropertyName("dynamicId")] public string DynamicId { get; init; } = "";
    [JsonPropertyName("prompt")] public string Prompt { get; init; } = "";
    [JsonPropertyName("translatedPrompt")] public string TranslatedPromptText { get; init; } = "";

    public static TranslatedPrompt FromRaw(RawPrompt source, long sourceLine, string translated) => new()
    {
        SourceLine = sourceLine,
        Id = source.Id,
        Seed = source.Seed,
        Index = source.Index,
        Mode = source.Mode,
        PrimaryWorldId = source.PrimaryWorldId,
        SecondaryWorldId = source.SecondaryWorldId,
        CharacterAId = source.CharacterAId,
        CharacterBId = source.CharacterBId,
        LocationId = source.LocationId,
        MotiveId = source.MotiveId,
        DynamicId = source.DynamicId,
        Prompt = source.Prompt,
        TranslatedPromptText = translated
    };
}

public sealed record CuratedPrompt
{
    [JsonPropertyName("id")] public string Id { get; init; } = "";
    [JsonPropertyName("seed")] public long Seed { get; init; }
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("mode")] public string Mode { get; init; } = "";
    [JsonPropertyName("primaryWorldId")] public string PrimaryWorldId { get; init; } = "";
    [JsonPropertyName("secondaryWorldId")] public string? SecondaryWorldId { get; init; }
    [JsonPropertyName("characterAId")] public string CharacterAId { get; init; } = "";
    [JsonPropertyName("characterBId")] public string CharacterBId { get; init; } = "";
    [JsonPropertyName("locationId")] public string LocationId { get; init; } = "";
    [JsonPropertyName("motiveId")] public string MotiveId { get; init; } = "";
    [JsonPropertyName("dynamicId")] public string DynamicId { get; init; } = "";
    [JsonPropertyName("prompt")] public string Prompt { get; init; } = "";
    [JsonPropertyName("translatedPrompt")] public string TranslatedPrompt { get; init; } = "";
    [JsonPropertyName("bridge")] public string? Bridge { get; init; }
    [JsonPropertyName("reconstructed")] public string? Reconstructed { get; init; }

    public static CuratedPrompt FromTranslated(TranslatedPrompt source, CurationDecision result) => new()
    {
        Id = source.Id,
        Seed = source.Seed,
        Index = source.Index,
        Mode = source.Mode,
        PrimaryWorldId = source.PrimaryWorldId,
        SecondaryWorldId = source.SecondaryWorldId,
        CharacterAId = source.CharacterAId,
        CharacterBId = source.CharacterBId,
        LocationId = source.LocationId,
        MotiveId = source.MotiveId,
        DynamicId = source.DynamicId,
        Prompt = source.Prompt,
        TranslatedPrompt = source.TranslatedPromptText,
        Bridge = result.Bridge,
        Reconstructed = result.Reconstructed
    };
}

public sealed record CurationDecision(string? Bridge, string? Reconstructed);

public enum PipelineStage
{
    Translate,
    Curate
}

public sealed record SourceSnapshot(
    string Kind,
    string RepoId,
    string Path,
    string Revision,
    string BlobId,
    long SizeBytes,
    string? RunId = null);

public sealed record StageCheckpoint(
    long CommittedThroughSourceLine,
    long CommittedRecords,
    long NextSourceByteOffset,
    int NextShardNumber);

public sealed record CheckpointShard(
    int Number,
    string Path,
    long FirstSourceLine,
    long LastSourceLine,
    long RecordCount,
    long SizeBytes,
    long StartByteOffset,
    long EndByteOffset,
    string Sha256);

public sealed record CheckpointManifest
{
    public int SchemaVersion { get; init; } = 1;
    public string Stage { get; init; } = "";
    public string RunId { get; init; } = "";
    public string Fingerprint { get; init; } = "";
    public SourceSnapshot Source { get; init; } = new("", "", "", "", "", 0);
    public string OutputRoot { get; init; } = "";
    public StageCheckpoint Checkpoint { get; init; } = new(0, 0, 0, 1);
    public bool IsCompleted { get; init; }
    public DateTimeOffset CreatedUtc { get; init; }
    public DateTimeOffset UpdatedUtc { get; init; }
    public List<CheckpointShard> Shards { get; init; } = [];
}

public sealed record StageManifestSnapshot(CheckpointManifest? Manifest, string HeadSha);

public sealed record JsonlStreamRecord<T>(
    long PhysicalLineNumber,
    long RecordNumber,
    long EndByteOffset,
    T Value);

public sealed record HubFileInfo(string RevisionSha, string BlobId, long SizeBytes);
public sealed record HubAddition(string LocalPath, string PathInRepo);
