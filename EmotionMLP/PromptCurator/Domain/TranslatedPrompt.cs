using System.Text.Json.Serialization;

namespace PromptCurator.Domain;

public sealed record TranslatedPrompt
{
    // Internal stable identity: the physical line in the immutable raw JSONL file.
    // It is serialized in the intermediate file so curation uses the same checkpoint key.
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
