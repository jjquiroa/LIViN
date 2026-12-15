using System.Text.Json.Serialization;

namespace PromptCurator.Domain;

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
