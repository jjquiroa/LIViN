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
