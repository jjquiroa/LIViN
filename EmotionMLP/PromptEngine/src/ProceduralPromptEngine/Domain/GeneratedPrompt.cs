namespace ProceduralPromptEngine.Domain;

/// <summary>
/// Complete output record. Entity IDs are retained so every generated prompt is auditable.
/// </summary>
public sealed record GeneratedPrompt
{
    public string Id { get; init; } = string.Empty;
    public ulong Seed { get; init; }
    public long Index { get; init; }
    public string Mode { get; init; } = string.Empty;
    public string PrimaryWorldId { get; init; } = string.Empty;
    public string? SecondaryWorldId { get; init; }
    public string CharacterAId { get; init; } = string.Empty;
    public string CharacterBId { get; init; } = string.Empty;
    public string LocationId { get; init; } = string.Empty;
    public string MotiveId { get; init; } = string.Empty;
    public string DynamicId { get; init; } = string.Empty;
    public string Prompt { get; init; } = string.Empty;
}
