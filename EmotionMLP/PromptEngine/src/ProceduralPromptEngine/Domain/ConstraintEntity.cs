namespace ProceduralPromptEngine.Domain;

/// <summary>
/// Contract shared by every catalog element participating in compatibility checks.
/// Tags are normalized to lowercase in the JSON catalog.
/// </summary>
public interface IConstraintEntity
{
    string Id { get; }
    string Name { get; }
    string Subgenre { get; }
    string PromptText { get; }
    string[] Tags { get; }
    string[] RequiredTags { get; }
    string[] ExcludedTags { get; }
}

public abstract record ConstraintEntity : IConstraintEntity
{
    public string Id { get; init; } = string.Empty;
    public string Name { get; init; } = string.Empty;
    public string Subgenre { get; init; } = string.Empty;
    public string PromptText { get; init; } = string.Empty;
    public string[] Tags { get; init; } = [];
    public string[] RequiredTags { get; init; } = [];
    public string[] ExcludedTags { get; init; } = [];
}

public sealed record Character : ConstraintEntity;

public sealed record Location : ConstraintEntity;

public sealed record Motive : ConstraintEntity;

public sealed record Dynamic : ConstraintEntity
{
    /// <summary>Whether this dynamic can be used when both characters belong to one world.</summary>
    public bool SupportsSingleWorld { get; init; } = true;

    /// <summary>Whether this dynamic can justify a meeting between two different worlds.</summary>
    public bool SupportsCrossover { get; init; }

    /// <summary>
    /// Optional alternative text used only when this dynamic is selected for a crossover.
    /// It lets one dynamic have a coherent local and cross-world interpretation.
    /// </summary>
    public string? CrossoverPromptText { get; init; }
}
