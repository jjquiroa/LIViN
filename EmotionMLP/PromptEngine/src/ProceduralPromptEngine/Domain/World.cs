namespace ProceduralPromptEngine.Domain;

public sealed record World
{
    public string Id { get; init; } = string.Empty;
    public string Name { get; init; } = string.Empty;
    public string LanguageGuide { get; init; } = string.Empty;
    public string[] Subgenres { get; init; } = [];
    public string[] Tags { get; init; } = [];
    public Character[] Characters { get; init; } = [];
    public Location[] Locations { get; init; } = [];
    public Motive[] Motives { get; init; } = [];
}

public sealed record GeneratorCatalog
{
    public int SchemaVersion { get; init; } = 1;
    public World[] Worlds { get; init; } = [];
    public Dynamic[] Dynamics { get; init; } = [];
}
