using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Deep-copies catalog arrays so callers cannot mutate the engine's inputs after
/// construction and silently change the sequence associated with a seed.
/// The record instances themselves are immutable; only their array members need copying.
/// </summary>
internal static class CatalogSnapshot
{
    public static GeneratorCatalog Create(GeneratorCatalog source)
    {
        return new GeneratorCatalog
        {
            SchemaVersion = source.SchemaVersion,
            Worlds = source.Worlds.Select(static world => new World
            {
                Id = world.Id,
                Name = world.Name,
                LanguageGuide = world.LanguageGuide,
                Subgenres = world.Subgenres.ToArray(),
                Tags = world.Tags.ToArray(),
                Characters = world.Characters.Select(Copy).ToArray(),
                Locations = world.Locations.Select(Copy).ToArray(),
                Motives = world.Motives.Select(Copy).ToArray()
            }).ToArray(),
            Dynamics = source.Dynamics.Select(Copy).ToArray()
        };
    }

    private static Character Copy(Character source) => source with
    {
        Tags = source.Tags.ToArray(),
        RequiredTags = source.RequiredTags.ToArray(),
        ExcludedTags = source.ExcludedTags.ToArray()
    };

    private static Location Copy(Location source) => source with
    {
        Tags = source.Tags.ToArray(),
        RequiredTags = source.RequiredTags.ToArray(),
        ExcludedTags = source.ExcludedTags.ToArray()
    };

    private static Motive Copy(Motive source) => source with
    {
        Tags = source.Tags.ToArray(),
        RequiredTags = source.RequiredTags.ToArray(),
        ExcludedTags = source.ExcludedTags.ToArray()
    };

    private static Dynamic Copy(Dynamic source) => source with
    {
        Tags = source.Tags.ToArray(),
        RequiredTags = source.RequiredTags.ToArray(),
        ExcludedTags = source.ExcludedTags.ToArray()
    };
}
