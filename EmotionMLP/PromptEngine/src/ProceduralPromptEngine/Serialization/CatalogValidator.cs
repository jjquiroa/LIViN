using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Serialization;

public static class CatalogValidator
{
    public static void ValidateOrThrow(GeneratorCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(catalog);

        var errors = Validate(catalog);
        if (errors.Count > 0)
        {
            throw new InvalidDataException(
                "Catalog validation failed:" + Environment.NewLine +
                string.Join(Environment.NewLine, errors.Select(static e => " - " + e)));
        }
    }

    public static List<string> Validate(GeneratorCatalog catalog)
    {
        var errors = new List<string>();
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var worldNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (catalog.SchemaVersion != 1)
        {
            errors.Add($"Unsupported schemaVersion '{catalog.SchemaVersion}'. Expected 1.");
        }

        if (catalog.Worlds is null || catalog.Worlds.Length == 0)
        {
            errors.Add("At least one world is required.");
            return errors;
        }

        if (catalog.Dynamics is null || catalog.Dynamics.Length == 0)
        {
            errors.Add("At least one dynamic is required.");
            return errors;
        }

        foreach (var world in catalog.Worlds)
        {
            if (world is null)
            {
                errors.Add("The worlds array contains a null item.");
                continue;
            }

            ValidateIdentifier(world.Id, $"world '{world.Name}'", ids, errors);

            if (string.IsNullOrWhiteSpace(world.Name))
                errors.Add($"World '{world.Id}' has an empty name.");
            else if (!worldNames.Add(world.Name))
                errors.Add($"Duplicate world name '{world.Name}'.");

            if (string.IsNullOrWhiteSpace(world.LanguageGuide))
                errors.Add($"World '{world.Id}' must define languageGuide.");

            ValidateStringArray(world.Subgenres, $"world '{world.Id}'.subgenres", errors, mustBeTags: false);
            ValidateTagArray(world.Tags, $"world '{world.Id}'.tags", errors);

            if (world.Characters is null || world.Characters.Length < 2)
                errors.Add($"World '{world.Id}' needs at least two characters.");
            if (world.Locations is null || world.Locations.Length == 0)
                errors.Add($"World '{world.Id}' needs at least one location.");
            if (world.Motives is null || world.Motives.Length == 0)
                errors.Add($"World '{world.Id}' needs at least one motive.");

            ValidateEntities(world.Characters, world, "characters", ids, errors);
            ValidateEntities(world.Locations, world, "locations", ids, errors);
            ValidateEntities(world.Motives, world, "motives", ids, errors);
        }

        var dynamics = catalog.Dynamics;
        ValidateEntities(dynamics, null, "dynamics", ids, errors);

        var declaredSubgenres = catalog.Worlds
            .Where(static world => world is not null && world.Subgenres is not null)
            .SelectMany(static world => world.Subgenres)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        foreach (var dynamicItem in dynamics.Where(static item => item is not null))
        {
            if (!string.Equals(dynamicItem.Subgenre, "transversal", StringComparison.OrdinalIgnoreCase) &&
                !declaredSubgenres.Contains(dynamicItem.Subgenre))
            {
                errors.Add(
                    $"Dynamic '{dynamicItem.Id}' uses subgenre '{dynamicItem.Subgenre}', " +
                    "which is neither 'transversal' nor declared by any world.");
            }
        }

        if (!dynamics.Any(static d => d is not null && d.SupportsSingleWorld))
            errors.Add("At least one dynamic must support single-world generation.");

        if (!dynamics.Any(static d => d is not null && d.SupportsCrossover))
            errors.Add("At least one dynamic must support crossover generation.");
        if (catalog.Worlds.Length < 2 && dynamics.Any(static d => d is not null && d.SupportsCrossover))
            errors.Add("Crossover generation requires at least two worlds.");

        var crossoverDynamics = dynamics.Where(static d => d is not null && d.SupportsCrossover).ToArray();
        var crossoverTexts = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var dynamicItem in crossoverDynamics)
        {
            if (string.IsNullOrWhiteSpace(dynamicItem.CrossoverPromptText))
            {
                errors.Add($"Crossover dynamic '{dynamicItem.Id}' requires crossoverPromptText.");
            }
            else if (!crossoverTexts.Add(dynamicItem.CrossoverPromptText))
            {
                errors.Add($"Duplicate crossoverPromptText near dynamic '{dynamicItem.Id}'.");
            }

            var bridgeTags = (dynamicItem.RequiredTags ?? [])
                .Where(static tag => tag is not null && tag.StartsWith("bridge:", StringComparison.OrdinalIgnoreCase))
                .ToArray();

            if (bridgeTags.Length == 0)
            {
                errors.Add($"Crossover dynamic '{dynamicItem.Id}' must require at least one bridge:* tag.");
                continue;
            }

            foreach (var world in catalog.Worlds)
            {
                if (world is null || world.Locations is null)
                    continue;

                var hasBridgeLocation = world.Locations.Any(location =>
                    location is not null && bridgeTags.All(tag => ContainsTag(location.Tags, tag)));

                if (!hasBridgeLocation)
                {
                    errors.Add(
                        $"World '{world.Id}' needs at least one location providing all bridge tags " +
                        $"required by crossover dynamic '{dynamicItem.Id}': " +
                        string.Join(", ", bridgeTags) + ".");
                }
            }
        }

        return errors;
    }

    private static void ValidateEntities<T>(
        T[]? entities,
        World? world,
        string collectionName,
        HashSet<string> ids,
        List<string> errors)
        where T : ConstraintEntity
    {
        if (entities is null)
            return;

        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var promptTexts = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var entity in entities)
        {
            if (entity is null)
            {
                errors.Add($"Collection '{collectionName}' contains a null item.");
                continue;
            }

            ValidateIdentifier(entity.Id, $"{collectionName} item '{entity.Name}'", ids, errors);
            if (string.IsNullOrWhiteSpace(entity.Name))
                errors.Add($"Entity '{entity.Id}' has an empty name.");
            if (string.IsNullOrWhiteSpace(entity.Subgenre))
                errors.Add($"Entity '{entity.Id}' has an empty subgenre.");
            if (string.IsNullOrWhiteSpace(entity.PromptText))
                errors.Add($"Entity '{entity.Id}' has an empty promptText.");

            if (world is not null && (world.Subgenres is null || !world.Subgenres.Contains(entity.Subgenre, StringComparer.OrdinalIgnoreCase)))
            {
                errors.Add(
                    $"Entity '{entity.Id}' uses subgenre '{entity.Subgenre}', " +
                    $"which is not declared by world '{world.Id}'.");
            }

            if (!names.Add(entity.Name))
                errors.Add($"Duplicate name '{entity.Name}' in collection '{collectionName}'.");
            if (!promptTexts.Add(entity.PromptText))
                errors.Add($"Duplicate promptText in collection '{collectionName}' (near '{entity.Id}').");

            ValidateTagArray(entity.Tags, $"entity '{entity.Id}'.tags", errors);
            ValidateTagArray(entity.RequiredTags, $"entity '{entity.Id}'.requiredTags", errors);
            ValidateTagArray(entity.ExcludedTags, $"entity '{entity.Id}'.excludedTags", errors);

            var requiredTags = entity.RequiredTags ?? [];
            var excludedTags = entity.ExcludedTags ?? [];
            if (requiredTags.Intersect(excludedTags, StringComparer.OrdinalIgnoreCase).Any())
            {
                errors.Add($"Entity '{entity.Id}' both requires and excludes the same tag.");
            }
        }
    }

    private static void ValidateIdentifier(
        string id,
        string description,
        HashSet<string> ids,
        List<string> errors)
    {
        if (string.IsNullOrWhiteSpace(id))
        {
            errors.Add($"{description} has an empty id.");
            return;
        }

        if (!ids.Add(id))
            errors.Add($"Duplicate catalog id '{id}'. IDs must be globally unique.");
    }

    private static void ValidateTagArray(
        string[]? tags,
        string description,
        List<string> errors)
    {
        ValidateStringArray(tags, description, errors, mustBeTags: true);
    }

    private static void ValidateStringArray(
        string[]? values,
        string description,
        List<string> errors,
        bool mustBeTags)
    {
        if (values is null)
        {
            errors.Add($"'{description}' cannot be null; use an empty array instead.");
            return;
        }

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var value in values)
        {
            if (string.IsNullOrWhiteSpace(value))
            {
                errors.Add($"'{description}' contains an empty value.");
                continue;
            }

            if (value != value.Trim())
                errors.Add($"'{description}' contains surrounding whitespace: '{value}'.");

            if (mustBeTags && value != value.ToLowerInvariant())
                errors.Add($"Tag '{value}' in '{description}' must be lowercase.");

            if (!seen.Add(value))
                errors.Add($"'{description}' contains duplicate value '{value}'.");
        }
    }

    private static bool ContainsTag(string[]? tags, string target) =>
        tags is not null && tags.Contains(target, StringComparer.OrdinalIgnoreCase);
}
