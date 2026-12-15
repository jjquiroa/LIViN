using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Allocation-light validation of required/excluded tags across the selected context.
/// A required tag must be supplied by the world context or another selected entity;
/// an excluded tag must be absent from both.
/// </summary>
internal sealed class CompatibilityValidator
{
    public bool IsCompatible(CombinationCandidate candidate)
    {
        if (candidate.IsCrossover)
        {
            if (!candidate.Dynamic.Subgenre.Equals("transversal", StringComparison.OrdinalIgnoreCase) &&
                (candidate.SecondaryWorld is null ||
                 !candidate.PrimaryWorld.Subgenres.Contains(candidate.Dynamic.Subgenre, StringComparer.OrdinalIgnoreCase) ||
                 !candidate.SecondaryWorld.Subgenres.Contains(candidate.Dynamic.Subgenre, StringComparer.OrdinalIgnoreCase)))
            {
                return false;
            }

            if (!candidate.Dynamic.SupportsCrossover ||
                candidate.SecondaryWorld is null ||
                candidate.PrimaryWorld.Id == candidate.SecondaryWorld.Id)
            {
                return false;
            }

            // A crossover must be physically/narratively anchored by its selected place.
            // Characters or motives cannot accidentally satisfy a bridge requirement.
            var hasBridgeRequirement = false;
            foreach (var bridgeTag in candidate.Dynamic.RequiredTags)
            {
                if (!bridgeTag.StartsWith("bridge:", StringComparison.OrdinalIgnoreCase))
                    continue;

                hasBridgeRequirement = true;
                if (!candidate.Location.Tags.Contains(bridgeTag, StringComparer.OrdinalIgnoreCase))
                    return false;
            }

            if (!hasBridgeRequirement)
                return false;
        }
        else if (!candidate.Dynamic.SupportsSingleWorld ||
                 (!candidate.Dynamic.Subgenre.Equals("transversal", StringComparison.OrdinalIgnoreCase) &&
                  !candidate.PrimaryWorld.Subgenres.Contains(candidate.Dynamic.Subgenre, StringComparer.OrdinalIgnoreCase)))
        {
            return false;
        }

        var a = candidate.CharacterA;
        var b = candidate.CharacterB;
        var location = candidate.Location;
        var motive = candidate.Motive;
        var dynamicItem = candidate.Dynamic;
        var primary = candidate.PrimaryWorld;
        var secondary = candidate.SecondaryWorld;

        return IsEntityCompatible(a, a, b, location, motive, dynamicItem, primary, secondary) &&
               IsEntityCompatible(b, a, b, location, motive, dynamicItem, primary, secondary) &&
               IsEntityCompatible(location, a, b, location, motive, dynamicItem, primary, secondary) &&
               IsEntityCompatible(motive, a, b, location, motive, dynamicItem, primary, secondary) &&
               IsEntityCompatible(dynamicItem, a, b, location, motive, dynamicItem, primary, secondary);
    }

    private static bool IsEntityCompatible(
        ConstraintEntity target,
        ConstraintEntity first,
        ConstraintEntity second,
        ConstraintEntity third,
        ConstraintEntity fourth,
        ConstraintEntity fifth,
        World primary,
        World? secondary)
    {
        foreach (var requiredTag in target.RequiredTags)
        {
            if (!IsWorldContextTag(requiredTag, primary, secondary) &&
                !IsProvidedByAnother(requiredTag, target, first, second, third, fourth, fifth))
            {
                return false;
            }
        }

        foreach (var excludedTag in target.ExcludedTags)
        {
            if (IsWorldContextTag(excludedTag, primary, secondary) ||
                IsProvidedByAnother(excludedTag, target, first, second, third, fourth, fifth))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsWorldContextTag(string tag, World primary, World? secondary)
    {
        if (MatchesPrefixedValue(tag, "world:", primary.Id) ||
            primary.Tags.Contains(tag, StringComparer.OrdinalIgnoreCase))
        {
            return true;
        }

        return secondary is not null &&
               (MatchesPrefixedValue(tag, "world:", secondary.Id) ||
                secondary.Tags.Contains(tag, StringComparer.OrdinalIgnoreCase));
    }

    private static bool IsProvidedByAnother(
        string tag,
        ConstraintEntity target,
        ConstraintEntity first,
        ConstraintEntity second,
        ConstraintEntity third,
        ConstraintEntity fourth,
        ConstraintEntity fifth)
    {
        return (!ReferenceEquals(target, first) && ProvidesTag(first, tag)) ||
               (!ReferenceEquals(target, second) && ProvidesTag(second, tag)) ||
               (!ReferenceEquals(target, third) && ProvidesTag(third, tag)) ||
               (!ReferenceEquals(target, fourth) && ProvidesTag(fourth, tag)) ||
               (!ReferenceEquals(target, fifth) && ProvidesTag(fifth, tag));
    }

    private static bool ProvidesTag(ConstraintEntity entity, string tag)
    {
        return entity.Tags.Contains(tag, StringComparer.OrdinalIgnoreCase) ||
               MatchesPrefixedValue(tag, "subgenre:", entity.Subgenre);
    }

    private static bool MatchesPrefixedValue(string value, string prefix, string expected)
    {
        return value.Length == prefix.Length + expected.Length &&
               value.AsSpan(0, prefix.Length).Equals(prefix.AsSpan(), StringComparison.OrdinalIgnoreCase) &&
               value.AsSpan(prefix.Length).Equals(expected.AsSpan(), StringComparison.OrdinalIgnoreCase);
    }
}
