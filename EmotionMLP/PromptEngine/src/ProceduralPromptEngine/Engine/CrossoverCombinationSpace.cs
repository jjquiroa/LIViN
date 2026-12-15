using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Flat mixed-radix space over ordered distinct world pairs. Character A and the setting
/// belong to the primary world; character B belongs to the secondary world.
/// </summary>
internal sealed class CrossoverCombinationSpace
{
    private sealed record WorldPairSlice(
        World Primary,
        World Secondary,
        Dynamic[] Dynamics,
        ulong Start,
        ulong Size);

    private readonly WorldPairSlice[] _slices;

    public ulong RawSize { get; }

    public CrossoverCombinationSpace(GeneratorCatalog catalog)
    {
        var dynamics = catalog.Dynamics
            .Where(static item => item.SupportsCrossover)
            .ToArray();

        var selectedSlices = new List<WorldPairSlice>();
        ulong offset = 0;

        if (dynamics.Length > 0)
        {
            foreach (var primary in catalog.Worlds)
            {
                foreach (var secondary in catalog.Worlds)
                {
                    if (ReferenceEquals(primary, secondary) || primary.Id == secondary.Id)
                        continue;

                    if (primary.Characters.Length == 0 || secondary.Characters.Length == 0 ||
                        primary.Locations.Length == 0 || primary.Motives.Length == 0)
                    {
                        continue;
                    }

                    var size = Product(
                        (ulong)primary.Characters.Length,
                        (ulong)secondary.Characters.Length,
                        (ulong)primary.Locations.Length,
                        (ulong)primary.Motives.Length,
                        (ulong)dynamics.Length);

                    selectedSlices.Add(new WorldPairSlice(primary, secondary, dynamics, offset, size));
                    offset = checked(offset + size);
                }
            }
        }

        _slices = selectedSlices.ToArray();
        RawSize = offset;
    }

    public CombinationCandidate Decode(ulong rawIndex)
    {
        if (rawIndex >= RawSize)
            throw new ArgumentOutOfRangeException(nameof(rawIndex));

        var slice = FindSlice(rawIndex);
        var local = rawIndex - slice.Start;

        var dynamicIndex = (int)(local % (ulong)slice.Dynamics.Length);
        local /= (ulong)slice.Dynamics.Length;

        var motiveIndex = (int)(local % (ulong)slice.Primary.Motives.Length);
        local /= (ulong)slice.Primary.Motives.Length;

        var locationIndex = (int)(local % (ulong)slice.Primary.Locations.Length);
        local /= (ulong)slice.Primary.Locations.Length;

        var characterBIndex = (int)(local % (ulong)slice.Secondary.Characters.Length);
        local /= (ulong)slice.Secondary.Characters.Length;
        var characterAIndex = (int)local;

        return new CombinationCandidate(
            slice.Primary,
            slice.Secondary,
            slice.Primary.Characters[characterAIndex],
            slice.Secondary.Characters[characterBIndex],
            slice.Primary.Locations[locationIndex],
            slice.Primary.Motives[motiveIndex],
            slice.Dynamics[dynamicIndex]);
    }

    private WorldPairSlice FindSlice(ulong rawIndex)
    {
        var low = 0;
        var high = _slices.Length - 1;

        while (low <= high)
        {
            var middle = low + ((high - low) / 2);
            var slice = _slices[middle];
            if (rawIndex < slice.Start)
                high = middle - 1;
            else if (rawIndex >= slice.Start + slice.Size)
                low = middle + 1;
            else
                return slice;
        }

        throw new InvalidOperationException("The raw index did not belong to a crossover slice.");
    }

    private static ulong Product(params ulong[] factors)
    {
        ulong result = 1;
        foreach (var factor in factors)
            result = checked(result * factor);
        return result;
    }
}
