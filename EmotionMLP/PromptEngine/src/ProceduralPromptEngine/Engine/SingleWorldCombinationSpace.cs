using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Flat mixed-radix space for (world, ordered distinct character pair, location, motive, dynamic).
/// No Cartesian product is materialized.
/// </summary>
internal sealed class SingleWorldCombinationSpace
{
    private sealed record WorldSlice(
        World World,
        Dynamic[] Dynamics,
        ulong Start,
        ulong Size);

    private readonly WorldSlice[] _slices;

    public ulong RawSize { get; }

    public SingleWorldCombinationSpace(GeneratorCatalog catalog)
    {
        var selectedSlices = new List<WorldSlice>();
        var dynamics = catalog.Dynamics
            .Where(static item => item.SupportsSingleWorld)
            .ToArray();
        ulong offset = 0;

        foreach (var world in catalog.Worlds)
        {

            if (world.Characters.Length < 2 || world.Locations.Length == 0 ||
                world.Motives.Length == 0 || dynamics.Length == 0)
            {
                continue;
            }

            var orderedCharacterPairs = checked((ulong)world.Characters.Length * (ulong)(world.Characters.Length - 1));
            var size = Product(
                orderedCharacterPairs,
                (ulong)world.Locations.Length,
                (ulong)world.Motives.Length,
                (ulong)dynamics.Length);

            selectedSlices.Add(new WorldSlice(world, dynamics, offset, size));
            offset = checked(offset + size);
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

        var motiveIndex = (int)(local % (ulong)slice.World.Motives.Length);
        local /= (ulong)slice.World.Motives.Length;

        var locationIndex = (int)(local % (ulong)slice.World.Locations.Length);
        local /= (ulong)slice.World.Locations.Length;

        var characterCount = slice.World.Characters.Length;
        var compressedCharacterB = (int)(local % (ulong)(characterCount - 1));
        var characterAIndex = (int)(local / (ulong)(characterCount - 1));
        var characterBIndex = compressedCharacterB >= characterAIndex
            ? compressedCharacterB + 1
            : compressedCharacterB;

        return new CombinationCandidate(
            slice.World,
            null,
            slice.World.Characters[characterAIndex],
            slice.World.Characters[characterBIndex],
            slice.World.Locations[locationIndex],
            slice.World.Motives[motiveIndex],
            slice.Dynamics[dynamicIndex]);
    }

    private WorldSlice FindSlice(ulong rawIndex)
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

        throw new InvalidOperationException("The raw index did not belong to a world slice.");
    }

    private static ulong Product(params ulong[] factors)
    {
        ulong result = 1;
        foreach (var factor in factors)
            result = checked(result * factor);
        return result;
    }
}
