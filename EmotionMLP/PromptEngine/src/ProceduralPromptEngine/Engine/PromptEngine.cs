using ProceduralPromptEngine.Domain;
using ProceduralPromptEngine.Serialization;

namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Deterministic prompt generator. The two mode-specific raw spaces are independently
/// permuted and filtered, so a valid tuple is never emitted twice within one seed batch.
/// </summary>
public sealed class PromptEngine
{
    private const ulong SingleWorldSeedSalt = 0xA0761D6478BD642FUL;
    private const ulong CrossoverSeedSalt = 0xE7037ED1A0B428DBUL;
    private const ulong CrossoverPhaseSalt = 0x8EBC6AF09C88C6E3UL;

    private readonly SingleWorldCombinationSpace _singleWorldSpace;
    private readonly CrossoverCombinationSpace _crossoverSpace;
    private readonly CompatibilityValidator _compatibility = new();

    public ulong SingleWorldRawCapacity => _singleWorldSpace.RawSize;
    public ulong CrossoverRawCapacity => _crossoverSpace.RawSize;

    public PromptEngine(GeneratorCatalog catalog)
    {
        CatalogValidator.ValidateOrThrow(catalog);
        var snapshot = CatalogSnapshot.Create(catalog);
        _singleWorldSpace = new SingleWorldCombinationSpace(snapshot);
        _crossoverSpace = new CrossoverCombinationSpace(snapshot);

        if (_singleWorldSpace.RawSize == 0)
            throw new InvalidDataException("The catalog does not define any single-world combinations.");
        if (_crossoverSpace.RawSize == 0)
            throw new InvalidDataException("The catalog does not define any crossover combinations.");
    }

    /// <summary>
    /// Produces the beginning of a deterministic sequence.
    /// The requested count must be divisible by five for an exact 20% crossover ratio.
    /// </summary>
    public IEnumerable<GeneratedPrompt> Generate(ulong seed, long totalCount) =>
        GenerateRange(seed, 0, totalCount);

    /// <summary>
    /// Produces a contiguous range from the seed's global sequence. This permits callers
    /// to split a large output into non-overlapping chunks. Earlier valid selections are
    /// replayed to reconstruct both cursors, so resuming a late range is deterministic but
    /// costs time proportional to startIndex.
    /// </summary>
    public IEnumerable<GeneratedPrompt> GenerateRange(ulong seed, long startIndex, long count)
    {
        if (startIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(startIndex));
        if (count <= 0)
            throw new ArgumentOutOfRangeException(nameof(count), "count must be positive.");
        if (count % 5 != 0)
        {
            throw new ArgumentException(
                "For an exact 20% crossover ratio, count must be divisible by five.",
                nameof(count));
        }
        if (count > long.MaxValue - startIndex)
            throw new ArgumentOutOfRangeException(nameof(count), "The requested sequence range exceeds Int64 indexing.");

        var phase = (int)(SeedMixer.Mix(seed ^ CrossoverPhaseSalt) % 5UL);
        var singleCursor = new DeterministicIndexCursor(
            _singleWorldSpace.RawSize,
            SeedMixer.Mix(seed ^ SingleWorldSeedSalt));
        var crossoverCursor = new DeterministicIndexCursor(
            _crossoverSpace.RawSize,
            SeedMixer.Mix(seed ^ CrossoverSeedSalt));

        var firstCrossoverResidue = (5 - phase) % 5;
        var crossoverBeforeStart = startIndex <= firstCrossoverResidue
            ? 0L
            : 1L + ((startIndex - 1L - firstCrossoverResidue) / 5L);
        var singleBeforeStart = startIndex - crossoverBeforeStart;

        SkipCompatible(_singleWorldSpace, singleCursor, singleBeforeStart, "single-world");
        SkipCompatible(_crossoverSpace, crossoverCursor, crossoverBeforeStart, "crossover");

        for (long offset = 0; offset < count; offset++)
        {
            var index = startIndex + offset;
            var isCrossover = (((index % 5) + phase) % 5) == 0;
            var candidate = isCrossover
                ? NextCompatible(_crossoverSpace, crossoverCursor, "crossover")
                : NextCompatible(_singleWorldSpace, singleCursor, "single-world");

            yield return new GeneratedPrompt
            {
                Id = $"P-{seed:X16}-{index:D10}",
                Seed = seed,
                Index = index,
                Mode = isCrossover ? "crossover" : "single-world",
                PrimaryWorldId = candidate.PrimaryWorld.Id,
                SecondaryWorldId = candidate.SecondaryWorld?.Id,
                CharacterAId = candidate.CharacterA.Id,
                CharacterBId = candidate.CharacterB.Id,
                LocationId = candidate.Location.Id,
                MotiveId = candidate.Motive.Id,
                DynamicId = candidate.Dynamic.Id,
                Prompt = PromptRenderer.Render(candidate)
            };
        }
    }

    private void SkipCompatible(
        SingleWorldCombinationSpace space,
        DeterministicIndexCursor cursor,
        long validCount,
        string mode)
    {
        for (long i = 0; i < validCount; i++)
            _ = NextCompatible(space, cursor, mode);
    }

    private void SkipCompatible(
        CrossoverCombinationSpace space,
        DeterministicIndexCursor cursor,
        long validCount,
        string mode)
    {
        for (long i = 0; i < validCount; i++)
            _ = NextCompatible(space, cursor, mode);
    }

    private CombinationCandidate NextCompatible(
        SingleWorldCombinationSpace space,
        DeterministicIndexCursor cursor,
        string mode)
    {
        while (cursor.TryNext(out var rawIndex))
        {
            var candidate = space.Decode(rawIndex);
            if (_compatibility.IsCompatible(candidate))
                return candidate;
        }

        throw new InvalidOperationException(
            $"The {mode} combination space was exhausted before the requested batch was complete. " +
            "Add compatible catalog entries or reduce the requested batch size.");
    }

    private CombinationCandidate NextCompatible(
        CrossoverCombinationSpace space,
        DeterministicIndexCursor cursor,
        string mode)
    {
        while (cursor.TryNext(out var rawIndex))
        {
            var candidate = space.Decode(rawIndex);
            if (_compatibility.IsCompatible(candidate))
                return candidate;
        }

        throw new InvalidOperationException(
            $"The {mode} combination space was exhausted before the requested batch was complete. " +
            "Add compatible catalog entries or reduce the requested batch size.");
    }
}
