namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Visits every integer in [0, size) exactly once, in a seed-dependent order.
/// The affine map is a permutation iff gcd(multiplier, size) == 1.
/// </summary>
internal sealed class DeterministicIndexCursor
{
    private readonly ulong _size;
    private readonly ulong _multiplier;
    private readonly ulong _offset;
    private ulong _visited;

    public DeterministicIndexCursor(ulong size, ulong seed)
    {
        if (size == 0)
            throw new ArgumentOutOfRangeException(nameof(size), "The index space cannot be empty.");

        _size = size;
        _offset = SeedMixer.Mix(seed ^ 0xD1B54A32D192ED03UL) % size;

        var candidate = SeedMixer.Mix(seed ^ 0x94D049BB133111EBUL) % size;
        if (candidate == 0)
            candidate = 1;

        while (GreatestCommonDivisor(candidate, size) != 1)
        {
            candidate++;
            if (candidate >= size)
                candidate = 1;
        }

        _multiplier = candidate;
    }

    public bool TryNext(out ulong index)
    {
        if (_visited >= _size)
        {
            index = 0;
            return false;
        }

        // UInt128 prevents overflow before the modulo operation.
        var value = ((UInt128)_multiplier * _visited + _offset) % _size;
        index = (ulong)value;
        _visited++;
        return true;
    }

    private static ulong GreatestCommonDivisor(ulong left, ulong right)
    {
        while (right != 0)
        {
            var remainder = left % right;
            left = right;
            right = remainder;
        }

        return left;
    }
}
