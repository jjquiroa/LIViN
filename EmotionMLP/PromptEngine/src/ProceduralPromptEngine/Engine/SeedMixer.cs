namespace ProceduralPromptEngine.Engine;

/// <summary>
/// Stable SplitMix64 finalizer. It is deliberately specified here rather than delegated
/// to System.Random, whose implementation is not a persistence contract across runtimes.
/// </summary>
internal static class SeedMixer
{
    public static ulong Mix(ulong value)
    {
        unchecked
        {
            value += 0x9E3779B97F4A7C15UL;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }
}
