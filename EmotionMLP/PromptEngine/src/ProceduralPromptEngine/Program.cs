using System.Globalization;
using ProceduralPromptEngine.Engine;
using ProceduralPromptEngine.Output;
using ProceduralPromptEngine.Serialization;

if (args.Length > 0 && args[0] == "--self-test")
{
    try
    {
        var catalogPath = args.Length > 1 ? args[1] : "data/catalog.json";
        var catalog = await CatalogLoader.LoadAsync(catalogPath);
        var engine = new PromptEngine(catalog);
        const ulong seed = 0x5EED_2026UL;
        const long sampleCount = 1_000;

        var firstRun = engine.Generate(seed, sampleCount).ToArray();
        var secondRun = engine.Generate(seed, sampleCount).ToArray();
        if (!firstRun.Select(static item => item.Prompt).SequenceEqual(secondRun.Select(static item => item.Prompt)))
            throw new InvalidOperationException("Determinism test failed: identical seed/catalog produced different prompts.");

        if (firstRun.Select(static item => item.Prompt).Distinct(StringComparer.Ordinal).Count() != sampleCount)
            throw new InvalidOperationException("Uniqueness test failed: duplicate prompt text detected in the sample.");
        if (firstRun.Select(static item => item.Id).Distinct(StringComparer.Ordinal).Count() != sampleCount)
            throw new InvalidOperationException("Uniqueness test failed: duplicate output IDs detected in the sample.");
        if (firstRun.Any(static item => item.CharacterAId == item.CharacterBId))
            throw new InvalidOperationException("Character-pair test failed: a prompt selected the same character twice.");
        if (firstRun.Any(static item => item.Mode == "crossover" &&
                (item.SecondaryWorldId is null || item.PrimaryWorldId == item.SecondaryWorldId)))
            throw new InvalidOperationException("Crossover test failed: both characters must belong to different worlds.");
        if (firstRun.Any(static item => item.Mode == "single-world" && item.SecondaryWorldId is not null))
            throw new InvalidOperationException("Single-world test failed: it unexpectedly contains a secondary world.");

        var crossoverCount = firstRun.Count(static item => item.Mode == "crossover");
        if (crossoverCount != sampleCount / 5)
            throw new InvalidOperationException($"Crossover ratio test failed: expected {sampleCount / 5}, received {crossoverCount}.");

        var longerRun = engine.Generate(seed, sampleCount + 100).ToArray();
        var resumedRun = engine.GenerateRange(seed, sampleCount, 100).ToArray();
        if (!longerRun.Skip((int)sampleCount).Select(static item => item.Prompt)
            .SequenceEqual(resumedRun.Select(static item => item.Prompt)))
            throw new InvalidOperationException("Range test failed: resumed segment differs from the full sequence.");

        Console.WriteLine("SELF-TEST PASSED");
        Console.WriteLine($"Determinism: {sampleCount:N0} prompts reproduced exactly.");
        Console.WriteLine($"Prompt and ID uniqueness: {sampleCount:N0} distinct records.");
        Console.WriteLine("Character-pair and world-separation checks: passed.");
        Console.WriteLine($"Crossover ratio: {crossoverCount:N0}/{sampleCount:N0} (20%).");
        Console.WriteLine("Range continuity: resumed segment matches the full sequence.");
        return 0;
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine("Self-test failed:");
        Console.Error.WriteLine(exception.Message);
        return 1;
    }
}

if (args.Length > 0 && (args[0] is "--help" or "-h"))
{
    Console.WriteLine("ProceduralPromptEngine (.NET 10)");
    Console.WriteLine("Usage:");
    Console.WriteLine("  dotnet run -- [catalog.json] [output.jsonl] [seed] [count] [startIndex]");
    Console.WriteLine("  dotnet run -- --self-test [catalog.json]");
    Console.WriteLine();
    Console.WriteLine("Defaults: data/catalog.json output/prompts.jsonl 20261128 1500000");
    Console.WriteLine("The count must be divisible by five for an exact 20% crossover ratio.");
    return 0;
}

try
{
    var catalogPath = args.Length > 0 ? args[0] : "data/catalog.json";
    var outputPath = args.Length > 1 ? args[1] : "output/prompts.jsonl";
    var seed = args.Length > 2
        ? ulong.Parse(args[2], NumberStyles.Integer, CultureInfo.InvariantCulture)
        : 20261128UL;
    var count = args.Length > 3
        ? long.Parse(args[3], NumberStyles.Integer, CultureInfo.InvariantCulture)
        : 1_500_000L;
    var startIndex = args.Length > 4
        ? long.Parse(args[4], NumberStyles.Integer, CultureInfo.InvariantCulture)
        : 0L;

    Console.WriteLine($"Loading catalog: {Path.GetFullPath(catalogPath)}");
    var catalog = await CatalogLoader.LoadAsync(catalogPath);
    var engine = new PromptEngine(catalog);

    Console.WriteLine($"Worlds: {catalog.Worlds.Length}");
    Console.WriteLine($"Characters: {catalog.Worlds.Sum(static world => world.Characters.Length)}");
    Console.WriteLine($"Locations: {catalog.Worlds.Sum(static world => world.Locations.Length)}");
    Console.WriteLine($"Motives: {catalog.Worlds.Sum(static world => world.Motives.Length)}");
    Console.WriteLine($"Dynamics: {catalog.Dynamics.Length}");
    Console.WriteLine($"Single-world raw capacity: {engine.SingleWorldRawCapacity:N0}");
    Console.WriteLine($"Crossover raw capacity: {engine.CrossoverRawCapacity:N0}");
    Console.WriteLine($"Seed: {seed}");
    Console.WriteLine($"Requested prompts: {count:N0}");
    Console.WriteLine($"Sequence start index: {startIndex:N0}");

    await JsonLinesWriter.WriteAsync(engine, outputPath, seed, count, startIndex);

    Console.WriteLine($"Completed: {Path.GetFullPath(outputPath)}");
    Console.WriteLine($"Single-world prompts: {count - (count / 5):N0}");
    Console.WriteLine($"Crossover prompts: {(count / 5):N0}");
    return 0;
}
catch (Exception exception)
{
    Console.Error.WriteLine("Generation failed:");
    Console.Error.WriteLine(exception.Message);
    return 1;
}
