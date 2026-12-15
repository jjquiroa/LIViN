namespace PromptCurator.Configuration;

public sealed class HardwareOptions
{
    public const string SectionName = "Hardware";
    public string DefaultProfile { get; set; } = "gpu";
    public Dictionary<string, HardwareProfileOptions> Profiles { get; set; } = new(StringComparer.OrdinalIgnoreCase);
}

public sealed class HardwareProfileOptions
{
    public string TranslationBaseUrl { get; set; } = "";
    public string CurationBaseUrl { get; set; } = "";
    public int TranslationConcurrency { get; set; } = 4;
    public int CurationConcurrency { get; set; } = 2;

    // Number of completed SQLite rows grouped into one durable writer transaction.
    // vLLM performs GPU/TPU continuous batching independently on the server.
    public int BatchSize { get; set; } = 128;

    public int RequestTimeoutSeconds { get; set; } = 600;
    public int MaxRetries { get; set; } = 5;
    public bool AllowCuration { get; set; } = true;
}

public sealed record RuntimeSelection(string HardwareName, int? Limit)
{
    public string RunId => Limit is null ? "full" : $"limit-{Limit.Value}";
}

public sealed class RuntimeProfile
{
    public required string Name { get; init; }
    public required string TranslationBaseUrl { get; init; }
    public required string CurationBaseUrl { get; init; }
    public required int TranslationConcurrency { get; init; }
    public required int CurationConcurrency { get; init; }
    public required int CheckpointBatchSize { get; init; }
    public required int RequestTimeoutSeconds { get; init; }
    public required int MaxRetries { get; init; }
    public required bool AllowCuration { get; init; }
    public int MaxConnectionsPerServer => Math.Max(TranslationConcurrency, CurationConcurrency) + 4;

    public static RuntimeProfile Create(HardwareOptions options, RuntimeSelection selection, VllmOptions vllm)
    {
        var pair = options.Profiles.FirstOrDefault(x =>
            string.Equals(x.Key, selection.HardwareName, StringComparison.OrdinalIgnoreCase));

        if (pair.Value is null)
            throw new InvalidOperationException($"Hardware profile '{selection.HardwareName}' does not exist in appsettings.json.");

        var p = pair.Value;
        return new RuntimeProfile
        {
            Name = pair.Key,
            TranslationBaseUrl = FirstNonEmpty(p.TranslationBaseUrl, vllm.Translation.BaseUrl),
            CurationBaseUrl = FirstNonEmpty(p.CurationBaseUrl, vllm.Curation.BaseUrl),
            TranslationConcurrency = p.TranslationConcurrency,
            CurationConcurrency = p.CurationConcurrency,
            CheckpointBatchSize = p.BatchSize,
            RequestTimeoutSeconds = p.RequestTimeoutSeconds,
            MaxRetries = p.MaxRetries,
            AllowCuration = p.AllowCuration
        };
    }

    private static string FirstNonEmpty(string preferred, string fallback) =>
        string.IsNullOrWhiteSpace(preferred) ? fallback : preferred;
}
