namespace PromptCurator.Configuration;

public sealed class HuggingFaceOptions
{
    public const string SectionName = "HuggingFace";

    public string RepoId { get; set; } = "";
    public string Revision { get; set; } = "main";
    public string RepoType { get; set; } = "dataset";
    public string PythonExecutable { get; set; } = "python";
    public string WorkerScript { get; set; } = "Infrastructure/HuggingFace/hf_worker.py";
    public int CommitRetries { get; set; } = 5;
}

public sealed class DatasetOptions
{
    public const string SectionName = "Dataset";

    public string RepoId { get; set; } = "";
    public string FilePathInRepo { get; set; } = "";
    public string Revision { get; set; } = "main";
    public string TranslationOutputRoot { get; set; } = "data_translated";
    public string CurationOutputRoot { get; set; } = "data_cleaned";
    public string CheckpointRoot { get; set; } = ".promptcurator/v1";
    public string TemporaryDirectory { get; set; } = "";
}

public sealed class PipelineOptions
{
    public const string SectionName = "Pipeline";

    // Each checkpoint is one immutable JSONL shard plus one manifest update in a single Hub commit.
    public int CheckpointEveryRecords { get; set; } = 2_500;
    public int CheckpointIntervalMinutes { get; set; } = 10;
    public int MaxShardBytes { get; set; } = 256 * 1024 * 1024;
    public int MaxOutputRepairAttempts { get; set; } = 2;
    public int MaxRuntimeMinutes { get; set; } = 0;
}

public sealed class PromptsOptions
{
    public const string SectionName = "Prompts";
    public string TranslationPath { get; set; } = "Prompts/translation_prompt_data.txt";
    public string CurationPath { get; set; } = "Prompts/curation_prompt_data.txt";
    public CurationParameters Parameters { get; set; } = new();
}

public sealed class CurationParameters
{
    public string WorldLogic { get; set; } = "AUTO";
    public string BridgeFamily { get; set; } = "AUTO";
    public string UnusualityLevel { get; set; } = "MEDIUM";
    public string Tone { get; set; } = "AUTO";
    public string DetailFocus { get; set; } = "MIXED";
    public string EndingHook { get; set; } = "AUTO";
    public string RecentlyUsedMechanisms { get; set; } = "NONE";
    public string DetailDensity { get; set; } = "RICH";
}

public sealed class VllmOptions
{
    public const string SectionName = "Vllm";
    public VllmPhaseOptions Translation { get; set; } = new();
    public VllmPhaseOptions Curation { get; set; } = new();
}

public sealed class VllmPhaseOptions
{
    public string Model { get; set; } = "";
    // Optional operator-supplied immutable model revision/weights identifier for run identity.
    public string ModelRevision { get; set; } = "";
    public string BaseUrl { get; set; } = "";
    public string ApiKey { get; set; } = "";
    public double Temperature { get; set; } = 0.2;
    public int MaxTokens { get; set; } = 1024;
    public bool UseJsonResponseFormat { get; set; }
}

public sealed class HardwareOptions
{
    public const string SectionName = "Hardware";
    public string DefaultProfile { get; set; } = "gpu";
    public Dictionary<string, HardwareProfileOptions> Profiles { get; set; } = new(StringComparer.OrdinalIgnoreCase);
}

public sealed class HardwareProfileOptions
{
    public int TranslationConcurrency { get; set; } = 4;
    public int CurationConcurrency { get; set; } = 2;
    public int RequestTimeoutSeconds { get; set; } = 600;
    public int MaxRetries { get; set; } = 5;
    public bool AllowTranslation { get; set; } = true;
    public bool AllowCuration { get; set; } = true;
    public bool RequiresAccelerator { get; set; } = true;
}

public sealed record RuntimeSelection(
    string HardwareName,
    int? Limit,
    int? MaxRuntimeMinutes,
    string? CliToken);

public sealed class RuntimeProfile
{
    public required string Name { get; init; }
    public required int TranslationConcurrency { get; init; }
    public required int CurationConcurrency { get; init; }
    public required int RequestTimeoutSeconds { get; init; }
    public required int MaxRetries { get; init; }
    public required bool AllowTranslation { get; init; }
    public required bool AllowCuration { get; init; }
    public required bool RequiresAccelerator { get; init; }

    public static RuntimeProfile Create(HardwareOptions options, RuntimeSelection selection)
    {
        var pair = options.Profiles.FirstOrDefault(x =>
            string.Equals(x.Key, selection.HardwareName, StringComparison.OrdinalIgnoreCase));

        if (pair.Value is null)
            throw new InvalidOperationException($"Hardware profile '{selection.HardwareName}' is not configured.");

        var profile = pair.Value;
        return new RuntimeProfile
        {
            Name = pair.Key,
            TranslationConcurrency = profile.TranslationConcurrency,
            CurationConcurrency = profile.CurationConcurrency,
            RequestTimeoutSeconds = profile.RequestTimeoutSeconds,
            MaxRetries = profile.MaxRetries,
            AllowTranslation = profile.AllowTranslation,
            AllowCuration = profile.AllowCuration,
            RequiresAccelerator = profile.RequiresAccelerator
        };
    }
}
