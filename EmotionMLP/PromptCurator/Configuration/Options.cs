using PromptCurator.Domain;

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
    public int CheckpointEveryRecords { get; set; } = 2500;
    public int CheckpointIntervalMinutes { get; set; } = 10;
    public int MaxShardBytes { get; set; } = 256 * 1024 * 1024;
    public int MaxOutputRepairAttempts { get; set; } = 2;
    public int MaxRuntimeMinutes { get; set; }
}

public sealed class PromptsOptions
{
    public const string SectionName = "Prompts";
    public string TranslationPath { get; set; } = "prompts/translation_prompt_data.txt";
    public string CurationPath { get; set; } = "prompts/curation_prompt_data.txt";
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
    public bool ManageLocalServer { get; set; } = true;
    public bool AutoInstall { get; set; }
    public string BootstrapPythonExecutable { get; set; } = "python3";
    public string PythonExecutable { get; set; } = ".promptcurator/vllm-env/bin/python";
    public string VllmExecutable { get; set; } = ".promptcurator/vllm-env/bin/vllm";
    public string EnvironmentDirectory { get; set; } = ".promptcurator/vllm-env";
    public string ModelCacheDirectory { get; set; } = ".promptcurator/models";
    public string LogDirectory { get; set; } = ".promptcurator/logs";
    public string PythonVersion { get; set; } = "3.12";
    public int StartupTimeoutSeconds { get; set; } = 1800;
    public int ShutdownTimeoutSeconds { get; set; } = 30;
    public int MetricsPollIntervalSeconds { get; set; } = 10;
    public VllmPhaseOptions Translation { get; set; } = new();
    public VllmPhaseOptions Curation { get; set; } = new();
}

public sealed class VllmPhaseOptions
{
    public string Model { get; set; } = "";
    public string ModelRevision { get; set; } = "";
    public string BaseUrl { get; set; } = "";
    public string ApiKey { get; set; } = "";
    public double Temperature { get; set; } = 0.2;
    public int MaxTokens { get; set; } = 1024;
    public bool UseJsonResponseFormat { get; set; }
    public int MaxConcurrentRequests { get; set; } = 16;
    public int MaxNumSeqs { get; set; } = 32;
    public int MaxNumBatchedTokens { get; set; } = 8192;
    public int MaxNumQueuedRequests { get; set; } = 64;
    public int MaxModelLen { get; set; } = -1;
    public int TensorParallelSize { get; set; }
    public int CpuOffloadGb { get; set; }
    public double? GpuMemoryUtilization { get; set; }
    public bool EnablePrefixCaching { get; set; } = true;
    public bool EnableChunkedPrefill { get; set; } = true;
    public bool TrustRemoteCode { get; set; }
    public bool DisableThinking { get; set; }
    public string ReasoningEffort { get; set; } = "";
}

public sealed class HardwareOptions
{
    public const string SectionName = "Hardware";
    public string DefaultProfile { get; set; } = "auto";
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
        string name = selection.HardwareName;
        if (string.Equals(name, "auto", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("Hardware selection must be resolved before creating RuntimeProfile.");

        var pair = options.Profiles.FirstOrDefault(x =>
            string.Equals(x.Key, name, StringComparison.OrdinalIgnoreCase));
        if (pair.Value is null)
            throw new InvalidOperationException($"Hardware profile '{name}' is not configured.");

        HardwareProfileOptions p = pair.Value;
        return new RuntimeProfile
        {
            Name = pair.Key,
            TranslationConcurrency = p.TranslationConcurrency,
            CurationConcurrency = p.CurationConcurrency,
            RequestTimeoutSeconds = p.RequestTimeoutSeconds,
            MaxRetries = p.MaxRetries,
            AllowTranslation = p.AllowTranslation,
            AllowCuration = p.AllowCuration,
            RequiresAccelerator = p.RequiresAccelerator
        };
    }
}

public sealed record HardwareInfo(
    string Backend,
    string OperatingSystem,
    string Architecture,
    int CpuThreads,
    long RamBytes,
    IReadOnlyList<AcceleratorInfo> Devices)
{
    public int DeviceCount => Devices.Count;
    public bool HasAccelerator => Backend is "cuda" or "rocm" or "xpu" or "tpu" or "tpu-torch" or "metal";
    public string ProfileName => Backend.StartsWith("tpu", StringComparison.Ordinal) ? "tpu" : HasAccelerator ? "gpu" : "cpu";
}

public sealed record AcceleratorInfo(string Name, long TotalMemoryBytes, long FreeMemoryBytes);
