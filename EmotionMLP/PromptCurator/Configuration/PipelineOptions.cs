namespace PromptCurator.Configuration;

public sealed class PipelineOptions
{
    public const string SectionName = "Pipeline";
    public int UploadEveryRecords { get; set; } = 25_000;
    public int UploadIntervalMinutes { get; set; } = 30;
    public int UploadShardRecords { get; set; } = 25_000;
    public int MaxOutputRepairAttempts { get; set; } = 2;
    public int SqliteBusyTimeoutSeconds { get; set; } = 60;
    public int WriterQueueCapacity { get; set; } = 4096;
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
