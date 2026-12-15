namespace PromptCurator.Configuration;

public sealed class VllmOptions
{
    public const string SectionName = "Vllm";
    public VllmPhaseOptions Translation { get; set; } = new();
    public VllmPhaseOptions Curation { get; set; } = new();
}

public sealed class VllmPhaseOptions
{
    public string Model { get; set; } = "";
    public string BaseUrl { get; set; } = "";
    public string ApiKey { get; set; } = "";
    public double Temperature { get; set; } = 0.2;
    public int MaxTokens { get; set; } = 1024;
    public bool UseJsonResponseFormat { get; set; }
}
