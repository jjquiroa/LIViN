namespace PromptCurator.Configuration;

public sealed class DatasetOptions
{
    public const string SectionName = "Dataset";

    public string RepoId { get; set; } = "";
    public string FilePathInRepo { get; set; } = "";
    public string RawPath { get; set; } = "";
    public string TranslatedPath { get; set; } = "";
    public string CuratedPath { get; set; } = "";
    public string WorkDirectory { get; set; } = "";
    public string StateDatabasePath { get; set; } = "";
    public int DownloadTimeoutMinutes { get; set; } = 90;
}
