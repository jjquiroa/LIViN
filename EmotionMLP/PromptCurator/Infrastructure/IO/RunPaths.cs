using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.IO;

public sealed class RunPaths
{
    public string RawPath { get; }
    public string TranslatedPath { get; }
    public string CuratedPath { get; }
    public string WorkDirectory { get; }

    public RunPaths(IOptions<DatasetOptions> options, RuntimeSelection selection)
    {
        var dataset = options.Value;
        RawPath = ApplyLimitSuffix(dataset.RawPath, selection.Limit);
        TranslatedPath = ApplyLimitSuffix(dataset.TranslatedPath, selection.Limit);
        CuratedPath = ApplyLimitSuffix(dataset.CuratedPath, selection.Limit);
        WorkDirectory = Path.Combine(Path.GetFullPath(dataset.WorkDirectory), selection.RunId);
        Directory.CreateDirectory(WorkDirectory);
    }

    private static string ApplyLimitSuffix(string path, int? limit)
    {
        if (limit is null)
            return Path.GetFullPath(path);

        string full = Path.GetFullPath(path);
        string directory = Path.GetDirectoryName(full)!;
        string name = Path.GetFileNameWithoutExtension(full);
        string extension = Path.GetExtension(full);
        return Path.Combine(directory, $"{name}.limit-{limit.Value}{extension}");
    }
}
