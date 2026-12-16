using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.IO;

public sealed class PromptLoader(IOptions<PromptsOptions> options, ILogger<PromptLoader> logger)
{
    public Task<string> LoadTranslationAsync(CancellationToken cancellationToken) =>
        LoadAsync(options.Value.TranslationPath, cancellationToken);

    public async Task<string> LoadCurationAsync(CancellationToken cancellationToken)
    {
        string prompt = await LoadAsync(options.Value.CurationPath, cancellationToken);
        CurationParameters p = options.Value.Parameters;
        return prompt
            .Replace("{WORLD_LOGIC}", p.WorldLogic, StringComparison.Ordinal)
            .Replace("{BRIDGE_FAMILY}", p.BridgeFamily, StringComparison.Ordinal)
            .Replace("{UNUSUALITY_LEVEL}", p.UnusualityLevel, StringComparison.Ordinal)
            .Replace("{TONE}", p.Tone, StringComparison.Ordinal)
            .Replace("{DETAIL_FOCUS}", p.DetailFocus, StringComparison.Ordinal)
            .Replace("{ENDING_HOOK}", p.EndingHook, StringComparison.Ordinal)
            .Replace("{RECENTLY_USED_MECHANISMS}", p.RecentlyUsedMechanisms, StringComparison.Ordinal)
            .Replace("{DETAIL_DENSITY}", p.DetailDensity, StringComparison.Ordinal);
    }

    private async Task<string> LoadAsync(string configuredPath, CancellationToken cancellationToken)
    {
        string path = ResolvePath(configuredPath);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Prompt file not found: '{configuredPath}'. Add the configured prompt file.", path);

        string content = await File.ReadAllTextAsync(path, cancellationToken);
        int newline = content.IndexOf('\n');
        string firstLine = (newline >= 0 ? content[..newline] : content).Trim();
        if (firstLine.StartsWith("Model:", StringComparison.OrdinalIgnoreCase))
            content = newline >= 0 ? content[(newline + 1)..] : string.Empty;

        logger.LogInformation("Loaded prompt {PromptFile}; characters={Characters:N0}.", Path.GetFileName(path), content.Length);
        return content.Trim();
    }

    private static string ResolvePath(string path)
    {
        if (Path.IsPathRooted(path)) return path;
        string appPath = Path.GetFullPath(path, AppContext.BaseDirectory);
        if (File.Exists(appPath)) return appPath;
        return Path.GetFullPath(path, Directory.GetCurrentDirectory());
    }
}
