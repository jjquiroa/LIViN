using Microsoft.Extensions.Options;
using Microsoft.Extensions.Logging;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.IO;

public sealed class PromptLoader(IOptions<PromptsOptions> options, ILogger<PromptLoader> logger)
{
    public async Task<string> LoadTranslationAsync(CancellationToken cancellationToken) =>
        await LoadAsync(options.Value.TranslationPath, cancellationToken);

    public async Task<string> LoadCurationAsync(CancellationToken cancellationToken)
    {
        string prompt = await LoadAsync(options.Value.CurationPath, cancellationToken);
        var p = options.Value.Parameters;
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
            throw new FileNotFoundException($"Prompt file not found: '{configuredPath}'.", path);

        string content = await File.ReadAllTextAsync(path, cancellationToken);
        // The source files supplied with the prototype begin with a model-selection metadata line.
        // Model selection belongs to Vllm options, so it is not sent as part of the system prompt.
        string firstLine = content.Split('\n', 2)[0].Trim();
        if (firstLine.StartsWith("Model:", StringComparison.OrdinalIgnoreCase))
        {
            int firstNewLine = content.IndexOf('\n');
            content = firstNewLine >= 0 ? content[(firstNewLine + 1)..] : string.Empty;
        }

        logger.LogInformation("Loaded prompt {PromptPath} ({CharacterCount:N0} chars)", path, content.Length);
        return content.Trim();
    }

    private static string ResolvePath(string path)
    {
        if (Path.IsPathRooted(path))
            return path;

        string current = Path.GetFullPath(path, Directory.GetCurrentDirectory());
        if (File.Exists(current))
            return current;

        return Path.GetFullPath(path, AppContext.BaseDirectory);
    }
}
