namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>Reads HF_TOKEN first and the CLI token fallback second.</summary>
public sealed class HuggingFaceTokenProvider(string? cliToken)
{
    public string GetRequiredToken()
    {
        string? token = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrWhiteSpace(token)) return token.Trim();
        if (!string.IsNullOrWhiteSpace(cliToken)) return cliToken.Trim();
        throw new InvalidOperationException(
            "Hugging Face token not found. Set HF_TOKEN in the environment or supply --token.");
    }
}
