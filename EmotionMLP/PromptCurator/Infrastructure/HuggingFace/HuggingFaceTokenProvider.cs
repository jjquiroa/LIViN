namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>Resolves HF_TOKEN first and the explicit CLI token second.</summary>
public sealed class HuggingFaceTokenProvider(string? cliToken)
{
    public string GetRequiredToken()
    {
        string? environmentToken = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrWhiteSpace(environmentToken))
            return environmentToken.Trim();

        if (!string.IsNullOrWhiteSpace(cliToken))
            return cliToken.Trim();

        throw new InvalidOperationException(
            "Hugging Face token not found. Set the HF_TOKEN environment variable " +
            "or supply --token on the CLI.");
    }
}
