namespace PromptCurator.Configuration;

public sealed class HuggingFaceOptions
{
    public const string SectionName = "HuggingFace";

    public string RepoId { get; set; } = "";
    public string Revision { get; set; } = "main";
    public string RepoType { get; set; } = "dataset";

    // Kaggle secrets are read through kaggle_secrets.UserSecretsClient in a short-lived
    // Python child process. The token itself is never written to appsettings or logs.
    public bool UseKaggleSecrets { get; set; } = true;
    public string KaggleSecretName { get; set; } = "HF_TOKEN";
    public string PythonExecutable { get; set; } = "python";

    // Optional fallback, intended for .NET User Secrets or a protected configuration provider.
    public string Token { get; set; } = "";

    // Official Hugging Face CLI executable. It handles LFS/Xet and commit creation.
    public string CliExecutable { get; set; } = "hf";
}
