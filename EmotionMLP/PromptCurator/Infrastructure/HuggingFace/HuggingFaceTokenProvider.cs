using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.HuggingFace;

public sealed class HuggingFaceTokenProvider(
    IOptions<HuggingFaceOptions> options,
    ILogger<HuggingFaceTokenProvider> logger)
{
    private string? _cachedToken;
    private readonly SemaphoreSlim _gate = new(1, 1);

    public async Task<string> GetRequiredTokenAsync(CancellationToken cancellationToken)
    {
        if (!string.IsNullOrWhiteSpace(_cachedToken))
            return _cachedToken;

        await _gate.WaitAsync(cancellationToken);
        try
        {
            if (!string.IsNullOrWhiteSpace(_cachedToken))
                return _cachedToken;

            HuggingFaceOptions settings = options.Value;
            if (settings.UseKaggleSecrets && !string.IsNullOrWhiteSpace(settings.KaggleSecretName))
            {
                string? kaggleToken = await TryReadKaggleSecretAsync(settings, cancellationToken);
                if (!string.IsNullOrWhiteSpace(kaggleToken))
                    return _cachedToken = kaggleToken.Trim();
            }

            // Locally this can be supplied with:
            // dotnet user-secrets set "HuggingFace:Token" "hf_..."
            // appsettings.json intentionally contains an empty value.
            if (!string.IsNullOrWhiteSpace(settings.Token))
                return _cachedToken = settings.Token.Trim();

            throw new InvalidOperationException(
                "Hugging Face token not found. In Kaggle, create the configured secret " +
                $"'{settings.KaggleSecretName}'. Locally, provide HuggingFace:Token through .NET User Secrets.");
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task<string?> TryReadKaggleSecretAsync(HuggingFaceOptions settings, CancellationToken cancellationToken)
    {
        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = settings.PythonExecutable,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            startInfo.ArgumentList.Add("-c");
            startInfo.ArgumentList.Add(
                "from kaggle_secrets import UserSecretsClient; " +
                "import sys; " +
                "print(UserSecretsClient().get_secret(sys.argv[1]))");
            startInfo.ArgumentList.Add(settings.KaggleSecretName);

            using var process = Process.Start(startInfo);
            if (process is null)
                return null;

            Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
            Task<string> stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
            await process.WaitForExitAsync(cancellationToken);
            string stdout = await stdoutTask;
            _ = await stderrTask; // Never log stderr: a provider may include secret metadata.

            if (process.ExitCode != 0)
            {
                logger.LogDebug("Kaggle secret provider was unavailable (exit code {ExitCode}).", process.ExitCode);
                return null;
            }

            return stdout.Trim();
        }
        catch (Exception exception) when (exception is not OperationCanceledException)
        {
            logger.LogDebug("Could not read Kaggle secret through Python: {Reason}", exception.Message);
            return null;
        }
    }
}
