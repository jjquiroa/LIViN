using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>
/// Uses the official `hf upload` client instead of reimplementing Hub commits and Git-LFS/Xet.
/// Each call uploads exactly one immutable local shard and creates one Hub commit.
/// </summary>
public sealed class HuggingFaceUploader(
    IOptions<HuggingFaceOptions> options,
    HuggingFaceTokenProvider tokenProvider,
    ILogger<HuggingFaceUploader> logger)
{
    public async Task UploadFileAsync(
        string localFilePath,
        string remotePath,
        string commitMessage,
        CancellationToken cancellationToken)
    {
        if (!File.Exists(localFilePath))
            throw new FileNotFoundException("Local shard to upload was not found.", localFilePath);

        var settings = options.Value;
        string token = await tokenProvider.GetRequiredTokenAsync(cancellationToken);
        var startInfo = new ProcessStartInfo
        {
            FileName = settings.CliExecutable,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        startInfo.ArgumentList.Add("upload");
        startInfo.ArgumentList.Add(settings.RepoId);
        startInfo.ArgumentList.Add(Path.GetFullPath(localFilePath));
        startInfo.ArgumentList.Add(remotePath);
        startInfo.ArgumentList.Add("--repo-type");
        startInfo.ArgumentList.Add(settings.RepoType);
        startInfo.ArgumentList.Add("--revision");
        startInfo.ArgumentList.Add(settings.Revision);
        startInfo.ArgumentList.Add("--commit-message");
        startInfo.ArgumentList.Add(commitMessage);
        startInfo.ArgumentList.Add("--quiet");

        // Hugging Face CLI reads this official credential variable. It is set only in the
        // child process and is not included in argv, logs, appsettings.json or the parent env.
        startInfo.Environment["HF_TOKEN"] = token;

        logger.LogInformation("Uploading {LocalFile} -> {RepoId}/{RemotePath}",
            Path.GetFileName(localFilePath), settings.RepoId, remotePath);

        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Could not start '{settings.CliExecutable}'. Install huggingface_hub and ensure 'hf' is on PATH.");

        Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
        Task<string> stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
        try
        {
            await process.WaitForExitAsync(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            try { process.Kill(entireProcessTree: true); }
            catch { /* process may already have exited */ }
            throw;
        }
        string stdout = await stdoutTask;
        string stderr = await stderrTask;

        if (process.ExitCode != 0)
        {
            string detail = string.Join("\n", new[] { stdout, stderr }.Where(x => !string.IsNullOrWhiteSpace(x)));
            if (detail.Length > 4000)
                detail = detail[^4000..];
            throw new InvalidOperationException(
                $"Hugging Face upload failed (exit code {process.ExitCode}) for '{remotePath}'. " +
                "Check repository write permissions and the configured CLI installation. " + detail);
        }

        logger.LogInformation("Hugging Face confirmed upload of {RemotePath}.", remotePath);
    }
}
