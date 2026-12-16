using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.HuggingFace;

/// <summary>
/// Hugging Face transport. File reads use authenticated HTTP streams; metadata and commits
/// use the official huggingface_hub Python API through a short-lived child process.
/// </summary>
public sealed class HuggingFaceHubClient(
    IHttpClientFactory httpClientFactory,
    IOptions<HuggingFaceOptions> options,
    HuggingFaceTokenProvider tokenProvider,
    ILogger<HuggingFaceHubClient> logger)
{
    private static readonly JsonSerializerOptions WorkerJsonOptions = new(JsonSerializerDefaults.Web);

    public async Task<string> DetectAcceleratorAsync(TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        AcceleratorResponse result = await InvokeWorkerAsync<AcceleratorResponse>(new WorkerRequest
        {
            Action = "detect_accelerator"
        }, workspace, cancellationToken);
        return result.Accelerator;
    }

    public async Task<HubFileInfo> ResolveFileAsync(
        string repoId,
        string path,
        string revision,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        var result = await InvokeWorkerAsync<ResolveFileResponse>(new WorkerRequest
        {
            Action = "resolve_file",
            RepoId = repoId,
            RepoType = options.Value.RepoType,
            Revision = revision,
            Path = path
        }, workspace, cancellationToken);
        return new HubFileInfo(result.RevisionSha, result.BlobId, result.SizeBytes);
    }

    public async Task<string> GetHeadAsync(TemporaryWorkspace workspace, CancellationToken cancellationToken)
    {
        var result = await InvokeWorkerAsync<HeadResponse>(new WorkerRequest
        {
            Action = "head",
            RepoId = options.Value.RepoId,
            RepoType = options.Value.RepoType,
            Revision = options.Value.Revision
        }, workspace, cancellationToken);
        return result.Sha;
    }

    public async Task<string> CreateCommitAsync(
        IReadOnlyList<HubAddition> additions,
        string parentCommit,
        string commitMessage,
        TemporaryWorkspace workspace,
        CancellationToken cancellationToken)
    {
        var request = new WorkerRequest
        {
            Action = "create_commit",
            RepoId = options.Value.RepoId,
            RepoType = options.Value.RepoType,
            Revision = options.Value.Revision,
            ParentCommit = parentCommit,
            CommitMessage = commitMessage,
            Additions = additions.Select(x => new WorkerAddition
            {
                LocalPath = x.LocalPath,
                PathInRepo = x.PathInRepo
            }).ToArray()
        };

        var result = await InvokeWorkerAsync<CommitResponse>(request, workspace, cancellationToken);
        logger.LogInformation("Hugging Face commit created: {CommitSha} ({Message}).", result.Oid, commitMessage);
        return result.Oid;
    }

    public async Task<string?> TryReadTextAsync(
        string pathInRepo,
        string revision,
        CancellationToken cancellationToken)
    {
        using var client = httpClientFactory.CreateClient("huggingface");
        using var request = CreateGetRequest(pathInRepo, revision);
        using HttpResponseMessage response = await client.SendAsync(
            request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);

        if (response.StatusCode == HttpStatusCode.NotFound)
            return null;

        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsStringAsync(cancellationToken);
    }

    public async Task<HubReadStream> OpenReadStreamAsync(
        string pathInRepo,
        string revision,
        long? byteOffset,
        CancellationToken cancellationToken)
    {
        var client = httpClientFactory.CreateClient("huggingface");
        var request = CreateGetRequest(pathInRepo, revision);
        if (byteOffset.HasValue && byteOffset.Value > 0)
            request.Headers.Range = new RangeHeaderValue(byteOffset.Value, null);

        HttpResponseMessage? response = null;
        try
        {
            response = await client.SendAsync(
                request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
            response.EnsureSuccessStatusCode();

            if (byteOffset is > 0)
            {
                if (response.StatusCode != HttpStatusCode.PartialContent)
                    throw new IOException("Hugging Face did not honor the requested HTTP Range. Refusing to restart from an unsafe byte offset.");
                if (response.Content.Headers.ContentRange?.From != byteOffset.Value)
                    throw new IOException("Hugging Face returned a different Content-Range start than requested.");
            }

            Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken);
            return new HubReadStream(client, request, response, stream);
        }
        catch
        {
            response?.Dispose();
            request.Dispose();
            client.Dispose();
            throw;
        }
    }

    private HttpRequestMessage CreateGetRequest(string pathInRepo, string revision)
    {
        string escapedRepo = string.Join("/", options.Value.RepoId.Split('/').Select(Uri.EscapeDataString));
        string escapedPath = string.Join("/", pathInRepo.Split('/').Select(Uri.EscapeDataString));
        string url = $"https://huggingface.co/datasets/{escapedRepo}/resolve/{Uri.EscapeDataString(revision)}/{escapedPath}?download=true";

        var request = new HttpRequestMessage(HttpMethod.Get, url);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", tokenProvider.GetRequiredToken());
        request.Headers.UserAgent.ParseAdd("PromptCurator/2.0");
        return request;
    }

    private async Task<T> InvokeWorkerAsync<T>(
        WorkerRequest request,
        TemporaryWorkspace? workspace,
        CancellationToken cancellationToken)
    {
        string token = tokenProvider.GetRequiredToken();
        string workerPath = ResolveWorkerPath(options.Value.WorkerScript);
        if (!File.Exists(workerPath))
            throw new FileNotFoundException("Hugging Face worker script was not found. Ensure it is deployed with the application.", workerPath);

        var startInfo = new ProcessStartInfo
        {
            FileName = options.Value.PythonExecutable,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        startInfo.ArgumentList.Add(workerPath);
        startInfo.Environment["HF_TOKEN"] = token;
        startInfo.Environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";
        startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";

        if (workspace is not null)
        {
            Directory.CreateDirectory(Path.Combine(workspace.HfHome, "hub"));
            Directory.CreateDirectory(Path.Combine(workspace.HfHome, "xet"));
            Directory.CreateDirectory(workspace.TemporaryDirectory);
            startInfo.Environment["HF_HOME"] = workspace.HfHome;
            startInfo.Environment["HF_HUB_CACHE"] = Path.Combine(workspace.HfHome, "hub");
            startInfo.Environment["HF_XET_CACHE"] = Path.Combine(workspace.HfHome, "xet");
            startInfo.Environment["TMPDIR"] = workspace.TemporaryDirectory;
            startInfo.Environment["TEMP"] = workspace.TemporaryDirectory;
            startInfo.Environment["TMP"] = workspace.TemporaryDirectory;
        }

        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Unable to start Python executable '{options.Value.PythonExecutable}'.");

        Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
        Task<string> stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
        try
        {
            string json = JsonSerializer.Serialize(request, WorkerJsonOptions);
            await process.StandardInput.WriteAsync(json.AsMemory(), cancellationToken);
            await process.StandardInput.FlushAsync(cancellationToken);
            process.StandardInput.Close();
            await process.WaitForExitAsync(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            try { process.Kill(entireProcessTree: true); }
            catch { /* process may have exited already */ }
            throw;
        }

        string stdout = await stdoutTask;
        string stderr = await stderrTask;
        if (process.ExitCode != 0)
        {
            string detail = string.IsNullOrWhiteSpace(stderr) ? stdout : stderr;
            if (detail.Length > 5000)
                detail = detail[^5000..];
            throw new InvalidOperationException(
                $"Hugging Face Python worker failed (exit code {process.ExitCode}). " +
                "Install the dependencies from requirements.txt and verify the repository/token. " + detail);
        }

        try
        {
            return JsonSerializer.Deserialize<T>(stdout, WorkerJsonOptions)
                ?? throw new InvalidDataException("Hugging Face worker returned an empty JSON result.");
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException("Hugging Face worker returned malformed JSON.", exception);
        }
    }

    private static string ResolveWorkerPath(string configuredPath)
    {
        if (Path.IsPathRooted(configuredPath))
            return configuredPath;

        string outputPath = Path.GetFullPath(configuredPath, AppContext.BaseDirectory);
        if (File.Exists(outputPath))
            return outputPath;
        return Path.GetFullPath(configuredPath, Directory.GetCurrentDirectory());
    }

    private sealed record WorkerRequest
    {
        public string Action { get; init; } = "";
        public string RepoId { get; init; } = "";
        public string RepoType { get; init; } = "dataset";
        public string Revision { get; init; } = "main";
        public string? Path { get; init; }
        public string? ParentCommit { get; init; }
        public string? CommitMessage { get; init; }
        public WorkerAddition[] Additions { get; init; } = [];
    }

    private sealed record WorkerAddition
    {
        public string LocalPath { get; init; } = "";
        public string PathInRepo { get; init; } = "";
    }

    private sealed record HeadResponse(string Sha);
    private sealed record AcceleratorResponse(string Accelerator);
    private sealed record ResolveFileResponse(string RevisionSha, string BlobId, long SizeBytes);
    private sealed record CommitResponse(string Oid, string? CommitUrl);
}

public sealed class HubReadStream(
    HttpClient client,
    HttpRequestMessage request,
    HttpResponseMessage response,
    Stream content) : IAsyncDisposable
{
    public Stream Content { get; } = content;

    public async ValueTask DisposeAsync()
    {
        try
        {
            await Content.DisposeAsync();
        }
        finally
        {
            response.Dispose();
            request.Dispose();
            client.Dispose();
        }
    }
}
