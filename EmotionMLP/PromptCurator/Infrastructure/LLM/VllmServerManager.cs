using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.HuggingFace;

namespace PromptCurator.Infrastructure.LLM;

/// <summary>Owns only processes it starts. A pre-existing local or remote endpoint is validated but never killed.</summary>
public sealed class VllmServerManager(
    IHttpClientFactory httpFactory,
    IOptions<VllmOptions> options,
    HardwareInfo hardware,
    HuggingFaceTokenProvider tokenProvider,
    VllmEndpointValidator validator,
    ILogger<VllmServerManager> logger)
{
    public async Task<VllmServerLease> EnsureStartedAsync(LlmPhase phase, CancellationToken cancellationToken)
    {
        VllmPhaseOptions phaseOptions = GetPhaseOptions(phase);
        if (!options.Value.ManageLocalServer)
        {
            await validator.ValidateAsync(phase, cancellationToken);
            return VllmServerLease.External();
        }

        if (!Uri.TryCreate(phaseOptions.BaseUrl, UriKind.Absolute, out Uri? baseUri))
            throw new InvalidOperationException($"Invalid BaseUrl for {phase}.");
        if (!IsLoopback(baseUri.Host))
            throw new InvalidOperationException($"ManageLocalServer=true requires a loopback BaseUrl; '{baseUri.Host}' is not local. Set ManageLocalServer=false for a remote server.");

        if (await IsServerRespondingAsync(baseUri, phaseOptions.ApiKey, cancellationToken))
        {
            await validator.ValidateAsync(phase, cancellationToken);
            logger.LogInformation("Reusing existing vLLM endpoint for {Phase} at {BaseUrl}; process ownership remains external.", phase, phaseOptions.BaseUrl);
            return VllmServerLease.External();
        }

        string executable = ResolveExecutable(options.Value.VllmExecutable);
        if (!File.Exists(executable) && !string.Equals(options.Value.VllmExecutable, "vllm", StringComparison.OrdinalIgnoreCase))
            throw new FileNotFoundException($"vLLM executable not found at '{executable}'. Run 'setup-vllm --install' first.", executable);

        Directory.CreateDirectory(Path.GetFullPath(options.Value.LogDirectory, Directory.GetCurrentDirectory()));
        Directory.CreateDirectory(Path.GetFullPath(options.Value.ModelCacheDirectory, Directory.GetCurrentDirectory()));
        string logRoot = Path.GetFullPath(options.Value.LogDirectory, Directory.GetCurrentDirectory());
        string stamp = DateTimeOffset.UtcNow.ToString("yyyyMMdd-HHmmss");
        string stdoutPath = Path.Combine(logRoot, $"{phase.ToString().ToLowerInvariant()}-{stamp}.stdout.log");
        string stderrPath = Path.Combine(logRoot, $"{phase.ToString().ToLowerInvariant()}-{stamp}.stderr.log");

        var start = new ProcessStartInfo
        {
            FileName = executable,
            WorkingDirectory = Directory.GetCurrentDirectory(),
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        foreach (string arg in BuildArguments(phase, phaseOptions, baseUri)) start.ArgumentList.Add(arg);
        string cache = Path.GetFullPath(options.Value.ModelCacheDirectory, Directory.GetCurrentDirectory());
        start.Environment["HF_HOME"] = cache;
        start.Environment["HF_HUB_CACHE"] = Path.Combine(cache, "hub");
        start.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
        start.Environment["TOKENIZERS_PARALLELISM"] = "true";
        start.Environment["VLLM_LOGGING_LEVEL"] = "INFO";
        string? token = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (string.IsNullOrWhiteSpace(token))
        {
            try { token = tokenProvider.GetRequiredToken(); } catch { }
        }
        if (!string.IsNullOrWhiteSpace(token)) start.Environment["HF_TOKEN"] = token;
        start.Environment.Remove("VLLM_API_KEY");
        if (!string.IsNullOrWhiteSpace(phaseOptions.ApiKey))
            start.Environment["VLLM_API_KEY"] = phaseOptions.ApiKey;
        start.Environment["VLLM_NO_USAGE_STATS"] = "1";

        Process process = Process.Start(start)
            ?? throw new InvalidOperationException("Failed to start vLLM process.");
        Task stdoutTask = PumpToFileAsync(process.StandardOutput, stdoutPath, CancellationToken.None);
        Task stderrTask = PumpToFileAsync(process.StandardError, stderrPath, CancellationToken.None);
        var lease = new VllmServerLease(process, stdoutTask, stderrTask,
            options.Value.ShutdownTimeoutSeconds, logger);

        logger.LogInformation("Started vLLM {Phase} server. Model={Model}; Port={Port}; Logs={LogDirectory}.",
            phase, phaseOptions.Model, baseUri.Port, logRoot);
        try
        {
            DateTimeOffset deadline = DateTimeOffset.UtcNow.AddSeconds(Math.Max(30, options.Value.StartupTimeoutSeconds));
            Exception? lastFailure = null;
            while (DateTimeOffset.UtcNow < deadline)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (process.HasExited)
                {
                    await lease.DisposeAsync();
                    throw new InvalidOperationException($"vLLM exited during startup with code {process.ExitCode}. See logs: {stderrPath}");
                }
                try
                {
                    using var probeTimeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                    probeTimeout.CancelAfter(TimeSpan.FromSeconds(5));
                    await validator.ValidateAsync(phase, probeTimeout.Token);
                    return lease;
                }
                catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException)
                {
                    lastFailure = ex;
                }
                await Task.Delay(TimeSpan.FromSeconds(2), cancellationToken);
            }
            await lease.DisposeAsync();
            throw new TimeoutException($"vLLM did not become ready within {options.Value.StartupTimeoutSeconds}s. Last check: {lastFailure?.Message}. Logs: {stderrPath}");
        }
        catch
        {
            await lease.DisposeAsync();
            throw;
        }
    }

    private IEnumerable<string> BuildArguments(LlmPhase phase, VllmPhaseOptions config, Uri baseUri)
    {
        yield return "serve";
        yield return config.Model;
        yield return "--host";
        yield return baseUri.Host;
        yield return "--port";
        yield return baseUri.Port.ToString(System.Globalization.CultureInfo.InvariantCulture);
        yield return "--served-model-name";
        yield return config.Model;
        yield return "--dtype";
        yield return "auto";
        yield return "--max-num-seqs";
        yield return Math.Max(1, config.MaxNumSeqs).ToString(System.Globalization.CultureInfo.InvariantCulture);
        yield return "--max-num-batched-tokens";
        yield return Math.Max(256, config.MaxNumBatchedTokens).ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (config.MaxNumQueuedRequests > 0)
        {
            yield return "--max-num-queued-reqs";
            yield return config.MaxNumQueuedRequests.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        yield return "--max-model-len";
        yield return config.MaxModelLen > 0 ? config.MaxModelLen.ToString(System.Globalization.CultureInfo.InvariantCulture) : "auto";
        int tensorParallel = config.TensorParallelSize > 0
            ? config.TensorParallelSize
            : hardware.Backend is "cuda" or "rocm" or "tpu-torch" ? Math.Max(1, hardware.DeviceCount) : 1;
        yield return "--tensor-parallel-size";
        yield return tensorParallel.ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (config.EnablePrefixCaching) yield return "--enable-prefix-caching";
        if (config.EnableChunkedPrefill) yield return "--enable-chunked-prefill";
        if (config.TrustRemoteCode) yield return "--trust-remote-code";
        if (config.CpuOffloadGb > 0)
        {
            yield return "--cpu-offload-gb";
            yield return config.CpuOffloadGb.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        if (config.GpuMemoryUtilization.HasValue)
        {
            yield return "--gpu-memory-utilization";
            yield return config.GpuMemoryUtilization.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        if (!string.IsNullOrWhiteSpace(config.ModelRevision))
        {
            yield return "--revision";
            yield return config.ModelRevision;
        }
    }

    private async Task<bool> IsServerRespondingAsync(Uri baseUri, string apiKey, CancellationToken cancellationToken)
    {
        using HttpClient client = httpFactory.CreateClient("vllm");
        using var request = new HttpRequestMessage(HttpMethod.Get, new Uri(baseUri.ToString().TrimEnd('/') + "/models"));
        if (!string.IsNullOrWhiteSpace(apiKey)) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        using var probeTimeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        probeTimeout.CancelAfter(TimeSpan.FromSeconds(3));
        try
        {
            using HttpResponseMessage response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, probeTimeout.Token);
            // Any HTTP response proves that the port is occupied. Let the endpoint validator
            // return the useful 401/404/5xx error instead of starting a second server on it.
            return true;
        }
        catch (HttpRequestException) { return false; }
        catch (TaskCanceledException) when (!cancellationToken.IsCancellationRequested) { return false; }
    }

    private VllmPhaseOptions GetPhaseOptions(LlmPhase phase) => phase == LlmPhase.Translation ? options.Value.Translation : options.Value.Curation;
    private static bool IsLoopback(string host) => host.Equals("localhost", StringComparison.OrdinalIgnoreCase) ||
        IPAddress.TryParse(host, out IPAddress? ip) && IPAddress.IsLoopback(ip);

    private static string ResolveExecutable(string path)
    {
        if (Path.IsPathRooted(path)) return path;
        string candidate = Path.GetFullPath(path, Directory.GetCurrentDirectory());
        return File.Exists(candidate) ? candidate : path;
    }

    private static async Task PumpToFileAsync(StreamReader reader, string path, CancellationToken cancellationToken)
    {
        await using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.ReadWrite,
            64 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
        await using var writer = new StreamWriter(file);
        while (true)
        {
            string? line = await reader.ReadLineAsync(cancellationToken);
            if (line is null) break;
            await writer.WriteLineAsync(line.AsMemory(), cancellationToken);
        }
    }
}

public sealed class VllmServerLease : IAsyncDisposable
{
    private readonly Process? _process;
    private readonly Task? _stdoutTask;
    private readonly Task? _stderrTask;
    private readonly int _shutdownTimeoutSeconds;
    private readonly ILogger? _logger;
    private int _disposed;

    private VllmServerLease() { }
    internal VllmServerLease(Process process, Task stdoutTask, Task stderrTask, int timeout, ILogger logger)
    {
        _process = process; _stdoutTask = stdoutTask; _stderrTask = stderrTask;
        _shutdownTimeoutSeconds = Math.Max(1, timeout); _logger = logger;
    }
    public static VllmServerLease External() => new();

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_process is null) return;
        try
        {
            if (!_process.HasExited)
            {
                // vLLM handles SIGTERM on Unix; do not expose a secret or use a shell command.
                if (OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())
                {
                    try
                    {
                        var signal = new ProcessStartInfo("kill") { UseShellExecute = false, CreateNoWindow = true };
                        signal.ArgumentList.Add("-TERM");
                        signal.ArgumentList.Add(_process.Id.ToString(System.Globalization.CultureInfo.InvariantCulture));
                        using Process? terminator = Process.Start(signal);
                        if (terminator is not null) await terminator.WaitForExitAsync();
                    }
                    catch { /* Fall back to a bounded wait and process-tree kill. */ }
                }
                else
                {
                    try { _process.CloseMainWindow(); } catch { }
                }

                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(_shutdownTimeoutSeconds));
                try { await _process.WaitForExitAsync(timeout.Token); }
                catch (OperationCanceledException)
                {
                    try { _process.Kill(entireProcessTree: true); } catch { }
                    await _process.WaitForExitAsync(CancellationToken.None);
                }
            }
            if (_stdoutTask is not null) await _stdoutTask;
            if (_stderrTask is not null) await _stderrTask;
        }
        catch (Exception ex) { _logger?.LogWarning(ex, "Error while stopping owned vLLM server."); }
        finally { _process.Dispose(); }
    }
}
