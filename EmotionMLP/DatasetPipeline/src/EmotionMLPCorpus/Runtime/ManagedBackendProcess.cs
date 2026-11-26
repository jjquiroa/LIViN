using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Collections.Concurrent;
using System.Text.Json;
using EmotionMLPCorpus.Inference;

namespace EmotionMLPCorpus.Runtime;

public sealed class ManagedBackendProcess : IAsyncDisposable
{
    private readonly Process _process;
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(2) };
    private readonly string _endpoint;
    private ManagedBackendProcess(Process process, string endpoint, double startupSeconds) { _process = process; _endpoint = endpoint; StartupSeconds = startupSeconds; }
    public double StartupSeconds { get; private set; }

    public static async Task<ManagedBackendProcess> StartAsync(string python, string script, ProcessorKind processor,
        string model, string? architecture, string parallelismMode, string deviceIds, int port, int startupTimeoutSeconds,
        double? modelMemoryGb, double? kvCacheMemoryGb, CancellationToken ct, int maxInflightPerWorker = 4, int maxModelLen = 4096, int maxNumSeqs = 4, string modelRevision = "main", string quantization = "none", string modelDtype = "auto", string? tokenizerRepository = null, string? tokenizerRevision = null, string kvCacheDtype = "auto", string? tpuProfileDirectory = null)
    {
        var endpoint = $"http://127.0.0.1:{port}";
        var start = new ProcessStartInfo(python) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        var pythonDirectory = Path.GetDirectoryName(Path.GetFullPath(python));
        if (!string.IsNullOrWhiteSpace(pythonDirectory))
            start.Environment["PATH"] = pythonDirectory + Path.PathSeparator + (Environment.GetEnvironmentVariable("PATH") ?? "");
        foreach (var arg in new[] { script, "serve", "--processor", processor.ToString(), "--model", model,
                     "--revision", modelRevision, "--dtype", modelDtype, "--quantization", quantization, "--tokenizer-revision", tokenizerRevision ?? modelRevision, "--kv-cache-dtype", kvCacheDtype, "--parallelism-mode", parallelismMode, "--device-ids", deviceIds, "--port", port.ToString(), "--startup-timeout", startupTimeoutSeconds.ToString(), "--max-inflight-per-worker", maxInflightPerWorker.ToString(), "--max-model-len", maxModelLen.ToString(), "--max-num-seqs", maxNumSeqs.ToString() })
            start.ArgumentList.Add(arg);
        if (!string.IsNullOrWhiteSpace(tokenizerRepository)) { start.ArgumentList.Add("--tokenizer"); start.ArgumentList.Add(tokenizerRepository); }
        if (modelMemoryGb.HasValue) { start.ArgumentList.Add("--model-memory-gb"); start.ArgumentList.Add(modelMemoryGb.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (kvCacheMemoryGb.HasValue) { start.ArgumentList.Add("--kv-cache-memory-gb"); start.ArgumentList.Add(kvCacheMemoryGb.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (!string.IsNullOrWhiteSpace(architecture)) { start.ArgumentList.Add("--architecture"); start.ArgumentList.Add(architecture); }
        if(!string.IsNullOrWhiteSpace(tpuProfileDirectory)){start.ArgumentList.Add("--tpu-profile-dir");start.ArgumentList.Add(Path.GetFullPath(tpuProfileDirectory));}
        var startedAt = System.Diagnostics.Stopwatch.GetTimestamp(); var process = Process.Start(start) ?? throw new InvalidOperationException("Failed to start the backend supervisor process.");
        var diagnostics=new ConcurrentQueue<string>();
        var stdoutPump=PumpAsync(process.StandardOutput, "backend",diagnostics);
        var stderrPump=PumpAsync(process.StandardError, "backend-error",diagnostics);
        var managed = new ManagedBackendProcess(process, endpoint, 0);
        var deadline = DateTimeOffset.UtcNow.AddSeconds(startupTimeoutSeconds + 30);
        while (DateTimeOffset.UtcNow < deadline)
        {
            ct.ThrowIfCancellationRequested();
            if (process.HasExited)
            {
                await Task.WhenAll(stdoutPump,stderrPump);
                var startup=diagnostics.Select(TryReadStartupError).FirstOrDefault(x=>x is not null);
                if(startup is not null) throw new BackendInferenceException(startup);
                throw new InvalidOperationException($"Backend supervisor exited during startup (code {process.ExitCode}). Check its backend diagnostics. Quarantine was not updated because failure classification is unknown.");
            }
            try
            {
                using var health = await managed._http.GetAsync(endpoint + "/health", ct);
                if (health.IsSuccessStatusCode)
                {
                    var json = await health.Content.ReadFromJsonAsync<System.Text.Json.JsonElement>(cancellationToken: ct);
                    if (json.TryGetProperty("status", out var status) && status.GetString() == "ok") { managed.StartupSeconds = Stopwatch.GetElapsedTime(startedAt).TotalSeconds; return managed; }
                }
            }
            catch (HttpRequestException) { }
            catch (TaskCanceledException) when (!ct.IsCancellationRequested) { }
            await Task.Delay(1000, ct);
        }
        await managed.DisposeAsync();
        throw new TimeoutException($"Backend supervisor did not become healthy at {endpoint} within the startup deadline.");
    }

    public string OpenAiEndpoint => _endpoint + "/v1";

    public async Task<System.Text.Json.JsonElement?> ReadTelemetryAsync(CancellationToken ct = default)
    {
        try { return await _http.GetFromJsonAsync<System.Text.Json.JsonElement>(_endpoint + "/health", ct); }
        catch (HttpRequestException) { return null; }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested) { return null; }
    }

    public async Task<JsonElement> StartTpuProfileAsync(CancellationToken ct=default)=>await ProfileAsync("start",ct);
    public async Task<JsonElement> StopTpuProfileAsync(CancellationToken ct=default)=>await ProfileAsync("stop",ct);
    private async Task<JsonElement> ProfileAsync(string action,CancellationToken ct)
    {using var response=await _http.PostAsync(_endpoint+$"/admin/profile/{action}",null,ct);var body=await response.Content.ReadAsStringAsync(ct);response.EnsureSuccessStatusCode();return JsonDocument.Parse(body).RootElement.Clone();}

    public async ValueTask DisposeAsync()
    {
        try { using var response = await _http.PostAsync(_endpoint + "/admin/shutdown", null); } catch { }
        try { await _process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(20)); }
        catch
        {
            try { _process.Kill(entireProcessTree: true); } catch { }
            try { await _process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(5)); } catch { }
        }
        _http.Dispose();
        _process.Dispose();
    }

    private static BackendErrorEnvelope? TryReadStartupError(string line)
    {
        try{using var d=JsonDocument.Parse(line);if(!d.RootElement.TryGetProperty("event",out var e)||e.GetString()!="startup_failed"||!d.RootElement.TryGetProperty("error",out var error))return null;return BackendErrorProtocol.Parse(JsonSerializer.Serialize(new{error}),"unknown","unknown","initialization");}catch(JsonException){return null;}
    }
    private static async Task PumpAsync(StreamReader reader, string category,ConcurrentQueue<string> diagnostics)
    {
        try { while (await reader.ReadLineAsync() is { } line) { diagnostics.Enqueue(line); Console.WriteLine($"[{category}] {line}"); } }
        catch (ObjectDisposedException) { }
    }
}
