using System.Diagnostics;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;
using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Runtime;

namespace EmotionMLPCorpus.Inference;

public interface IChatProvider : IAsyncDisposable
{
    string ProviderName { get; }
    string ModelName { get; }
    ChatMetrics Metrics { get; }
    Task<string> CompleteAsync(string prompt, CancellationToken ct);
}
public interface IAdaptiveConcurrencyProvider { int ConcurrencyLimit { get; } int QueueDepth { get; } void SetConcurrencyLimit(int value); void SetSubmissionLimit(int value); }
public interface IInferenceRequestContext { IDisposable PushRequestContext(string requestId, string stage); }
public sealed record ChatMetrics(long Calls, long Failures, double AverageLatencyMs, double RequestsPerSecond);
public sealed class MeteredChatProvider(IChatProvider inner) : IChatProvider, IAdaptiveConcurrencyProvider, IInferenceRequestContext
{
    private long _calls, _failures, _ticks; private readonly long _started = System.Diagnostics.Stopwatch.GetTimestamp();
    public string ProviderName => inner.ProviderName; public string ModelName => inner.ModelName;
    public ChatMetrics Metrics { get { var calls = Interlocked.Read(ref _calls); var elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(_started).TotalSeconds; return new(calls, Interlocked.Read(ref _failures), calls == 0 ? 0 : Interlocked.Read(ref _ticks) * 1000d / System.Diagnostics.Stopwatch.Frequency / calls, elapsed <= 0 ? 0 : calls / elapsed); } }
    public int ConcurrencyLimit => inner is IAdaptiveConcurrencyProvider adaptive ? adaptive.ConcurrencyLimit : 1;
    public int QueueDepth => inner is IAdaptiveConcurrencyProvider adaptive ? adaptive.QueueDepth : 0;
    public void SetConcurrencyLimit(int value) { if (inner is IAdaptiveConcurrencyProvider adaptive) adaptive.SetConcurrencyLimit(value); }
    public void SetSubmissionLimit(int value) { if (inner is IAdaptiveConcurrencyProvider adaptive) adaptive.SetSubmissionLimit(value); }
    public IDisposable PushRequestContext(string requestId, string stage) => inner is IInferenceRequestContext context ? context.PushRequestContext(requestId, stage) : NoopScope.Instance;
    public async Task<string> CompleteAsync(string prompt, CancellationToken ct) { var t = System.Diagnostics.Stopwatch.GetTimestamp(); Interlocked.Increment(ref _calls); try { return await inner.CompleteAsync(prompt, ct); } catch { Interlocked.Increment(ref _failures); throw; } finally { Interlocked.Add(ref _ticks, System.Diagnostics.Stopwatch.GetTimestamp() - t); } }
    public ValueTask DisposeAsync() => inner.DisposeAsync();
}

/// <summary>A role-specific view over a shared model endpoint. The semaphore bounds submitted
/// work while the backend remains responsible for continuous batching and device scheduling.</summary>
public sealed class RoleChatProvider(IChatProvider inner, string role, int maxConcurrency, AdaptiveConcurrencyGate? engineGate = null) : IChatProvider, IAdaptiveConcurrencyProvider, IInferenceRequestContext
{
    private readonly AdaptiveConcurrencyGate _slots = new(Validate(maxConcurrency));
    private readonly AdaptiveConcurrencyGate _engineSlots = engineGate ?? new AdaptiveConcurrencyGate(Validate(maxConcurrency));
    private static int Validate(int value) => value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(maxConcurrency));
    private long _calls, _failures, _ticks;
    private readonly long _started = Stopwatch.GetTimestamp();
    public string Role { get; } = role;
    public int ConcurrencyLimit => _slots.Limit;
    public int QueueDepth => _slots.WaitingCount;
    public void SetConcurrencyLimit(int value) => _slots.SetLimit(value);
    public void SetSubmissionLimit(int value) => _engineSlots.SetLimit(value);
    public IDisposable PushRequestContext(string requestId, string stage) => inner is IInferenceRequestContext context ? context.PushRequestContext(requestId, stage) : NoopScope.Instance;
    public string ProviderName => inner.ProviderName;
    public string ModelName => inner.ModelName;
    public ChatMetrics Metrics
    {
        get
        {
            var calls = Interlocked.Read(ref _calls);
            var elapsed = Stopwatch.GetElapsedTime(_started).TotalSeconds;
            return new(calls, Interlocked.Read(ref _failures), calls == 0 ? 0 : Interlocked.Read(ref _ticks) * 1000d / Stopwatch.Frequency / calls, elapsed <= 0 ? 0 : calls / elapsed);
        }
    }
    public async Task<string> CompleteAsync(string prompt, CancellationToken ct)
    {
        await _slots.AcquireAsync(ct);
        try { await _engineSlots.AcquireAsync(ct); }
        catch { _slots.Release(); throw; }
        var started = Stopwatch.GetTimestamp();
        Interlocked.Increment(ref _calls);
        try { return await inner.CompleteAsync(prompt, ct); }
        catch { Interlocked.Increment(ref _failures); throw; }
        finally { Interlocked.Add(ref _ticks, Stopwatch.GetTimestamp() - started); _engineSlots.Release(); _slots.Release(); }
    }
    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

public sealed class AdaptiveConcurrencyGate(int initialLimit)
{
    private readonly object _sync = new(); private int _active, _waiting, _limit = initialLimit;
    private TaskCompletionSource _changed = NewSignal();
    public int Limit { get { lock (_sync) return _limit; } }
    public int WaitingCount { get { lock (_sync) return _waiting; } }
    public void SetLimit(int value)
    {
        if (value < 1) throw new ArgumentOutOfRangeException(nameof(value));
        lock (_sync) { _limit = value; Pulse(); }
    }
    public async ValueTask AcquireAsync(CancellationToken ct)
    {
        while (true)
        {
            Task wait;
            lock (_sync) { if (_active < _limit) { _active++; return; } wait = _changed.Task; _waiting++; }
            try { await wait.WaitAsync(ct); }
            finally { lock (_sync) _waiting--; }
        }
    }
    public void Release() { lock (_sync) { _active--; Pulse(); } }
    private void Pulse() { var old = _changed; _changed = NewSignal(); old.TrySetResult(); }
    private static TaskCompletionSource NewSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);
}

internal sealed class NoopScope : IDisposable
{
    public static NoopScope Instance { get; } = new();
    public void Dispose() { }
}

/// <summary>Owns one transport per compatible model endpoint and exposes isolated role limits.</summary>
public sealed record ModelEngineIdentity(string Provider, string Backend, string ModelRepository, string Revision = "main", string Architecture = "unknown", string TokenizerRepository = "unknown", string TokenizerRevision = "unknown", string Quantization = "none", string DataType = "default", int MaxContextLength = 4096, int TensorParallelSize = 1, string DeviceAssignment = "auto", string KvCacheConfiguration = "default", string RuntimeSettings = "default")
{
    public string CanonicalConfiguration => System.Text.Json.JsonSerializer.Serialize(new { Provider, Backend, ModelRepository, Revision, Architecture, TokenizerRepository, TokenizerRevision, Quantization, DataType, MaxContextLength, TensorParallelSize, DeviceAssignment, KvCacheConfiguration, RuntimeSettings });
    public string EngineId => global::EmotionMLPCorpus.Persistence.RequestLedger.CanonicalEngineId(CanonicalConfiguration);
    public string CanonicalKey => string.Join("\n", Provider, Backend, ModelRepository, Revision, Architecture, TokenizerRepository, TokenizerRevision, Quantization, DataType, MaxContextLength.ToString(System.Globalization.CultureInfo.InvariantCulture), TensorParallelSize.ToString(System.Globalization.CultureInfo.InvariantCulture), DeviceAssignment, KvCacheConfiguration, RuntimeSettings);
}

public sealed class ChatProviderSet : IAsyncDisposable
{
    private readonly int _maxEngineConcurrency;
    private readonly Dictionary<string, IChatProvider> _engines = new(StringComparer.Ordinal);
    private readonly Dictionary<string, AdaptiveConcurrencyGate> _engineGates = new(StringComparer.Ordinal);
    private readonly object _sync = new();
    public ChatProviderSet(int maxEngineConcurrency = 4) => _maxEngineConcurrency = maxEngineConcurrency > 0 ? maxEngineConcurrency : throw new ArgumentOutOfRangeException(nameof(maxEngineConcurrency));
    public int EngineCount { get { lock (_sync) return _engines.Count; } }
    public IChatProvider CreateRole(ProviderKind provider, ProcessorKind processor, string endpoint, string model, string role, int concurrency, ModelEngineIdentity? identity = null)
    {
        var effective = provider == ProviderKind.Auto ? processor is ProcessorKind.TPU or ProcessorKind.GPU ? ProviderKind.Vllm : ProviderKind.Ollama : provider;
        identity ??= new(effective.ToString(), processor.ToString(), model);
        var key = identity.CanonicalKey + "\n" + endpoint.TrimEnd('/');
        IChatProvider engine; AdaptiveConcurrencyGate engineGate;
        lock (_sync)
        {
            if (!_engines.TryGetValue(key, out engine!)) _engines[key] = engine = ProviderFactory.Create(provider, processor, endpoint, model);
            if (!_engineGates.TryGetValue(key, out engineGate!)) _engineGates[key] = engineGate = new AdaptiveConcurrencyGate(_maxEngineConcurrency);
        }
        var roleProvider = new RoleChatProvider(engine, role, concurrency, engineGate);
        return new MeteredChatProvider(roleProvider);
    }
    public async ValueTask DisposeAsync()
    {
        IChatProvider[] engines; lock (_sync) { engines = _engines.Values.Distinct().ToArray(); _engines.Clear(); _engineGates.Clear(); }
        foreach (var engine in engines) await engine.DisposeAsync();
    }
}
public sealed class OpenAiCompatibleProvider(string endpoint, string model, string provider, string? apiKey = null) : IChatProvider, IInferenceRequestContext
{
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(8) };
    private readonly AsyncLocal<(string RequestId, string Stage)?> _requestContext = new();
    public string ProviderName => provider; public string ModelName => model;
    public ChatMetrics Metrics => new(0, 0, 0, 0);
    public IDisposable PushRequestContext(string requestId, string stage)
    {
        var previous = _requestContext.Value; _requestContext.Value = (requestId, stage);
        return new RequestContextScope(() => _requestContext.Value = previous);
    }
    public async Task<string> CompleteAsync(string prompt, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, $"{endpoint.TrimEnd('/')}/chat/completions") { Content = JsonContent.Create(new { model, temperature = .65, top_p = .9, messages = new[] { new { role = "system", content = "Follow the output schema exactly. Do not expose analysis." }, new { role = "user", content = prompt } } }) };
        if (!string.IsNullOrWhiteSpace(apiKey)) req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        if (_requestContext.Value is { } context) { req.Headers.TryAddWithoutValidation("X-Request-ID", context.RequestId); req.Headers.TryAddWithoutValidation("X-Execution-Stage", context.Stage); }
        HttpResponseMessage response;
        try { response = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct); }
        catch (TaskCanceledException ex) when (!ct.IsCancellationRequested) { throw new BackendInferenceException(new("Timeout", provider, null, null, model, "initialized", null, null, "inference", true, false, ex.Message, "bounded_same_id_retry"), ex); }
        catch (HttpRequestException ex) { throw new BackendInferenceException(new("NetworkError", provider, null, null, model, "initialized", null, null, "inference", true, false, ex.Message, "bounded_same_id_retry"), ex); }
        using (response)
        {
        var body = await response.Content.ReadAsStringAsync(ct);
        if (!response.IsSuccessStatusCode) throw new BackendInferenceException(BackendErrorProtocol.Parse(body, provider, model, "inference"));
        using var doc = JsonDocument.Parse(body); return doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString() ?? throw new InvalidDataException("Provider returned empty content.");
        }
    }
    public ValueTask DisposeAsync() { _http.Dispose(); return ValueTask.CompletedTask; }
    private sealed class RequestContextScope(Action dispose) : IDisposable { public void Dispose() => dispose(); }
}
public sealed class OllamaProvider(string endpoint, string model, bool forceCpu = false) : IChatProvider
{
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(8) };
    public string ProviderName => "ollama"; public string ModelName => model;
    public ChatMetrics Metrics => new(0, 0, 0, 0);
    public async Task<string> CompleteAsync(string prompt, CancellationToken ct)
    {
        using var r = await _http.PostAsJsonAsync($"{endpoint.TrimEnd('/')}/api/chat", new { model, stream = false, format = "json", options = forceCpu ? new Dictionary<string, int> { { "num_gpu", 0 } } : null, messages = new[] { new { role = "system", content = "Return only valid JSON matching the requested schema." }, new { role = "user", content = prompt } } }, ct); var raw = await r.Content.ReadAsStringAsync(ct); r.EnsureSuccessStatusCode(); using var d = JsonDocument.Parse(raw); return d.RootElement.GetProperty("message").GetProperty("content").GetString() ?? "";
    }
    public ValueTask DisposeAsync() { _http.Dispose(); return ValueTask.CompletedTask; }
}
public static class ProviderFactory
{
    public static IChatProvider Create(ProviderKind provider, ProcessorKind processor, string endpoint, string model)
    {
        var selected = provider == ProviderKind.Auto ? processor is ProcessorKind.TPU or ProcessorKind.GPU ? ProviderKind.Vllm : ProviderKind.Ollama : provider;
        if (processor == ProcessorKind.TPU && selected == ProviderKind.Ollama) throw new NotSupportedException("Ollama has no TPU backend. Select vLLM with the vLLM-TorchTPU plugin.");
        if (processor == ProcessorKind.TPU && selected == ProviderKind.Torch) throw new NotSupportedException("The single-device Transformers helper is not a distributed TPU inference backend. Use vLLM with vLLM-TorchTPU; PyTorch/XLA is deprecated and is not used as a fallback.");
        if (selected == ProviderKind.Vllm) return new OpenAiCompatibleProvider(endpoint, model, "vllm");
        if (selected == ProviderKind.Ollama) return new OllamaProvider(endpoint, model, processor == ProcessorKind.CPU);
        if (selected == ProviderKind.Torch) return new OpenAiCompatibleProvider(endpoint, model, "torch-worker");
        throw new NotSupportedException($"Unsupported provider {selected}.");
    }
}

