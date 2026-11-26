namespace EmotionMLPCorpus.Runtime;

public enum ParallelismMode { Auto, Replica, TensorParallel }
public enum ExecutionStrategy { Single, Replicas, TensorParallel }
public enum NumericFormat { Float32, Float16, BFloat16 }

public sealed record ModelRequirements(string Model, double WeightMemoryGb, double KvCacheMemoryGb, int? RequiredDevices = null, bool TensorParallelSupported = true, bool ReplicaSafe = true, string? Architecture = null);
public sealed record BackendCapabilities(bool CudaAvailable, bool NcclAvailable, bool TorchCudaAvailable, bool VllmAvailable, bool TorchTpuAvailable, bool VllmTorchTpuAvailable, IReadOnlySet<string> SupportedTpuArchitectures, string? RuntimeVersion = null);
public sealed record DeviceAllocation(string DeviceId, double CapacityGb, double ReservedRuntimeGb, double ModelWeightGb, double KvCacheGb, double FreeForWorkGb);
public sealed record BackendPlan(ProcessorKind Processor, ProviderKind Provider, ExecutionStrategy Strategy, NumericFormat Format, IReadOnlyList<string> DeviceIds, IReadOnlyList<DeviceAllocation> Allocations, string Explanation)
{
    public int WorkerCount => Strategy == ExecutionStrategy.TensorParallel ? 1 : DeviceIds.Count;
}

/// <summary>Pure planning logic, deliberately separate from discovery and initialization.</summary>
public static class BackendPlanSelector
{
    public static BackendPlan Select(ProcessorKind processor, ProviderKind requestedProvider, ParallelismMode mode,
        IReadOnlyList<DeviceInfo> devices, ModelRequirements model, BackendCapabilities capabilities,
        IReadOnlyList<string>? deviceIds = null, double safetyFraction = 0.15, double runtimeReserveGb = 1.0)
    {
        var visible = devices.Where(d => d.Detected && d.Usable && d.Kind == processor)
            .Where(d => deviceIds is null || deviceIds.Contains(d.Id, StringComparer.OrdinalIgnoreCase)).ToArray();
        if (visible.Length == 0) throw new InvalidOperationException($"No usable {processor} devices are available to the selected backend.");
        var provider = requestedProvider == ProviderKind.Auto ? processor switch { ProcessorKind.GPU => ProviderKind.Vllm, ProcessorKind.TPU => ProviderKind.Vllm, _ => ProviderKind.Torch } : requestedProvider;
        EnsureBackend(processor, provider, capabilities);
        if (processor == ProcessorKind.TPU && (model.Architecture is null || !capabilities.SupportedTpuArchitectures.Contains(model.Architecture)))
            throw new NotSupportedException($"TPU backend '{provider}' has not declared architecture '{model.Architecture ?? "unknown"}' supported. Check the installed vLLM-TorchTPU supported-model matrix; no model loading was attempted.");

        var headroom = Math.Clamp(safetyFraction, 0.05, 0.4);
        var capacities = visible.Select(d => Math.Min(d.AvailableMemoryGb ?? d.MemoryGb ?? 0, d.MemoryGb ?? double.MaxValue) * (1 - headroom)).ToArray();
        if (capacities.Any(c => c <= runtimeReserveGb)) throw new InvalidOperationException("Detected accelerator memory is below the required runtime safety reserve.");
        var perDeviceBudget = capacities.Select(c => c - runtimeReserveGb).ToArray();
        var requestedIds = visible.Select(d => d.Id).ToArray();
        var format = processor == ProcessorKind.GPU ? NumericFormat.Float16 : processor == ProcessorKind.TPU ? NumericFormat.BFloat16 : NumericFormat.Float32;

        // The current serving launcher has a supported independent-replica topology only for CUDA.
        // TorchTPU device isolation must be validated by the runtime before replica routing is enabled.
        var canReplicate = processor == ProcessorKind.GPU && model.ReplicaSafe && model.WeightMemoryGb + model.KvCacheMemoryGb <= perDeviceBudget.Min();
        var tpSize = Math.Max(model.RequiredDevices ?? visible.Length, 1);
        var canTensorParallel = model.TensorParallelSupported && provider == ProviderKind.Vllm && (processor != ProcessorKind.GPU || capabilities.NcclAvailable) && visible.Length >= tpSize
            && Enumerable.Range(0, Math.Min(tpSize, perDeviceBudget.Length)).All(i => (model.WeightMemoryGb + model.KvCacheMemoryGb) / tpSize <= perDeviceBudget[i]);
        var strategy = mode switch
        {
            ParallelismMode.Replica when canReplicate => ExecutionStrategy.Replicas,
            ParallelismMode.Replica => throw new InvalidOperationException("Replica mode was requested, but this model plus its KV cache does not fit within one device's safety-adjusted memory budget."),
            ParallelismMode.TensorParallel when canTensorParallel => ExecutionStrategy.TensorParallel,
            ParallelismMode.TensorParallel => throw new InvalidOperationException("Tensor parallelism was requested but the selected backend/model/device topology does not support the requested world size and memory footprint."),
            _ when canReplicate => ExecutionStrategy.Replicas,
            _ when canTensorParallel => ExecutionStrategy.TensorParallel,
            _ => throw new InvalidOperationException("The model and expected KV cache do not fit on the detected devices with the configured memory safety margins.")
        };

        var used = strategy == ExecutionStrategy.TensorParallel ? requestedIds.Take(tpSize).ToArray() : strategy == ExecutionStrategy.Replicas ? requestedIds : [requestedIds[0]];
        var allocs = used.Select((id, i) =>
        {
            var weights = strategy == ExecutionStrategy.TensorParallel ? model.WeightMemoryGb / used.Length : model.WeightMemoryGb;
            var kv = strategy == ExecutionStrategy.TensorParallel ? model.KvCacheMemoryGb / used.Length : model.KvCacheMemoryGb;
            return new DeviceAllocation(id, visible[i].MemoryGb ?? 0, runtimeReserveGb + (visible[i].MemoryGb ?? 0) * headroom, weights, kv, perDeviceBudget[i] - weights - kv);
        }).ToArray();
        var description = strategy switch
        {
            ExecutionStrategy.Replicas => $"Independent {provider} replicas; each replica owns one device and its own weights/KV budget. Batching and scheduling are handled by the serving engine.",
            ExecutionStrategy.TensorParallel => $"One {provider} tensor-parallel engine across {used.Length} devices; per-device memory remains independent and weights/KV cache are sharded by the backend.",
            _ => $"Single-device {provider} inference."
        };
        return new(processor, provider, strategy, format, used, allocs, description);
    }

    private static void EnsureBackend(ProcessorKind processor, ProviderKind provider, BackendCapabilities caps)
    {
        if (processor == ProcessorKind.GPU)
        {
            if (provider == ProviderKind.Vllm && !caps.VllmAvailable) throw new InvalidOperationException("vLLM is not installed in the selected GPU environment.");
            if (provider == ProviderKind.Torch && (!caps.TorchCudaAvailable || !caps.CudaAvailable)) throw new InvalidOperationException("PyTorch CUDA is unavailable; install a matching CUDA-enabled PyTorch build and verify the driver/runtime.");
            if (provider == ProviderKind.Ollama) throw new NotSupportedException("Ollama is not selected by this managed device planner because per-GPU assignment and replica topology cannot be guaranteed. Use vLLM or the CUDA Torch worker.");
            if (provider == ProviderKind.Vllm && !caps.CudaAvailable) throw new InvalidOperationException("CUDA is unavailable to vLLM.");
        }
        else if (processor == ProcessorKind.TPU)
        {
            if (provider == ProviderKind.Torch && !caps.TorchTpuAvailable) throw new InvalidOperationException("TorchTPU (torch_tpu) is unavailable. Install it in the isolated Python 3.12 TPU environment; PyTorch/XLA is not used as a fallback.");
            if (provider == ProviderKind.Vllm && !caps.VllmTorchTpuAvailable) throw new InvalidOperationException("vLLM-TorchTPU plugin is unavailable. Install a compatible vllm-torchtpu environment and complete TPU preflight.");
            if (provider is ProviderKind.Ollama or ProviderKind.Auto) throw new NotSupportedException("The selected provider has no supported TPU implementation.");
        }
    }
}

/// <summary>Tracks in-flight work per initialized worker and chooses the least-loaded ready worker.</summary>
public sealed class DeviceWorkScheduler
{
    private readonly object _sync = new();
    private readonly Dictionary<string, WorkerState> _workers;
    public DeviceWorkScheduler(IEnumerable<string> workerIds, int maxQueuePerWorker = 32)
    {
        if (maxQueuePerWorker < 1) throw new ArgumentOutOfRangeException(nameof(maxQueuePerWorker));
        _workers = workerIds.Distinct(StringComparer.Ordinal).ToDictionary(id => id, id => new WorkerState(maxQueuePerWorker), StringComparer.Ordinal);
        if (_workers.Count == 0) throw new ArgumentException("At least one initialized worker is required.", nameof(workerIds));
    }
    public IReadOnlyDictionary<string, int> QueueDepths { get { lock (_sync) return _workers.ToDictionary(x => x.Key, x => x.Value.Pending, StringComparer.Ordinal); } }
    public bool TryAcquire(out string workerId)
    {
        lock (_sync)
        {
            var selected = _workers.Where(x => x.Value.Healthy && x.Value.Pending < x.Value.MaxQueue).OrderBy(x => x.Value.Pending).ThenBy(x => x.Value.AverageLatencyMs).FirstOrDefault();
            if (selected.Key is null) { workerId = ""; return false; }
            selected.Value.Pending++; workerId = selected.Key; return true;
        }
    }
    public void Complete(string workerId, double latencyMs, bool success)
    {
        lock (_sync)
        {
            if (!_workers.TryGetValue(workerId, out var w)) throw new KeyNotFoundException($"Unknown worker {workerId}.");
            w.Pending = Math.Max(0, w.Pending - 1);
            if (success) { w.Failures = 0; w.Completed++; w.AverageLatencyMs = w.Completed == 1 ? latencyMs : w.AverageLatencyMs * 0.8 + latencyMs * 0.2; }
            else if (++w.Failures >= 3) w.Healthy = false;
        }
    }
    public void MarkRestarted(string workerId) { lock (_sync) { var w = _workers[workerId]; w.Healthy = true; w.Failures = 0; } }
    private sealed class WorkerState(int maxQueue) { public int MaxQueue { get; } = maxQueue; public int Pending; public int Failures; public int Completed; public bool Healthy = true; public double AverageLatencyMs; }
}

/// <summary>Slow, bounded concurrency/batch controller driven by accepted records, never raw tokens.
/// Call once per configured window; callers retain quality thresholds unchanged.</summary>
public sealed class AcceptedThroughputController(int initialConcurrency, int initialBatch, int minConcurrency = 1, int maxConcurrency = 16, int minBatch = 1, int maxBatch = 32)
{
    private double _previousRate = -1;
    private int _staleWindows;
    private int _direction = 1;
    public int Concurrency { get; private set; } = initialConcurrency;
    public int BatchSize { get; private set; } = initialBatch;
    public double LastAcceptedPerMinute { get; private set; }
    public (int Concurrency, int BatchSize) Observe(long accepted, TimeSpan elapsed, bool memoryPressure = false)
    {
        if (accepted < 0 || elapsed <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(accepted));
        LastAcceptedPerMinute = accepted * 60d / elapsed.TotalSeconds;
        if (memoryPressure) { Concurrency = Math.Max(minConcurrency, Concurrency - 1); BatchSize = Math.Max(minBatch, BatchSize / 2); _staleWindows = 0; return (Concurrency, BatchSize); }
        // Probe slowly in one direction; two weak windows reverse direction. This avoids reacting
        // to one noisy sample and prevents rapid oscillation.
        if (_previousRate < 0) _previousRate = LastAcceptedPerMinute;
        else if (LastAcceptedPerMinute < _previousRate * .97) _staleWindows++;
        else if (LastAcceptedPerMinute > _previousRate * 1.03) { _staleWindows = 0; _previousRate = LastAcceptedPerMinute; }
        if (_staleWindows >= 2) { _direction *= -1; _staleWindows = 0; _previousRate = LastAcceptedPerMinute; }
        Concurrency = Math.Clamp(Concurrency + _direction, minConcurrency, maxConcurrency);
        BatchSize = Math.Clamp(BatchSize + _direction, minBatch, maxBatch);
        return (Concurrency, BatchSize);
    }
}
