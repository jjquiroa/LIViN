using System.Text.Json;

namespace EmotionMLPCorpus.Inference;

public enum BackendErrorCode
{
    CudaModelInitializationOom, CudaInferenceOom, CudaKvCacheExhaustion, CudaBatchAllocationOom,
    CudaRuntimeInitializationFailure, UnsupportedKernel, GpuWorkerProcessFailure,
    TpuRuntimeInitializationFailure, TpuModelInitializationFailure, TpuMemoryAllocationFailure,
    TpuCompilationFailure, DistributedInitializationFailure, DistributedCommunicationFailure,
    UnsupportedArchitecture, IncompatibleQuantization, ImpossibleMemoryRequirements, MissingBackendCapability,
    InvalidModelConfiguration, TpuWorkerOrRankTermination, ModelIncompatibility, InvalidConfiguration,
    NetworkError, Timeout, MalformedModelResponse, RequestQueueFull, UnknownBackendError
}

public sealed record BackendErrorEnvelope(string Code, string Backend, string? DeviceIdentity,
    string? WorkerIdentity, string? ModelIdentity, string? ModelInitializationState,
    string? RequestId, string? BatchId, string? ExecutionStage, bool Retryable, bool Permanent,
    string? Diagnostic, string? RecommendedRecovery)
{
    public BackendErrorCode TypedCode => Enum.TryParse<BackendErrorCode>(Code.Replace("_", "", StringComparison.Ordinal).Replace("-", "", StringComparison.Ordinal), true, out var parsed)
        ? parsed : BackendErrorCode.UnknownBackendError;
}

public sealed class BackendInferenceException(BackendErrorEnvelope error, Exception? inner = null)
    : Exception($"Backend {error.Backend} reported {error.TypedCode}: {error.Diagnostic ?? "no diagnostic supplied"}", inner)
{
    public BackendErrorEnvelope Error { get; } = error;
}

public static class BackendErrorProtocol
{
    public static BackendErrorEnvelope Parse(string body, string backend, string model, string stage)
    {
        try
        {
            using var document = JsonDocument.Parse(body);
            if (document.RootElement.TryGetProperty("error", out var error) && error.ValueKind == JsonValueKind.Object)
            {
                string? S(string name) => error.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
                bool B(string name, bool fallback) => error.TryGetProperty(name, out var value) && value.ValueKind is JsonValueKind.True or JsonValueKind.False ? value.GetBoolean() : fallback;
                return new(S("code") ?? "UnknownBackendError", S("backend") ?? backend, S("device_identity"),
                    S("worker_identity"), S("model_identity") ?? model, S("model_initialization_state"),
                    S("request_id"), S("batch_id"), S("execution_stage") ?? stage, B("retryable", false),
                    B("permanent", false), S("diagnostic") ?? body, S("recommended_recovery"));
            }
        }
        catch (JsonException) { }
        return new("UnknownBackendError", backend, null, null, model, "initialized", null, null, stage,
            false, false, body, "operator_intervention");
    }
}
