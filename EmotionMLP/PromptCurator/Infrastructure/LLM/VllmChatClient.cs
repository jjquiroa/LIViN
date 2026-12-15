using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.LLM;

public enum LlmPhase
{
    Translation,
    Curation
}

/// <summary>HTTP client for the OpenAI-compatible vLLM /v1/chat/completions endpoint.</summary>
public sealed class VllmChatClient(
    IHttpClientFactory httpClientFactory,
    IOptions<VllmOptions> vllmOptions,
    RuntimeProfile profile,
    ILogger<VllmChatClient> logger)
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    public async Task<string> CompleteAsync(
        LlmPhase phase,
        string systemPrompt,
        string userPrompt,
        CancellationToken cancellationToken)
    {
        VllmPhaseOptions phaseOptions = phase == LlmPhase.Translation
            ? vllmOptions.Value.Translation
            : vllmOptions.Value.Curation;
        string baseUrl = phase == LlmPhase.Translation
            ? profile.TranslationBaseUrl
            : profile.CurationBaseUrl;
        if (!Uri.TryCreate(baseUrl, UriKind.Absolute, out var baseUri) ||
            (baseUri.Scheme != Uri.UriSchemeHttp && baseUri.Scheme != Uri.UriSchemeHttps))
            throw new InvalidOperationException($"Invalid vLLM endpoint for {phase}: '{baseUrl}'.");

        var endpoint = new Uri(baseUri.ToString().TrimEnd('/') + "/chat/completions", UriKind.Absolute);
        var payload = new ChatCompletionRequest
        {
            Model = phaseOptions.Model,
            Messages =
            [
                new ChatMessage("system", systemPrompt),
                new ChatMessage("user", userPrompt)
            ],
            Temperature = phaseOptions.Temperature,
            MaxTokens = phaseOptions.MaxTokens,
            Stream = false,
            ResponseFormat = phaseOptions.UseJsonResponseFormat ? new ResponseFormat("json_object") : null
        };

        using HttpClient client = httpClientFactory.CreateClient("vllm");
        int totalAttempts = Math.Max(1, profile.MaxRetries + 1);

        for (int attempt = 1; attempt <= totalAttempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutSource.CancelAfter(TimeSpan.FromSeconds(profile.RequestTimeoutSeconds));

            using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
            {
                Content = new StringContent(JsonSerializer.Serialize(payload, JsonOptions), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(phaseOptions.ApiKey))
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", phaseOptions.ApiKey);

            try
            {
                using HttpResponseMessage response = await client.SendAsync(
                    request, HttpCompletionOption.ResponseHeadersRead, timeoutSource.Token);

                if (IsTransient(response.StatusCode) && attempt < totalAttempts)
                {
                    TimeSpan delay = GetRetryDelay(response, attempt);
                    logger.LogWarning("vLLM {Phase} returned HTTP {StatusCode}; retry {Attempt}/{Total} in {DelaySeconds:F1}s.",
                        phase, (int)response.StatusCode, attempt, totalAttempts, delay.TotalSeconds);
                    await Task.Delay(delay, cancellationToken);
                    continue;
                }

                string responseBody = await response.Content.ReadAsStringAsync(timeoutSource.Token);
                if (!response.IsSuccessStatusCode)
                {
                    string excerpt = responseBody.Length > 1800 ? responseBody[..1800] : responseBody;
                    throw new HttpRequestException(
                        $"vLLM {phase} failed with HTTP {(int)response.StatusCode} ({response.ReasonPhrase}). Body: {excerpt}",
                        null,
                        response.StatusCode);
                }

                ChatCompletionResponse? result;
                try
                {
                    result = JsonSerializer.Deserialize<ChatCompletionResponse>(responseBody, JsonOptions);
                }
                catch (JsonException exception)
                {
                    throw new InvalidDataException("vLLM returned a malformed Chat Completions response.", exception);
                }

                string? content = result?.Choices?.FirstOrDefault()?.Message?.Content;
                if (string.IsNullOrWhiteSpace(content))
                    throw new InvalidDataException($"vLLM {phase} returned an empty message content.");

                return content.Trim();
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && attempt < totalAttempts)
            {
                TimeSpan delay = Backoff(attempt);
                logger.LogWarning("vLLM {Phase} timed out; retry {Attempt}/{Total} in {DelaySeconds:F1}s.",
                    phase, attempt, totalAttempts, delay.TotalSeconds);
                await Task.Delay(delay, cancellationToken);
            }
            catch (HttpRequestException exception) when (IsTransient(exception.StatusCode) && attempt < totalAttempts)
            {
                TimeSpan delay = Backoff(attempt);
                logger.LogWarning(exception, "Transient vLLM {Phase} network error; retry {Attempt}/{Total} in {DelaySeconds:F1}s.",
                    phase, attempt, totalAttempts, delay.TotalSeconds);
                await Task.Delay(delay, cancellationToken);
            }
        }

        throw new InvalidOperationException($"vLLM {phase} exhausted its retry budget.");
    }

    private static bool IsTransient(HttpStatusCode? statusCode) =>
        !statusCode.HasValue ||
        statusCode.Value == HttpStatusCode.RequestTimeout ||
        (int)statusCode.Value >= 500 ||
        statusCode.Value == (HttpStatusCode)429;

    private static TimeSpan GetRetryDelay(HttpResponseMessage response, int attempt)
    {
        if (response.Headers.RetryAfter?.Delta is TimeSpan delta)
            return ClampDelay(delta);
        if (response.Headers.RetryAfter?.Date is DateTimeOffset date)
            return ClampDelay(date - DateTimeOffset.UtcNow);
        return Backoff(attempt);
    }

    private static TimeSpan Backoff(int attempt)
    {
        double seconds = Math.Min(60, Math.Pow(2, Math.Min(attempt, 6)) + Random.Shared.NextDouble());
        return TimeSpan.FromSeconds(seconds);
    }

    private static TimeSpan ClampDelay(TimeSpan delay) =>
        TimeSpan.FromSeconds(Math.Clamp(delay.TotalSeconds, 1, 120));

    private sealed record ChatCompletionRequest
    {
        [JsonPropertyName("model")] public string Model { get; init; } = "";
        [JsonPropertyName("messages")] public IReadOnlyList<ChatMessage> Messages { get; init; } = [];
        [JsonPropertyName("temperature")] public double Temperature { get; init; }
        [JsonPropertyName("max_tokens")] public int MaxTokens { get; init; }
        [JsonPropertyName("stream")] public bool Stream { get; init; }
        [JsonPropertyName("response_format")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ResponseFormat? ResponseFormat { get; init; }
    }

    private sealed record ChatMessage(
        [property: JsonPropertyName("role")] string Role,
        [property: JsonPropertyName("content")] string Content);

    private sealed record ResponseFormat([property: JsonPropertyName("type")] string Type);

    private sealed record ChatCompletionResponse
    {
        [JsonPropertyName("choices")] public List<ChatChoice>? Choices { get; init; }
    }

    private sealed record ChatChoice
    {
        [JsonPropertyName("message")] public ChatMessageResponse? Message { get; init; }
    }

    private sealed record ChatMessageResponse
    {
        [JsonPropertyName("content")] public string? Content { get; init; }
    }
}
