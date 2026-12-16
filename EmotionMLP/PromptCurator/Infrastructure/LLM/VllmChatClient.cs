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

public sealed class VllmChatClient(
    IHttpClientFactory httpClientFactory,
    IOptions<VllmOptions> options,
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
            ? options.Value.Translation
            : options.Value.Curation;
        if (!Uri.TryCreate(phaseOptions.BaseUrl, UriKind.Absolute, out Uri? baseUri) ||
            (baseUri.Scheme != Uri.UriSchemeHttp && baseUri.Scheme != Uri.UriSchemeHttps))
            throw new InvalidOperationException($"Invalid vLLM BaseUrl for {phase}: '{phaseOptions.BaseUrl}'.");

        Uri endpoint = new(baseUri.ToString().TrimEnd('/') + "/chat/completions", UriKind.Absolute);
        var payload = new ChatCompletionRequest
        {
            Model = phaseOptions.Model,
            Messages = [new ChatMessage("system", systemPrompt), new ChatMessage("user", userPrompt)],
            Temperature = phaseOptions.Temperature,
            MaxTokens = phaseOptions.MaxTokens,
            Stream = false,
            ResponseFormat = phaseOptions.UseJsonResponseFormat ? new ResponseFormat("json_object") : null
        };

        using HttpClient client = httpClientFactory.CreateClient("vllm");
        int attempts = Math.Max(1, profile.MaxRetries + 1);

        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(TimeSpan.FromSeconds(profile.RequestTimeoutSeconds));

            using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
            {
                Content = new StringContent(JsonSerializer.Serialize(payload, JsonOptions), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(phaseOptions.ApiKey))
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", phaseOptions.ApiKey);

            try
            {
                using HttpResponseMessage response = await client.SendAsync(
                    request, HttpCompletionOption.ResponseHeadersRead, timeout.Token);
                if (IsTransient(response.StatusCode) && attempt < attempts)
                {
                    TimeSpan delay = RetryDelay(response, attempt);
                    logger.LogWarning("vLLM {Phase} returned HTTP {Status}; retry {Attempt}/{Total} after {Delay:F1}s.",
                        phase, (int)response.StatusCode, attempt, attempts, delay.TotalSeconds);
                    await Task.Delay(delay, cancellationToken);
                    continue;
                }

                string body = await response.Content.ReadAsStringAsync(timeout.Token);
                if (!response.IsSuccessStatusCode)
                {
                    string excerpt = body.Length > 1800 ? body[..1800] : body;
                    throw new HttpRequestException(
                        $"vLLM {phase} failed with HTTP {(int)response.StatusCode} ({response.ReasonPhrase}). Body: {excerpt}",
                        null, response.StatusCode);
                }

                ChatCompletionResponse? result = JsonSerializer.Deserialize<ChatCompletionResponse>(body, JsonOptions);
                string? content = result?.Choices?.FirstOrDefault()?.Message?.Content;
                if (string.IsNullOrWhiteSpace(content))
                    throw new InvalidDataException($"vLLM {phase} returned an empty message.");
                return content.Trim();
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested && attempt < attempts)
            {
                TimeSpan delay = Backoff(attempt);
                logger.LogWarning("vLLM {Phase} request timed out; retry {Attempt}/{Total} after {Delay:F1}s.",
                    phase, attempt, attempts, delay.TotalSeconds);
                await Task.Delay(delay, cancellationToken);
            }
            catch (HttpRequestException exception) when (IsTransient(exception.StatusCode) && attempt < attempts)
            {
                TimeSpan delay = Backoff(attempt);
                logger.LogWarning(exception, "Transient vLLM {Phase} error; retry {Attempt}/{Total} after {Delay:F1}s.",
                    phase, attempt, attempts, delay.TotalSeconds);
                await Task.Delay(delay, cancellationToken);
            }
        }

        throw new InvalidOperationException($"vLLM {phase} exhausted its retry budget.");
    }

    private static bool IsTransient(HttpStatusCode? status) =>
        !status.HasValue || status == HttpStatusCode.RequestTimeout || status == (HttpStatusCode)429 || (int)status.Value >= 500;

    private static TimeSpan RetryDelay(HttpResponseMessage response, int attempt)
    {
        if (response.Headers.RetryAfter?.Delta is TimeSpan delta)
            return Clamp(delta);
        if (response.Headers.RetryAfter?.Date is DateTimeOffset date)
            return Clamp(date - DateTimeOffset.UtcNow);
        return Backoff(attempt);
    }

    private static TimeSpan Backoff(int attempt) =>
        TimeSpan.FromSeconds(Math.Min(60, Math.Pow(2, Math.Min(attempt, 6)) + Random.Shared.NextDouble()));

    private static TimeSpan Clamp(TimeSpan delay) => TimeSpan.FromSeconds(Math.Clamp(delay.TotalSeconds, 1, 120));

    private sealed record ChatCompletionRequest
    {
        [JsonPropertyName("model")] public string Model { get; init; } = "";
        [JsonPropertyName("messages")] public IReadOnlyList<ChatMessage> Messages { get; init; } = [];
        [JsonPropertyName("temperature")] public double Temperature { get; init; }
        [JsonPropertyName("max_tokens")] public int MaxTokens { get; init; }
        [JsonPropertyName("stream")] public bool Stream { get; init; }
        [JsonPropertyName("response_format")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public ResponseFormat? ResponseFormat { get; init; }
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
