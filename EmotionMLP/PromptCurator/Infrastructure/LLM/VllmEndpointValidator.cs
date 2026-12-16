using System.Net.Http.Headers;
using System.Text.Json;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.LLM;

/// <summary>Verifies that the remote inference service exposes the configured model before work starts.</summary>
public sealed class VllmEndpointValidator(
    IHttpClientFactory factory,
    IOptions<VllmOptions> options)
{
    public async Task ValidateAsync(LlmPhase phase, CancellationToken cancellationToken)
    {
        VllmPhaseOptions phaseOptions = phase == LlmPhase.Translation
            ? options.Value.Translation
            : options.Value.Curation;

        if (!Uri.TryCreate(phaseOptions.BaseUrl, UriKind.Absolute, out Uri? baseUri))
            throw new InvalidOperationException($"Invalid {phase} vLLM BaseUrl.");

        using HttpClient client = factory.CreateClient("vllm");
        using var request = new HttpRequestMessage(
            HttpMethod.Get, new Uri(baseUri.ToString().TrimEnd('/') + "/models"));
        if (!string.IsNullOrWhiteSpace(phaseOptions.ApiKey))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", phaseOptions.ApiKey);

        using HttpResponseMessage response = await client.SendAsync(
            request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        response.EnsureSuccessStatusCode();
        await using Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken);
        using JsonDocument document = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken);

        if (!document.RootElement.TryGetProperty("data", out JsonElement data) || data.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"The {phase} endpoint did not return the OpenAI-compatible /models response.");

        bool modelAvailable = data.EnumerateArray().Any(item =>
            item.TryGetProperty("id", out JsonElement id) &&
            string.Equals(id.GetString(), phaseOptions.Model, StringComparison.Ordinal));

        if (!modelAvailable)
            throw new InvalidOperationException(
                $"Configured {phase} model '{phaseOptions.Model}' is not advertised by {baseUri}. " +
                "Check the vLLM --served-model-name and Vllm model setting.");
    }
}
