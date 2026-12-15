using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;

namespace PromptCurator.Application;

public sealed class PromptCurationService(
    VllmChatClient llm,
    PromptLoader promptLoader,
    IOptions<PipelineOptions> pipelineOptions,
    ILogger<PromptCurationService> logger)
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.Never
    };

    private string? _systemPrompt;
    private readonly SemaphoreSlim _promptGate = new(1, 1);

    public async Task<CurationDecision> CurateAsync(TranslatedPrompt source, CancellationToken cancellationToken)
    {
        string systemPrompt = await GetSystemPromptAsync(cancellationToken);
        string userPrompt = JsonSerializer.Serialize(new
        {
            source.Id,
            source.Seed,
            source.Index,
            source.Mode,
            source.PrimaryWorldId,
            source.SecondaryWorldId,
            source.CharacterAId,
            source.CharacterBId,
            source.LocationId,
            source.MotiveId,
            source.DynamicId,
            prompt = source.TranslatedPromptText
        }, JsonOptions);

        int repairAttempts = Math.Max(0, pipelineOptions.Value.MaxOutputRepairAttempts);
        for (int attempt = 0; attempt <= repairAttempts; attempt++)
        {
            string response = await llm.CompleteAsync(LlmPhase.Curation, systemPrompt, userPrompt, cancellationToken);
            try
            {
                return ParseStrictDecision(response);
            }
            catch (JsonException exception) when (attempt < repairAttempts)
            {
                logger.LogWarning("Curation output for record {RecordId} was invalid JSON/shape; requesting repair ({Attempt}/{Max}).",
                    source.Id, attempt + 1, repairAttempts);
                userPrompt =
                    "The previous response did not comply with the required output contract. " +
                    "Return exactly one valid JSON object with exactly 'bridge' and 'reconstructed'. " +
                    "Exactly one must be a non-empty English string and the other must be JSON null. " +
                    "Do not add markdown or any other fields. Original scenario input:\n" + userPrompt;
                logger.LogDebug("Curation validation detail: {Detail}", exception.Message);
            }
        }

        throw new InvalidOperationException("Curation output could not be repaired within the configured attempt count.");
    }

    private async Task<string> GetSystemPromptAsync(CancellationToken cancellationToken)
    {
        if (_systemPrompt is not null)
            return _systemPrompt;

        await _promptGate.WaitAsync(cancellationToken);
        try
        {
            _systemPrompt ??= await promptLoader.LoadCurationAsync(cancellationToken);
            return _systemPrompt;
        }
        finally
        {
            _promptGate.Release();
        }
    }

    private static CurationDecision ParseStrictDecision(string response)
    {
        using JsonDocument document = JsonDocument.Parse(response);
        if (document.RootElement.ValueKind != JsonValueKind.Object)
            throw new JsonException("Curation response must be a JSON object.");

        var properties = document.RootElement.EnumerateObject().ToArray();
        if (properties.Length != 2 ||
            properties.Count(x => x.NameEquals("bridge")) != 1 ||
            properties.Count(x => x.NameEquals("reconstructed")) != 1)
            throw new JsonException("Curation JSON must contain exactly 'bridge' and 'reconstructed'.");

        JsonElement bridgeElement = document.RootElement.GetProperty("bridge");
        JsonElement reconstructedElement = document.RootElement.GetProperty("reconstructed");
        string? bridge = ReadNullableString(bridgeElement, "bridge");
        string? reconstructed = ReadNullableString(reconstructedElement, "reconstructed");

        bool bridgePresent = !string.IsNullOrWhiteSpace(bridge);
        bool reconstructedPresent = !string.IsNullOrWhiteSpace(reconstructed);
        if (bridgePresent == reconstructedPresent)
            throw new JsonException("Exactly one of 'bridge' and 'reconstructed' must be a non-empty string.");

        return new CurationDecision(bridgePresent ? bridge!.Trim() : null,
            reconstructedPresent ? reconstructed!.Trim() : null);
    }

    private static string? ReadNullableString(JsonElement element, string propertyName) => element.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => element.GetString(),
        _ => throw new JsonException($"'{propertyName}' must be a string or JSON null.")
    };
}
