using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.LLM;

public sealed class PromptCurationService(
    VllmChatClient llm,
    PromptLoader promptLoader,
    IOptions<PipelineOptions> pipelineOptions,
    ILogger<PromptCurationService> logger)
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private string? _systemPrompt;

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
        }, JsonDefaults.Options);

        int repairs = Math.Max(0, pipelineOptions.Value.MaxOutputRepairAttempts);
        for (int attempt = 0; attempt <= repairs; attempt++)
        {
            string response = await llm.CompleteAsync(LlmPhase.Curation, systemPrompt, userPrompt, cancellationToken);
            try
            {
                return ParseStrictDecision(response);
            }
            catch (JsonException exception) when (attempt < repairs)
            {
                logger.LogWarning("Invalid curation output for record {RecordId}; requesting repair {Attempt}/{Max}.",
                    source.Id, attempt + 1, repairs);
                logger.LogDebug("Curation validation detail: {Detail}", exception.Message);
                userPrompt =
                    "The previous response did not comply with the required output contract. " +
                    "Return exactly one valid JSON object with exactly 'bridge' and 'reconstructed'. " +
                    "Exactly one must be a non-empty English string and the other must be JSON null. " +
                    "Do not add markdown or any other fields. Original scenario input:\n" + userPrompt;
            }
        }

        throw new InvalidOperationException("Curation output could not be repaired within the configured attempt count.");
    }

    private async Task<string> GetSystemPromptAsync(CancellationToken cancellationToken)
    {
        if (_systemPrompt is not null)
            return _systemPrompt;
        await _gate.WaitAsync(cancellationToken);
        try
        {
            _systemPrompt ??= await promptLoader.LoadCurationAsync(cancellationToken);
            return _systemPrompt;
        }
        finally
        {
            _gate.Release();
        }
    }

    private static CurationDecision ParseStrictDecision(string response)
    {
        using JsonDocument document = JsonDocument.Parse(response);
        if (document.RootElement.ValueKind != JsonValueKind.Object)
            throw new JsonException("Curation response must be a JSON object.");

        JsonProperty[] properties = document.RootElement.EnumerateObject().ToArray();
        if (properties.Length != 2 ||
            properties.Count(x => x.NameEquals("bridge")) != 1 ||
            properties.Count(x => x.NameEquals("reconstructed")) != 1)
            throw new JsonException("Curation JSON must contain exactly 'bridge' and 'reconstructed'.");

        string? bridge = ReadNullableString(document.RootElement.GetProperty("bridge"), "bridge");
        string? reconstructed = ReadNullableString(document.RootElement.GetProperty("reconstructed"), "reconstructed");
        bool hasBridge = !string.IsNullOrWhiteSpace(bridge);
        bool hasReconstruction = !string.IsNullOrWhiteSpace(reconstructed);
        if (hasBridge == hasReconstruction)
            throw new JsonException("Exactly one field must contain a non-empty string.");

        return new CurationDecision(hasBridge ? bridge!.Trim() : null,
            hasReconstruction ? reconstructed!.Trim() : null);
    }

    private static string? ReadNullableString(JsonElement value, string propertyName) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => value.GetString(),
        _ => throw new JsonException($"'{propertyName}' must be a string or JSON null.")
    };
}
