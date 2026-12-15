using Microsoft.Extensions.Logging;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;

namespace PromptCurator.Application;

public sealed class PromptTranslationService(
    VllmChatClient llm,
    PromptLoader promptLoader,
    ILogger<PromptTranslationService> logger)
{
    private string? _systemPrompt;
    private readonly SemaphoreSlim _promptGate = new(1, 1);

    public async Task<string> TranslateAsync(string spanishPrompt, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(spanishPrompt))
            return spanishPrompt;

        string systemPrompt = await GetSystemPromptAsync(cancellationToken);
        string translated = await llm.CompleteAsync(LlmPhase.Translation, systemPrompt, spanishPrompt, cancellationToken);
        if (string.IsNullOrWhiteSpace(translated))
            throw new InvalidDataException("The translation model returned an empty translation.");

        logger.LogDebug("Translated prompt ({OriginalLength} -> {TranslatedLength} chars).",
            spanishPrompt.Length, translated.Length);
        return translated;
    }

    private async Task<string> GetSystemPromptAsync(CancellationToken cancellationToken)
    {
        if (_systemPrompt is not null)
            return _systemPrompt;

        await _promptGate.WaitAsync(cancellationToken);
        try
        {
            _systemPrompt ??= await promptLoader.LoadTranslationAsync(cancellationToken);
            return _systemPrompt;
        }
        finally
        {
            _promptGate.Release();
        }
    }
}
