using Microsoft.Extensions.Logging;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.LLM;

public sealed class PromptTranslationService(
    VllmChatClient llm,
    PromptLoader promptLoader,
    ILogger<PromptTranslationService> logger)
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private string? _systemPrompt;

    public async Task<string> TranslateAsync(string source, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(source))
            return source;

        string prompt = await GetSystemPromptAsync(cancellationToken);
        string result = await llm.CompleteAsync(LlmPhase.Translation, prompt, source, cancellationToken);
        if (string.IsNullOrWhiteSpace(result))
            throw new InvalidDataException("Translation model returned an empty translation.");

        logger.LogDebug("Translated prompt: {SourceLength} -> {ResultLength} characters.", source.Length, result.Length);
        return result;
    }

    private async Task<string> GetSystemPromptAsync(CancellationToken cancellationToken)
    {
        if (_systemPrompt is not null)
            return _systemPrompt;
        await _gate.WaitAsync(cancellationToken);
        try
        {
            _systemPrompt ??= await promptLoader.LoadTranslationAsync(cancellationToken);
            return _systemPrompt;
        }
        finally
        {
            _gate.Release();
        }
    }
}
