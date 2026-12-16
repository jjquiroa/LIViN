using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Application;

public static class RunIdentity
{
    public static (string RunId, string Fingerprint) ForTranslation(
        HubFileInfo source,
        DatasetOptions dataset,
        string repoId,
        VllmPhaseOptions model,
        string prompt,
        int? limit)
    {
        string promptHash = Hash(Encoding.UTF8.GetBytes(prompt));
        var identity = new
        {
            schema = 1,
            stage = "translate",
            repo = repoId,
            path = dataset.FilePathInRepo,
            sourceBlobId = source.BlobId,
            model = model.Model,
            modelRevision = model.ModelRevision,
            promptSha256 = promptHash,
            temperature = model.Temperature,
            maxTokens = model.MaxTokens,
            responseFormat = model.UseJsonResponseFormat,
            limit
        };
        string fingerprint = Hash(JsonSerializer.SerializeToUtf8Bytes(identity, JsonDefaults.Options));
        return (fingerprint, fingerprint);
    }

    public static (string RunId, string Fingerprint) ForCuration(
        string translationRunId,
        VllmPhaseOptions model,
        string prompt,
        int maxOutputRepairAttempts,
        int? limit)
    {
        string promptHash = Hash(Encoding.UTF8.GetBytes(prompt));
        var identity = new
        {
            schema = 1,
            stage = "curate",
            translationRunId,
            model = model.Model,
            modelRevision = model.ModelRevision,
            promptSha256 = promptHash,
            temperature = model.Temperature,
            maxTokens = model.MaxTokens,
            responseFormat = model.UseJsonResponseFormat,
            maxOutputRepairAttempts,
            limit
        };
        string fingerprint = Hash(JsonSerializer.SerializeToUtf8Bytes(identity, JsonDefaults.Options));
        return (fingerprint, fingerprint);
    }

    private static string Hash(byte[] bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
}
