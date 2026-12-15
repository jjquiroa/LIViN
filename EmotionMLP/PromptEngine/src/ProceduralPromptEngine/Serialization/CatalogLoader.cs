using System.Text.Json;
using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Serialization;

public static class CatalogLoader
{
    public static async Task<GeneratorCatalog> LoadAsync(
        string path,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        await using var stream = new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 64 * 1024,
            options: FileOptions.Asynchronous | FileOptions.SequentialScan);

        var catalog = await JsonSerializer.DeserializeAsync(
            stream,
            CatalogJsonContext.Default.GeneratorCatalog,
            cancellationToken);

        if (catalog is null)
        {
            throw new InvalidDataException($"The catalog at '{path}' is empty or invalid.");
        }

        CatalogValidator.ValidateOrThrow(catalog);
        return catalog;
    }
}
