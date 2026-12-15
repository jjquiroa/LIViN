using System.Text.Json.Serialization;
using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Serialization;

/// <summary>
/// Compile-time JSON metadata. No reflection-based fallback is enabled by the project.
/// </summary>
[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    GenerationMode = JsonSourceGenerationMode.Default,
    WriteIndented = false)]
[JsonSerializable(typeof(GeneratorCatalog))]
[JsonSerializable(typeof(GeneratedPrompt))]
internal partial class CatalogJsonContext : JsonSerializerContext
{
}
