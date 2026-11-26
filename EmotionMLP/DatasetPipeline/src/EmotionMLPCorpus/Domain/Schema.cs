using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace EmotionMLPCorpus.Domain;

public sealed record Label(int Id, string Name);
public sealed class LabelCatalog
{
    public required IReadOnlyList<Label> Labels { get; init; }
    public static LabelCatalog Load(string path)
    {
        var names = JsonSerializer.Deserialize<string[]>(File.ReadAllText(path)) ?? throw new InvalidDataException("labels.json is empty");
        if (names.Length != 65 || names.Distinct(StringComparer.Ordinal).Count() != 65) throw new InvalidDataException("The canonical schema must contain exactly 65 unique labels.");
        return new() { Labels = names.Select((n, i) => new Label(i, n)).ToArray() };
    }
}

public sealed record Comprehension(float Rpg, float Cyberpunk, float Internet, float AdvancedEnglish)
{
    public float[] ToArray() => [Rpg, Cyberpunk, Internet, AdvancedEnglish];
    public bool IsValid => ToArray().All(x => float.IsFinite(x) && x is >= 0 and <= 1);
}
public sealed record Turn(string Speaker, string Text);
public sealed record SampleRecord
{
    public int SchemaVersion { get; init; } = 1;
    public required string Id { get; init; }
    public required string Kind { get; init; }
    public required string Text { get; init; }
    public string? ConversationId { get; init; }
    public IReadOnlyList<Turn> Turns { get; init; } = [];
    public string? TargetSpeaker { get; init; }
    public int TokenCount { get; init; }
    public bool SourceContinues { get; init; }
    public required int[] LabelIds { get; init; }
    public required string[] LabelNames { get; init; }
    public int ActiveLabelCount => LabelIds.Length;
    public bool IsMultitarget => ActiveLabelCount > 1;
    public required Comprehension Comprehension { get; init; }
    public string GeneratorModel { get; init; } = "";
    public string ClassifierModel { get; init; } = "";
    public string PromptVersion { get; init; } = "scenario-v1";
    public ulong Seed { get; init; }
    public DateTimeOffset GeneratedAt { get; init; } = DateTimeOffset.UtcNow;
    public string Validation { get; init; } = "accepted";
    public string? Provenance { get; init; }
    public string SplitGroupId => ConversationId ?? Id;
}

public static class TextIdentity
{
    public static string Normalize(string text)
    {
        var sb = new StringBuilder(); bool space = false;
        foreach (var rune in text.Normalize(NormalizationForm.FormKC).EnumerateRunes())
        {
            if (Rune.IsWhiteSpace(rune)) { space = sb.Length > 0; continue; }
            if (space) sb.Append(' ');
            sb.Append(rune.ToString().ToLowerInvariant()); space = false;
        }
        return sb.ToString();
    }
    public static string Hash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(Normalize(text)))).ToLowerInvariant();
    // Unicode scalar values, not UTF-16 code units: emoji count as one character.
    public static int CharacterCount(string text) => text.EnumerateRunes().Count();
}
