using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace EmotionMLPCorpus.Validation;

public interface ITextTokenizer { int Count(string text); }

/// <summary>Byte-level BPE from the exact Hugging Face tokenizer.json used by the consuming MLP.</summary>
public sealed class ConsumerTokenizer : ITextTokenizer
{
    public const string Model = "nomic-ai/modernbert-embed-base";
    public const string Revision = "d556a88e332558790b210f7bdbe87da2fa94a8d8";
    private static readonly Regex Pieces = new("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+", RegexOptions.Compiled | RegexOptions.CultureInvariant);
    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<string, int> _mergeRanks;
    private readonly Dictionary<byte, Rune> _byteEncoder;
    private readonly string[] _addedTokens;
    private ConsumerTokenizer(Dictionary<string, int> vocab, Dictionary<string, int> ranks, string[] addedTokens)
    { _vocab = vocab; _mergeRanks = ranks; _addedTokens = addedTokens.OrderByDescending(x => x.Length).ToArray(); _byteEncoder = BuildByteEncoder(); }
    public static async Task<ConsumerTokenizer> LoadAsync(string cacheDir, CancellationToken ct = default)
    {
        Directory.CreateDirectory(cacheDir); var file = Path.Combine(cacheDir, $"modernbert-tokenizer-{Revision}.json");
        if (!File.Exists(file)) { using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(3) }; var bytes = await http.GetByteArrayAsync($"https://huggingface.co/{Model}/resolve/{Revision}/tokenizer.json", ct); await File.WriteAllBytesAsync(file, bytes, ct); }
        return await LoadFileAsync(file, ct);
    }
    public static async Task<ConsumerTokenizer> LoadFileAsync(string file, CancellationToken ct = default)
    {
        using var json = JsonDocument.Parse(await File.ReadAllTextAsync(file, ct)); var model = json.RootElement.GetProperty("model");
        if (model.GetProperty("type").GetString() != "BPE" || json.RootElement.GetProperty("pre_tokenizer").GetProperty("type").GetString() != "ByteLevel") throw new InvalidDataException("Tokenizer is not the expected ModernBERT byte-level BPE definition.");
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal); foreach (var p in model.GetProperty("vocab").EnumerateObject()) vocab[p.Name] = p.Value.GetInt32();
        var ranks = new Dictionary<string, int>(StringComparer.Ordinal); var rank = 0; foreach (var pair in model.GetProperty("merges").EnumerateArray()) { var a = pair[0].GetString()!; var b = pair[1].GetString()!; ranks[PairKey(a, b)] = rank++; }
        var added = json.RootElement.TryGetProperty("added_tokens", out var entries) ? entries.EnumerateArray().Select(x => x.GetProperty("content").GetString()!).Where(x => !string.IsNullOrEmpty(x)).Distinct(StringComparer.Ordinal).ToArray() : [];
        return new(vocab, ranks, added);
    }
    public int Count(string text)
    {
        text = text.Normalize(NormalizationForm.FormC); var count = 2; // tokenizer.json TemplateProcessing inserts [CLS] and [SEP].
        var position = 0;
        while (position < text.Length)
        {
            var nextIndex = text.Length; string? added = null;
            foreach (var candidate in _addedTokens) { var found = text.IndexOf(candidate, position, StringComparison.Ordinal); if (found >= 0 && (found < nextIndex || found == nextIndex && candidate.Length > (added?.Length ?? 0))) { nextIndex = found; added = candidate; } }
            if (nextIndex > position) count += CountBpe(text[position..nextIndex]);
            if (added is null) break; count++; position = nextIndex + added.Length;
        }
        return count;
    }
    private int CountBpe(string text)
    {
        var count = 0; foreach (Match match in Pieces.Matches(text))
        {
            var bytes = Encoding.UTF8.GetBytes(match.Value); var symbols = bytes.Select(b => _byteEncoder[b].ToString()).ToList();
            while (symbols.Count > 1)
            {
                var bestRank = int.MaxValue; var best = -1;
                for (var i = 0; i < symbols.Count - 1; i++) if (_mergeRanks.TryGetValue(PairKey(symbols[i], symbols[i + 1]), out var r) && r < bestRank) { bestRank = r; best = i; }
                if (best < 0) break; symbols[best] += symbols[best + 1]; symbols.RemoveAt(best + 1);
            }
            foreach (var symbol in symbols) { if (_vocab.ContainsKey(symbol)) count++; else if (_vocab.ContainsKey("[UNK]")) count++; else throw new InvalidDataException($"Byte-level BPE token absent from pinned vocabulary: {symbol}"); }
        }
        return count;
    }
    private static string PairKey(string a, string b) => a + "\u0000" + b;
    private static Dictionary<byte, Rune> BuildByteEncoder()
    {
        var visible = new List<int>(); visible.AddRange(Enumerable.Range(33, 94)); visible.AddRange(Enumerable.Range(161, 12)); visible.AddRange(Enumerable.Range(174, 82));
        var map = new Dictionary<byte, Rune>(); var bs = Enumerable.Range(0, 256).Where(x => visible.Contains(x)).ToList(); var cs = bs.ToList(); var n = 0;
        for (var b = 0; b < 256; b++) if (!visible.Contains(b)) { bs.Add(b); cs.Add(256 + n++); }
        for (var i = 0; i < bs.Count; i++) map[(byte)bs[i]] = new Rune(cs[i]); return map;
    }
}
