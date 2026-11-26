using System.Collections.Concurrent;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using EmotionMLPCorpus.Domain;
using Parquet;

namespace EmotionMLPCorpus.Persistence;

public sealed class PersistentDeduplicator(string root) : IAsyncDisposable
{
    private readonly ConcurrentDictionary<string, byte> _exact = new(StringComparer.Ordinal);
    private readonly List<Entry> _approx = []; private readonly Dictionary<(string Kind, int Band, ushort Value), List<int>> _bands = [];
    private readonly object _gate = new(); private readonly SemaphoreSlim _writeGate = new(1, 1); private readonly string _file = Path.Combine(root, "dedupe.jsonl"); private FileStream? _stream; private StreamWriter? _writer; private long _writes;
    public async Task LoadAsync(CancellationToken ct = default)
    {
        Directory.CreateDirectory(root);
        if (File.Exists(_file)) { await RepairTrailingLineAsync(ct); await foreach (var line in File.ReadLinesAsync(_file, ct)) { try { var row = System.Text.Json.JsonSerializer.Deserialize<Entry>(line); if (row is not null) lock (_gate) Index(row); } catch { throw new InvalidDataException("Corrupt dedupe index; refusing unsafe resume."); } } }
        _stream = new FileStream(_file, FileMode.Append, FileAccess.Write, FileShare.Read, 65536, true); _writer = new StreamWriter(_stream);
        if (_approx.Count == 0 && File.Exists(Path.Combine(root, "manifest.json"))) await RebuildFromParquetAsync(ct);
    }
    public async Task EnsureMatchesCheckpointAsync(long persistedRows, CancellationToken ct = default)
    {
        if (_approx.Count == persistedRows) return;
        await _writer!.DisposeAsync(); await _stream!.DisposeAsync(); _writer = null; _stream = null; _exact.Clear(); _approx.Clear(); _bands.Clear();
        await using (var truncate = new FileStream(_file, FileMode.Create, FileAccess.Write, FileShare.None, 1, true)) await truncate.FlushAsync(ct);
        _stream = new FileStream(_file, FileMode.Append, FileAccess.Write, FileShare.Read, 65536, true); _writer = new StreamWriter(_stream); await RebuildFromParquetAsync(ct);
    }
    private async Task RepairTrailingLineAsync(CancellationToken ct)
    {
        await using var f = new FileStream(_file, FileMode.Open, FileAccess.ReadWrite, FileShare.Read, 4096, true); if (f.Length == 0) return; f.Position = f.Length - 1; var last = f.ReadByte(); if (last == 10) return;
        var pos = f.Length; var buffer = new byte[4096]; long cut = 0; while (pos > 0) { var n = (int)Math.Min(buffer.Length, pos); pos -= n; f.Position = pos; await f.ReadExactlyAsync(buffer.AsMemory(0, n), ct); for (var i = n - 1; i >= 0; i--) if (buffer[i] == 10) { cut = pos + i + 1; pos = 0; break; } }
        f.SetLength(cut); f.Flush(true);
    }
    public async Task<bool> TryAddAsync(SampleRecord s, CancellationToken ct = default)
    {
        var content = s.Kind + "\n" + (s.Kind == "phrase" ? s.Text : string.Join("\n", s.Turns.Select(t => t.Speaker + ":" + t.Text))); var labels = string.Join(',', s.LabelIds.Order()); var profile = string.Join(',', s.Comprehension.ToArray().Select(x => x.ToString("F3", System.Globalization.CultureInfo.InvariantCulture))); var canonical = content + $"\nlabels={labels}\nprofile={profile}";
        var hash = TextIdentity.Hash(canonical); var fp = SimHash(content);
        if (_exact.ContainsKey(hash)) return false;
        lock (_gate) { var candidates = CandidateIds(s.Kind, fp); if (candidates.Any(i => Hamming(_approx[i].SimHash, fp) <= 3 && LabelOverlap(_approx[i].Labels, labels) >= .75 && ProfilesClose(_approx[i].Profile, profile))) return false; }
        var entry = new Entry(hash, fp, s.Kind, labels, profile); var json = System.Text.Json.JsonSerializer.Serialize(entry);
        await _writeGate.WaitAsync(ct); try { if (_exact.ContainsKey(hash)) return false; await _writer!.WriteLineAsync(json.AsMemory(), ct); await _writer.FlushAsync(ct); if (++_writes % 100 == 0) _stream!.Flush(true); lock (_gate) Index(entry); } finally { _writeGate.Release(); }
        return true;
    }
    private sealed record Entry(string Hash, ulong SimHash, string Kind, string Labels, string Profile);
    private async Task RebuildFromParquetAsync(CancellationToken ct)
    {
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")))
        {
            await using var fs = File.OpenRead(path); using var reader = await ParquetReader.CreateAsync(fs, cancellationToken: ct);
            var kindField = reader.Schema.DataFields.Single(x => x.Name == "kind"); var textField = reader.Schema.DataFields.Single(x => x.Name == "text"); var turnsField = reader.Schema.DataFields.Single(x => x.Name == "turns_json"); var labelsField = reader.Schema.DataFields.Single(x => x.Name == "label_ids_json"); var profileFields = new[] { "rpg_comprehension", "cyberpunk_comprehension", "internet_comprehension", "advanced_english_comprehension" }.Select(n => reader.Schema.DataFields.Single(x => x.Name == n)).ToArray();
            for (var group = 0; group < reader.RowGroupCount; group++)
            {
                using var rg = reader.OpenRowGroupReader(group); var kinds = (string[])(await rg.ReadColumnAsync(kindField)).Data; var texts = (string[])(await rg.ReadColumnAsync(textField)).Data; var turnJson = (string[])(await rg.ReadColumnAsync(turnsField)).Data; var labelJson = (string[])(await rg.ReadColumnAsync(labelsField)).Data; var profileValues = new float[4][]; for (var j = 0; j < 4; j++) profileValues[j] = (float[])(await rg.ReadColumnAsync(profileFields[j])).Data;
                for (var i = 0; i < kinds.Length; i++)
                {
                    var turns = kinds[i] == "conversation" ? System.Text.Json.JsonSerializer.Deserialize<Turn[]>(turnJson[i]) ?? [] : []; var content = kinds[i] + "\n" + (kinds[i] == "phrase" ? texts[i] : string.Join("\n", turns.Select(t => t.Speaker + ":" + t.Text))); var labelIds = System.Text.Json.JsonSerializer.Deserialize<int[]>(labelJson[i]) ?? []; var labels = string.Join(',', labelIds.Order()); var profile = string.Join(',', profileValues.Select(x => x[i].ToString("F3", System.Globalization.CultureInfo.InvariantCulture))); var canonical = content + $"\nlabels={labels}\nprofile={profile}"; var row = new Entry(TextIdentity.Hash(canonical), SimHash(content), kinds[i], labels, profile);
                    lock (_gate) Index(row); await _writer!.WriteLineAsync(System.Text.Json.JsonSerializer.Serialize(row).AsMemory(), ct); if (++_writes % 1000 == 0) await _writer.FlushAsync(ct);
                }
            }
        }
        await _writer!.FlushAsync(ct); _stream!.Flush(true);
    }
    private void Index(Entry entry) { if (!_exact.TryAdd(entry.Hash, 0)) return; var id = _approx.Count; _approx.Add(entry); for (var band = 0; band < 4; band++) { var value = (ushort)((entry.SimHash >> (band * 16)) & 0xffff); var key = (entry.Kind, band, value); if (!_bands.TryGetValue(key, out var ids)) _bands[key] = ids = []; ids.Add(id); } }
    private int[] CandidateIds(string kind, ulong fp) { var ids = new HashSet<int>(); for (var band = 0; band < 4; band++) { var key = (kind, band, (ushort)((fp >> (band * 16)) & 0xffff)); if (_bands.TryGetValue(key, out var found)) ids.UnionWith(found); } return ids.ToArray(); }
    private static ulong SimHash(string text)
    {
        var tokens = TextIdentity.Normalize(text).Split(' ', StringSplitOptions.RemoveEmptyEntries); Span<int> votes = stackalloc int[64];
        foreach (var gram in tokens.Chunk(3).Select(x => string.Join(' ', x))) { var h = SHA256.HashData(Encoding.UTF8.GetBytes(gram)); var v = BitConverter.ToUInt64(h); for (var i = 0; i < 64; i++) votes[i] += ((v >> i) & 1) == 1 ? 1 : -1; }
        ulong result = 0; for (var i = 0; i < 64; i++) if (votes[i] >= 0) result |= 1UL << i; return result;
    }
    private static int Hamming(ulong a, ulong b) => BitOperations.PopCount(a ^ b);
    private static double LabelOverlap(string a, string b) { var x = a.Split(',', StringSplitOptions.RemoveEmptyEntries).ToHashSet(); var y = b.Split(',', StringSplitOptions.RemoveEmptyEntries).ToHashSet(); return x.Count == 0 && y.Count == 0 ? 1 : (double)x.Intersect(y).Count() / Math.Max(x.Count, y.Count); }
    private static bool ProfilesClose(string a, string b) { var x = a.Split(',').Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray(); var y = b.Split(',').Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray(); return x.Length == 4 && y.Length == 4 && x.Zip(y).All(p => Math.Abs(p.First - p.Second) <= .12); }
    public async ValueTask DisposeAsync() { if (_writer is not null) { await _writer.FlushAsync(); _stream!.Flush(true); await _writer.DisposeAsync(); await _stream.DisposeAsync(); } _writeGate.Dispose(); }
}
