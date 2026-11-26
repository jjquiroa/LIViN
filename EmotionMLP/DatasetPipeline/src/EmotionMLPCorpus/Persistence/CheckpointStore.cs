using System.Security.Cryptography;
using System.Text.Json;
using EmotionMLPCorpus.Domain;
using Parquet;
using Parquet.Data;
using Parquet.Schema;
using EmotionMLPCorpus.Generation;

namespace EmotionMLPCorpus.Persistence;

public sealed class CheckpointStore(string root, int interval, LabelCatalog catalog)
{
    public sealed class CheckpointBackupException(string message, Exception inner) : IOException(message, inner);
    private readonly List<SampleRecord> _pending = []; private readonly HashSet<string> _recordIds = new(StringComparer.Ordinal); private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly string _manifest = Path.Combine(root, "manifest.json");
    public string Root => root;
    public Func<CancellationToken, Task>? OnBatchCommitted { get; set; }
    /// <summary>Deterministic CPU test seam for persistence interruption points; production leaves this null.</summary>
    public Func<string, CancellationToken, Task>? FailurePointAsync { get; set; }
    public sealed record ResumeStats(long Phrases, long Conversations, long PhraseMulti, long PhraseSingle, long ConversationMulti, long ConversationSingle);
    public async Task<ResumeStats> ReadResumeStatsAsync(QuotaPlanner planner, CancellationToken ct = default)
    {
        long p = 0, c = 0, pm = 0, ps = 0, cm = 0, cs = 0;
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")))
        {
            await using var fs = File.OpenRead(path); using var reader = await ParquetReader.CreateAsync(fs, cancellationToken: ct);
            var labelField = reader.Schema.DataFields.Single(x => x.Name == "label_ids_json"); var kind = reader.Schema.DataFields.Single(x => x.Name == "kind");
            for (var i = 0; i < reader.RowGroupCount; i++) { using var rg = reader.OpenRowGroupReader(i); var labels = (string[])(await rg.ReadColumnAsync(labelField)).Data; var kinds = (string[])(await rg.ReadColumnAsync(kind)).Data; foreach (var (json, k) in labels.Zip(kinds)) { var ids = JsonSerializer.Deserialize<int[]>(json) ?? []; var multi = ids.Length > 1; planner.Restore(ids, multi); if (k == "phrase") { p++; if (multi) pm++; else ps++; } else { c++; if (multi) cm++; else cs++; } } }
        }
        return new(p, c, pm, ps, cm, cs);
    }
    public async Task InitializeAsync(CancellationToken ct = default)
    {
        Directory.CreateDirectory(Path.Combine(root, "phrases")); Directory.CreateDirectory(Path.Combine(root, "conversations"));
        if (File.Exists(_manifest + ".tmp")) File.Delete(_manifest + ".tmp");
        if (!File.Exists(_manifest)) await WriteManifestAsync(new Manifest(1, 0, 0, [], DateTimeOffset.UtcNow), ct);
        else
        {
            Manifest? m;
            try { m = JsonSerializer.Deserialize<Manifest>(await File.ReadAllTextAsync(_manifest, ct)); }
            catch (JsonException ex) { await RebuildManifestFromFilesAsync($"Manifest JSON is corrupt: {ex.Message}", ct); m = null; }
            if (m is null && File.Exists(_manifest))
            {
                using var check = JsonDocument.Parse(await File.ReadAllTextAsync(_manifest, ct));
                m = JsonSerializer.Deserialize<Manifest>(check.RootElement.GetRawText());
            }
            if (m is not null && m.SchemaVersion != 1) throw new InvalidDataException($"Unsupported manifest schema {m.SchemaVersion}.");
        }
        await ValidateManifestBatchesAsync(ct);
        await RecoverOrphansAsync(ct);
        await LoadRecordIdsAsync(ct);
    }
    private async Task RebuildManifestFromFilesAsync(string reason, CancellationToken ct)
    {
        var entries = new List<BatchEntry>(); long phrases = 0, conversations = 0; var errors = new List<string>();
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")))
        {
            try
            {
                await using var stream = File.OpenRead(path); using var parquet = await ParquetReader.CreateAsync(stream, cancellationToken: ct);
                var rows = 0; for (var i = 0; i < parquet.RowGroupCount; i++) { using var group = parquet.OpenRowGroupReader(i); rows += checked((int)group.RowCount); }
                if (rows <= 0) throw new InvalidDataException("batch has no rows");
                await using var digestStream = File.OpenRead(path); var digest = Convert.ToHexString(await SHA256.HashDataAsync(digestStream, ct)).ToLowerInvariant();
                var rel = Path.GetRelativePath(root, path).Replace('\\', '/'); entries.Add(new(rel, rows, digest, File.GetCreationTimeUtc(path)));
                if (rel.StartsWith("phrases/", StringComparison.Ordinal)) phrases += rows; else conversations += rows;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ParquetException or UnauthorizedAccessException)
            { errors.Add($"{Path.GetRelativePath(root, path)}: {ex.GetType().Name}: {ex.Message}"); }
        }
        if (errors.Count > 0) throw new InvalidDataException($"Cannot safely rebuild corrupt manifest; invalid committed batch(es): {string.Join("; ", errors)}");
        var manifest = new Manifest(1, phrases, conversations, entries.ToArray(), DateTimeOffset.UtcNow); await WriteManifestAsync(manifest, ct);
        var report = new { recovered = true, reason, reconstructedBatchCount = entries.Count, reconstructedPhraseCount = phrases,
            reconstructedConversationCount = conversations, warning = "A corrupt manifest cannot prove whether a batch file was previously committed and then lost; records absent from the directory cannot be reconstructed." };
        await File.WriteAllTextAsync(Path.Combine(root, "manifest-recovery-report.json"), JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }), ct);
    }
    private async Task ValidateManifestBatchesAsync(CancellationToken ct)
    {
        if (!File.Exists(_manifest)) return;
        var manifest = JsonSerializer.Deserialize<Manifest>(await File.ReadAllTextAsync(_manifest, ct)) ?? throw new InvalidDataException("Manifest is empty or invalid.");
        foreach (var item in manifest.Batches)
        {
            var full = Path.GetFullPath(Path.Combine(root, item.Path));
            if (!full.StartsWith(Path.GetFullPath(root) + Path.DirectorySeparatorChar, StringComparison.Ordinal)) throw new InvalidDataException($"Manifest batch path escapes checkpoint root: {item.Path}");
            if (!File.Exists(full)) throw new InvalidDataException($"Manifest records committed batch '{item.Path}', but the file is missing; data loss is possible and automatic recovery is unsafe.");
            await using var stream = File.OpenRead(full); var actual = Convert.ToHexString(await SHA256.HashDataAsync(stream, ct)).ToLowerInvariant();
            if (!string.Equals(actual, item.Sha256, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException($"Manifest checksum mismatch for committed batch '{item.Path}'.");
        }
    }
    private async Task LoadRecordIdsAsync(CancellationToken ct)
    {
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")))
        { await using var fs = File.OpenRead(path); using var reader = await ParquetReader.CreateAsync(fs, cancellationToken: ct); var field = reader.Schema.DataFields.Single(x => x.Name == "id"); for (var i = 0; i < reader.RowGroupCount; i++) { using var group = reader.OpenRowGroupReader(i); foreach (var id in (string[])(await group.ReadColumnAsync(field)).Data) if (!_recordIds.Add(id)) throw new InvalidDataException($"Duplicate record ID exists in checkpoint data: {id}"); } }
    }
    private async Task RecoverOrphansAsync(CancellationToken ct)
    {
        var current = JsonSerializer.Deserialize<Manifest>(await File.ReadAllTextAsync(_manifest, ct))!; var known = current.Batches.Select(x => x.Path).ToHashSet(StringComparer.Ordinal); var recovered = new List<BatchEntry>(); long p = 0, c = 0;
        foreach (var temp in Directory.GetFiles(root, "*.parquet.tmp", SearchOption.AllDirectories)) File.Delete(temp);
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")))
        {
            var rel = Path.GetRelativePath(root, path).Replace('\\', '/'); if (known.Contains(rel)) continue; await using var fs = File.OpenRead(path); using var parquet = await ParquetReader.CreateAsync(fs, cancellationToken: ct); long rows = 0; for (var i = 0; i < parquet.RowGroupCount; i++) { using var rg = parquet.OpenRowGroupReader(i); rows += rg.RowCount; }
            if (rows <= 0) throw new InvalidDataException($"Orphan checkpoint is empty or invalid: {rel}"); await using var check = File.OpenRead(path); var digest = Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(check, ct)).ToLowerInvariant(); recovered.Add(new(rel, checked((int)rows), digest, File.GetCreationTimeUtc(path))); if (rel.StartsWith("phrases/", StringComparison.Ordinal)) p += rows; else c += rows;
        }
        if (recovered.Count > 0) await WriteManifestAsync(current with { PhraseCount = current.PhraseCount + p, ConversationCount = current.ConversationCount + c, Batches = current.Batches.Concat(recovered).ToArray(), UpdatedAt = DateTimeOffset.UtcNow }, ct);
    }
    public async Task<bool> AddAsync(SampleRecord s, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try { if (!_recordIds.Add(s.Id)) return false; _pending.Add(s); if (_pending.Count >= interval) await FlushUnsafeAsync(ct); return true; } finally { _gate.Release(); }
    }
    public async Task<bool> ContainsRecordIdAsync(string id, CancellationToken ct = default) { await _gate.WaitAsync(ct); try { return _recordIds.Contains(id); } finally { _gate.Release(); } }
    public async Task FlushAsync(CancellationToken ct = default) { await _gate.WaitAsync(ct); try { await FlushUnsafeAsync(ct); } finally { _gate.Release(); } }
    private async Task FlushUnsafeAsync(CancellationToken ct)
    {
        if (_pending.Count == 0) return;
        foreach (var group in _pending.GroupBy(x => x.Kind))
        {
            var dir = Path.Combine(root, group.Key == "phrase" ? "phrases" : "conversations");
            var next = Directory.GetFiles(dir, "batch_*.parquet").Select(Path.GetFileNameWithoutExtension).Select(x => int.TryParse(x![6..], out var n) ? n : 0).DefaultIfEmpty(0).Max() + 1;
            var path = Path.Combine(dir, $"batch_{next:D6}.parquet"); var temp = path + ".tmp";
            if (FailurePointAsync is not null) await FailurePointAsync("before_file_creation", ct);
            await WriteParquetAsync(temp, group.ToArray(), catalog, ct, FailurePointAsync); File.Move(temp, path);
            if (FailurePointAsync is not null) await FailurePointAsync("after_batch_commit_before_manifest", ct);
            var digest = Convert.ToHexString(await SHA256.HashDataAsync(File.OpenRead(path), ct)).ToLowerInvariant();
            var old = JsonSerializer.Deserialize<Manifest>(await File.ReadAllTextAsync(_manifest, ct))!;
            var e = new BatchEntry(Path.GetRelativePath(root, path).Replace('\\', '/'), group.Count(), digest, DateTimeOffset.UtcNow);
            var updated = old with { PhraseCount = old.PhraseCount + (group.Key == "phrase" ? group.Count() : 0), ConversationCount = old.ConversationCount + (group.Key == "conversation" ? group.Count() : 0), Batches = old.Batches.Append(e).ToArray(), UpdatedAt = DateTimeOffset.UtcNow };
            if (FailurePointAsync is not null) await FailurePointAsync("during_checkpoint_update", ct);
            await WriteManifestAsync(updated, ct);
        }
        _pending.Clear();
        if (OnBatchCommitted is not null) try { await OnBatchCommitted(ct); } catch (Exception ex) { throw new CheckpointBackupException("Local Parquet checkpoint is durable, but its Hugging Face backup failed; stop and resume after resolving the remote error.", ex); }
    }
    private static async Task WriteParquetAsync(string path, SampleRecord[] rows, LabelCatalog catalog, CancellationToken ct,
        Func<string, CancellationToken, Task>? failurePoint = null)
    {
        var baseFields = new DataField[] { new DataField<string>("id"), new DataField<int>("schema_version"), new DataField<string>("kind"), new DataField<string>("text"), new DataField<string>("conversation_id"), new DataField<string>("turns_json"), new DataField<string>("target_speaker"), new DataField<int>("token_count"), new DataField<bool>("source_continues"), new DataField<string>("label_ids_json"), new DataField<string>("label_names_json"), new DataField<int>("active_label_count"), new DataField<bool>("is_multitarget"), new DataField<float>("rpg_comprehension"), new DataField<float>("cyberpunk_comprehension"), new DataField<float>("internet_comprehension"), new DataField<float>("advanced_english_comprehension"), new DataField<string>("generator_model"), new DataField<string>("classifier_model"), new DataField<string>("prompt_version"), new DataField<long>("seed"), new DataField<string>("generated_at"), new DataField<string>("validation"), new DataField<string>("provenance"), new DataField<string>("split_group_id"), new DataField<string>("current"), new DataField<string>("conversation_history"), new DataField<int>("history_available") };
        var labelFields = catalog.Labels.Select(x => (DataField)new DataField<bool>(x.Name)).ToArray(); var fields = baseFields.Concat(labelFields).ToArray();
        var schema = new ParquetSchema(fields);
        await using var fs = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, 65536, true);
        if (failurePoint is not null) await failurePoint("during_file_writing", ct);
        await using var writer = await ParquetWriter.CreateAsync(schema, fs, cancellationToken: ct);
        using var rg = writer.CreateRowGroup();
        async Task W<T>(int i, T[] data) where T : notnull => await rg.WriteColumnAsync(new DataColumn((DataField)fields[i], data));
        await W(0, rows.Select(x => x.Id).ToArray()); await W(1, rows.Select(x => x.SchemaVersion).ToArray()); await W(2, rows.Select(x => x.Kind).ToArray()); await W(3, rows.Select(x => x.Text).ToArray());
        await W(4, rows.Select(x => x.ConversationId ?? "").ToArray()); await W(5, rows.Select(x => JsonSerializer.Serialize(x.Turns)).ToArray()); await W(6, rows.Select(x => x.TargetSpeaker ?? "").ToArray()); await W(7, rows.Select(x => x.TokenCount).ToArray()); await W(8, rows.Select(x => x.SourceContinues).ToArray()); await W(9, rows.Select(x => JsonSerializer.Serialize(x.LabelIds)).ToArray()); await W(10, rows.Select(x => JsonSerializer.Serialize(x.LabelNames)).ToArray()); await W(11, rows.Select(x => x.ActiveLabelCount).ToArray()); await W(12, rows.Select(x => x.IsMultitarget).ToArray());
        await W(13, rows.Select(x => x.Comprehension.Rpg).ToArray()); await W(14, rows.Select(x => x.Comprehension.Cyberpunk).ToArray()); await W(15, rows.Select(x => x.Comprehension.Internet).ToArray()); await W(16, rows.Select(x => x.Comprehension.AdvancedEnglish).ToArray()); await W(17, rows.Select(x => x.GeneratorModel).ToArray()); await W(18, rows.Select(x => x.ClassifierModel).ToArray()); await W(19, rows.Select(x => x.PromptVersion).ToArray()); await W(20, rows.Select(x => unchecked((long)x.Seed)).ToArray()); await W(21, rows.Select(x => x.GeneratedAt.ToString("O")).ToArray()); await W(22, rows.Select(x => x.Validation).ToArray()); await W(23, rows.Select(x => x.Provenance ?? "").ToArray()); await W(24, rows.Select(x => x.SplitGroupId).ToArray());
        if (failurePoint is not null) await failurePoint("during_serialization", ct);
        await W(25, rows.Select(x => x.Text).ToArray()); await W(26, rows.Select(x => x.Kind == "conversation" ? string.Join("\n", x.Turns.Take(x.Turns.Count - 1).Select(t => $"{t.Speaker}: {t.Text}")) : "").ToArray()); await W(27, rows.Select(x => x.Kind == "conversation" ? 1 : 0).ToArray());
        for (var i = 0; i < catalog.Labels.Count; i++) { var labelId = catalog.Labels[i].Id; await W(28 + i, rows.Select(x => x.LabelIds.Contains(labelId)).ToArray()); }
    }
    private async Task WriteManifestAsync(Manifest m, CancellationToken ct)
    {
        var temp = _manifest + ".tmp"; await File.WriteAllTextAsync(temp, JsonSerializer.Serialize(m, new JsonSerializerOptions { WriteIndented = true }), ct);
        using (var f = new FileStream(temp, FileMode.Open, FileAccess.ReadWrite, FileShare.None)) f.Flush(true); File.Move(temp, _manifest, true);
    }
    public sealed record Manifest(int SchemaVersion, long PhraseCount, long ConversationCount, BatchEntry[] Batches, DateTimeOffset UpdatedAt);
    public sealed record BatchEntry(string Path, int Rows, string Sha256, DateTimeOffset CreatedAt, bool RemoteConfirmed = false);
}
