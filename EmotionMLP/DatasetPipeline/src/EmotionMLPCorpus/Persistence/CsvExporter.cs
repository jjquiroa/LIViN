using System.Text;
using Parquet;
using EmotionMLPCorpus.Domain;

namespace EmotionMLPCorpus.Persistence;

public sealed class CsvExporter(LabelCatalog labels)
{
    public async Task ExportAsync(string root, string destination, CancellationToken ct = default)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(destination))!); var temp = destination + ".tmp";
        await using var fs = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 65536, true); await using var writer = new StreamWriter(fs, new UTF8Encoding(false));
        var header = new List<string> { "current", "conversation_history" }; header.AddRange(labels.Labels.Select(x => x.Name)); header.AddRange(["rpg_comprehension", "cyberpunk_comprehension", "internet_comprehension", "advanced_english_comprehension", "history_available", "conversation_id", "source_id"]); await writer.WriteLineAsync(string.Join(',', header.Select(Escape)));
        foreach (var path in Directory.GetFiles(Path.Combine(root, "phrases"), "batch_*.parquet").Concat(Directory.GetFiles(Path.Combine(root, "conversations"), "batch_*.parquet")).Order(StringComparer.Ordinal))
        {
            await using var input = File.OpenRead(path); using var parquet = await ParquetReader.CreateAsync(input, cancellationToken: ct); var schema = parquet.Schema;
            var current = schema.DataFields.Single(x => x.Name == "current"); var history = schema.DataFields.Single(x => x.Name == "conversation_history"); var group = schema.DataFields.Single(x => x.Name == "split_group_id"); var fields = labels.Labels.Select(x => schema.DataFields.Single(f => f.Name == x.Name)).ToArray();
            var domains = new[] { schema.DataFields.Single(x => x.Name == "rpg_comprehension"), schema.DataFields.Single(x => x.Name == "cyberpunk_comprehension"), schema.DataFields.Single(x => x.Name == "internet_comprehension"), schema.DataFields.Single(x => x.Name == "advanced_english_comprehension") }; var available = schema.DataFields.Single(x => x.Name == "history_available"); var source = schema.DataFields.Single(x => x.Name == "kind");
            for (var rgIndex = 0; rgIndex < parquet.RowGroupCount; rgIndex++)
            {
                using var rg = parquet.OpenRowGroupReader(rgIndex); var currents = (string[])(await rg.ReadColumnAsync(current)).Data; var histories = (string[])(await rg.ReadColumnAsync(history)).Data; var groups = (string[])(await rg.ReadColumnAsync(group)).Data; var active = (int[])(await rg.ReadColumnAsync(available)).Data; var kinds = (string[])(await rg.ReadColumnAsync(source)).Data;
                var labelValues = new bool[fields.Length][]; for (var j = 0; j < fields.Length; j++) labelValues[j] = (bool[])(await rg.ReadColumnAsync(fields[j])).Data; var domainValues = new float[4][]; for (var j = 0; j < 4; j++) domainValues[j] = (float[])(await rg.ReadColumnAsync(domains[j])).Data;
                for (var row = 0; row < currents.Length; row++) { var values = new List<string> { currents[row], histories[row] }; values.AddRange(labelValues.Select(col => col[row] ? "1" : "0")); values.AddRange(domainValues.Select(col => col[row].ToString("R", System.Globalization.CultureInfo.InvariantCulture))); values.Add(active[row].ToString()); values.Add(kinds[row] == "conversation" ? groups[row] : ""); values.Add("EmotionMLPCorpus"); await writer.WriteLineAsync(string.Join(',', values.Select(Escape))); }
            }
        }
        await writer.FlushAsync(ct); fs.Flush(true); File.Move(temp, destination, true);
    }
    private static string Escape(string s) => s.Contains(',') || s.Contains('"') || s.Contains('\n') || s.Contains('\r') ? '"' + s.Replace("\"", "\"\"") + '"' : s;
}
