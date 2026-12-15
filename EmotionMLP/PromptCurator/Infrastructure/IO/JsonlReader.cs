using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace PromptCurator.Infrastructure.IO;

public sealed record JsonlRecord<T>(long PhysicalLineNumber, long RecordNumber, T Value);

public static class JsonlReader
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public static async IAsyncEnumerable<JsonlRecord<T>> ReadAsync<T>(
        string path,
        int? limit,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException("Input JSONL file was not found.", path);

        await using var stream = new FileStream(
            path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 128 * 1024,
            options: FileOptions.Asynchronous | FileOptions.SequentialScan);
        using var reader = new StreamReader(stream, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: true, bufferSize: 128 * 1024);

        long physicalLine = 0;
        long recordNumber = 0;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string? line = await reader.ReadLineAsync(cancellationToken);
            if (line is null)
                yield break;

            physicalLine++;
            if (string.IsNullOrWhiteSpace(line))
                continue;

            T? value;
            try
            {
                value = JsonSerializer.Deserialize<T>(line, JsonOptions);
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException($"Invalid JSONL record at physical line {physicalLine} in '{path}'.", exception);
            }

            if (value is null)
                throw new InvalidDataException($"JSONL record at physical line {physicalLine} deserialized to null.");

            recordNumber++;
            yield return new JsonlRecord<T>(physicalLine, recordNumber, value);
            if (limit.HasValue && recordNumber >= limit.Value)
                yield break;
        }
    }
}
