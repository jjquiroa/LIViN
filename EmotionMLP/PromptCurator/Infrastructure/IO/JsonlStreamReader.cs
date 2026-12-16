using System.Buffers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using PromptCurator.Domain;

namespace PromptCurator.Infrastructure.IO;

/// <summary>
/// Reads UTF-8 JSONL from a network stream without materializing the source file on disk.
/// The byte cursor is exact and can be used as the starting point of an HTTP Range request.
/// </summary>
public static class JsonlStreamReader
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public static async IAsyncEnumerable<JsonlStreamRecord<T>> ReadAsync<T>(
        Stream stream,
        long initialByteOffset,
        long initialPhysicalLine,
        long initialRecordNumber,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("The supplied stream is not readable.", nameof(stream));
        if (initialByteOffset < 0 || initialPhysicalLine < 0 || initialRecordNumber < 0)
            throw new ArgumentOutOfRangeException(nameof(initialByteOffset));

        byte[] buffer = new byte[128 * 1024];
        var line = new ArrayBufferWriter<byte>(4096);
        long byteOffset = initialByteOffset;
        long physicalLine = initialPhysicalLine;
        long recordNumber = initialRecordNumber;

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int read = await stream.ReadAsync(buffer.AsMemory(), cancellationToken);
            if (read == 0)
                break;

            int segmentStart = 0;
            while (segmentStart < read)
            {
                int newline = Array.IndexOf(buffer, (byte)'\n', segmentStart, read - segmentStart);
                if (newline < 0)
                {
                    Append(line, buffer, segmentStart, read - segmentStart);
                    byteOffset += read - segmentStart;
                    break;
                }

                int segmentLength = newline - segmentStart;
                Append(line, buffer, segmentStart, segmentLength);
                byteOffset += segmentLength + 1;
                physicalLine++;

                JsonlStreamRecord<T>? record = ParseLine<T>(line, physicalLine, ++recordNumber, byteOffset);
                line.Clear();
                segmentStart = newline + 1;

                if (record is not null)
                    yield return record;
                else
                    recordNumber--;
            }
        }

        // A final JSONL record is allowed to omit its trailing newline.
        if (line.WrittenCount > 0)
        {
            physicalLine++;
            JsonlStreamRecord<T>? record = ParseLine<T>(line, physicalLine, ++recordNumber, byteOffset);
            if (record is not null)
                yield return record;
        }
    }

    private static void Append(ArrayBufferWriter<byte> writer, byte[] source, int offset, int count)
    {
        if (count <= 0)
            return;

        Memory<byte> destination = writer.GetMemory(count);
        source.AsMemory(offset, count).CopyTo(destination);
        writer.Advance(count);
    }

    private static JsonlStreamRecord<T>? ParseLine<T>(
        ArrayBufferWriter<byte> line,
        long physicalLine,
        long recordNumber,
        long endByteOffset)
    {
        if (line.WrittenCount == 0)
            return null;

        byte[] bytes = line.WrittenMemory.ToArray();
        int start = physicalLine == 1 && bytes.Length >= 3 &&
            bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF ? 3 : 0;
        int length = bytes.Length;
        if (length > start && bytes[length - 1] == (byte)'\r')
            length--;

        if (length <= start)
            return null;

        string json = Encoding.UTF8.GetString(bytes, start, length - start);
        if (string.IsNullOrWhiteSpace(json))
            return null;

        try
        {
            T? value = JsonSerializer.Deserialize<T>(json, JsonOptions);
            if (value is null)
                throw new InvalidDataException($"JSONL record at physical line {physicalLine} deserialized to null.");

            return new JsonlStreamRecord<T>(physicalLine, recordNumber, endByteOffset, value);
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException($"Invalid JSONL at physical line {physicalLine}.", exception);
        }
    }
}
