using System.Net;
using System.Net.Http.Headers;
using System.Text;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.HuggingFace;

public sealed class DatasetDownloader(
    IHttpClientFactory httpClientFactory,
    IOptions<DatasetOptions> datasetOptions,
    HuggingFaceTokenProvider tokenProvider,
    RunPaths paths,
    ILogger<DatasetDownloader> logger)
{
    public async Task DownloadAsync(int? limit, CancellationToken cancellationToken)
    {
        string destinationPath = paths.RawPath;
        Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);

        if (File.Exists(destinationPath))
        {
            logger.LogInformation("Raw dataset (or requested test subset) already exists at {Path}; skipping download.", destinationPath);
            return;
        }

        string repoId = datasetOptions.Value.RepoId;
        string remotePath = datasetOptions.Value.FilePathInRepo;
        string escapedPath = string.Join("/", remotePath.Split('/').Select(Uri.EscapeDataString));
        string url = $"https://huggingface.co/datasets/{repoId}/resolve/main/{escapedPath}";
        string token = await tokenProvider.GetRequiredTokenAsync(cancellationToken);
        using var client = httpClientFactory.CreateClient("huggingface-download");
        using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutSource.CancelAfter(TimeSpan.FromMinutes(datasetOptions.Value.DownloadTimeoutMinutes));
        CancellationToken downloadToken = timeoutSource.Token;

        // A limited/test download is intentionally isolated and bounded to the first N JSONL rows.
        // Production downloads use HTTP Range + If-Range so an interrupted 3 GB transfer can resume.
        if (limit.HasValue)
        {
            await DownloadLimitedAsync(client, url, token, destinationPath, limit.Value, downloadToken);
            return;
        }

        string partialPath = destinationPath + ".partial";
        string etagPath = partialPath + ".etag";
        long existingLength = File.Exists(partialPath) ? new FileInfo(partialPath).Length : 0;
        string? previousEtag = File.Exists(etagPath) ? await File.ReadAllTextAsync(etagPath, downloadToken) : null;

        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        if (existingLength > 0 && !string.IsNullOrWhiteSpace(previousEtag) &&
            EntityTagHeaderValue.TryParse(previousEtag.Trim(), out var etag))
        {
            request.Headers.Range = new RangeHeaderValue(existingLength, null);
            request.Headers.IfRange = new RangeConditionHeaderValue(etag);
        }

        logger.LogInformation("Downloading dataset from Hugging Face ({ExistingBytes:N0} bytes already present).", existingLength);
        using HttpResponseMessage response = await client.SendAsync(
            request, HttpCompletionOption.ResponseHeadersRead, downloadToken);

        response.EnsureSuccessStatusCode();
        bool append = response.StatusCode == HttpStatusCode.PartialContent && existingLength > 0;
        if (!append)
            existingLength = 0; // Server returned a full representation (or the ETag changed).

        string? newEtag = response.Headers.ETag?.ToString();
        if (!string.IsNullOrWhiteSpace(newEtag))
            await File.WriteAllTextAsync(etagPath, newEtag, downloadToken);

        await using var input = await response.Content.ReadAsStreamAsync(downloadToken);
        await using var output = new FileStream(
            partialPath,
            append ? FileMode.Append : FileMode.Create,
            FileAccess.Write,
            FileShare.None,
            bufferSize: 1024 * 1024,
            options: FileOptions.Asynchronous | FileOptions.SequentialScan);

        byte[] buffer = new byte[1024 * 1024];
        long transferred = 0;
        long lastLogged = 0;
        int read;
        while ((read = await input.ReadAsync(buffer, downloadToken)) > 0)
        {
            await output.WriteAsync(buffer.AsMemory(0, read), downloadToken);
            transferred += read;
            if (transferred - lastLogged >= 512L * 1024 * 1024)
            {
                logger.LogInformation("Download progress: {DownloadedGiB:F2} GiB", (existingLength + transferred) / 1024d / 1024d / 1024d);
                lastLogged = transferred;
            }
        }

        await output.FlushAsync(downloadToken);
        output.Flush(flushToDisk: true);

        long expectedTotal = response.Content.Headers.ContentRange?.Length
            ?? (response.Content.Headers.ContentLength.HasValue
                ? existingLength + response.Content.Headers.ContentLength.Value
                : -1);
        long actualTotal = new FileInfo(partialPath).Length;
        if (expectedTotal >= 0 && actualTotal != expectedTotal)
            throw new IOException($"Download is incomplete ({actualTotal:N0}/{expectedTotal:N0} bytes). The partial file was kept for resume.");

        File.Move(partialPath, destinationPath, overwrite: true);
        TryDelete(etagPath);
        logger.LogInformation("Dataset downloaded to {Path} ({Bytes:N0} bytes).", destinationPath, actualTotal);
    }

    private async Task DownloadLimitedAsync(
        HttpClient client,
        string url,
        string token,
        string destinationPath,
        int limit,
        CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        using HttpResponseMessage response = await client.SendAsync(
            request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        response.EnsureSuccessStatusCode();

        string temporaryPath = destinationPath + ".building";
        try
        {
            await using var input = await response.Content.ReadAsStreamAsync(cancellationToken);
            using var reader = new StreamReader(input, new UTF8Encoding(false), true, 64 * 1024, leaveOpen: true);
            await using var output = new FileStream(
                temporaryPath, FileMode.Create, FileAccess.Write, FileShare.None,
                bufferSize: 64 * 1024, options: FileOptions.Asynchronous | FileOptions.SequentialScan);
            await using (var writer = new StreamWriter(output, new UTF8Encoding(false), 64 * 1024, leaveOpen: true))
            {
                int count = 0;
                while (count < limit)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    string? line = await reader.ReadLineAsync(cancellationToken);
                    if (line is null)
                        break;
                    if (string.IsNullOrWhiteSpace(line))
                        continue;
                    await writer.WriteLineAsync(line);
                    count++;
                }
                await writer.FlushAsync(cancellationToken);
                logger.LogInformation("Downloaded test subset: {Count} records.", count);
            }
            output.Flush(flushToDisk: true);
            await output.DisposeAsync();
            File.Move(temporaryPath, destinationPath, overwrite: true);
        }
        catch
        {
            TryDelete(temporaryPath);
            throw;
        }
    }

    private static void TryDelete(string path)
    {
        try { if (File.Exists(path)) File.Delete(path); }
        catch { /* best-effort cleanup */ }
    }
}
