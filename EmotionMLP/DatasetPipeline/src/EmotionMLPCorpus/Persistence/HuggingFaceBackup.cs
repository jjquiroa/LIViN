using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace EmotionMLPCorpus.Persistence;

public sealed class HuggingFaceBackup(HttpClient? client = null) : IAsyncDisposable
{
    private sealed class PermanentUploadException(string message) : HttpRequestException(message);
    private readonly HttpClient _http = client ?? new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
    public async Task SyncAsync(string root, string repo, string secretName, CancellationToken ct = default)
    {
        var token = Environment.GetEnvironmentVariable("HF_TOKEN") ?? Environment.GetEnvironmentVariable("HUGGING_FACE_HUB_TOKEN") ?? await ReadKaggleSecret(secretName, ct);
        if (string.IsNullOrWhiteSpace(token)) throw new InvalidOperationException($"No Hugging Face token available. Set HF_TOKEN or Kaggle UserSecretsClient secret '{secretName}'.");
        var baseApi = $"https://huggingface.co/api/datasets/{repo}"; var auth = new AuthenticationHeaderValue("Bearer", token);
        var tree = await GetTree(baseApi, auth, ct); var known = tree.ToHashSet(StringComparer.Ordinal);
        var localManifest = Path.Combine(root, "manifest.json"); var manifest = JsonDocument.Parse(await File.ReadAllTextAsync(localManifest, ct));
        if (!known.Contains("manifest.json"))
        {
            var remoteBatches=known.Where(p=>p.StartsWith("phrases/",StringComparison.Ordinal)||p.StartsWith("conversations/",StringComparison.Ordinal)).ToArray();
            if(remoteBatches.Length>0)
            {
                var expected=manifest.RootElement.GetProperty("Batches").EnumerateArray().ToDictionary(x=>x.GetProperty("Path").GetString()!,x=>x.GetProperty("Sha256").GetString()!,StringComparer.Ordinal);
                foreach(var path in remoteBatches)
                {
                    if(!expected.TryGetValue(path,out var expectedHash))throw new InvalidDataException($"Remote repository contains unknown batch {path} without a manifest. Refusing to adopt it.");
                    var localPath=Path.Combine(root,path);if(!File.Exists(localPath))throw new InvalidDataException($"Remote orphan batch {path} has no local copy for checksum recovery.");
                    var localHash=Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(File.OpenRead(localPath),ct)).ToLowerInvariant();
                    var remoteHash=await RemoteSha256(repo,path,auth,ct);
                    if(!string.Equals(expectedHash,localHash,StringComparison.OrdinalIgnoreCase)||!string.Equals(expectedHash,remoteHash,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException($"Remote batch {path} without a manifest does not match the local manifest checksum.");
                }
            }
        }
        if (known.Contains("manifest.json"))
        {
            var remoteManifestPath = Path.Combine(Path.GetTempPath(), "emotionmlp-remote-" + Guid.NewGuid().ToString("N") + ".json");
            try { await Download(repo, "manifest.json", remoteManifestPath, auth, ct); using var remote = JsonDocument.Parse(await File.ReadAllTextAsync(remoteManifestPath, ct)); var localPaths = manifest.RootElement.GetProperty("Batches").EnumerateArray().Select(x => x.GetProperty("Path").GetString()!).ToHashSet(StringComparer.Ordinal); var absent = remote.RootElement.GetProperty("Batches").EnumerateArray().Select(x => x.GetProperty("Path").GetString()!).Where(x => !localPaths.Contains(x)).ToArray(); if (absent.Length > 0) throw new InvalidDataException($"Remote repository contains {absent.Length} batch(es) missing locally. Resume/restore remote state before upload."); }
            finally { File.Delete(remoteManifestPath); }
        }
        foreach (var batch in manifest.RootElement.GetProperty("Batches").EnumerateArray())
        {
            var rel = batch.GetProperty("Path").GetString()!; if (known.Contains(rel)) { var localHash = batch.GetProperty("Sha256").GetString(); var remoteHash = await RemoteSha256(repo, rel, auth, ct); if (!string.Equals(localHash, remoteHash, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException($"Remote batch {rel} differs from local checksum; refusing overwrite."); continue; }
            await Upload(baseApi, rel, Path.Combine(root, rel), auth, ct);
            known.Add(rel);
            // A successful response and subsequent tree query confirm remote persistence.
            var verify = await GetTree(baseApi, auth, ct); if (!verify.Contains(rel)) throw new IOException($"Hugging Face upload returned but {rel} is absent from repository tree."); var expected = batch.GetProperty("Sha256").GetString(); var actual = await RemoteSha256(repo, rel, auth, ct); if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase)) throw new IOException($"Remote checksum verification failed for {rel}.");
        }
        var oldManifest = manifest.RootElement; var entries = oldManifest.GetProperty("Batches").Deserialize<CheckpointStore.BatchEntry[]>() ?? []; var updated = new CheckpointStore.Manifest(1, oldManifest.GetProperty("PhraseCount").GetInt64(), oldManifest.GetProperty("ConversationCount").GetInt64(), entries.Select(x => x with { RemoteConfirmed = true }).ToArray(), DateTimeOffset.UtcNow); var confirmedJson = JsonSerializer.Serialize(updated, new JsonSerializerOptions { WriteIndented = true });
        var remoteManifest = Path.Combine(Path.GetTempPath(), "emotionmlp-manifest-" + Guid.NewGuid().ToString("N") + ".json");
        try { await File.WriteAllTextAsync(remoteManifest, confirmedJson, ct); await Upload(baseApi, "manifest.json", remoteManifest, auth, ct); var verify = await GetTree(baseApi, auth, ct); if (!verify.Contains("manifest.json")) throw new IOException("Remote manifest was not confirmed."); await using var manifestStream = File.OpenRead(remoteManifest); var expected = Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(manifestStream, ct)).ToLowerInvariant(); var actual = await RemoteSha256(repo, "manifest.json", auth, ct); if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase)) throw new IOException("Remote manifest checksum verification failed."); }
        finally { File.Delete(remoteManifest); }
        var tempLocal = localManifest + ".confirmed"; await File.WriteAllTextAsync(tempLocal, confirmedJson, ct); File.Move(tempLocal, localManifest, true);
    }
    public async Task<bool> RestoreIfEmptyAsync(string root, string repo, string secretName, CancellationToken ct = default)
    {
        var manifestPath = Path.Combine(root, "manifest.json"); var hasLocal = File.Exists(manifestPath);
        var token = Environment.GetEnvironmentVariable("HF_TOKEN") ?? Environment.GetEnvironmentVariable("HUGGING_FACE_HUB_TOKEN") ?? await ReadKaggleSecret(secretName, ct);
        if (string.IsNullOrWhiteSpace(token)) throw new InvalidOperationException("Remote resume requested but no Hugging Face credential is available.");
        var api = $"https://huggingface.co/api/datasets/{repo}"; var auth = new AuthenticationHeaderValue("Bearer", token); var tree = await GetTree(api, auth, ct); if (!tree.Contains("manifest.json")) { if (tree.Any(p => p.StartsWith("phrases/", StringComparison.Ordinal) || p.StartsWith("conversations/", StringComparison.Ordinal))) throw new InvalidDataException("Remote batches exist without a manifest; automatic resume is unsafe."); return false; }
        if (hasLocal)
        {
            var remoteTemp = Path.Combine(Path.GetTempPath(), "emotionmlp-remote-state-" + Guid.NewGuid().ToString("N") + ".json");
            try { await Download(repo, "manifest.json", remoteTemp, auth, ct); using var local = JsonDocument.Parse(await File.ReadAllTextAsync(manifestPath, ct)); using var remote = JsonDocument.Parse(await File.ReadAllTextAsync(remoteTemp, ct)); var localEntries = local.RootElement.GetProperty("Batches").EnumerateArray().ToDictionary(x => x.GetProperty("Path").GetString()!, x => x.GetProperty("Sha256").GetString()!, StringComparer.Ordinal); foreach (var item in remote.RootElement.GetProperty("Batches").EnumerateArray()) { var path = item.GetProperty("Path").GetString()!; if (!localEntries.TryGetValue(path, out var hash) || hash != item.GetProperty("Sha256").GetString()) throw new InvalidDataException($"Local resume state is behind or conflicts with remote batch {path}; restore into an empty --output directory before continuing."); } return false; }
            finally { File.Delete(remoteTemp); }
        }
        Directory.CreateDirectory(root); var paths = new List<string> { "manifest.json" };
        var tempManifest = Path.Combine(root, "manifest.remote.tmp"); await Download(repo, "manifest.json", tempManifest, auth, ct);
        using var doc = JsonDocument.Parse(await File.ReadAllTextAsync(tempManifest, ct)); foreach (var batch in doc.RootElement.GetProperty("Batches").EnumerateArray()) paths.Add(batch.GetProperty("Path").GetString()!);
        foreach (var rel in paths.Skip(1)) { Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(root, rel))!); await Download(repo, rel, Path.Combine(root, rel), auth, ct); }
        File.Move(tempManifest, manifestPath, true);
        foreach (var batch in doc.RootElement.GetProperty("Batches").EnumerateArray()) { var rel = batch.GetProperty("Path").GetString()!; var hash = Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(File.OpenRead(Path.Combine(root, rel)), ct)).ToLowerInvariant(); if (hash != batch.GetProperty("Sha256").GetString()) throw new InvalidDataException($"Remote resume checksum mismatch for {rel}."); }
        return true;
    }
    private async Task Download(string repo, string path, string destination, AuthenticationHeaderValue auth, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, $"https://huggingface.co/datasets/{repo}/resolve/main/{string.Join('/', path.Split('/').Select(Uri.EscapeDataString))}"); req.Headers.Authorization = auth; using var res = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct); res.EnsureSuccessStatusCode(); await using var output = File.Create(destination); await res.Content.CopyToAsync(output, ct);
    }
    private async Task<string> RemoteSha256(string repo, string path, AuthenticationHeaderValue auth, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, $"https://huggingface.co/datasets/{repo}/resolve/main/{string.Join('/', path.Split('/').Select(Uri.EscapeDataString))}"); req.Headers.Authorization = auth; using var res = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct); res.EnsureSuccessStatusCode(); await using var stream = await res.Content.ReadAsStreamAsync(ct); var hash = await System.Security.Cryptography.SHA256.HashDataAsync(stream, ct); return Convert.ToHexString(hash).ToLowerInvariant();
    }
    private async Task<HashSet<string>> GetTree(string api, AuthenticationHeaderValue auth, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Get, api + "/tree/main?recursive=true&expand=false"); req.Headers.Authorization = auth;
        using var res = await _http.SendAsync(req, ct); if (res.StatusCode == HttpStatusCode.NotFound) return []; res.EnsureSuccessStatusCode();
        using var doc = JsonDocument.Parse(await res.Content.ReadAsStringAsync(ct)); return doc.RootElement.EnumerateArray().Select(x => x.GetProperty("path").GetString()!).ToHashSet(StringComparer.Ordinal);
    }
    private async Task Upload(string api, string path, string local, AuthenticationHeaderValue auth, CancellationToken ct)
    {
        for (var attempt = 0; attempt < 5; attempt++)
        {
            try
            {
                await using var fs = File.OpenRead(local); using var req = new HttpRequestMessage(HttpMethod.Put, $"{api}/upload/main/{string.Join('/', path.Split('/').Select(Uri.EscapeDataString))}") { Content = new StreamContent(fs) }; req.Content.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream"); req.Headers.Authorization = auth;
                using var res = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct); if (res.IsSuccessStatusCode) return; var message = await res.Content.ReadAsStringAsync(ct); if ((int)res.StatusCode is not (408 or 429) && (int)res.StatusCode < 500) throw new PermanentUploadException($"Hugging Face upload failed for {path}: HTTP {(int)res.StatusCode} {message}"); if (attempt == 4) throw new HttpRequestException($"Hugging Face upload failed for {path} after retries: HTTP {(int)res.StatusCode} {message}");
            }
            catch (PermanentUploadException) { throw; }
            catch (HttpRequestException) when (attempt < 4) { }
            catch (TaskCanceledException) when (!ct.IsCancellationRequested && attempt < 4) { }
            await Task.Delay(TimeSpan.FromMilliseconds(Math.Min(8000, 500 * Math.Pow(2, attempt))), ct);
        }
    }
    private static async Task<string?> ReadKaggleSecret(string name, CancellationToken ct)
    {
        try { var psi = new ProcessStartInfo("python3", "-c \"from kaggle_secrets import UserSecretsClient; print(UserSecretsClient().get_secret('" + name.Replace("'", "\\'") + "'))\"") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false }; using var p = Process.Start(psi); if (p is null) return null; var value = await p.StandardOutput.ReadToEndAsync(ct); await p.WaitForExitAsync(ct); return p.ExitCode == 0 ? value.Trim() : null; } catch { return null; }
    }
    public ValueTask DisposeAsync() { _http.Dispose(); return ValueTask.CompletedTask; }
}
