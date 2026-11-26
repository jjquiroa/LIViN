using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Persistence;
using System.Net;
using System.Text.Json;

if (args.Length == 3 && args[0] is "remote-crash" or "remote-retry")
{
    var localRoot = args[1]; var remoteRoot = args[2]; Directory.CreateDirectory(remoteRoot);
    Environment.SetEnvironmentVariable("HF_TOKEN", "mock-token");
    await using var backup = new HuggingFaceBackup(new HttpClient(new DiskHubHandler(remoteRoot, args[0] == "remote-crash")));
    await backup.SyncAsync(localRoot, "owner/data", "unused");
    return;
}
if (args.Length != 2) throw new ArgumentException("Usage: PersistenceCrashWorker ROOT FAILURE_POINT | remote-crash|remote-retry LOCAL_ROOT MOCK_REMOTE_ROOT");
var root = args[0]; var point = args[1];
var labels = LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory, "labels.json"));
Directory.CreateDirectory(root);
var now = DateTimeOffset.UtcNow;
await using (var ledger = await RequestLedger.OpenAsync(Path.Combine(root, "request-ledger.sqlite")))
    await ledger.CreateAsync(new LedgerRequest("crash-run", "stable-crash-request", "stable-crash-record", "generation", "phrase", "prompt", "engine", RequestState.Pending, 0, null, now, now, null, "not_validated", "not_persisted", null, "{\"recoverable\":true}"));
var store = new CheckpointStore(root, 1, labels);
await store.InitializeAsync();
store.FailurePointAsync = async (current, _) =>
{
    if (current == point) Environment.FailFast("injected persistence process termination at " + point);
    await Task.CompletedTask;
};
await store.AddAsync(new SampleRecord
{
    Id = "stable-crash-record", Kind = "phrase", Text = "A crash-recovery fixture.", TokenCount = 4,
    LabelIds = [5], LabelNames = [labels.Labels[5].Name], Comprehension = new(.2f, .3f, .4f, .5f)
});

sealed class DiskHubHandler(string remoteRoot, bool crashAfterBatchWrite) : HttpMessageHandler
{
    private readonly string _countsPath = Path.Combine(remoteRoot, "upload-counts.json");
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var uri = request.RequestUri ?? throw new InvalidOperationException("Mock request has no URI.");
        if (request.Method == HttpMethod.Get && uri.AbsolutePath.EndsWith("/tree/main", StringComparison.Ordinal))
        {
            var rows = Directory.GetFiles(remoteRoot, "*", SearchOption.AllDirectories)
                .Where(p => p != _countsPath).Select(p => new { path = Path.GetRelativePath(remoteRoot, p).Replace(Path.DirectorySeparatorChar, '/') });
            return Json(HttpStatusCode.OK, JsonSerializer.Serialize(rows));
        }
        var resolve = uri.AbsolutePath.IndexOf("/resolve/main/", StringComparison.Ordinal);
        if (request.Method == HttpMethod.Get && resolve >= 0)
        {
            var path = DecodePath(uri.AbsolutePath[(resolve + "/resolve/main/".Length)..]);
            var full = Path.Combine(remoteRoot, path);
            return File.Exists(full) ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(await File.ReadAllBytesAsync(full, ct)) } : new HttpResponseMessage(HttpStatusCode.NotFound);
        }
        var upload = uri.AbsolutePath.IndexOf("/upload/main/", StringComparison.Ordinal);
        if (request.Method == HttpMethod.Put && upload >= 0)
        {
            var path = DecodePath(uri.AbsolutePath[(upload + "/upload/main/".Length)..]); var full = Path.Combine(remoteRoot, path);
            Directory.CreateDirectory(Path.GetDirectoryName(full)!); await File.WriteAllBytesAsync(full, await request.Content!.ReadAsByteArrayAsync(ct), ct); Increment(path);
            if (crashAfterBatchWrite && path.StartsWith("phrases/", StringComparison.Ordinal)) Environment.FailFast("Injected application crash after remote batch write before confirmation.");
            return new HttpResponseMessage(HttpStatusCode.OK);
        }
        return Json(HttpStatusCode.NotFound, "{}");
    }
    private void Increment(string path)
    {
        var counts = File.Exists(_countsPath) ? JsonSerializer.Deserialize<Dictionary<string,int>>(File.ReadAllText(_countsPath))! : new Dictionary<string,int>();
        counts[path] = counts.GetValueOrDefault(path) + 1; File.WriteAllText(_countsPath, JsonSerializer.Serialize(counts));
    }
    private static string DecodePath(string value) => string.Join('/', value.Split('/').Select(Uri.UnescapeDataString));
    private static HttpResponseMessage Json(HttpStatusCode status, string value) => new(status) { Content = new StringContent(value, System.Text.Encoding.UTF8, "application/json") };
}
