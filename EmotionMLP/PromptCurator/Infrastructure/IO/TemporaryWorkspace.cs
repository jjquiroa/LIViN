using System.Security.Cryptography;

namespace PromptCurator.Infrastructure.IO;

/// <summary>Per-invocation temporary files. Persistent model caches and checkpoints must live elsewhere.</summary>
public sealed class TemporaryWorkspace : IAsyncDisposable
{
    private readonly FileStream _lease;
    private bool _disposed;

    private TemporaryWorkspace(string rootPath)
    {
        RootPath = rootPath;
        HfHome = Path.Combine(rootPath, "hf-home");
        Directory.CreateDirectory(RootPath);
        _lease = new FileStream(Path.Combine(RootPath, ".active.lock"), FileMode.OpenOrCreate,
            FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
        Directory.CreateDirectory(HfHome);
        Directory.CreateDirectory(TemporaryDirectory);
    }

    public string RootPath { get; }
    public string HfHome { get; }
    public string TemporaryDirectory => Path.Combine(RootPath, "tmp");

    public static async Task<TemporaryWorkspace> CreateAsync(
        string configuredBaseDirectory, CancellationToken cancellationToken)
    {
        string baseDirectory = string.IsNullOrWhiteSpace(configuredBaseDirectory)
            ? Path.GetTempPath()
            : Path.GetFullPath(configuredBaseDirectory);
        string sessionsRoot = Path.Combine(baseDirectory, "promptcurator");
        Directory.CreateDirectory(sessionsRoot);

        string startupLockPath = Path.Combine(sessionsRoot, ".workspace-creation.lock");
        FileStream? startupLock = null;
        while (startupLock is null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                startupLock = new FileStream(startupLockPath, FileMode.OpenOrCreate,
                    FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
            }
            catch (IOException)
            {
                await Task.Delay(100, cancellationToken);
            }
        }

        try
        {
            CleanupAbandonedWorkspaces(sessionsRoot);
            string id = Convert.ToHexString(RandomNumberGenerator.GetBytes(16)).ToLowerInvariant();
            return new TemporaryWorkspace(Path.Combine(sessionsRoot, id));
        }
        finally
        {
            await startupLock.DisposeAsync();
        }
    }

    public string CreateFilePath(string name)
    {
        if (string.IsNullOrWhiteSpace(name) || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ||
            name.Contains(Path.DirectorySeparatorChar) || name.Contains(Path.AltDirectorySeparatorChar))
            throw new ArgumentException("Invalid temporary file name.", nameof(name));
        return Path.Combine(RootPath, name);
    }

    public async Task<string> WriteJsonAsync<T>(string name, T value, CancellationToken cancellationToken)
    {
        string path = CreateFilePath(name);
        await using var stream = new FileStream(path, FileMode.Create, FileAccess.Write,
            FileShare.None, 64 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
        await System.Text.Json.JsonSerializer.SerializeAsync(stream, value, JsonDefaults.Options, cancellationToken);
        await stream.FlushAsync(cancellationToken);
        return path;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;
        await _lease.DisposeAsync();
        try
        {
            if (Directory.Exists(RootPath))
                Directory.Delete(RootPath, recursive: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best effort. A later invocation removes an abandoned workspace.
        }
    }

    private static void CleanupAbandonedWorkspaces(string sessionsRoot)
    {
        foreach (string directory in Directory.EnumerateDirectories(sessionsRoot))
        {
            try
            {
                string lockPath = Path.Combine(directory, ".active.lock");
                using (new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None)) { }
                Directory.Delete(directory, recursive: true);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}

public sealed class TemporaryWorkspaceFactory(
    Microsoft.Extensions.Options.IOptions<PromptCurator.Configuration.DatasetOptions> options)
{
    public Task<TemporaryWorkspace> CreateAsync(CancellationToken cancellationToken) =>
        TemporaryWorkspace.CreateAsync(options.Value.TemporaryDirectory, cancellationToken);
}
