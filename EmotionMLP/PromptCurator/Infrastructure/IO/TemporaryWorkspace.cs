using System.Security.Cryptography;

namespace PromptCurator.Infrastructure.IO;

/// <summary>
/// Owns all local artifacts for one command invocation. Nothing in this workspace is a checkpoint.
/// A file lease lets the next invocation safely remove workspaces left behind by a hard process kill.
/// </summary>
public sealed class TemporaryWorkspace : IAsyncDisposable
{
    private readonly FileStream _lease;
    private bool _disposed;

    private TemporaryWorkspace(string rootPath)
    {
        RootPath = rootPath;
        HfHome = Path.Combine(rootPath, "hf-home");
        Directory.CreateDirectory(RootPath);
        _lease = new FileStream(
            Path.Combine(RootPath, ".active.lock"),
            FileMode.OpenOrCreate,
            FileAccess.ReadWrite,
            FileShare.None,
            bufferSize: 1,
            FileOptions.DeleteOnClose);
        Directory.CreateDirectory(HfHome);
        Directory.CreateDirectory(TemporaryDirectory);
    }

    public string RootPath { get; }
    public string HfHome { get; }
    public string TemporaryDirectory => Path.Combine(RootPath, "tmp");

    public static async Task<TemporaryWorkspace> CreateAsync(string configuredBaseDirectory, CancellationToken cancellationToken)
    {
        string baseDirectory = string.IsNullOrWhiteSpace(configuredBaseDirectory)
            ? Path.GetTempPath()
            : Path.GetFullPath(configuredBaseDirectory);
        string sessionsRoot = Path.Combine(baseDirectory, "promptcurator");
        Directory.CreateDirectory(sessionsRoot);

        // Serialize startup cleanup across processes. The new workspace obtains its own lease
        // before this gate is released, so another invocation cannot mistake it for stale data.
        string startupLockPath = Path.Combine(sessionsRoot, ".workspace-creation.lock");
        FileStream? startupLock = null;
        while (startupLock is null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                startupLock = new FileStream(
                    startupLockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite,
                    FileShare.None, bufferSize: 1, FileOptions.DeleteOnClose);
            }
            catch (IOException)
            {
                await Task.Delay(TimeSpan.FromMilliseconds(100), cancellationToken);
            }
        }

        try
        {
            CleanupAbandonedWorkspaces(sessionsRoot);
            string sessionId = Convert.ToHexString(RandomNumberGenerator.GetBytes(16)).ToLowerInvariant();
            string path = Path.Combine(sessionsRoot, sessionId);
            return new TemporaryWorkspace(path);
        }
        finally
        {
            await startupLock.DisposeAsync();
        }
    }

    public string CreateFilePath(string name)
    {
        if (string.IsNullOrWhiteSpace(name) || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ArgumentException("Invalid temporary file name.", nameof(name));
        return Path.Combine(RootPath, name);
    }

    public async Task<string> WriteJsonAsync<T>(string name, T value, CancellationToken cancellationToken)
    {
        string path = CreateFilePath(name);
        await using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None,
            64 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
        await System.Text.Json.JsonSerializer.SerializeAsync(stream, value,
            JsonDefaults.Options, cancellationToken);
        await stream.FlushAsync(cancellationToken);
        return path;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;
        _disposed = true;
        await _lease.DisposeAsync();
        try
        {
            if (Directory.Exists(RootPath))
                Directory.Delete(RootPath, recursive: true);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Best effort. The folder is under the OS temporary directory and stale sessions
            // are reclaimed by the next invocation when their exclusive lease is available.
        }
    }

    private static void CleanupAbandonedWorkspaces(string sessionsRoot)
    {
        foreach (string directory in Directory.EnumerateDirectories(sessionsRoot))
        {
            try
            {
                string lockPath = Path.Combine(directory, ".active.lock");
                using (new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None))
                {
                    // Acquiring the exclusive lease proves no live PromptCurator process owns it.
                }
                Directory.Delete(directory, recursive: true);
            }
            catch (IOException)
            {
                // Another active invocation owns the workspace.
            }
            catch (UnauthorizedAccessException)
            {
                // Leave it alone; this must never affect a live or inaccessible session.
            }
        }
    }
}

public static class JsonDefaults
{
    public static readonly System.Text.Json.JsonSerializerOptions Options = new(System.Text.Json.JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.Never,
        WriteIndented = true
    };

    // JSONL records must be compact single-line JSON; never use the indented manifest options.
    public static readonly System.Text.Json.JsonSerializerOptions JsonlOptions = new(System.Text.Json.JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.Never,
        WriteIndented = false
    };
}
