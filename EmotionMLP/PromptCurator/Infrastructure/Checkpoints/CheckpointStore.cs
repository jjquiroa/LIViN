using System.Text;
using System.Threading.Channels;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;

namespace PromptCurator.Infrastructure.Checkpoints;

/// <summary>
/// SQLite is the source of truth. A result and its completion marker are inserted in the
/// same transaction. JSONL files are reproducible exports, so a crash never creates a
/// checkpoint/file append gap or causes duplicate output records.
/// </summary>
public sealed class CheckpointStore : IAsyncDisposable
{
    private readonly string _connectionString;
    private readonly string _databasePath;
    private readonly string _runId;
    private readonly int _writerBatchSize;
    private readonly int _queueCapacity;
    private readonly int _busyTimeoutSeconds;
    private readonly ILogger<CheckpointStore> _logger;
    private readonly Channel<PendingWrite> _writes;
    private readonly SemaphoreSlim _initializeGate = new(1, 1);
    private Task? _writerTask;
    private bool _initialized;

    public CheckpointStore(
        IOptions<DatasetOptions> dataset,
        IOptions<PipelineOptions> pipeline,
        RuntimeProfile profile,
        RuntimeSelection selection,
        ILogger<CheckpointStore> logger)
    {
        _databasePath = Path.GetFullPath(dataset.Value.StateDatabasePath);
        _runId = selection.RunId;
        _writerBatchSize = Math.Clamp(profile.CheckpointBatchSize, 1, 2048);
        _queueCapacity = Math.Max(pipeline.Value.WriterQueueCapacity, profile.CheckpointBatchSize * 2);
        _busyTimeoutSeconds = pipeline.Value.SqliteBusyTimeoutSeconds;
        _logger = logger;

        var directory = Path.GetDirectoryName(_databasePath);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        _connectionString = new SqliteConnectionStringBuilder
        {
            DataSource = _databasePath,
            Mode = SqliteOpenMode.ReadWriteCreate,
            Cache = SqliteCacheMode.Shared,
            Pooling = true,
            DefaultTimeout = Math.Max(30, _busyTimeoutSeconds)
        }.ToString();

        _writes = Channel.CreateBounded<PendingWrite>(new BoundedChannelOptions(_queueCapacity)
        {
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
            SingleWriter = false
        });
    }

    public async Task InitializeAsync(CancellationToken cancellationToken)
    {
        if (_initialized)
            return;

        await _initializeGate.WaitAsync(cancellationToken);
        try
        {
            if (_initialized)
                return;

            await using var connection = new SqliteConnection(_connectionString);
            await connection.OpenAsync(cancellationToken);
            await using var command = connection.CreateCommand();
            command.CommandText = $"""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=FULL;
                PRAGMA temp_store=MEMORY;
                PRAGMA busy_timeout={Math.Max(1000, _busyTimeoutSeconds * 1000)};

                CREATE TABLE IF NOT EXISTS stage_results (
                    run_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    source_line INTEGER NOT NULL,
                    record_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    completed_utc TEXT NOT NULL,
                    PRIMARY KEY (run_id, stage, source_line)
                ) WITHOUT ROWID;

                CREATE TABLE IF NOT EXISTS upload_state (
                    run_id TEXT PRIMARY KEY,
                    next_shard_number INTEGER NOT NULL DEFAULT 1,
                    last_uploaded_source_line INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS upload_shards (
                    run_id TEXT NOT NULL,
                    shard_number INTEGER NOT NULL,
                    first_source_line INTEGER NOT NULL,
                    last_source_line INTEGER NOT NULL,
                    record_count INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    remote_path TEXT NOT NULL,
                    uploaded_utc TEXT NOT NULL,
                    PRIMARY KEY (run_id, shard_number)
                ) WITHOUT ROWID;

                INSERT OR IGNORE INTO upload_state(run_id, next_shard_number, last_uploaded_source_line)
                VALUES ('{_runId.Replace("'", "''", StringComparison.Ordinal)}', 1, 0);
                """;
            await command.ExecuteNonQueryAsync(cancellationToken);

            _writerTask = WriterLoopAsync();
            _initialized = true;
            _logger.LogInformation("Checkpoint database ready at {DatabasePath}; run={RunId}", _databasePath, _runId);
        }
        finally
        {
            _initializeGate.Release();
        }
    }

    public async Task<HashSet<long>> GetCompletedLinesAsync(string stage, CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        await using var connection = await OpenConnectionAsync(cancellationToken);
        await using var command = connection.CreateCommand();
        command.CommandText = "SELECT source_line FROM stage_results WHERE run_id = $run AND stage = $stage;";
        command.Parameters.AddWithValue("$run", _runId);
        command.Parameters.AddWithValue("$stage", stage);

        var completed = new HashSet<long>();
        await using var reader = await command.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
            completed.Add(reader.GetInt64(0));

        return completed;
    }

    public async Task SaveAsync(StageResult result, CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);

        var pending = new PendingWrite(result, new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously));
        await _writes.Writer.WriteAsync(pending, cancellationToken);
        await pending.Completion.Task.WaitAsync(cancellationToken);
    }

    private async Task WriterLoopAsync()
    {
        await using var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync(CancellationToken.None);

        while (await _writes.Reader.WaitToReadAsync(CancellationToken.None))
        {
            var batch = new List<PendingWrite>(_writerBatchSize);
            while (batch.Count < _writerBatchSize && _writes.Reader.TryRead(out var item))
                batch.Add(item);

            if (batch.Count == 0)
                continue;

            try
            {
                using var transaction = connection.BeginTransaction();
                foreach (var item in batch)
                {
                    await using var command = connection.CreateCommand();
                    command.Transaction = transaction;
                    command.CommandText = """
                        INSERT OR IGNORE INTO stage_results
                            (run_id, stage, source_line, record_id, payload_json, completed_utc)
                        VALUES ($run, $stage, $line, $id, $payload, $utc);
                        """;
                    command.Parameters.AddWithValue("$run", _runId);
                    command.Parameters.AddWithValue("$stage", item.Result.Stage);
                    command.Parameters.AddWithValue("$line", item.Result.SourceLine);
                    command.Parameters.AddWithValue("$id", item.Result.RecordId ?? "");
                    command.Parameters.AddWithValue("$payload", item.Result.PayloadJson);
                    command.Parameters.AddWithValue("$utc", DateTimeOffset.UtcNow.ToString("O"));
                    await command.ExecuteNonQueryAsync(CancellationToken.None);
                }

                transaction.Commit();
                foreach (var item in batch)
                    item.Completion.TrySetResult(true);
            }
            catch (Exception exception)
            {
                _logger.LogError(exception, "SQLite checkpoint batch failed ({Count} records).", batch.Count);
                foreach (var item in batch)
                    item.Completion.TrySetException(exception);
            }
        }
    }

    public async Task ExportStageAsync(string stage, string outputPath, CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        string fullPath = Path.GetFullPath(outputPath);
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        string temporaryPath = fullPath + ".building";

        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken);
            await using var command = connection.CreateCommand();
            command.CommandText = """
                SELECT payload_json
                FROM stage_results
                WHERE run_id = $run AND stage = $stage
                ORDER BY source_line;
                """;
            command.Parameters.AddWithValue("$run", _runId);
            command.Parameters.AddWithValue("$stage", stage);

            await using var reader = await command.ExecuteReaderAsync(cancellationToken);
            await using var file = new FileStream(
                temporaryPath, FileMode.Create, FileAccess.Write, FileShare.None,
                bufferSize: 128 * 1024, options: FileOptions.Asynchronous | FileOptions.SequentialScan);
            await using (var writer = new StreamWriter(file, new UTF8Encoding(false), 128 * 1024, leaveOpen: true))
            {
                while (await reader.ReadAsync(cancellationToken))
                {
                    await writer.WriteLineAsync(reader.GetString(0));
                }
                await writer.FlushAsync(cancellationToken);
            }
            file.Flush(flushToDisk: true);
            await file.DisposeAsync();
            File.Move(temporaryPath, fullPath, overwrite: true);
            _logger.LogInformation("Exported {Stage} checkpoint to {Path}", stage, fullPath);
        }
        catch
        {
            TryDelete(temporaryPath);
            throw;
        }
    }

    public async Task<UploadState> GetUploadStateAsync(CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        await using var connection = await OpenConnectionAsync(cancellationToken);
        await using var command = connection.CreateCommand();
        command.CommandText = "SELECT next_shard_number, last_uploaded_source_line FROM upload_state WHERE run_id = $run;";
        command.Parameters.AddWithValue("$run", _runId);
        await using var reader = await command.ExecuteReaderAsync(cancellationToken);
        if (!await reader.ReadAsync(cancellationToken))
            throw new InvalidOperationException($"Upload state for run '{_runId}' was not initialized.");
        return new UploadState(reader.GetInt32(0), reader.GetInt64(1));
    }

    /// <summary>
    /// Returns only the contiguous prefix after lastUploadedSourceLine. A later completed
    /// row is deliberately held back when an earlier row is still being curated, preserving
    /// stable dataset order across shards and restarts.
    /// </summary>
    public async Task<IReadOnlyList<UploadRow>> GetContiguousCuratedRowsAsync(
        long lastUploadedSourceLine,
        int maximumRows,
        CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        await using var connection = await OpenConnectionAsync(cancellationToken);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT translated.source_line, curated.payload_json
            FROM stage_results AS translated
            LEFT JOIN stage_results AS curated
              ON curated.run_id = translated.run_id
             AND curated.stage = 'curate'
             AND curated.source_line = translated.source_line
            WHERE translated.run_id = $run
              AND translated.stage = 'translate'
              AND translated.source_line > $last
            ORDER BY translated.source_line
            LIMIT $limit;
            """;
        command.Parameters.AddWithValue("$run", _runId);
        command.Parameters.AddWithValue("$last", lastUploadedSourceLine);
        command.Parameters.AddWithValue("$limit", maximumRows);

        var rows = new List<UploadRow>(maximumRows);
        await using var reader = await command.ExecuteReaderAsync(cancellationToken);
        while (await reader.ReadAsync(cancellationToken))
        {
            if (reader.IsDBNull(1))
                break;
            rows.Add(new UploadRow(reader.GetInt64(0), reader.GetString(1)));
        }
        return rows;
    }

    public async Task MarkShardUploadedAsync(
        int shardNumber,
        long firstSourceLine,
        long lastSourceLine,
        int recordCount,
        string sha256,
        string remotePath,
        CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        await using var connection = await OpenConnectionAsync(cancellationToken);
        using var transaction = connection.BeginTransaction();

        await using (var insert = connection.CreateCommand())
        {
            insert.Transaction = transaction;
            insert.CommandText = """
                INSERT OR REPLACE INTO upload_shards
                    (run_id, shard_number, first_source_line, last_source_line, record_count, sha256, remote_path, uploaded_utc)
                VALUES ($run, $shard, $first, $last, $count, $sha, $path, $utc);
                """;
            insert.Parameters.AddWithValue("$run", _runId);
            insert.Parameters.AddWithValue("$shard", shardNumber);
            insert.Parameters.AddWithValue("$first", firstSourceLine);
            insert.Parameters.AddWithValue("$last", lastSourceLine);
            insert.Parameters.AddWithValue("$count", recordCount);
            insert.Parameters.AddWithValue("$sha", sha256);
            insert.Parameters.AddWithValue("$path", remotePath);
            insert.Parameters.AddWithValue("$utc", DateTimeOffset.UtcNow.ToString("O"));
            await insert.ExecuteNonQueryAsync(cancellationToken);
        }

        await using (var update = connection.CreateCommand())
        {
            update.Transaction = transaction;
            update.CommandText = "UPDATE upload_state SET next_shard_number = $next, last_uploaded_source_line = $last WHERE run_id = $run;";
            update.Parameters.AddWithValue("$next", shardNumber + 1);
            update.Parameters.AddWithValue("$last", lastSourceLine);
            update.Parameters.AddWithValue("$run", _runId);
            await update.ExecuteNonQueryAsync(cancellationToken);
        }

        transaction.Commit();
    }

    public async Task<long> CountStageAsync(string stage, CancellationToken cancellationToken)
    {
        await InitializeAsync(cancellationToken);
        await using var connection = await OpenConnectionAsync(cancellationToken);
        await using var command = connection.CreateCommand();
        command.CommandText = "SELECT COUNT(*) FROM stage_results WHERE run_id = $run AND stage = $stage;";
        command.Parameters.AddWithValue("$run", _runId);
        command.Parameters.AddWithValue("$stage", stage);
        return (long)(await command.ExecuteScalarAsync(cancellationToken) ?? 0L);
    }

    private async Task<SqliteConnection> OpenConnectionAsync(CancellationToken cancellationToken)
    {
        var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync(cancellationToken);
        return connection;
    }

    private static void TryDelete(string path)
    {
        try { if (File.Exists(path)) File.Delete(path); }
        catch { /* best-effort cleanup */ }
    }

    public async ValueTask DisposeAsync()
    {
        _writes.Writer.TryComplete();
        if (_writerTask is not null)
        {
            try { await _writerTask; }
            catch (Exception exception) { _logger.LogWarning(exception, "Checkpoint writer stopped with an error."); }
        }
        _initializeGate.Dispose();
    }

    private sealed record PendingWrite(StageResult Result, TaskCompletionSource<bool> Completion);
}
