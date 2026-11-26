using Microsoft.Data.Sqlite;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace EmotionMLPCorpus.Persistence;

public enum RequestState { Pending, Submitted, Executing, Completed, Validated, Persisted, Failed, Rejected }

public sealed record LedgerRequest(string RunId, string RequestId, string RecordId, string Stage,
    string RequestType, string PromptHash, string ModelIdentity, RequestState State, int RetryCount,
    string? WorkerIdentity, DateTimeOffset CreatedAt, DateTimeOffset UpdatedAt, string? ResponseHash,
    string ValidationState, string PersistenceState, string? ErrorDetails, string PayloadJson,
    string? ResponsePayload = null);
public sealed record StageReplay(RequestState State, int RetryCount, string? ResponsePayload);
public sealed record EngineQuarantine(string EngineId, string FailureClass, string ErrorCode, DateTimeOffset FirstFailureAt,
    DateTimeOffset LastFailureAt, int FailureCount, bool Retryable, string Reason, string Diagnostic,
    string LastConfiguration, DateTimeOffset? OperatorResetAt);

/// <summary>Transactional, durable request journal. Inference may run more than once; request and record
/// identities remain stable and local dataset commitment is reconciled from Parquet on resume.</summary>
public sealed class RequestLedger : IAsyncDisposable
{
    private static int _providerInitialized;
    private readonly SqliteConnection _db;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private RequestLedger(SqliteConnection db) => _db = db;
    public static async Task<RequestLedger> OpenAsync(string path, CancellationToken ct = default)
    {
        if (Interlocked.Exchange(ref _providerInitialized, 1) == 0) SQLitePCL.raw.SetProvider(new SQLitePCL.SQLite3Provider_sqlite3());
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        var db = new SqliteConnection(new SqliteConnectionStringBuilder { DataSource = path, Mode = SqliteOpenMode.ReadWriteCreate, Cache = SqliteCacheMode.Shared }.ToString());
        await db.OpenAsync(ct);
        await using var cmd = db.CreateCommand();
        cmd.CommandText = "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON; CREATE TABLE IF NOT EXISTS requests (request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, record_id TEXT NOT NULL, stage TEXT NOT NULL, request_type TEXT NOT NULL, prompt_hash TEXT NOT NULL, model_identity TEXT NOT NULL, state TEXT NOT NULL, retry_count INTEGER NOT NULL DEFAULT 0, worker_identity TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, response_hash TEXT, validation_state TEXT NOT NULL, persistence_state TEXT NOT NULL, error_details TEXT, payload_json TEXT NOT NULL, response_payload TEXT); CREATE INDEX IF NOT EXISTS ix_requests_recovery ON requests(run_id,state); CREATE TABLE IF NOT EXISTS counters (key TEXT PRIMARY KEY, value INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS engine_quarantine(engine_id TEXT PRIMARY KEY,failure_class TEXT NOT NULL,error_code TEXT NOT NULL,first_failure_at TEXT NOT NULL,last_failure_at TEXT NOT NULL,failure_count INTEGER NOT NULL,retryable INTEGER NOT NULL,reason TEXT NOT NULL,diagnostic TEXT NOT NULL,last_configuration TEXT NOT NULL,operator_reset_at TEXT);";
        await cmd.ExecuteNonQueryAsync(ct);
        await using (var migration = db.CreateCommand())
        {
            migration.CommandText = "PRAGMA table_info(requests);";
            await using var columns = await migration.ExecuteReaderAsync(ct);
            var hasResponsePayload = false;
            while (await columns.ReadAsync(ct)) if (columns.GetString(1) == "response_payload") hasResponsePayload = true;
            await columns.CloseAsync();
            if (!hasResponsePayload)
            {
                await using var alter = db.CreateCommand(); alter.CommandText = "ALTER TABLE requests ADD COLUMN response_payload TEXT;";
                await alter.ExecuteNonQueryAsync(ct);
            }
        }
        return new RequestLedger(db);
    }

    public static string StableId(string runId, string itemId, string stage, string generationMetadata) =>
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes($"{runId}\n{itemId}\n{stage}\n{generationMetadata}"))).ToLowerInvariant()[..32];

    public async Task<long> AllocateItemAsync(string runId, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            await using var tx = await _db.BeginTransactionAsync(ct);
            await using var cmd = _db.CreateCommand(); cmd.Transaction = (SqliteTransaction)tx;
            cmd.CommandText = "INSERT INTO counters(key,value) VALUES($k,1) ON CONFLICT(key) DO UPDATE SET value=value+1 RETURNING value;"; cmd.Parameters.AddWithValue("$k", $"item:{runId}");
            var value = (long)(await cmd.ExecuteScalarAsync(ct) ?? 0L); await tx.CommitAsync(ct); return value;
        }
        finally { _gate.Release(); }
    }

    public async Task CreateAsync(LedgerRequest request, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try { await using var cmd = _db.CreateCommand(); cmd.CommandText = "INSERT INTO requests(request_id,run_id,record_id,stage,request_type,prompt_hash,model_identity,state,retry_count,worker_identity,created_at,updated_at,response_hash,validation_state,persistence_state,error_details,payload_json) VALUES($id,$run,$record,$stage,$type,$prompt,$model,$state,$retry,$worker,$created,$updated,$response,$validation,$persistence,$error,$payload) ON CONFLICT(request_id) DO NOTHING;"; Bind(cmd, request); await cmd.ExecuteNonQueryAsync(ct); } finally { _gate.Release(); }
    }

    public async Task SaveResponsePayloadAsync(string id, string response, string responseHash, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            await using var cmd = _db.CreateCommand();
            cmd.CommandText = "UPDATE requests SET state='Completed',response_payload=$response,response_hash=$hash,updated_at=$updated WHERE request_id=$id AND state IN ('Executing','Completed');";
            cmd.Parameters.AddWithValue("$response", response); cmd.Parameters.AddWithValue("$hash", responseHash);
            cmd.Parameters.AddWithValue("$updated", DateTimeOffset.UtcNow.ToString("O")); cmd.Parameters.AddWithValue("$id", id);
            if (await cmd.ExecuteNonQueryAsync(ct) != 1) throw new InvalidOperationException($"Cannot persist inference response for request {id} outside execution.");
        }
        finally { _gate.Release(); }
    }

    public async Task<StageReplay?> ReadStageReplayAsync(string id, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            await using var cmd = _db.CreateCommand(); cmd.CommandText = "SELECT state,retry_count,response_payload FROM requests WHERE request_id=$id;"; cmd.Parameters.AddWithValue("$id", id);
            await using var reader = await cmd.ExecuteReaderAsync(ct); return await reader.ReadAsync(ct)
                ? new StageReplay(Enum.Parse<RequestState>(reader.GetString(0)), reader.GetInt32(1), reader.IsDBNull(2) ? null : reader.GetString(2)) : null;
        }
        finally { _gate.Release(); }
    }

    public async Task TransitionAsync(string id, RequestState state, string? worker = null, string? responseHash = null, string? validation = null, string? persistence = null, string? error = null, bool retry = false, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            await using var tx = await _db.BeginTransactionAsync(ct); await using var cmd = _db.CreateCommand(); cmd.Transaction = (SqliteTransaction)tx;
            cmd.CommandText = "SELECT state,retry_count FROM requests WHERE request_id=$id;"; cmd.Parameters.AddWithValue("$id", id); await using (var reader = await cmd.ExecuteReaderAsync(ct)) { if (!await reader.ReadAsync(ct)) throw new KeyNotFoundException($"Unknown request {id}."); var current = Enum.Parse<RequestState>(reader.GetString(0)); var retries = reader.GetInt32(1); if (!CanTransition(current, state, retry, retries)) throw new InvalidOperationException($"Illegal request transition {current} -> {state} for {id}."); }
            cmd.Parameters.Clear();
            cmd.CommandText = "UPDATE requests SET state=$state,retry_count=retry_count+$retry,worker_identity=COALESCE($worker,worker_identity),response_hash=COALESCE($response,response_hash),validation_state=COALESCE($validation,validation_state),persistence_state=COALESCE($persistence,persistence_state),error_details=$error,updated_at=$updated WHERE request_id=$id;";
            cmd.Parameters.AddWithValue("$state", state.ToString()); cmd.Parameters.AddWithValue("$retry", retry ? 1 : 0); cmd.Parameters.AddWithValue("$worker", (object?)worker ?? DBNull.Value); cmd.Parameters.AddWithValue("$response", (object?)responseHash ?? DBNull.Value); cmd.Parameters.AddWithValue("$validation", (object?)validation ?? DBNull.Value); cmd.Parameters.AddWithValue("$persistence", (object?)persistence ?? DBNull.Value); cmd.Parameters.AddWithValue("$error", (object?)error ?? DBNull.Value); cmd.Parameters.AddWithValue("$updated", DateTimeOffset.UtcNow.ToString("O")); cmd.Parameters.AddWithValue("$id", id);
            if (await cmd.ExecuteNonQueryAsync(ct) != 1) throw new KeyNotFoundException($"Unknown request {id}."); await tx.CommitAsync(ct);
        }
        finally { _gate.Release(); }
    }

    public async Task<IReadOnlyList<LedgerRequest>> RecoverableAsync(string runId, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try { await using (var exhausted = _db.CreateCommand()) { exhausted.CommandText = "UPDATE requests SET state='Failed',error_details=COALESCE(error_details,'Retry limit reached before restart replay.'),updated_at=$updated WHERE run_id=$run AND retry_count>=5 AND stage='generation' AND state NOT IN ('Persisted','Rejected','Failed');"; exhausted.Parameters.AddWithValue("$updated", DateTimeOffset.UtcNow.ToString("O")); exhausted.Parameters.AddWithValue("$run", runId); await exhausted.ExecuteNonQueryAsync(ct); } await using var cmd = _db.CreateCommand(); cmd.CommandText = "SELECT run_id,request_id,record_id,stage,request_type,prompt_hash,model_identity,state,retry_count,worker_identity,created_at,updated_at,response_hash,validation_state,persistence_state,error_details,payload_json,response_payload FROM requests WHERE run_id=$run AND stage='generation' AND state NOT IN ('Persisted','Rejected','Failed') ORDER BY created_at,request_id;"; cmd.Parameters.AddWithValue("$run", runId); await using var reader = await cmd.ExecuteReaderAsync(ct); var result = new List<LedgerRequest>(); while (await reader.ReadAsync(ct)) result.Add(Read(reader)); return result; } finally { _gate.Release(); }
    }

    public async Task<long> CountAsync(CancellationToken ct = default)
    { await _gate.WaitAsync(ct); try { await using var cmd = _db.CreateCommand(); cmd.CommandText = "SELECT COUNT(*) FROM requests"; return (long)(await cmd.ExecuteScalarAsync(ct) ?? 0L); } finally { _gate.Release(); } }

    public static string CanonicalEngineId(string canonicalConfiguration) =>
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(canonicalConfiguration))).ToLowerInvariant();

    public async Task<EngineQuarantine?> ReadEngineQuarantineAsync(string engineId, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            await using var cmd = _db.CreateCommand(); cmd.CommandText = "SELECT engine_id,failure_class,error_code,first_failure_at,last_failure_at,failure_count,retryable,reason,diagnostic,last_configuration,operator_reset_at FROM engine_quarantine WHERE engine_id=$id;"; cmd.Parameters.AddWithValue("$id", engineId);
            await using var r = await cmd.ExecuteReaderAsync(ct); return await r.ReadAsync(ct) ? new(r.GetString(0),r.GetString(1),r.GetString(2),DateTimeOffset.Parse(r.GetString(3)),DateTimeOffset.Parse(r.GetString(4)),r.GetInt32(5),r.GetInt32(6)!=0,r.GetString(7),r.GetString(8),r.GetString(9),r.IsDBNull(10)?null:DateTimeOffset.Parse(r.GetString(10))) : null;
        } finally { _gate.Release(); }
    }

    public async Task RecordPermanentEngineFailureAsync(string engineId, string failureClass, string errorCode, string reason, string diagnostic, string configuration, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try
        {
            var now=DateTimeOffset.UtcNow.ToString("O"); await using var cmd=_db.CreateCommand();
            cmd.CommandText="INSERT INTO engine_quarantine(engine_id,failure_class,error_code,first_failure_at,last_failure_at,failure_count,retryable,reason,diagnostic,last_configuration,operator_reset_at) VALUES($id,$class,$code,$now,$now,1,0,$reason,$diagnostic,$configuration,NULL) ON CONFLICT(engine_id) DO UPDATE SET last_failure_at=$now,failure_count=failure_count+1,retryable=0,reason=$reason,diagnostic=$diagnostic,last_configuration=$configuration,operator_reset_at=NULL;";
            cmd.Parameters.AddWithValue("$id",engineId);cmd.Parameters.AddWithValue("$class",failureClass);cmd.Parameters.AddWithValue("$code",errorCode);cmd.Parameters.AddWithValue("$now",now);cmd.Parameters.AddWithValue("$reason",reason);cmd.Parameters.AddWithValue("$diagnostic",diagnostic);cmd.Parameters.AddWithValue("$configuration",configuration);await cmd.ExecuteNonQueryAsync(ct);
        } finally { _gate.Release(); }
    }

    public async Task<bool> ResetEngineQuarantineAsync(string engineId, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct); try { await using var cmd=_db.CreateCommand(); cmd.CommandText="UPDATE engine_quarantine SET operator_reset_at=$now WHERE engine_id=$id AND operator_reset_at IS NULL;";cmd.Parameters.AddWithValue("$now",DateTimeOffset.UtcNow.ToString("O"));cmd.Parameters.AddWithValue("$id",engineId);return await cmd.ExecuteNonQueryAsync(ct)==1; } finally { _gate.Release(); }
    }

    public async Task<bool> IsEngineQuarantinedAsync(string engineId, CancellationToken ct = default)
    { var state=await ReadEngineQuarantineAsync(engineId,ct); return state is not null && state.OperatorResetAt is null; }

    private static void Bind(SqliteCommand c, LedgerRequest r)
    {
        c.Parameters.AddWithValue("$id", r.RequestId); c.Parameters.AddWithValue("$run", r.RunId); c.Parameters.AddWithValue("$record", r.RecordId); c.Parameters.AddWithValue("$stage", r.Stage); c.Parameters.AddWithValue("$type", r.RequestType); c.Parameters.AddWithValue("$prompt", r.PromptHash); c.Parameters.AddWithValue("$model", r.ModelIdentity); c.Parameters.AddWithValue("$state", r.State.ToString()); c.Parameters.AddWithValue("$retry", r.RetryCount); c.Parameters.AddWithValue("$worker", (object?)r.WorkerIdentity ?? DBNull.Value); c.Parameters.AddWithValue("$created", r.CreatedAt.ToString("O")); c.Parameters.AddWithValue("$updated", r.UpdatedAt.ToString("O")); c.Parameters.AddWithValue("$response", (object?)r.ResponseHash ?? DBNull.Value); c.Parameters.AddWithValue("$validation", r.ValidationState); c.Parameters.AddWithValue("$persistence", r.PersistenceState); c.Parameters.AddWithValue("$error", (object?)r.ErrorDetails ?? DBNull.Value); c.Parameters.AddWithValue("$payload", r.PayloadJson);
    }
    private static LedgerRequest Read(SqliteDataReader r) => new(r.GetString(0), r.GetString(1), r.GetString(2), r.GetString(3), r.GetString(4), r.GetString(5), r.GetString(6), Enum.Parse<RequestState>(r.GetString(7)), r.GetInt32(8), r.IsDBNull(9) ? null : r.GetString(9), DateTimeOffset.Parse(r.GetString(10)), DateTimeOffset.Parse(r.GetString(11)), r.IsDBNull(12) ? null : r.GetString(12), r.GetString(13), r.GetString(14), r.IsDBNull(15) ? null : r.GetString(15), r.GetString(16), r.IsDBNull(17) ? null : r.GetString(17));
    private static bool CanTransition(RequestState current, RequestState next, bool retry, int retries)
    {
        if (current == next) return !retry || current is RequestState.Completed or RequestState.Pending;
        if (next == RequestState.Failed) return current is not (RequestState.Persisted or RequestState.Rejected);
        if (next == RequestState.Pending) return retry && retries < 5 && current is (RequestState.Submitted or RequestState.Executing or RequestState.Completed or RequestState.Validated or RequestState.Failed);
        return (current, next) switch
        {
            (RequestState.Pending, RequestState.Submitted) => true,
            (RequestState.Submitted, RequestState.Executing) => true,
            (RequestState.Executing, RequestState.Completed) => true,
            (RequestState.Completed, RequestState.Validated or RequestState.Persisted or RequestState.Submitted) => true,
            (RequestState.Completed, RequestState.Failed) => true,
            (RequestState.Validated, RequestState.Persisted or RequestState.Submitted) => true,
            (RequestState.Persisted, RequestState.Persisted) => true,
            _ => false
        };
    }
    public ValueTask DisposeAsync() { _gate.Dispose(); return _db.DisposeAsync(); }
}
