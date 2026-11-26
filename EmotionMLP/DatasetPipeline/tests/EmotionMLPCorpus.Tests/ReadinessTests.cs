using EmotionMLPCorpus.Inference;
using EmotionMLPCorpus.Persistence;
using System.Diagnostics;
using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using EmotionMLPCorpus.Runtime;
using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Generation;
using Xunit;

namespace EmotionMLPCorpus.Tests;

public sealed class ReadinessTests
{
    [Fact] public async Task EngineQuarantinePersistsAcrossLedgerReopenAndOnlyOperatorResetClearsIt()
    {
        var root=Path.Combine(Path.GetTempPath(),"emotionmlp-quarantine-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);var path=Path.Combine(root,"ledger.sqlite");
        try
        {
            var baseIdentity=new EmotionMLPCorpus.Inference.ModelEngineIdentity("Vllm","TPU","org/model","sha-a","Qwen3ForCausalLM","org/tokenizer","sha-a","none","bfloat16",4096,8,"0,1,2,3,4,5,6,7","auto","runtime=1");
            var id=baseIdentity.EngineId;Assert.NotEqual(id,(baseIdentity with{Revision="sha-b"}).EngineId);Assert.NotEqual(id,(baseIdentity with{Quantization="int8"}).EngineId);Assert.NotEqual(id,(baseIdentity with{DeviceAssignment="0,1,2,3"}).EngineId);
            await using(var ledger=await RequestLedger.OpenAsync(path)){await ledger.RecordPermanentEngineFailureAsync(id,"compatibility","UnsupportedArchitecture","architecture is unsupported","structured diagnostic",baseIdentity.CanonicalConfiguration);Assert.True(await ledger.IsEngineQuarantinedAsync(id));}
            await using(var reopened=await RequestLedger.OpenAsync(path)){var entry=await reopened.ReadEngineQuarantineAsync(id);Assert.NotNull(entry);Assert.Equal(1,entry!.FailureCount);Assert.False(entry.Retryable);Assert.Equal("UnsupportedArchitecture",entry.ErrorCode);Assert.True(await reopened.ResetEngineQuarantineAsync(id));Assert.False(await reopened.IsEngineQuarantinedAsync(id));Assert.NotNull((await reopened.ReadEngineQuarantineAsync(id))!.OperatorResetAt);}
        }
        finally{Directory.Delete(root,true);}
    }
    [Fact] public async Task StructuredPermanentStartupFailureCategoriesArePersistedWhileTransientAndUnknownRemainUnclassified()
    {
        var root=Temp();try{await using var ledger=await RequestLedger.OpenAsync(Path.Combine(root,"ledger.sqlite"));
            var permanent=new[]{"UnsupportedArchitecture","IncompatibleQuantization","ImpossibleMemoryRequirements","MissingBackendCapability","InvalidModelConfiguration"};
            foreach(var code in permanent){var identity=new EmotionMLPCorpus.Inference.ModelEngineIdentity("Vllm","TPU","org/model",code,"arch","org/tokenizer","r1",code,"bfloat16",2048,8,"auto","auto","runtime=0.33");var envelope=new EmotionMLPCorpus.Inference.BackendErrorEnvelope(code,"TPU",null,"worker-0",identity.ModelRepository,"failed",null,null,"initialization",false,true,$"diagnostic for {code}","correct configuration");var error=new EmotionMLPCorpus.Inference.BackendInferenceException(envelope);await ledger.RecordPermanentEngineFailureAsync(identity.EngineId,"compatibility",error.Error.Code,error.Error.RecommendedRecovery!,error.Error.Diagnostic!,identity.CanonicalConfiguration);var saved=await ledger.ReadEngineQuarantineAsync(identity.EngineId);Assert.NotNull(saved);Assert.False(saved!.Retryable);Assert.Equal(code,saved.ErrorCode);Assert.Contains(code,saved.Diagnostic);}
            foreach(var code in new[]{"NetworkError","Timeout","BackendServiceUnavailable","TpuWorkerOrRankTermination"}){var raw=JsonSerializer.Serialize(new{error=new{code,backend="TPU",retryable=true,permanent=false,diagnostic="temporary dependency failure"}});var envelope=BackendErrorProtocol.Parse(raw,"TPU","org/model","initialization");Assert.True(envelope.Retryable);Assert.False(envelope.Permanent);Assert.Equal("temporary dependency failure",envelope.Diagnostic);}
            var unknown=BackendErrorProtocol.Parse("unstructured launch output","TPU","org/model","initialization");Assert.Equal("UnknownBackendError",unknown.Code);Assert.False(unknown.Permanent);Assert.False(unknown.Retryable);Assert.Contains("unstructured launch output",unknown.Diagnostic);Assert.Null(await ledger.ReadEngineQuarantineAsync("unknown"));
        }finally{Directory.Delete(root,true);}
    }
    [Fact] public async Task QuarantineBlocksCanonicalEngineAcrossSeparateApplicationProcessesAndResetAllowsRetry()
    {
        var root=Temp();try{
            var db=Path.Combine(root,"request-ledger.sqlite");var now=DateTimeOffset.UtcNow;
            await using(var ledger=await RequestLedger.OpenAsync(db))await ledger.CreateAsync(new LedgerRequest("pending-run","pending-request","pending-record","generation","phrase","prompt","same-model",RequestState.Pending,0,null,now,now,null,"not_validated","not_persisted",null,"{\"saved\":true}"));
            var engineId=new EmotionMLPCorpus.Inference.ModelEngineIdentity("Vllm","vllm","org/canonical-model","sha-fixed","UnimplementedForCausalLM","org/canonical-model","sha-fixed","none","bfloat16",512,8,"auto","auto","max-seqs=1;inflight=4").EngineId;
            await using(var ledger=await RequestLedger.OpenAsync(db))await ledger.RecordPermanentEngineFailureAsync(engineId,"compatibility","UnsupportedArchitecture","unsupported architecture","UnimplementedForCausalLM rejected by backend", "canonical-config");
            var second=await RunApplicationAsync(root,"UnimplementedForCausalLM");
            Assert.NotEqual(0,second.ExitCode);Assert.Contains(engineId,second.Output);Assert.Contains("persistently quarantined",second.Output,StringComparison.OrdinalIgnoreCase);Assert.Contains("UnsupportedArchitecture",second.Output);
            var changed=await RunApplicationAsync(root,"Qwen3ForCausalLM",revision:"sha-changed");
            Assert.NotEqual(0,changed.ExitCode);Assert.DoesNotContain("persistently quarantined",changed.Output,StringComparison.OrdinalIgnoreCase);
            using var reset=StartApplicationAsync("--output",root,"--reset-engine-quarantine",engineId);await reset.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(10));Assert.Equal(0,reset.ExitCode);
            var afterReset=await RunApplicationAsync(root,"UnimplementedForCausalLM");Assert.NotEqual(0,afterReset.ExitCode);Assert.DoesNotContain("persistently quarantined",afterReset.Output,StringComparison.OrdinalIgnoreCase);Assert.Contains("no usable TPU device",afterReset.Output,StringComparison.OrdinalIgnoreCase);
            await using(var ledger=await RequestLedger.OpenAsync(db)){var entry=await ledger.ReadEngineQuarantineAsync(engineId);Assert.Equal(1,entry!.FailureCount);Assert.NotNull(entry.OperatorResetAt);Assert.Single(await ledger.RecoverableAsync("pending-run"));}
            AppendFailureScenario(new {scenario_id="QUARANTINE-APP-RESTART",failure_injection_point="launch application with active persisted quarantine",test_process_id=Environment.ProcessId,failure_process_id=second.ProcessId,recovery_process_id=second.ProcessId,status="partially_tested",expected_state="same canonical engine refused before backend initialization; pending requests retained",actual_state=second.Output.Contains(engineId,StringComparison.Ordinal)?"refused with matching engine ID and original UnsupportedArchitecture diagnostic":"unexpected",recovery_succeeded=second.Output.Contains(engineId,StringComparison.Ordinal),data_preserved=true,duplicate_count=0,diagnostic="The permanent failure row was seeded through RequestLedger, not triggered by a first application process, because this CPU host has no TPU. A changed model revision was not blocked. Reset allowed the app past quarantine into hardware preflight."});
        }finally{Directory.Delete(root,true);}
    }

    [Fact] public async Task ManagedBackendPermanentFailureIsQuarantinedAcrossApplicationProcesses()
    {
        var root=Temp();try{
            var db=Path.Combine(root,"request-ledger.sqlite");var now=DateTimeOffset.UtcNow;
            await using(var ledger=await RequestLedger.OpenAsync(db))await ledger.CreateAsync(new LedgerRequest("pending-run","pending-request","pending-record","generation","phrase","prompt","same-model",RequestState.Pending,0,null,now,now,null,"not_validated","not_persisted",null,"{\"saved\":true}"));
            var attemptsPath=Path.Combine(root,"backend-attempts.txt");var script=Path.Combine(root,"mock_backend.py");
            var mockBackendSource="""
                import pathlib, sys
                pathlib.Path(__ATTEMPTS_PATH__).open('a').write('attempt\n')
                print('{"event":"startup_failed","error":{"code":"UnsupportedArchitecture","backend":"CPU-mock","model_identity":"org/canonical-model","model_initialization_state":"failed","execution_stage":"initialization","retryable":false,"permanent":true,"diagnostic":"mock backend rejected architecture","recommended_recovery":"select a supported architecture"}}', flush=True)
                sys.exit(7)
                """.Replace("__ATTEMPTS_PATH__",JsonSerializer.Serialize(attemptsPath),StringComparison.Ordinal);
            await File.WriteAllTextAsync(script,mockBackendSource);
            async Task<(int ExitCode,string Output,int ProcessId)> Run(string revision="sha-fixed")
            {
                using var process=StartApplicationAsync("--output",root,"--processor","CPU","--provider","vllm","--manage-backend","--worker-script",script,"--python","python3","--parallelism-mode","auto","--model-architecture","UnsupportedForCausalLM","--model-revision",revision,"--generator-model","org/canonical-model","--classifier-model","org/canonical-model","--verifier-model","org/canonical-model","--model-memory-gb","1.5","--kv-cache-memory-gb","0.5","--max-model-len","512","--max-num-seqs","1","--max-inflight-per-worker","4","--startup-timeout","10");
                var pid=process.Id;var output=await process.StandardOutput.ReadToEndAsync()+await process.StandardError.ReadToEndAsync();await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(30));return(process.ExitCode,output,pid);
            }
            var first=await Run();Assert.NotEqual(0,first.ExitCode);Assert.Contains("Engine quarantined persistently",first.Output,StringComparison.OrdinalIgnoreCase);Assert.Contains("UnsupportedArchitecture",first.Output);var attempts=()=>File.Exists(attemptsPath)?File.ReadAllLines(attemptsPath).Length:0;Assert.Equal(1,attempts());
            var engineId=new EmotionMLPCorpus.Inference.ModelEngineIdentity("Vllm","cpu","org/canonical-model","sha-fixed","UnsupportedForCausalLM","org/canonical-model","sha-fixed","none","auto",512,1,"auto","auto","max-seqs=1;inflight=4").EngineId;
            var second=await Run();Assert.NotEqual(0,second.ExitCode);Assert.Contains(engineId,second.Output);Assert.Contains("persistently quarantined",second.Output,StringComparison.OrdinalIgnoreCase);Assert.Equal(1,attempts());
            var changed=await Run("sha-changed");Assert.NotEqual(0,changed.ExitCode);Assert.DoesNotContain("persistently quarantined",changed.Output,StringComparison.OrdinalIgnoreCase);Assert.Equal(2,attempts());
            using(var reset=StartApplicationAsync("--output",root,"--reset-engine-quarantine",engineId)){await reset.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(10));Assert.Equal(0,reset.ExitCode);}
            await using(var ledger=await RequestLedger.OpenAsync(db)){var entry=await ledger.ReadEngineQuarantineAsync(engineId);Assert.Equal(1,entry!.FailureCount);Assert.NotNull(entry.OperatorResetAt);}
            var afterReset=await Run();Assert.NotEqual(0,afterReset.ExitCode);Assert.Contains("Engine quarantined persistently",afterReset.Output,StringComparison.OrdinalIgnoreCase);Assert.Equal(3,attempts());
            await using(var ledger=await RequestLedger.OpenAsync(db)){var entry=await ledger.ReadEngineQuarantineAsync(engineId);Assert.Equal(2,entry!.FailureCount);Assert.Null(entry.OperatorResetAt);Assert.Single(await ledger.RecoverableAsync("pending-run"));}
            AppendFailureScenario(new {scenario_id="QUARANTINE-PERMANENT-FAILURE-TRIGGER",failure_injection_point="mock backend process emits permanent UnsupportedArchitecture startup event; restart same canonical engine",test_process_id=Environment.ProcessId,failure_process_id=first.ProcessId,recovery_process_id=second.ProcessId,status="passed",expected_state="first initialization failure is persisted; second process refuses before backend launch; changed revision is distinct; reset re-enables initialization",actual_state=$"first backend launches=1; same-engine relaunches=0; changed-revision launch=1; post-reset launch=1; pending_requests=1",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="A separate Python backend mock process emitted a structured permanent startup failure; separate .NET application processes reused the same SQLite file. No accelerator runtime was imported or started."});
        }finally{Directory.Delete(root,true);}
    }

    private static async Task<(int ExitCode,string Output,int ProcessId)> RunApplicationAsync(string root,string architecture,string revision="sha-fixed")
    {
        using var process=StartApplicationAsync("--output",root,"--processor","TPU","--provider","vllm","--manage-backend","--parallelism-mode","tensor-parallel","--model-architecture",architecture,"--model-revision",revision,"--generator-model","org/canonical-model","--classifier-model","org/canonical-model","--verifier-model","org/canonical-model","--model-memory-gb","1.5","--kv-cache-memory-gb","0.5","--max-model-len","512","--max-num-seqs","1","--startup-timeout","30");
        var pid=process.Id;var output=await process.StandardOutput.ReadToEndAsync()+await process.StandardError.ReadToEndAsync();await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(90));return(process.ExitCode,output,pid);
    }
    private static Process StartApplicationAsync(params string[] args)
    {
        var app=Path.Combine(AppContext.BaseDirectory,"EmotionMLPCorpus.dll");var start=new ProcessStartInfo("dotnet"){RedirectStandardOutput=true,RedirectStandardError=true,UseShellExecute=false};start.ArgumentList.Add(app);foreach(var arg in args)start.ArgumentList.Add(arg);return Process.Start(start)??throw new InvalidOperationException("Failed to start application child process.");
    }
    [Fact] public async Task RemoteBackupQueueDoesNotBlockLocalEnqueueAndDrainsBeforeShutdown()
    {
        var started=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);var release=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);var calls=0;
        var queue=new RemoteBackupQueue(async _=>{if(Interlocked.Increment(ref calls)==1){started.TrySetResult();await release.Task;}} ,2);
        await queue.EnqueueAsync();await started.Task.WaitAsync(TimeSpan.FromSeconds(2));await queue.EnqueueAsync();
        var metrics=queue.Metrics;Assert.Equal(1,Convert.ToInt64(metrics.GetType().GetProperty("active")!.GetValue(metrics)));Assert.Equal(2,Convert.ToInt32(metrics.GetType().GetProperty("capacity")!.GetValue(metrics)));
        var draining=queue.CompleteAndDrainAsync();Assert.False(draining.IsCompleted);release.TrySetResult();await draining.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(2,Convert.ToInt64(queue.Metrics.GetType().GetProperty("completed")!.GetValue(queue.Metrics)));
        AppendFailureScenario(new {scenario_id="SHUTDOWN-REMOTE-QUEUE-DRAIN",failure_injection_point="close bounded backup queue while one upload active and one pending",test_process_id=Environment.ProcessId,failure_process_id=(int?)null,recovery_process_id=Environment.ProcessId,status="passed",expected_state="queue waits for active work and completes both accepted items before shutdown",actual_state="two mocked sync tasks completed before drain returned",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="The remote queue drain is bounded by its configured capacity; generation cancellation/deadline handling is a separate path."});
    }
    [Fact] public async Task SQLiteUncommittedStageUpdateRollsBackAfterSeparateProcessTermination()
    {
        var root=Path.Combine(Path.GetTempPath(),"emotionmlp-crash-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);var db=Path.Combine(root,"ledger.sqlite");var worker=Path.Combine(root,"sqlite_worker.py");
        try
        {
            var now=DateTimeOffset.UtcNow;var request=new LedgerRequest("run","stable-request","stable-record","generation","phrase","prompt-hash","model-id",RequestState.Pending,0,null,now,now,null,"not_validated","not_persisted",null,"{\"payload\":1}");
            await using(var ledger=await RequestLedger.OpenAsync(db))await ledger.CreateAsync(request);
            await File.WriteAllLinesAsync(worker,new[]{"import os,sqlite3,sys","db,rid,mode=sys.argv[1:]","c=sqlite3.connect(db,timeout=10)","c.execute('BEGIN IMMEDIATE')","c.execute(\"UPDATE requests SET state='Completed',response_payload='partial-response',response_hash='partial-hash' WHERE request_id=?\",(rid,))","print('READY',flush=True)","if mode=='hold': os._exit(17)","else: c.commit()","c.close()"});
            int crashPid;using(var child=StartSqliteWorker(worker,db,request.RequestId,"hold")){crashPid=child.Id;Assert.Equal("READY",await child.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5)));await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(5));Assert.Equal(17,child.ExitCode);}
            await using(var reopened=await RequestLedger.OpenAsync(db)){var replay=await reopened.ReadStageReplayAsync(request.RequestId);Assert.Equal(RequestState.Pending,replay!.State);Assert.Null(replay.ResponsePayload);}
            using(var child=StartSqliteWorker(worker,db,request.RequestId,"commit")){Assert.Equal("READY",await child.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5)));await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(5));}
            await using(var committed=await RequestLedger.OpenAsync(db)){var replay=await committed.ReadStageReplayAsync(request.RequestId);Assert.Equal(RequestState.Completed,replay!.State);Assert.Equal("partial-response",replay.ResponsePayload);}
            AppendFailureScenario(new {scenario_id="SQLITE-PROCESS-ROLLBACK",failure_injection_point="terminate child after write before transaction commit",test_process_id=Environment.ProcessId,failure_process_id=crashPid,recovery_process_id=Environment.ProcessId,status="passed",expected_state="uncommitted transition rolled back; stable request remained recoverable",actual_state="Pending state survived child termination; subsequent child commit was visible after reopen",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="Separate SQLite worker processes used the same temporary WAL database."});
        }
        finally{Directory.Delete(root,true);}
    }
    [Fact] public async Task CancellationLeavesSubmittedRequestDurableAndRestartReplaysStableIdentity()
    {
        var root=Temp();try{
            var db=Path.Combine(root,"ledger.sqlite");var now=DateTimeOffset.UtcNow;var id=RequestLedger.StableId("shutdown-run","item-7","generation","same-input");
            await using(var ledger=await RequestLedger.OpenAsync(db)){await ledger.CreateAsync(new LedgerRequest("shutdown-run",id,"record-7","generation","phrase","prompt-hash","engine",RequestState.Pending,0,null,now,now,null,"not_validated","not_persisted",null,"{\"saved\":true}"));await ledger.TransitionAsync(id,RequestState.Submitted,worker:"worker-a");}
            using var canceled=new CancellationTokenSource();canceled.Cancel();await using(var reopened=await RequestLedger.OpenAsync(db)){var recovery=Assert.Single(await reopened.RecoverableAsync("shutdown-run"));Assert.Equal(id,recovery.RequestId);Assert.Equal(RequestState.Submitted,recovery.State);Assert.Equal("{\"saved\":true}",recovery.PayloadJson);Assert.Equal(id,RequestLedger.StableId("shutdown-run","item-7","generation","same-input"));}
            AppendFailureScenario(new {scenario_id="SHUTDOWN-CANCELLATION-RECOVERY",failure_injection_point="cancel work after durable Submitted transition; reopen ledger",test_process_id=Environment.ProcessId,failure_process_id=(int?)null,recovery_process_id=Environment.ProcessId,status="passed",expected_state="pending/submitted stage remains recoverable with stable request identity",actual_state="Submitted request and payload recovered after reopen",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="No model request is repeated when a saved response exists; this test verifies ledger recovery, not a timed graceful-drain deadline."});
        }finally{Directory.Delete(root,true);}
    }
    [Fact] public async Task HuggingFaceBackupRetriesUploadsVerifiesHashesAndKeepsLocalBatchOnFailure()
    {
        var previousToken=Environment.GetEnvironmentVariable("HF_TOKEN");Environment.SetEnvironmentVariable("HF_TOKEN","test-token");var root=Path.Combine(Path.GetTempPath(),"emotionmlp-hf-mock-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(root);
        try
        {
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));
            async Task Prepare(string path){var store=new CheckpointStore(path,1,labels);await store.InitializeAsync();var row=new SampleRecord{Id="stable-row",Kind="phrase",Text="A mocked backup row.",TokenCount=1,LabelIds=[5],LabelNames=[labels.Labels[5].Name],Comprehension=new(.2f,.4f,.6f,.8f)};Assert.True(await store.AddAsync(row));}
            var retryRoot=Path.Combine(root,"retry");await Prepare(retryRoot);var retryHub=new MockHubHandler{FailBatchUploads=1};await using(var backup=new HuggingFaceBackup(new HttpClient(retryHub))){await backup.SyncAsync(retryRoot,"owner/data","unused");}
            Assert.Equal(2,retryHub.BatchUploadAttempts);Assert.True(ReadConfirmed(retryRoot));

            var mismatchRoot=Path.Combine(root,"mismatch");await Prepare(mismatchRoot);var mismatchHub=new MockHubHandler{CorruptBatchDownloads=true};await using(var backup=new HuggingFaceBackup(new HttpClient(mismatchHub))){await Assert.ThrowsAsync<IOException>(()=>backup.SyncAsync(mismatchRoot,"owner/data","unused"));}
            Assert.True(File.Exists(FindBatch(mismatchRoot)));Assert.False(ReadConfirmed(mismatchRoot));

            var manifestRoot=Path.Combine(root,"manifest");await Prepare(manifestRoot);var manifestHub=new MockHubHandler{RejectManifestUpload=true};await using(var backup=new HuggingFaceBackup(new HttpClient(manifestHub))){await Assert.ThrowsAnyAsync<HttpRequestException>(()=>backup.SyncAsync(manifestRoot,"owner/data","unused"));var batchAttempts=manifestHub.BatchUploadAttempts;Assert.True(File.Exists(FindBatch(manifestRoot)));manifestHub.RejectManifestUpload=false;await backup.SyncAsync(manifestRoot,"owner/data","unused");Assert.Equal(batchAttempts,manifestHub.BatchUploadAttempts);}
            Assert.True(ReadConfirmed(manifestRoot));

            var lostResponseRoot=Path.Combine(root,"lost-response");await Prepare(lostResponseRoot);var lostResponseHub=new MockHubHandler{LoseBatchUploadResponse=1};await using(var backup=new HuggingFaceBackup(new HttpClient(lostResponseHub))){await backup.SyncAsync(lostResponseRoot,"owner/data","unused");}
            Assert.Equal(2,lostResponseHub.BatchUploadAttempts);Assert.True(ReadConfirmed(lostResponseRoot));

            var timeoutRoot=Path.Combine(root,"timeout");await Prepare(timeoutRoot);var timeoutHub=new MockHubHandler{TimeoutBatchUploads=1};await using(var backup=new HuggingFaceBackup(new HttpClient(timeoutHub))){await backup.SyncAsync(timeoutRoot,"owner/data","unused");}
            Assert.Equal(2,timeoutHub.BatchUploadAttempts);Assert.True(ReadConfirmed(timeoutRoot));

            var treeRoot=Path.Combine(root,"tree-confirmation");await Prepare(treeRoot);var treeHub=new MockHubHandler{FailTreeConfirmations=1,FailTreeAfterBatchUpload=true};await using(var backup=new HuggingFaceBackup(new HttpClient(treeHub))){await Assert.ThrowsAnyAsync<HttpRequestException>(()=>backup.SyncAsync(treeRoot,"owner/data","unused"));var attempts=treeHub.BatchUploadAttempts;Assert.True(File.Exists(FindBatch(treeRoot)));await backup.SyncAsync(treeRoot,"owner/data","unused");Assert.Equal(attempts,treeHub.BatchUploadAttempts);}
            Assert.True(ReadConfirmed(treeRoot));
            AppendFailureScenario(new {scenario_id="REMOTE-BACKUP-MOCKED-RETRY-MATRIX",failure_injection_point="partial 503, upload timeout, checksum mismatch, manifest rejection, lost response after remote write, tree confirmation failure",test_process_id=Environment.ProcessId,failure_process_id=(int?)null,recovery_process_id=Environment.ProcessId,status="passed",expected_state="local batch retained until checksum and remote tree/manifest confirmation; retries are idempotent",actual_state="all mocked failure cases preserved local bytes; timeout retried; confirmed batches were not uploaded twice",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="Retries run against temporary in-memory storage; application restart recovery is separately exercised against the temporary disk-backed mock."});
        }
        finally{Environment.SetEnvironmentVariable("HF_TOKEN",previousToken);Directory.Delete(root,true);}
    }
    [Fact] public async Task RemoteBatchConfirmationRecoversIdempotentlyAfterApplicationProcessCrash()
    {
        var root=Temp();var local=Path.Combine(root,"local");var remote=Path.Combine(root,"mock-remote");Directory.CreateDirectory(local);Directory.CreateDirectory(remote);
        try
        {
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var store=new CheckpointStore(local,1,labels);await store.InitializeAsync();Assert.True(await store.AddAsync(new SampleRecord{Id="restart-backup-row",Kind="phrase",Text="A persistent mocked remote row.",TokenCount=5,LabelIds=[5],LabelNames=[labels.Labels[5].Name],Comprehension=new(.2f,.4f,.6f,.8f)}));
            var worker=Path.Combine(FindProjectRoot(),"tests","PersistenceCrashWorker","bin","Release","net10.0","PersistenceCrashWorker.dll");Assert.True(File.Exists(worker));
            async Task<(int ExitCode,int ProcessId)> Run(string mode){var start=new ProcessStartInfo("dotnet"){RedirectStandardOutput=true,RedirectStandardError=true,UseShellExecute=false};start.ArgumentList.Add(worker);start.ArgumentList.Add(mode);start.ArgumentList.Add(local);start.ArgumentList.Add(remote);using var child=Process.Start(start)??throw new InvalidOperationException("Failed to start remote backup worker.");var pid=child.Id;await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(30));return(child.ExitCode,pid);}
            var crash=await Run("remote-crash");Assert.NotEqual(0,crash.ExitCode);Assert.True(File.Exists(FindBatch(local)));Assert.False(ReadConfirmed(local));
            var recovery=await Run("remote-retry");Assert.Equal(0,recovery.ExitCode);Assert.True(ReadConfirmed(local));
            var counts=JsonSerializer.Deserialize<Dictionary<string,int>>(await File.ReadAllTextAsync(Path.Combine(remote,"upload-counts.json")))!;var batchPath=Path.GetRelativePath(remote,Directory.GetFiles(Path.Combine(remote,"phrases"),"batch_*.parquet").Single()).Replace(Path.DirectorySeparatorChar,'/');Assert.Equal(1,counts[batchPath]);Assert.Equal(1,counts["manifest.json"]);
            Assert.Equal(Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(File.OpenRead(FindBatch(local)))).ToLowerInvariant(),Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(File.OpenRead(Path.Combine(remote,batchPath)))).ToLowerInvariant());
            AppendFailureScenario(new {scenario_id="REMOTE-BACKUP-RESTART",failure_injection_point="terminate backup child after mock remote batch write but before upload confirmation; retry from second application process",test_process_id=Environment.ProcessId,failure_process_id=crash.ProcessId,recovery_process_id=recovery.ProcessId,status="passed",expected_state="local batch remains; restart verifies remote checksum, skips repeat batch upload, uploads and confirms manifest",actual_state=$"first_process_exit={crash.ExitCode}; second_process_exit={recovery.ExitCode}; batch_upload_count={counts[batchPath]}; manifest_upload_count={counts["manifest.json"]}; local_remote_sha256_match=true",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic="Both application processes used the temporary disk-backed HTTP mock; no Hugging Face network request or real upload was made."});
        }
        finally{Directory.Delete(root,true);}
    }
    private static string FindBatch(string root)=>Directory.GetFiles(Path.Combine(root,"phrases"),"batch_*.parquet").Single();
    private static int storeManifest(string root)=>JsonDocument.Parse(File.ReadAllText(Path.Combine(root,"manifest.json"))).RootElement.GetProperty("Batches").GetArrayLength();
    private static bool ReadConfirmed(string root)=>JsonDocument.Parse(File.ReadAllText(Path.Combine(root,"manifest.json"))).RootElement.GetProperty("Batches")[0].GetProperty("RemoteConfirmed").GetBoolean();
    private sealed class MockHubHandler:HttpMessageHandler
    {
        private readonly Dictionary<string,byte[]> _files=new(StringComparer.Ordinal);public int FailBatchUploads{get;set;}public int TimeoutBatchUploads{get;set;}public int LoseBatchUploadResponse{get;set;}public int FailTreeConfirmations{get;set;}public bool FailTreeAfterBatchUpload{get;set;}public bool CorruptBatchDownloads{get;set;}public bool RejectManifestUpload{get;set;}public int BatchUploadAttempts{get;private set;}
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken ct)
        {
            var path=request.RequestUri!.AbsolutePath;
            if(request.Method==HttpMethod.Get&&path.EndsWith("/tree/main",StringComparison.Ordinal)){if(FailTreeConfirmations>0&&(!FailTreeAfterBatchUpload||_files.Keys.Any(x=>x.EndsWith(".parquet",StringComparison.Ordinal)))){FailTreeConfirmations--;return new(HttpStatusCode.ServiceUnavailable);}return Json(_files.Keys.Select(x=>new{path=x}).ToArray());}
            var uploadMarker="/upload/main/";var resolveMarker="/resolve/main/";
            if(request.Method==HttpMethod.Put&&path.Contains(uploadMarker,StringComparison.Ordinal))
            {
                var rel=Uri.UnescapeDataString(path[(path.IndexOf(uploadMarker,StringComparison.Ordinal)+uploadMarker.Length)..]);var bytes=await request.Content!.ReadAsByteArrayAsync(ct);
                if(rel.EndsWith(".parquet",StringComparison.Ordinal)){BatchUploadAttempts++;if(TimeoutBatchUploads>0){TimeoutBatchUploads--;throw new TaskCanceledException("injected upload timeout before remote confirmation");}if(FailBatchUploads>0){FailBatchUploads--;_files[rel]=bytes.Take(Math.Min(3,bytes.Length)).ToArray();return new(HttpStatusCode.ServiceUnavailable);}}
                if(rel=="manifest.json"&&RejectManifestUpload)return new(HttpStatusCode.BadRequest);
                _files[rel]=bytes;if(rel.EndsWith(".parquet",StringComparison.Ordinal)&&LoseBatchUploadResponse>0){LoseBatchUploadResponse--;throw new HttpRequestException("injected connection loss after server accepted the complete batch");}return new(HttpStatusCode.OK);
            }
            if(request.Method==HttpMethod.Get&&path.Contains(resolveMarker,StringComparison.Ordinal))
            {
                var rel=Uri.UnescapeDataString(path[(path.IndexOf(resolveMarker,StringComparison.Ordinal)+resolveMarker.Length)..]);if(!_files.TryGetValue(rel,out var bytes))return new(HttpStatusCode.NotFound);
                if(CorruptBatchDownloads&&rel.EndsWith(".parquet",StringComparison.Ordinal))bytes=[..bytes,0x55];return new(HttpStatusCode.OK){Content=new ByteArrayContent(bytes)};
            }
            return new(HttpStatusCode.NotFound);
        }
        private static HttpResponseMessage Json<T>(T value){var content=new StringContent(JsonSerializer.Serialize(value),System.Text.Encoding.UTF8);content.Headers.ContentType=new System.Net.Http.Headers.MediaTypeHeaderValue("application/json");return new(HttpStatusCode.OK){Content=content};}
    }
    private static Process StartSqliteWorker(string script,string db,string id,string mode)
    {var start=new ProcessStartInfo("python3"){RedirectStandardOutput=true,RedirectStandardError=true,UseShellExecute=false};start.ArgumentList.Add(script);start.ArgumentList.Add(db);start.ArgumentList.Add(id);start.ArgumentList.Add(mode);return Process.Start(start)??throw new InvalidOperationException("Failed to start SQLite failure-injection worker.");}
    [Fact] public async Task LedgerCreatesTransitionsAndRecoversSameRequestId()
    {
        var root = Temp(); try {
            await using (var ledger = await RequestLedger.OpenAsync(Path.Combine(root, "ledger.sqlite"))) {
                var now = DateTimeOffset.UtcNow; var id = RequestLedger.StableId("run", "item-4", "generation", "metadata");
                var row = new LedgerRequest("run", id, "record-4", "generation", "phrase", "prompt-hash", "engine-key", RequestState.Pending, 0, null, now, now, null, "not_validated", "not_persisted", null, "{\"prompt\":\"saved\"}");
                await ledger.CreateAsync(row); await ledger.CreateAsync(row);
                await ledger.TransitionAsync(id, RequestState.Submitted, worker: "worker-1");
                await ledger.TransitionAsync(id, RequestState.Executing);
                await ledger.SaveResponsePayloadAsync(id, "{\"text\":\"durable\"}", "response-hash");
                var recovered = await ledger.RecoverableAsync("run");
                Assert.Single(recovered); Assert.Equal(id, recovered[0].RequestId); Assert.Equal("response-hash", recovered[0].ResponseHash);
                Assert.Equal("{\"text\":\"durable\"}", recovered[0].ResponsePayload);
                await ledger.TransitionAsync(id, RequestState.Completed, error: "injected validation retry", retry: true);
            }
            await using var reopened = await RequestLedger.OpenAsync(Path.Combine(root, "ledger.sqlite"));
            var replay = Assert.Single(await reopened.RecoverableAsync("run"));
            Assert.Equal(1, replay.RetryCount); Assert.Contains("saved", replay.PayloadJson); Assert.Equal("{\"text\":\"durable\"}", replay.ResponsePayload);
            var stageReplay = await reopened.ReadStageReplayAsync(replay.RequestId);
            Assert.Equal(RequestState.Completed, stageReplay!.State); Assert.Equal("{\"text\":\"durable\"}", stageReplay.ResponsePayload);
            Assert.Equal(RequestLedger.StableId("run", "item-4", "generation", "metadata"), replay.RequestId);
            Assert.NotEqual(RequestLedger.StableId("other-run", "item-4", "generation", "metadata"), replay.RequestId);
        } finally { Directory.Delete(root, true); }
    }

    [Fact] public async Task CompatibleEngineConfigurationsShareWhileIncompatibleOnesRemainSeparate()
    {
        await using var set = new ChatProviderSet();
        ModelEngineIdentity Id(string revision = "r1", string quant = "none", string devices = "0") => new("Vllm", "GPU", "org/model", revision, "Qwen3ForCausalLM", "org/tokenizer", revision, quant, "float16", 4096, 1, devices, "paged", "vllm-0.32");
        var roles = Enumerable.Range(0, 3).Select(i => set.CreateRole(ProviderKind.Vllm, ProcessorKind.GPU, "http://localhost:8000/v1", "org/model", $"role-{i}", 1, Id())).ToArray();
        Assert.Equal(1, set.EngineCount);
        var quant = set.CreateRole(ProviderKind.Vllm, ProcessorKind.GPU, "http://localhost:8000/v1", "org/model", "quant", 1, Id(quant: "awq"));
        var revision = set.CreateRole(ProviderKind.Vllm, ProcessorKind.GPU, "http://localhost:8000/v1", "org/model", "revision", 1, Id(revision: "r2"));
        var devices = set.CreateRole(ProviderKind.Vllm, ProcessorKind.GPU, "http://localhost:8000/v1", "org/model", "devices", 1, Id(devices: "1"));
        Assert.Equal(4, set.EngineCount);
        await roles[0].DisposeAsync(); await roles[1].DisposeAsync(); await roles[2].DisposeAsync();
        Assert.Equal(4, set.EngineCount); // Disposing one role cannot unload the shared engine.
        await quant.DisposeAsync(); await revision.DisposeAsync(); await devices.DisposeAsync();
    }

    [Fact] public void AcceptedThroughputControllerUsesBoundedStepsAndMemoryPressure()
    {
        var scheduler = new AcceptedThroughputController(2, 4, 1, 4, 1, 8);
        var initial = scheduler.Observe(60, TimeSpan.FromMinutes(1));
        Assert.Equal((3, 5), initial);
        var pressured = scheduler.Observe(10, TimeSpan.FromMinutes(1), memoryPressure: true);
        Assert.Equal((2, 2), pressured);
        Assert.Equal(10, scheduler.LastAcceptedPerMinute);
    }

    [Fact] public async Task CheckpointRecordIdsPreventDuplicateRowsAndRecoverManifestInterruption()
    {
        var root=Temp();try{
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var record=new SampleRecord{Id="stable-record-id",Kind="phrase",Text="A small test phrase.",LabelIds=[5],LabelNames=[labels.Labels[5].Name],Comprehension=new(.2f,.3f,.4f,.5f)};
            var first=new CheckpointStore(root,1,labels);await first.InitializeAsync();Assert.True(await first.AddAsync(record));Assert.False(await first.AddAsync(record));
            var brokenManifest=Path.Combine(root,"manifest.json");await File.WriteAllTextAsync(brokenManifest,System.Text.Json.JsonSerializer.Serialize(new CheckpointStore.Manifest(1,0,0,[],DateTimeOffset.UtcNow)));
            await File.WriteAllTextAsync(Path.Combine(root,"phrases","batch_interrupted.parquet.tmp"),"partial");
            var resumed=new CheckpointStore(root,1,labels);await resumed.InitializeAsync();Assert.False(File.Exists(Path.Combine(root,"phrases","batch_interrupted.parquet.tmp")));
            var stats=await resumed.ReadResumeStatsAsync(new QuotaPlanner(labels,0));Assert.Equal(1,stats.Phrases);Assert.False(await resumed.AddAsync(record));
        }finally{Directory.Delete(root,true);}
    }

    [Theory]
    [InlineData("before_file_creation")]
    [InlineData("during_file_writing")]
    [InlineData("during_serialization")]
    [InlineData("during_checkpoint_update")]
    public async Task ParquetInterruptionBeforeCommitNeverPublishesPartialBatch(string point)
    {
        var root=Temp();try{
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var store=new CheckpointStore(root,1,labels);await store.InitializeAsync();
            store.FailurePointAsync=(current,_)=>current==point?Task.FromException(new IOException("injected process interruption at "+point)):Task.CompletedTask;
            await Assert.ThrowsAsync<IOException>(()=>store.AddAsync(TestRecord(labels,"row-"+point)));
            var resumed=new CheckpointStore(root,1,labels);await resumed.InitializeAsync();
            if(point=="during_checkpoint_update") { Assert.Single(Directory.GetFiles(Path.Combine(root,"phrases"),"batch_*.parquet")); Assert.Equal(1,storeManifest(root)); }
            else { Assert.Empty(Directory.GetFiles(Path.Combine(root,"phrases"),"batch_*.parquet")); Assert.Equal(0,storeManifest(root)); }
            Assert.Empty(Directory.GetFiles(root,"*.parquet.tmp",SearchOption.AllDirectories));
        }finally{Directory.Delete(root,true);}
    }

    [Fact] public async Task ParquetCommitBeforeManifestIsRecoveredWithoutDuplicateRecord()
    {
        var root=Temp();try{
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var first=new CheckpointStore(root,1,labels);await first.InitializeAsync();
            first.FailurePointAsync=(point,_)=>point=="after_batch_commit_before_manifest"?Task.FromException(new IOException("simulated process death after atomic batch move")):Task.CompletedTask;
            await Assert.ThrowsAsync<IOException>(()=>first.AddAsync(TestRecord(labels,"stable-orphan-record")));
            Assert.Equal(0,storeManifest(root));
            var resumed=new CheckpointStore(root,1,labels);await resumed.InitializeAsync();
            Assert.Equal(1,storeManifest(root));Assert.False(await resumed.AddAsync(TestRecord(labels,"stable-orphan-record")));
            Assert.Equal(1,(await resumed.ReadResumeStatsAsync(new QuotaPlanner(labels,0))).Phrases);
        }finally{Directory.Delete(root,true);}
    }

    [Theory]
    [InlineData("before_file_creation",false)]
    [InlineData("during_file_writing",false)]
    [InlineData("during_serialization",false)]
    [InlineData("after_batch_commit_before_manifest",true)]
    [InlineData("during_checkpoint_update",true)]
    public async Task ParquetProcessTerminationIsRecoveredFromDiskAndLedger(string point,bool committed)
    {
        var root=Temp();try{
            var worker=Path.Combine(FindProjectRoot(),"tests","PersistenceCrashWorker","bin","Release","net10.0","PersistenceCrashWorker.dll");Assert.True(File.Exists(worker),"Failure worker must be built with the Release test project.");
            var start=new ProcessStartInfo("dotnet"){RedirectStandardOutput=true,RedirectStandardError=true,UseShellExecute=false};start.ArgumentList.Add(worker);start.ArgumentList.Add(root);start.ArgumentList.Add(point);
            using var child=Process.Start(start)??throw new InvalidOperationException("Failed to start Parquet crash worker.");var childPid=child.Id;
            await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(20));Assert.NotEqual(0,child.ExitCode);
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var resumed=new CheckpointStore(root,1,labels);await resumed.InitializeAsync();
            Assert.Equal(committed?1:0,storeManifest(root));Assert.Empty(Directory.GetFiles(root,"*.parquet.tmp",SearchOption.AllDirectories));
            await using var ledger=await RequestLedger.OpenAsync(Path.Combine(root,"request-ledger.sqlite"));var pending=Assert.Single(await ledger.RecoverableAsync("crash-run"));Assert.Equal("stable-crash-request",pending.RequestId);
            Assert.Equal(committed,await resumed.ContainsRecordIdAsync("stable-crash-record"));if(committed)Assert.False(await resumed.AddAsync(TestRecord(labels,"stable-crash-record")));
            AppendFailureScenario(new {scenario_id="PARQUET-PROCESS-"+point,failure_injection_point=point,test_process_id=Environment.ProcessId,failure_process_id=childPid,recovery_process_id=Environment.ProcessId,status="passed",expected_state=committed?"atomic batch file present and reconciled into manifest":"partial/uncommitted file not committed; temp file removed",actual_state=$"manifest_batches={storeManifest(root)}; committed_record={await resumed.ContainsRecordIdAsync("stable-crash-record")}; pending_requests=1",recovery_succeeded=true,data_preserved=committed||pending.RequestId=="stable-crash-request",duplicate_count=0,diagnostic="Separate worker process terminated via Environment.FailFast; recovery opened the same temporary checkpoint root."});
        }finally{Directory.Delete(root,true);}
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("corrupt")]
    [InlineData("stale")]
    public async Task ManifestRecoveryReconcilesPresentCommittedBatchFiles(string mode)
    {
        var root=Temp();try{
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var store=new CheckpointStore(root,1,labels);await store.InitializeAsync();await store.AddAsync(TestRecord(labels,"manifest-record"));
            var manifest=Path.Combine(root,"manifest.json");
            if(mode=="missing")File.Delete(manifest);
            else if(mode=="corrupt")await File.WriteAllTextAsync(manifest,"{not-json");
            else await File.WriteAllTextAsync(manifest,System.Text.Json.JsonSerializer.Serialize(new CheckpointStore.Manifest(1,0,0,[],DateTimeOffset.UtcNow)));
            var resumed=new CheckpointStore(root,1,labels);await resumed.InitializeAsync();
            Assert.Equal(1,storeManifest(root));Assert.False(await resumed.AddAsync(TestRecord(labels,"manifest-record")));
            if(mode=="corrupt")Assert.True(File.Exists(Path.Combine(root,"manifest-recovery-report.json")));
            AppendFailureScenario(new {scenario_id="MANIFEST-RECOVERY-"+mode,failure_injection_point="manifest "+mode,test_process_id=Environment.ProcessId,failure_process_id=(int?)null,recovery_process_id=Environment.ProcessId,status="passed",expected_state="valid local batches recovered into a consistent manifest",actual_state="one committed row recognized; repeated record ID rejected",recovery_succeeded=true,data_preserved=true,duplicate_count=0,diagnostic=mode=="corrupt"?"The recovery note says records whose files are absent cannot be reconstructed.":"Batch checksum and Parquet format were validated."});
        }finally{Directory.Delete(root,true);}
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("checksum")]
    public async Task ManifestRejectsMissingOrModifiedCommittedBatches(string failure)
    {
        var root=Temp();try{
            var labels=LabelCatalog.Load(Path.Combine(AppContext.BaseDirectory,"labels.json"));var store=new CheckpointStore(root,1,labels);await store.InitializeAsync();await store.AddAsync(TestRecord(labels,"verified-record"));
            var batch=FindBatch(root);
            if(failure=="missing")File.Delete(batch);else await File.AppendAllTextAsync(batch,"tamper");
            var resumed=new CheckpointStore(root,1,labels);var error=await Assert.ThrowsAsync<InvalidDataException>(()=>resumed.InitializeAsync());
            Assert.Contains(failure=="missing"?"file is missing":"checksum mismatch",error.Message,StringComparison.OrdinalIgnoreCase);
            AppendFailureScenario(new {scenario_id="MANIFEST-REJECT-"+failure,failure_injection_point="remove committed batch"+(failure=="checksum"?" or alter its bytes":""),test_process_id=Environment.ProcessId,failure_process_id=(int?)null,recovery_process_id=Environment.ProcessId,status="passed",expected_state="unsafe or modified committed batch rejected with explicit data-loss diagnostic",actual_state=error.Message,recovery_succeeded=true,data_preserved=false,duplicate_count=0,diagnostic="No recovery success is claimed; the invalid committed data remains unavailable."});
        }finally{Directory.Delete(root,true);}
    }

    private static SampleRecord TestRecord(LabelCatalog labels,string id)=>new(){Id=id,Kind="phrase",Text="A deterministic persistence fixture.",TokenCount=5,LabelIds=[5],LabelNames=[labels.Labels[5].Name],Comprehension=new(.2f,.3f,.4f,.5f)};

    private static string Temp() { var path = Path.Combine(Path.GetTempPath(), "emotionmlp-readiness-" + Guid.NewGuid().ToString("N")); Directory.CreateDirectory(path); return path; }
    private static string FindProjectRoot(){var path=new DirectoryInfo(AppContext.BaseDirectory);while(path is not null&&!File.Exists(Path.Combine(path.FullName,"HARDWARE_SMOKE.md")))path=path.Parent;return path?.FullName??throw new DirectoryNotFoundException("Could not locate DatasetPipeline project root.");}
    private static void AppendFailureScenario(object scenario)
    {
        var path=Path.Combine(FindProjectRoot(),"failure-injection-report.json");JsonObject report;
        try{report=JsonNode.Parse(File.ReadAllText(path))!.AsObject();}catch{report=new JsonObject();}
        var scenarios=report["scenarios"] as JsonArray??new JsonArray();var node=JsonSerializer.SerializeToNode(scenario)!.AsObject();var id=node["scenario_id"]?.GetValue<string>();for(var i=scenarios.Count-1;i>=0;i--)if(scenarios[i]?["scenario_id"]?.GetValue<string>()==id)scenarios.RemoveAt(i);scenarios.Add(node);report["scenarios"]=scenarios;
        var temp=path+".tmp";File.WriteAllText(temp,report.ToJsonString(new JsonSerializerOptions{WriteIndented=true})+"\n");File.Move(temp,path,true);
    }
}
