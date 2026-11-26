using System.Text.Json;
using System.Threading.Channels;
using System.Collections.Concurrent;
using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Generation;
using EmotionMLPCorpus.Inference;
using EmotionMLPCorpus.Persistence;
using EmotionMLPCorpus.Validation;

namespace EmotionMLPCorpus.Generation;

public sealed class GenerationEngine(LabelCatalog labels, ConsumerTokenizer tokenizer, ScenarioComposer scenarios, ComprehensionSampler comprehension, QuotaPlanner quotas, IChatProvider generator, IChatProvider classifier, IChatProvider verifier, SampleValidator validator, PersistentDeduplicator dedupe, CheckpointStore store, ulong seed, CheckpointStore.ResumeStats? resume = null, int generationConcurrency = 1, int queueCapacity = 4, RequestLedger? ledger = null, string runId = "default", int classificationQueueCapacity = 0, int verificationQueueCapacity = 0, int persistenceQueueCapacity = 0, int shutdownDrainSeconds = 30)
{
    private readonly Random _random = new(unchecked((int)seed));
    private readonly object _planSync = new();
    private readonly SemaphoreSlim _persistGate = new(1, 1);
    private readonly ConcurrentQueue<SampleRecord> _representatives = new();
    private readonly ConcurrentQueue<string> _validatedRequests = [];
    private Channel<ClassificationWork>? _classificationQueue;
    private Channel<VerificationWork>? _verificationQueue;
    private Channel<PersistenceWork>? _persistenceQueue;
    private long _classificationActive, _verificationActive, _classificationCompleted, _verificationCompleted, _stageFailures;
    private long _persistenceActive, _persistenceCompleted;
    private readonly long _startedAt = System.Diagnostics.Stopwatch.GetTimestamp();
    private int ClassificationCapacity => classificationQueueCapacity <= 0 ? queueCapacity : classificationQueueCapacity;
    private int VerificationCapacity => verificationQueueCapacity <= 0 ? queueCapacity : verificationQueueCapacity;
    private int PersistenceCapacity => persistenceQueueCapacity <= 0 ? queueCapacity : persistenceQueueCapacity;
    private readonly AdaptiveExecutionScheduler _scheduler = new(generationConcurrency, classifier is Inference.IAdaptiveConcurrencyProvider c ? c.ConcurrencyLimit : 1, verifier is Inference.IAdaptiveConcurrencyProvider v ? v.ConcurrencyLimit : 1, Math.Max(queueCapacity,Math.Max(Math.Max(classificationQueueCapacity,verificationQueueCapacity),persistenceQueueCapacity)), 1, 16, 16);
    private long _phraseCount = resume?.Phrases ?? 0;
    private long _conversationCount = resume?.Conversations ?? 0;
    private long _phraseMulti = resume?.PhraseMulti ?? 0;
    private long _phraseSingle = resume?.PhraseSingle ?? 0;
    private long _conversationMulti = resume?.ConversationMulti ?? 0;
    private long _conversationSingle = resume?.ConversationSingle ?? 0;
    private long _rejected, _duplicates, _accepted, _generated, _nextItem, _targetPhrases, _targetConversations;
    public IReadOnlyList<SampleRecord> RepresentativeSamples => _representatives.ToArray();

    public object Metrics()
    { lock (_planSync) { var minutes = Math.Max(.001, System.Diagnostics.Stopwatch.GetElapsedTime(_startedAt).TotalMinutes); return new { accepted = _accepted, generated = _generated, rejected = _rejected, duplicates = _duplicates, generatedRecordsPerMinute = _generated / minutes, acceptedValidatedNonduplicateRecordsPerMinute = _accepted / minutes, duplicateRejectionRate = (_duplicates + _accepted) == 0 ? 0 : (double)_duplicates / (_duplicates + _accepted), phraseCount = _phraseCount, conversationCount = _conversationCount, phraseMulti = _phraseMulti, phraseSingle = _phraseSingle, conversationMulti = _conversationMulti, conversationSingle = _conversationSingle, adaptiveScheduler = _scheduler.Snapshot, stages = new { classificationQueueDepth = _classificationQueue?.Reader.CanCount == true ? _classificationQueue.Reader.Count : 0, verificationQueueDepth = _verificationQueue?.Reader.CanCount == true ? _verificationQueue.Reader.Count : 0, persistenceQueueDepth = _persistenceQueue?.Reader.CanCount == true ? _persistenceQueue.Reader.Count : 0, classificationActiveWorkers = Interlocked.Read(ref _classificationActive), verificationActiveWorkers = Interlocked.Read(ref _verificationActive), persistenceActiveWorkers = Interlocked.Read(ref _persistenceActive), classificationCompleted = Interlocked.Read(ref _classificationCompleted), verificationCompleted = Interlocked.Read(ref _verificationCompleted), persistenceCompleted = Interlocked.Read(ref _persistenceCompleted), failures = Interlocked.Read(ref _stageFailures), classificationCapacity = _classificationQueue is null ? 0 : ClassificationCapacity, verificationCapacity = _verificationQueue is null ? 0 : VerificationCapacity, persistenceCapacity = _persistenceQueue is null ? 0 : PersistenceCapacity }, generator = generator.Metrics, classifier = classifier.Metrics, verifier = verifier.Metrics, quotas = quotas.Snapshot() }; } }
    public object ComplianceReport(long targetPhrases, long targetConversations) { lock (_planSync) return new { targets = new { phrases = targetPhrases, conversations = targetConversations }, actual = new { phrases = _phraseCount, conversations = _conversationCount }, quotas = quotas.Snapshot(), labelQuotasMet = quotas.QuotasMet, phraseMultitargetRatio = _phraseCount == 0 ? 0 : (double)_phraseMulti / _phraseCount, conversationMultitargetRatio = _conversationCount == 0 ? 0 : (double)_conversationMulti / _conversationCount, requiredMultitargetRatio = .65, multitargetTolerance = .005, exactCountsMet = _phraseCount == targetPhrases && _conversationCount == targetConversations }; }
    private sealed record WorkItem(bool Conversation, int[] Targets, string Domain, Comprehension Profile, Scenario Scenario, string Prompt, string RequestId, long ItemNumber, string? CompletedResponse = null);
    private sealed record ClassificationWork(string Prompt, string ParentRequestId, string RecordId, TaskCompletionSource<int[]> Completion);
    private sealed record VerificationWork(string Prompt, int[] ExpectedLabels, string ParentRequestId, string RecordId, TaskCompletionSource<int[]> Completion);
    private sealed record PersistenceWork(SampleRecord Record, TaskCompletionSource<bool> Completion);
    public async Task RunAsync(long targetPhrases, long targetConversations, CancellationToken ct)
    {
        _targetPhrases = targetPhrases; _targetConversations = targetConversations;
        if (generationConcurrency < 1 || queueCapacity < 1) throw new ArgumentOutOfRangeException(nameof(generationConcurrency));
        if (shutdownDrainSeconds < 1) throw new ArgumentOutOfRangeException(nameof(shutdownDrainSeconds));
        using var pipelineStop = new CancellationTokenSource();
        using var workerStop = new CancellationTokenSource();
        using var shutdownTimerStop = new CancellationTokenSource();
        using var producerStop = CancellationTokenSource.CreateLinkedTokenSource(ct, pipelineStop.Token);
        using var workerTokenSource = CancellationTokenSource.CreateLinkedTokenSource(workerStop.Token, pipelineStop.Token);
        var producerCt = producerStop.Token; var runCt = workerTokenSource.Token;
        using var shutdownRegistration = ct.Register(() => _ = CancelWorkersAfterDeadlineAsync(shutdownTimerStop.Token, workerStop, shutdownDrainSeconds));
        var channel = Channel.CreateBounded<WorkItem>(new BoundedChannelOptions(queueCapacity) { FullMode = BoundedChannelFullMode.Wait, SingleWriter = false });
        if(ClassificationCapacity<1||VerificationCapacity<1)throw new ArgumentOutOfRangeException(nameof(classificationQueueCapacity));
        _classificationQueue = _scheduler.CreateBoundedQueue<ClassificationWork>(ClassificationCapacity);
        _verificationQueue = _scheduler.CreateBoundedQueue<VerificationWork>(VerificationCapacity);
        if(PersistenceCapacity<1)throw new ArgumentOutOfRangeException(nameof(persistenceQueueCapacity));
        _persistenceQueue = _scheduler.CreateBoundedQueue<PersistenceWork>(PersistenceCapacity);
        // Spare async workers let the adaptive role gates raise live concurrency without rebuilding
        // the pipeline; the provider gate remains the actual inference concurrency limit.
        var classifierWorkers = Enumerable.Range(0, 16).Select(_ => ClassificationWorkerAsync(_classificationQueue.Reader, _verificationQueue.Writer, runCt)).ToArray();
        var verifierWorkers = Enumerable.Range(0, 16).Select(_ => VerificationWorkerAsync(_verificationQueue.Reader, runCt)).ToArray();
        var persistenceWorkers = new[] { PersistenceWorkerAsync(_persistenceQueue.Reader,runCt) };
        long outstanding = 0; var producerCompleted = false; var completionSync = new object();
        void CompleteIfDrained() { lock (completionSync) if (producerCompleted && Interlocked.Read(ref outstanding) == 0) channel.Writer.TryComplete(); }
        long consecutiveFailures = 0;
        if (ledger is not null)
        {
            foreach (var saved in await ledger.RecoverableAsync(runId, runCt))
            {
                try { var recovered = JsonSerializer.Deserialize<WorkItem>(saved.PayloadJson) ?? throw new InvalidDataException("Ledger request payload is invalid."); Interlocked.Increment(ref outstanding); await channel.Writer.WriteAsync(recovered with { CompletedResponse = saved.ResponsePayload }, runCt); }
                catch (JsonException ex) { await ledger.TransitionAsync(saved.RequestId, RequestState.Failed, error: $"Cannot recover request payload: {ex.Message}", ct: runCt); throw; }
            }
        }
        async Task ProduceAsync()
        {
            try
            {
                while (true)
                {
                    producerCt.ThrowIfCancellationRequested(); bool conversation; int[] targets; string domain; Comprehension profile; Scenario scenario; string prompt;
                    lock (_planSync)
                    {
                        if (_phraseCount >= targetPhrases && _conversationCount >= targetConversations) break;
                        conversation = (_conversationCount < targetConversations) && (_phraseCount >= targetPhrases || _conversationCount * 1d / Math.Max(1, targetConversations) < _phraseCount * 1d / Math.Max(1, targetPhrases));
                        var multi = conversation ? ChooseMulti(_conversationMulti, _conversationSingle) : ChooseMulti(_phraseMulti, _phraseSingle);
                        targets = quotas.ChooseTargetLabels(multi ? 2 : 1, multi); domain = ChooseDomain(); profile = comprehension.Next(); scenario = _accepted % 20 == 19 ? scenarios.NextCollision(domain, targets[0]) : scenarios.Next(domain, targets[0]);
                        prompt = scenarios.ToPrompt(scenario, targets, labels, profile, conversation) + (conversation ? " Return {\"turns\":[{\"speaker\":\"A\",\"text\":\"...\"},{\"speaker\":\"B\",\"text\":\"...\"}]}." : " Return {\"text\":\"...\"}.");
                    }
                    var number = ledger is null ? Interlocked.Increment(ref _nextItem) : await ledger.AllocateItemAsync(runId, producerCt);
                    var requestId = RequestLedger.StableId(runId, number.ToString(System.Globalization.CultureInfo.InvariantCulture), "generation", $"generation-v2|{generator.ModelName}|{conversation}|{string.Join(',', targets)}|{prompt}");
                    var item = new WorkItem(conversation, targets, domain, profile, scenario, prompt, requestId, number);
                    if (ledger is not null) { var now = DateTimeOffset.UtcNow; await ledger.CreateAsync(new(runId, requestId, requestId, "generation", conversation ? "conversation" : "phrase", TextIdentity.Hash(prompt), generator.ModelName, RequestState.Pending, 0, null, now, now, null, "not_validated", "not_persisted", null, JsonSerializer.Serialize(item)), producerCt); }
                    Interlocked.Increment(ref outstanding);
                    try { await channel.Writer.WriteAsync(item, producerCt); }
                    catch { Interlocked.Decrement(ref outstanding); throw; }
                }
                lock (completionSync) producerCompleted = true;
                CompleteIfDrained();
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested && !pipelineStop.IsCancellationRequested)
            { lock (completionSync) producerCompleted = true; CompleteIfDrained(); }
            catch (Exception ex) { channel.Writer.TryComplete(ex); throw; }
        }
        async Task ConsumeAsync()
        {
            await foreach (var item in channel.Reader.ReadAllAsync(runCt))
            {
                var completedResponse = item.CompletedResponse;
                var duplicatesBefore = Interlocked.Read(ref _duplicates);
                var requeued = false;
                try
                {
                    var raw = completedResponse;
                    if (raw is null)
                    {
                        if (ledger is not null) await ledger.TransitionAsync(item.RequestId, RequestState.Submitted, worker: Environment.MachineName, ct: runCt);
                        if (ledger is not null) await ledger.TransitionAsync(item.RequestId, RequestState.Executing, ct: runCt);
                        using var requestContext = generator is IInferenceRequestContext generationContext ? generationContext.PushRequestContext(item.RequestId, "generation") : null;
                        raw = await generator.CompleteAsync(item.Prompt, runCt);
                        completedResponse = raw;
                        Interlocked.Increment(ref _generated);
                        if (ledger is not null) await ledger.SaveResponsePayloadAsync(item.RequestId, raw, TextIdentity.Hash(raw), runCt);
                    }
                    var committed = item.Conversation ? await AcceptConversationAsync(raw, item.Targets, item.Profile, item.Domain, item.Scenario, item.RequestId, runCt) : await AcceptPhraseAsync(raw, item.Targets, item.Profile, item.Domain, item.Scenario, item.RequestId, runCt);
                    if (ledger is not null) { await ledger.TransitionAsync(item.RequestId, committed ? RequestState.Validated : RequestState.Rejected, validation: committed ? "validated" : "rejected_or_duplicate", persistence: committed ? "local_checkpoint_pending" : "not_persisted", ct: runCt); if (committed) _validatedRequests.Enqueue(item.RequestId); }
                    _scheduler.Observe(generated: item.CompletedResponse is null ? 1 : 0, classified: 1,
                        accepted: committed ? 1 : 0, duplicates: Interlocked.Read(ref _duplicates) - duplicatesBefore,
                        generationQueue: channel.Reader.CanCount ? channel.Reader.Count : 0,
                        classificationQueue: classifier is IAdaptiveConcurrencyProvider classifierTelemetry ? classifierTelemetry.QueueDepth : 0,
                        verificationQueue: verifier is IAdaptiveConcurrencyProvider verifierTelemetry ? verifierTelemetry.QueueDepth : 0);
                    ApplyAdaptiveLimits();
                    Interlocked.Exchange(ref consecutiveFailures, 0);
                }
                catch (OperationCanceledException) { throw; }
                catch (CheckpointStore.CheckpointBackupException) { pipelineStop.Cancel(); throw; }
                catch (Exception ex) { Interlocked.Increment(ref _rejected); var n = Interlocked.Increment(ref consecutiveFailures); _scheduler.Observe(structuralRejected: 1, duplicates: Interlocked.Read(ref _duplicates) - duplicatesBefore, retries: IsRecoverable(ex) ? 1 : 0, generationQueue: channel.Reader.CanCount ? channel.Reader.Count : 0, classificationQueue: classifier is IAdaptiveConcurrencyProvider classifierTelemetry ? classifierTelemetry.QueueDepth : 0, verificationQueue: verifier is IAdaptiveConcurrencyProvider verifierTelemetry ? verifierTelemetry.QueueDepth : 0, workerFailed: ex is BackendInferenceException); ApplyAdaptiveLimits(); var failure = ClassifyFailure(ex); Console.Error.WriteLine($"Rejected generation: {failure}: {ex.Message}"); var retryAllowed = IsRecoverable(ex); if (ledger is not null) { var prior = (await ledger.RecoverableAsync(runId, runCt)).FirstOrDefault(x => x.RequestId == item.RequestId); retryAllowed = retryAllowed && (prior is null || prior.RetryCount < 5); if (retryAllowed) await ledger.TransitionAsync(item.RequestId, completedResponse is null ? RequestState.Pending : RequestState.Completed, error: failure, retry: true, ct: runCt); else await ledger.TransitionAsync(item.RequestId, RequestState.Failed, error: $"Nonrecoverable failure or retry limit exceeded: {failure}", ct: runCt); } if (n >= 200) { pipelineStop.Cancel(); throw new InvalidOperationException("200 consecutive generation/validation failures; checkpoints are preserved.", ex); } if (retryAllowed) { await channel.Writer.WriteAsync(item with { CompletedResponse = completedResponse }, runCt); requeued = true; await Task.Delay(TimeSpan.FromMilliseconds(Math.Min(30000, 350 * Math.Pow(2, Math.Min(n - 1, 6)))), runCt); } }
                if (!requeued) { Interlocked.Decrement(ref outstanding); CompleteIfDrained(); }
                if (Interlocked.Read(ref _accepted) > 0 && Interlocked.Read(ref _accepted) % 100 == 0) Console.WriteLine(JsonSerializer.Serialize(new { progress = Metrics(), hardware = "metrics are host snapshots; sampled separately" }));
            }
        }
        // Workers form a bounded execution pool. Provider role gates supply the live per-role
        // limits; keeping spare workers lets the feedback controller raise those limits.
        var workerPoolSize = generationConcurrency >= 4 ? 16 : generationConcurrency * 4;
        var producer = ProduceAsync(); var consumers = Enumerable.Range(0, workerPoolSize).Select(_ => ConsumeAsync()).ToArray(); await Task.WhenAll(consumers.Prepend(producer));
        _classificationQueue.Writer.TryComplete(); await Task.WhenAll(classifierWorkers); _verificationQueue.Writer.TryComplete(); await Task.WhenAll(verifierWorkers);
        _persistenceQueue.Writer.TryComplete(); await Task.WhenAll(persistenceWorkers);
        await store.FlushAsync(CancellationToken.None);
        if (ledger is not null) foreach (var id in _validatedRequests.Distinct(StringComparer.Ordinal)) await ledger.TransitionAsync(id, RequestState.Persisted, persistence: "local_checkpoint_flushed_and_manifest_reconciled", ct: CancellationToken.None);
        shutdownTimerStop.Cancel();
        if (ct.IsCancellationRequested) throw new OperationCanceledException("Generation stopped after draining queued work within the configured shutdown deadline; remaining requests are durable for resume.", ct);
    }

    private static async Task CancelWorkersAfterDeadlineAsync(CancellationToken stop, CancellationTokenSource workers, int seconds)
    {
        try { await Task.Delay(TimeSpan.FromSeconds(seconds), stop); workers.Cancel(); }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
    }
    private void ApplyAdaptiveLimits()
    {
        var limits = _scheduler.Snapshot;
        if (generator is Inference.IAdaptiveConcurrencyProvider g) g.SetConcurrencyLimit(limits.GenerationConcurrency);
        if (generator is Inference.IAdaptiveConcurrencyProvider gEngine) gEngine.SetSubmissionLimit(limits.SubmissionWindow);
        if (classifier is Inference.IAdaptiveConcurrencyProvider c) { c.SetConcurrencyLimit(limits.ClassificationConcurrency); c.SetSubmissionLimit(limits.SubmissionWindow); }
        if (verifier is Inference.IAdaptiveConcurrencyProvider v) { v.SetConcurrencyLimit(limits.VerificationConcurrency); v.SetSubmissionLimit(limits.SubmissionWindow); }
    }
    private bool ChooseMulti(long multi, long single)
    {
        var nextTotal = multi + single + 1; var desired = (long)Math.Floor(nextTotal * .65); return multi < desired;
    }
    private string ChooseDomain() => new[] { "cyberpunk", "rpg", "internet", "advanced English", "everyday English" }[_random.Next(5)];
    private async Task<bool> AcceptPhraseAsync(string raw, int[] targets, Comprehension c, string domain, Scenario scenario, string requestId, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(ExtractJson(raw)); var text = doc.RootElement.GetProperty("text").GetString() ?? ""; if (TextIdentity.CharacterCount(text) > 69) throw new InvalidDataException("Phrase >69 Unicode scalar values.");
        var recordId = StableId(requestId + ":phrase"); var ids = await ClassifyAsync(text, "", c, ct, requestId, recordId); CheckClassification(ids, targets);
        var record = Make(recordId, "phrase", text, null, [], null, tokenizer.Count("classification: " + text), false, ids, c, scenario, domain, requestId);
        return await PersistIfValid(record, ct);
    }
    private async Task<bool> AcceptConversationAsync(string raw, int[] targets, Comprehension c, string domain, Scenario scenario, string requestId, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(ExtractJson(raw)); var turns = doc.RootElement.GetProperty("turns").EnumerateArray().Select(x => new Turn(x.GetProperty("speaker").GetString() ?? "", x.GetProperty("text").GetString() ?? "")).ToArray();
        if (turns.Length < 2 || turns.Any((t) => TextIdentity.CharacterCount(t.Text) > 69) || turns.Zip(turns.Skip(1)).Any(p => p.First.Speaker == p.Second.Speaker) || turns.Any(t => t.Speaker is not ("A" or "B"))) throw new InvalidDataException("Malformed turns or strict A/B alternation violation.");
        // Each retained prefix is a valid sample at an intermediate point. Keep only prefixes
        // with at least one prior turn; never expose future turns to classification.
        var conversationId = StableId(requestId + ":conversation"); int remaining; int[] chosen; lock (_planSync) { remaining = (int)Math.Max(0, _targetConversations - _conversationCount); chosen = Enumerable.Range(1, turns.Length - 1).Where(_ => _random.NextDouble() < .5).Append(turns.Length - 1).Distinct().Order().Take(remaining).ToArray(); }
        if (remaining == 0) return false; var accepted = 0;
        foreach (var end in chosen)
        {
            var prefix = turns.Take(end + 1).ToArray(); while (prefix.Length >= 2 && tokenizer.Count("classification: " + Serialize(prefix)) > 99) prefix = prefix[2..];
            if (prefix.Length < 2) continue; var target = prefix[^1]; var context = Serialize(prefix[..^1]); var recordId = StableId(requestId + ":turn:" + end); var ids = await ClassifyAsync(target.Text, context, c, ct, requestId, recordId); CheckClassification(ids, targets);
            var id = Make(recordId, "conversation", target.Text, conversationId, prefix, target.Speaker, tokenizer.Count("classification: " + Serialize(prefix)), end < turns.Length - 1, ids, c, scenario, domain, requestId);
            if (await PersistIfValid(id, ct)) accepted++;
        }
        return accepted > 0;
    }
    private async Task<int[]> ClassifyAsync(string text, string history, Comprehension c, CancellationToken ct, string parentRequestId, string recordId)
    {
        var prompt = $"Classify ONLY the target message. Use previous turns solely as context; do not label prior speakers. Values are comprehension levels, in order RPG, cyberpunk, internet, advanced English: {c.Rpg:F2}, {c.Cyberpunk:F2}, {c.Internet:F2}, {c.AdvancedEnglish:F2}. Labels: {string.Join(", ", labels.Labels.Select(x => $"{x.Id}:{x.Name}"))}. Return JSON {{\"label_ids\":[integer IDs],\"confidence\":0..1,\"rationale\":\"brief evidence\"}}. Never force unrelated co-labels.\nContext:\n{history}\nTarget: {text}";
        var queue=_classificationQueue ?? throw new InvalidOperationException("Classification stage is not running."); var completion=new TaskCompletionSource<int[]>(TaskCreationOptions.RunContinuationsAsynchronously);
        await queue.Writer.WriteAsync(new(prompt,parentRequestId,recordId,completion),ct); return await completion.Task.WaitAsync(ct);
    }

    private async Task ClassificationWorkerAsync(ChannelReader<ClassificationWork> reader, ChannelWriter<VerificationWork> verifyWriter, CancellationToken ct)
    {
        await foreach(var work in reader.ReadAllAsync(ct))
        {
            Interlocked.Increment(ref _classificationActive);
            try
            {
                var result=await InvokeStageAsync(classifier,work.Prompt,"classification","classifier",work.ParentRequestId,work.RecordId,ct);
                using var d=JsonDocument.Parse(ExtractJson(result));var confidence=d.RootElement.GetProperty("confidence").GetDouble();var ids=d.RootElement.GetProperty("label_ids").EnumerateArray().Select(x=>x.GetInt32()).Distinct().Order().ToArray();
                if(confidence<.72||ids.Length==0||ids.Any(i=>i<0||i>=65))throw new InvalidDataException($"Low classifier confidence or invalid labels ({confidence:F2}).");
                if(ids.Length>1&&confidence<.84)
                {
                    var done=new TaskCompletionSource<int[]>(TaskCreationOptions.RunContinuationsAsynchronously);
                    await verifyWriter.WriteAsync(new(work.Prompt+"\nSecond independent review: return JSON with label_ids and confidence only.",ids,work.ParentRequestId,work.RecordId,done),ct);
                    var second=await done.Task.WaitAsync(ct);if(!ids.SequenceEqual(second))throw new InvalidDataException("Independent classification disagreement.");
                }
                work.Completion.TrySetResult(ids);Interlocked.Increment(ref _classificationCompleted);
            }
            catch(Exception ex){Interlocked.Increment(ref _stageFailures);work.Completion.TrySetException(ex);}
            finally{Interlocked.Decrement(ref _classificationActive);}
        }
    }

    private async Task VerificationWorkerAsync(ChannelReader<VerificationWork> reader,CancellationToken ct)
    {
        await foreach(var work in reader.ReadAllAsync(ct))
        {
            Interlocked.Increment(ref _verificationActive);
            try
            {
                var result=await InvokeStageAsync(verifier,work.Prompt,"verification","verifier",work.ParentRequestId,work.RecordId,ct);using var d=JsonDocument.Parse(ExtractJson(result));
                var ids=d.RootElement.GetProperty("label_ids").EnumerateArray().Select(x=>x.GetInt32()).Distinct().Order().ToArray();work.Completion.TrySetResult(ids);Interlocked.Increment(ref _verificationCompleted);
            }
            catch(Exception ex){Interlocked.Increment(ref _stageFailures);work.Completion.TrySetException(ex);}
            finally{Interlocked.Decrement(ref _verificationActive);}
        }
    }
    private async Task<string> InvokeStageAsync(IChatProvider provider, string prompt, string stage, string requestType, string parentRequestId, string recordId, CancellationToken ct)
    {
        var id = RequestLedger.StableId(runId, parentRequestId + ":" + recordId, stage, $"{provider.ProviderName}|{provider.ModelName}|{TextIdentity.Hash(prompt)}");
        if (ledger is not null)
        {
            var now = DateTimeOffset.UtcNow;
            await ledger.CreateAsync(new(runId, id, recordId, stage, requestType, TextIdentity.Hash(prompt), $"{provider.ProviderName}:{provider.ModelName}", RequestState.Pending, 0, null, now, now, null, "not_validated", "not_applicable", null, JsonSerializer.Serialize(new { parentRequestId, prompt })), ct);
            var replay = await ledger.ReadStageReplayAsync(id, ct) ?? throw new InvalidOperationException($"Stage request {id} disappeared from the ledger.");
            if (replay.ResponsePayload is not null) return replay.ResponsePayload;
            if (replay.State != RequestState.Pending)
            {
                if (replay.RetryCount >= 5) throw new InvalidOperationException($"Stage request {id} exhausted its bounded replay attempts.");
                await ledger.TransitionAsync(id, RequestState.Pending, error: "replay_after_incomplete_stage", retry: true, ct: ct);
            }
            await ledger.TransitionAsync(id, RequestState.Submitted, worker: Environment.MachineName, ct: ct);
            await ledger.TransitionAsync(id, RequestState.Executing, ct: ct);
        }
        using var requestContext = provider is IInferenceRequestContext context ? context.PushRequestContext(id, stage) : null;
        var response = await provider.CompleteAsync(prompt, ct);
        if (ledger is not null) await ledger.SaveResponsePayloadAsync(id, response, TextIdentity.Hash(response), ct);
        return response;
    }
    private void CheckClassification(int[] actual, int[] requested)
    { if (!actual.Intersect(requested).Any()) throw new InvalidDataException("Classifier disagrees with all requested target semantics."); if ((actual.Length > 1) != (requested.Length > 1)) throw new InvalidDataException("Classifier target cardinality differs from the requested single/multitarget stratum."); }
    private async Task<bool> PersistIfValid(SampleRecord record, CancellationToken ct)
    {
        var queue=_persistenceQueue??throw new InvalidOperationException("Persistence stage is not running.");var completion=new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        await queue.Writer.WriteAsync(new(record,completion),ct);return await completion.Task.WaitAsync(ct);
    }
    private async Task PersistenceWorkerAsync(ChannelReader<PersistenceWork> reader,CancellationToken ct)
    {
        await foreach(var work in reader.ReadAllAsync(ct))
        {
            Interlocked.Increment(ref _persistenceActive);
            try{work.Completion.TrySetResult(await PersistRecordCoreAsync(work.Record,ct));Interlocked.Increment(ref _persistenceCompleted);}
            catch(Exception ex){Interlocked.Increment(ref _stageFailures);work.Completion.TrySetException(ex);}
            finally{Interlocked.Decrement(ref _persistenceActive);}
        }
    }
    private async Task<bool> PersistRecordCoreAsync(SampleRecord record, CancellationToken ct)
    {
        await _persistGate.WaitAsync(ct); try
        {
            if (record.Kind == "phrase" && _phraseCount >= _targetPhrases || record.Kind == "conversation" && _conversationCount >= _targetConversations) return false;
            validator.Validate(record); if (await store.ContainsRecordIdAsync(record.Id, ct)) return true; if (!await dedupe.TryAddAsync(record, ct)) { Interlocked.Increment(ref _duplicates); return false; }
            if (!await store.AddAsync(record, ct)) return true; lock (_planSync) { quotas.Record(record); Interlocked.Increment(ref _accepted); if (record.Kind == "phrase") { _phraseCount++; if (record.IsMultitarget) _phraseMulti++; else _phraseSingle++; } else { _conversationCount++; if (record.IsMultitarget) _conversationMulti++; else _conversationSingle++; } }
            if (_representatives.Count < 10) _representatives.Enqueue(record);
            return true;
        }
        finally { _persistGate.Release(); }
    }
    private static string ClassifyFailure(Exception ex) => ex switch
    {
        BackendInferenceException backend => backend.Error.Code,
        NotSupportedException => "model_incompatibility",
        ArgumentException => "invalid_configuration",
        JsonException or InvalidDataException => "malformed_model_response_or_quality_rejection",
        OperationCanceledException => "timeout_or_cancellation",
        _ => "unknown_backend_or_pipeline_error"
    };
    private static bool IsRecoverable(Exception ex) => ex switch
    {
        BackendInferenceException backend => backend.Error.Retryable && !backend.Error.Permanent,
        NotSupportedException or ArgumentException or InvalidOperationException or JsonException or InvalidDataException => false,
        HttpRequestException or TaskCanceledException => true,
        _ => false
    };
    private SampleRecord Make(string id, string kind, string text, string? cid, IReadOnlyList<Turn> turns, string? speaker, int tokenCount, bool continues, int[] ids, Comprehension c, Scenario s, string domain, string requestId) { ulong recordSeed; lock (_planSync) recordSeed = unchecked((ulong)_random.NextInt64()); return new() { Id = id, Kind = kind, Text = text, ConversationId = cid, Turns = turns, TargetSpeaker = speaker, TokenCount = tokenCount, SourceContinues = continues, LabelIds = ids, LabelNames = ids.Select(i => labels.Labels[i].Name).ToArray(), Comprehension = c, GeneratorModel = generator.ModelName, ClassifierModel = classifier.ModelName, Seed = recordSeed, Provenance = $"request_id={requestId};domain={domain};scenario={JsonSerializer.Serialize(s)}" }; }
    private static string StableId(string value) => TextIdentity.Hash(value)[..32];
    private static string Serialize(IEnumerable<Turn> turns) => string.Join("\n", turns.Select(t => $"{t.Speaker}: {t.Text}"));
    private static string ExtractJson(string text) { var start = text.IndexOf('{'); var end = text.LastIndexOf('}'); if (start < 0 || end < start) throw new InvalidDataException("Model returned no JSON object."); return text[start..(end + 1)]; }
}
