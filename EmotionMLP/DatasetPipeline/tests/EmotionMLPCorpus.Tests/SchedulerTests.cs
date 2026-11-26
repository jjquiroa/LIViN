using EmotionMLPCorpus.Generation;
using EmotionMLPCorpus.Inference;
using Xunit;

namespace EmotionMLPCorpus.Tests;

public sealed class SchedulerTests
{
    [Fact]
    public void FeedbackChangesTheLiveClassificationAndVerificationLimits()
    {
        var scheduler = new AdaptiveExecutionScheduler(2, 1, 1, 8, observationRecords: 1, cooldown: TimeSpan.Zero);
        scheduler.Observe(generated: 1, classificationQueue: 4);
        Assert.Equal("classification-bottleneck", scheduler.Snapshot.LastAdjustment);
        Assert.Equal(2, scheduler.Snapshot.ClassificationConcurrency);
        scheduler.Observe(classified: 1, verificationQueue: 4);
        Assert.Equal("verification-bottleneck", scheduler.Snapshot.LastAdjustment);
        Assert.Equal(2, scheduler.Snapshot.VerificationConcurrency);
    }

    [Fact]
    public async Task BoundedStageQueueAppliesBackpressureUntilAConsumerReads()
    {
        var scheduler = new AdaptiveExecutionScheduler(1, 1, 1, 2);
        var queue = scheduler.CreateBoundedQueue<int>(1);
        await queue.Writer.WriteAsync(1);
        using var timeout = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await queue.Writer.WriteAsync(2, timeout.Token));
        Assert.Equal(1, await queue.Reader.ReadAsync());
        await queue.Writer.WriteAsync(2);
        Assert.Equal(2, await queue.Reader.ReadAsync());
    }

    [Fact]
    public void QueueAndConcurrencyAdjustmentsNeverExceedConfiguredBounds()
    {
        var scheduler = new AdaptiveExecutionScheduler(2, 2, 2, 3, maximum: 4, observationRecords: 1, cooldown: TimeSpan.Zero);
        for (var i = 0; i < 20; i++) scheduler.Observe(accepted: 1, generationQueue: 1);
        Assert.InRange(scheduler.Snapshot.GenerationConcurrency, 1, 4);
        Assert.InRange(scheduler.Snapshot.SubmissionWindow, 1, 3);
        Assert.Equal(3, scheduler.Snapshot.QueueCapacity);
    }

    [Fact]
    public void StructuredBackendErrorRetainsIdentityAndDoesNotGuessUnknownCodes()
    {
        var error = BackendErrorProtocol.Parse("""{"error":{"code":"UNKNOWN_BACKEND_ERROR","backend":"TPU","worker_identity":"rank-group","model_identity":"model@rev","model_initialization_state":"initialized","request_id":"stable-1","batch_id":"batch-2","execution_stage":"inference","retryable":true,"permanent":false,"diagnostic":"unclassified","recommended_recovery":"bounded_same_id_retry"}}""", "fallback", "fallback-model", "generation");
        Assert.Equal(BackendErrorCode.UnknownBackendError, error.TypedCode);
        Assert.Equal("stable-1", error.RequestId);
        Assert.Equal("batch-2", error.BatchId);
        Assert.Equal("rank-group", error.WorkerIdentity);
        Assert.True(error.Retryable);
    }

    [Fact]
    public async Task AdaptiveRoleGateChangesActualConcurrentProviderWork()
    {
        var scheduler = new AdaptiveExecutionScheduler(1, 1, 1, 4, observationRecords: 1, cooldown: TimeSpan.Zero);
        var inner = new ConcurrentProvider();
        await using var role = new RoleChatProvider(inner, "classifier", 1, new AdaptiveConcurrencyGate(4));
        var first = role.CompleteAsync("one", CancellationToken.None);
        await inner.FirstEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
        var second = role.CompleteAsync("two", CancellationToken.None);
        var waitingDeadline=DateTimeOffset.UtcNow.AddSeconds(2);
        while(role.QueueDepth==0&&DateTimeOffset.UtcNow<waitingDeadline)await Task.Delay(5);
        Assert.True(role.QueueDepth>0,"The second request must be observed waiting before the adaptive limit changes.");
        Assert.Equal(1, inner.MaxObserved);
        scheduler.Observe(generated: 1, classificationQueue: 1);
        role.SetConcurrencyLimit(scheduler.Snapshot.ClassificationConcurrency);
        await Task.WhenAll(first, second);
        Assert.Equal(2, inner.MaxObserved);
    }

    private sealed class ConcurrentProvider : IChatProvider
    {
        private int _active, _max;
        public TaskCompletionSource FirstEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public int MaxObserved => _max;
        public string ProviderName => "mock";
        public string ModelName => "mock";
        public ChatMetrics Metrics => new(0, 0, 0, 0);
        public async Task<string> CompleteAsync(string prompt, CancellationToken ct)
        {
            var active = Interlocked.Increment(ref _active);
            int observed;
            while (active > (observed = _max) && Interlocked.CompareExchange(ref _max, active, observed) != observed) { }
            FirstEntered.TrySetResult();
            await Task.Delay(100, ct);
            Interlocked.Decrement(ref _active);
            return "ok";
        }
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
