using System.Diagnostics;
using System.Threading.Channels;

namespace EmotionMLPCorpus.Generation;

public sealed record SchedulerSnapshot(
    int GenerationConcurrency, int ClassificationConcurrency, int VerificationConcurrency,
    int SubmissionWindow, int QueueCapacity, long Observations, double AcceptedPerMinute,
    double DuplicateRate, double RejectionRate, string LastAdjustment);

/// <summary>Bounded, deterministic feedback controller. SubmissionWindow is the maximum
/// outstanding C# work allowed toward a shared vLLM engine; vLLM retains continuous batching.</summary>
public sealed class AdaptiveExecutionScheduler
{
    private readonly object _sync = new();
    private readonly int _minimum, _maximum, _capacity;
    private readonly TimeSpan _cooldown;
    private DateTimeOffset _lastAdjustment = DateTimeOffset.MinValue;
    private long _lastObservation = Stopwatch.GetTimestamp();
    private long _generated, _classified, _verified, _accepted, _duplicates, _semanticRejected, _structuralRejected, _retries;
    private int _generation, _classification, _verification, _window;
    private string _last = "initial";
    private long _observations;

    public AdaptiveExecutionScheduler(int generation, int classification, int verification, int capacity,
        int minimum = 1, int maximum = 16, int observationRecords = 16, TimeSpan? cooldown = null)
    {
        if (minimum < 1 || maximum < minimum || capacity < 1 || observationRecords < 1) throw new ArgumentOutOfRangeException(nameof(minimum));
        _minimum = minimum; _maximum = maximum; _capacity = capacity; ObservationRecords = observationRecords;
        _cooldown = cooldown ?? TimeSpan.FromSeconds(10);
        _generation = Clamp(generation); _classification = Clamp(classification); _verification = Clamp(verification);
        _window = Math.Min(capacity, Math.Max(_generation, _classification));
    }

    public int ObservationRecords { get; }
    public Channel<T> CreateBoundedQueue<T>(int capacity) => Channel.CreateBounded<T>(new BoundedChannelOptions(Math.Clamp(capacity, 1, _capacity))
    { FullMode = BoundedChannelFullMode.Wait, SingleReader = false, SingleWriter = false, AllowSynchronousContinuations = false });

    public SchedulerSnapshot Snapshot
    {
        get { lock (_sync) { var mins = Math.Max(.001, Stopwatch.GetElapsedTime(_lastObservation).TotalMinutes); return new(_generation, _classification, _verification, _window, _capacity, _observations, _accepted / mins, Rate(_duplicates, _accepted), Rate(_semanticRejected + _structuralRejected, _accepted), _last); } }
    }

    public void Observe(long generated = 0, long classified = 0, long verified = 0, long accepted = 0,
        long duplicates = 0, long semanticRejected = 0, long structuralRejected = 0, long retries = 0,
        int generationQueue = 0, int classificationQueue = 0, int verificationQueue = 0, bool workerFailed = false)
    {
        lock (_sync)
        {
            _generated += generated; _classified += classified; _verified += verified; _accepted += accepted;
            _duplicates += duplicates; _semanticRejected += semanticRejected; _structuralRejected += structuralRejected; _retries += retries;
            if (_generated + _classified + _verified + _accepted + _duplicates + _semanticRejected + _structuralRejected + _retries < ObservationRecords) return;
            _observations++;
            var now = DateTimeOffset.UtcNow;
            var available = Math.Min(_capacity, Math.Max(_generation, Math.Max(_classification, _verification)));
            var before = (_generation, _classification, _verification, _window);
            if (workerFailed)
            {
                _generation = Math.Max(_minimum, _generation - 1); _classification = Math.Max(_minimum, _classification - 1);
                _verification = Math.Max(_minimum, _verification - 1); _window = Math.Max(1, _window - 1); _last = "worker-failure-decrease";
            }
            else if (now - _lastAdjustment >= _cooldown)
            {
                // Raise capacity where work is queuing; lower upstream pressure when downstream stalls.
                if (verificationQueue > 0) { _verification = Math.Min(_maximum, _verification + 1); _window = Math.Min(_capacity, _window + 1); _last = "verification-bottleneck"; }
                else if (classificationQueue > 0) { _classification = Math.Min(_maximum, _classification + 1); _window = Math.Min(_capacity, _window + 1); _generation = Math.Max(_minimum, _generation - 1); _last = "classification-bottleneck"; }
                else if (generationQueue > 0) { _generation = Math.Min(_maximum, _generation + 1); _window = Math.Min(_capacity, _window + 1); _last = "generation-bottleneck"; }
                else if (_duplicates + _semanticRejected + _structuralRejected > _accepted && _window > 1) { _window--; _last = "low-acceptance-backpressure"; }
                else if (_accepted > 0) { _window = Math.Min(_capacity, _window + 1); _last = "accepted-throughput-probe"; }
            }
            if (before != (_generation, _classification, _verification, _window)) _lastAdjustment = now;
            _generated = _classified = _verified = _accepted = _duplicates = _semanticRejected = _structuralRejected = _retries = 0;
            _lastObservation = Stopwatch.GetTimestamp();
        }
    }

    private int Clamp(int value) => Math.Clamp(value, _minimum, _maximum);
    private static double Rate(long rejects, long accepted) => rejects + accepted == 0 ? 0 : (double)rejects / (rejects + accepted);
}
