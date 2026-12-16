using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.LLM;

/// <summary>A resizable async gate. Parallel.ForEachAsync supplies the hard ceiling; this gate adapts the active request count.</summary>
public sealed class AdaptiveConcurrencyGate
{
    private readonly object _sync = new();
    private readonly int _maximum;
    private int _target;
    private int _active;
    private TaskCompletionSource<bool> _changed = NewSignal();

    public AdaptiveConcurrencyGate(int maximum, int? initial = null)
    {
        _maximum = Math.Max(1, maximum);
        _target = Math.Clamp(initial ?? _maximum, 1, _maximum);
    }

    public int Maximum => _maximum;
    public int Target { get { lock (_sync) return _target; } }
    public int Active { get { lock (_sync) return _active; } }

    public async ValueTask<IDisposable> EnterAsync(CancellationToken cancellationToken)
    {
        while (true)
        {
            Task wait;
            lock (_sync)
            {
                if (_active < _target)
                {
                    _active++;
                    return new Releaser(this);
                }
                wait = _changed.Task;
            }
            await wait.WaitAsync(cancellationToken);
        }
    }

    public void SetTarget(int target)
    {
        TaskCompletionSource<bool> signal;
        lock (_sync)
        {
            int next = Math.Clamp(target, 1, _maximum);
            if (next == _target) return;
            _target = next;
            signal = _changed;
            _changed = NewSignal();
        }
        signal.TrySetResult(true);
    }

    private void Release()
    {
        TaskCompletionSource<bool> signal;
        lock (_sync)
        {
            _active = Math.Max(0, _active - 1);
            signal = _changed;
            _changed = NewSignal();
        }
        signal.TrySetResult(true);
    }

    private static TaskCompletionSource<bool> NewSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    private sealed class Releaser(AdaptiveConcurrencyGate owner) : IDisposable
    {
        private AdaptiveConcurrencyGate? _owner = owner;
        public void Dispose() => Interlocked.Exchange(ref _owner, null)?.Release();
    }
}

public sealed class AdaptiveConcurrencyService(RuntimeProfile profile, IOptions<PromptCurator.Configuration.VllmOptions> options)
{
    public AdaptiveConcurrencyGate Translation { get; } = new(
        Math.Max(1, Math.Min(profile.TranslationConcurrency, options.Value.Translation.MaxConcurrentRequests)));
    public AdaptiveConcurrencyGate Curation { get; } = new(
        Math.Max(1, Math.Min(profile.CurationConcurrency, options.Value.Curation.MaxConcurrentRequests)));
    public AdaptiveConcurrencyGate For(LlmPhase phase) => phase == LlmPhase.Translation ? Translation : Curation;
}
