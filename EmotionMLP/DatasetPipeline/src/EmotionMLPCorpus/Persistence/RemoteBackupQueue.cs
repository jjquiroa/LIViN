using System.Threading.Channels;

namespace EmotionMLPCorpus.Persistence;

/// <summary>Bounded remote-sync queue. Local checkpoint commits finish before upload work is dequeued.</summary>
public sealed class RemoteBackupQueue
{
    private readonly Channel<byte> _queue;
    private readonly Task _worker;
    private readonly Func<CancellationToken,Task> _sync;
    private readonly int _capacity;
    private Exception? _lastFailure;
    private long _completed,_failures,_active;
    private int _closed;
    public RemoteBackupQueue(Func<CancellationToken,Task> sync,int capacity=2)
    {
        if(capacity<1)throw new ArgumentOutOfRangeException(nameof(capacity));
        _sync=sync??throw new ArgumentNullException(nameof(sync));_capacity=capacity;
        _queue=Channel.CreateBounded<byte>(new BoundedChannelOptions(capacity){FullMode=BoundedChannelFullMode.Wait,SingleReader=true,SingleWriter=false,AllowSynchronousContinuations=false});_worker=WorkAsync();
    }
    public object Metrics=>new{queueDepth=_queue.Reader.CanCount?_queue.Reader.Count:0,active=Interlocked.Read(ref _active),completed=Interlocked.Read(ref _completed),failures=Interlocked.Read(ref _failures),capacity=_capacity};
    public ValueTask EnqueueAsync(CancellationToken ct=default)
    {if(Volatile.Read(ref _closed)!=0)throw new InvalidOperationException("Remote backup queue is closed.");return _queue.Writer.WriteAsync(0,ct);}
    private async Task WorkAsync()
    {
        await foreach(var _ in _queue.Reader.ReadAllAsync())
        {
            Interlocked.Increment(ref _active);
            try{await _sync(CancellationToken.None);Interlocked.Increment(ref _completed);_lastFailure=null;}
            catch(Exception ex){_lastFailure=ex;Interlocked.Increment(ref _failures);}
            finally{Interlocked.Decrement(ref _active);}
        }
    }
    public async Task CompleteAndDrainAsync()
    {if(Interlocked.Exchange(ref _closed,1)==0)_queue.Writer.TryComplete();await _worker;if(_lastFailure is not null)throw new IOException("One or more Hugging Face sync attempts failed. Local batches remain committed and available for retry.",_lastFailure);}
}
