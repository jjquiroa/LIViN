using System.Globalization;
using System.Net.Http.Headers;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.LLM;

/// <summary>Reads vLLM Prometheus metrics and gently reduces/restores client concurrency under KV-cache pressure.</summary>
public sealed class VllmPerformanceMonitor(
    IHttpClientFactory factory,
    IOptions<VllmOptions> options,
    AdaptiveConcurrencyService concurrency,
    ILogger<VllmPerformanceMonitor> logger)
{
    public async Task RunAsync(LlmPhase phase, CancellationToken cancellationToken)
    {
        VllmPhaseOptions phaseOptions = phase == LlmPhase.Translation ? options.Value.Translation : options.Value.Curation;
        AdaptiveConcurrencyGate gate = concurrency.For(phase);
        if (!Uri.TryCreate(phaseOptions.BaseUrl, UriKind.Absolute, out Uri? baseUri)) return;
        Uri metricsUri = new(baseUri.GetLeftPart(UriPartial.Authority) + "/metrics");
        int idleCycles = 0;

        while (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                using HttpClient client = factory.CreateClient("vllm");
                using var request = new HttpRequestMessage(HttpMethod.Get, metricsUri);
                if (!string.IsNullOrWhiteSpace(phaseOptions.ApiKey))
                    request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", phaseOptions.ApiKey);
                using HttpResponseMessage response = await client.SendAsync(request, cancellationToken);
                if (response.IsSuccessStatusCode)
                {
                    string body = await response.Content.ReadAsStringAsync(cancellationToken);
                    double kv = ReadMetric(body, "vllm:kv_cache_usage_perc");
                    double waiting = ReadMetric(body, "vllm:num_requests_waiting");
                    double running = ReadMetric(body, "vllm:num_requests_running");
                    int target = gate.Target;
                    if (kv >= 0.90)
                    {
                        target = Math.Max(1, target - 2);
                        idleCycles = 0;
                    }
                    else if (kv >= 0.80)
                    {
                        target = Math.Max(1, target - 1);
                        idleCycles = 0;
                    }
                    else if (waiting > 0 && running >= target && kv < 0.72)
                    {
                        target = Math.Min(gate.Maximum, target + 1);
                        idleCycles = 0;
                    }
                    else if (waiting <= 0 && running < Math.Max(1, target / 2d))
                    {
                        idleCycles++;
                        if (idleCycles >= 3 && target > Math.Min(2, gate.Maximum))
                        {
                            target = Math.Max(Math.Min(2, gate.Maximum), target - 1);
                            idleCycles = 0;
                        }
                    }
                    else idleCycles = 0;

                    if (target != gate.Target)
                    {
                        logger.LogInformation("Adaptive {Phase} concurrency: {Old} -> {New}; KV cache={Kv:P0}; running={Running}; waiting={Waiting}.",
                            phase, gate.Target, target, kv, running, waiting);
                        gate.SetTarget(target);
                    }
                }
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { break; }
            catch (Exception ex)
            {
                logger.LogDebug(ex, "Could not read vLLM metrics for {Phase}; keeping current concurrency.", phase);
            }
            await Task.Delay(TimeSpan.FromSeconds(Math.Max(3, options.Value.MetricsPollIntervalSeconds)), cancellationToken);
        }
    }

    private static double ReadMetric(string metrics, string name)
    {
        foreach (string line in metrics.Split('\n'))
        {
            string trimmed = line.Trim();
            if (trimmed.Length == 0 || trimmed.StartsWith('#')) continue;
            string metric = trimmed.Split(' ', StringSplitOptions.RemoveEmptyEntries)[0];
            if (!metric.Equals(name, StringComparison.Ordinal) && !metric.StartsWith(name + "{", StringComparison.Ordinal)) continue;
            string[] parts = trimmed.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2 && double.TryParse(parts[^1], NumberStyles.Float, CultureInfo.InvariantCulture, out double value))
                return value;
        }
        return double.NaN;
    }
}
