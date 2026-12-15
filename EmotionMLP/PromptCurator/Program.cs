using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Application;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.Checkpoints;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;
using System.CommandLine;

return await PromptCuratorCli.RunAsync(args);

internal static class PromptCuratorCli
{
    public static async Task<int> RunAsync(string[] args)
    {
        var root = new RootCommand("PromptCurator - resumable JSONL translation and narrative curation with vLLM.");
        AddCommand(root, "download", "Stream the private raw JSONL dataset from Hugging Face.");
        AddCommand(root, "translate", "Translate prompts with the translation vLLM endpoint.");
        AddCommand(root, "curate", "Enrich/bridge/reconstruct translated prompts and publish shards.");
        AddCommand(root, "upload", "Upload any remaining contiguous curated shards to Hugging Face.");
        AddCommand(root, "run-all", "Run download, translate, curate and upload sequentially.");

        return await root.Parse(args).InvokeAsync();
    }

    private static void AddCommand(RootCommand root, string name, string description)
    {
        var command = new Command(name, description);
        var hardwareOption = new Option<string?>("--hardware")
        {
            Description = "Execution profile: cpu, gpu or tpu.",
        };
        var limitOption = new Option<int?>("--limit")
        {
            Description = "Process only the first N non-empty JSONL records (isolated checkpoint namespace)."
        };
        var testOption = new Option<bool>("--test")
        {
            Description = "Shortcut for --limit 500; test artifacts are isolated from the full run."
        };

        command.Options.Add(hardwareOption);
        command.Options.Add(limitOption);
        command.Options.Add(testOption);
        command.SetAction(async (parseResult, cancellationToken) =>
        {
            string? hardware = parseResult.GetValue(hardwareOption);
            int? limit = parseResult.GetValue(limitOption);
            bool test = parseResult.GetValue(testOption);

            if (limit is <= 0)
            {
                Console.Error.WriteLine("--limit must be greater than zero.");
                return 2;
            }
            if (test)
                limit = limit.HasValue ? Math.Min(limit.Value, 500) : 500;

            try
            {
                await ExecuteWithHostAsync(name, hardware, limit, cancellationToken);
                return 0;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                Console.Error.WriteLine("Operation cancelled. Completed records remain checkpointed in SQLite.");
                return 130;
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine($"ERROR: {exception.Message}");
                return 1;
            }
        });

        root.Subcommands.Add(command);
    }

    private static async Task ExecuteWithHostAsync(
        string commandName,
        string? requestedHardware,
        int? limit,
        CancellationToken cancellationToken)
    {
        var builder = Host.CreateApplicationBuilder(new HostApplicationBuilderSettings
        {
            Args = [],
            ContentRootPath = AppContext.BaseDirectory
        });

        string hardware = string.IsNullOrWhiteSpace(requestedHardware)
            ? builder.Configuration["Hardware:DefaultProfile"] ?? "gpu"
            : requestedHardware;

        builder.Services.AddOptions<DatasetOptions>()
            .Bind(builder.Configuration.GetSection(DatasetOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.RepoId), "Dataset:RepoId is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.FilePathInRepo), "Dataset:FilePathInRepo is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.RawPath), "Dataset:RawPath is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.TranslatedPath), "Dataset:TranslatedPath is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.CuratedPath), "Dataset:CuratedPath is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.WorkDirectory), "Dataset:WorkDirectory is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.StateDatabasePath), "Dataset:StateDatabasePath is required.")
            .Validate(x => x.DownloadTimeoutMinutes > 0, "Dataset:DownloadTimeoutMinutes must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<HuggingFaceOptions>()
            .Bind(builder.Configuration.GetSection(HuggingFaceOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.RepoId), "HuggingFace:RepoId is required.")
            .Validate(x => x.RepoType is "dataset" or "model" or "space", "HuggingFace:RepoType must be dataset, model or space.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.CliExecutable), "HuggingFace:CliExecutable is required.")
            .ValidateOnStart();

        builder.Services.AddOptions<VllmOptions>()
            .Bind(builder.Configuration.GetSection(VllmOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.Translation.Model), "Vllm:Translation:Model is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.Curation.Model), "Vllm:Curation:Model is required.")
            .Validate(x => x.Translation.MaxTokens > 0 && x.Curation.MaxTokens > 0, "vLLM max token limits must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<PipelineOptions>()
            .Bind(builder.Configuration.GetSection(PipelineOptions.SectionName))
            .Validate(x => x.UploadEveryRecords > 0, "Pipeline:UploadEveryRecords must be positive.")
            .Validate(x => x.UploadIntervalMinutes > 0, "Pipeline:UploadIntervalMinutes must be positive.")
            .Validate(x => x.UploadShardRecords > 0, "Pipeline:UploadShardRecords must be positive.")
            .Validate(x => x.MaxOutputRepairAttempts >= 0, "Pipeline:MaxOutputRepairAttempts cannot be negative.")
            .Validate(x => x.SqliteBusyTimeoutSeconds > 0, "Pipeline:SqliteBusyTimeoutSeconds must be positive.")
            .Validate(x => x.WriterQueueCapacity > 0, "Pipeline:WriterQueueCapacity must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<PromptsOptions>()
            .Bind(builder.Configuration.GetSection(PromptsOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.TranslationPath) && !string.IsNullOrWhiteSpace(x.CurationPath), "Both prompt paths are required.")
            .ValidateOnStart();

        builder.Services.AddOptions<HardwareOptions>()
            .Bind(builder.Configuration.GetSection(HardwareOptions.SectionName))
            .Validate(x => x.Profiles.Count > 0, "At least one Hardware profile must be configured.")
            .Validate(x => x.Profiles.Any(p => string.Equals(p.Key, hardware, StringComparison.OrdinalIgnoreCase)),
                $"Hardware profile '{hardware}' is not configured.")
            .Validate(x => x.Profiles.All(p => p.Value.TranslationConcurrency > 0 && p.Value.BatchSize > 0 &&
                p.Value.RequestTimeoutSeconds > 0 && p.Value.MaxRetries >= 0 &&
                (p.Value.CurationConcurrency > 0 || !p.Value.AllowCuration)),
                "Hardware profiles contain invalid concurrency, batch, timeout or retry values.")
            .ValidateOnStart();

        builder.Services.AddSingleton(new RuntimeSelection(hardware, limit));
        builder.Services.AddSingleton(sp => RuntimeProfile.Create(
            sp.GetRequiredService<IOptions<HardwareOptions>>().Value,
            sp.GetRequiredService<RuntimeSelection>(),
            sp.GetRequiredService<IOptions<VllmOptions>>().Value));

        builder.Services.AddHttpClient("huggingface-download", client =>
        {
            client.Timeout = Timeout.InfiniteTimeSpan;
        }).ConfigurePrimaryHttpMessageHandler(() => new SocketsHttpHandler
        {
            MaxConnectionsPerServer = 4,
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            AutomaticDecompression = System.Net.DecompressionMethods.All
        });

        builder.Services.AddHttpClient("vllm", client =>
        {
            // Per-request timeout is applied by VllmChatClient, not at the shared HttpClient level.
            client.Timeout = Timeout.InfiniteTimeSpan;
        }).ConfigurePrimaryHttpMessageHandler(sp => new SocketsHttpHandler
        {
            MaxConnectionsPerServer = sp.GetRequiredService<RuntimeProfile>().MaxConnectionsPerServer,
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            EnableMultipleHttp2Connections = true
        });

        builder.Services.AddSingleton<HuggingFaceTokenProvider>();
        builder.Services.AddSingleton<DatasetDownloader>();
        builder.Services.AddSingleton<HuggingFaceUploader>();
        builder.Services.AddSingleton<PromptLoader>();
        builder.Services.AddSingleton<VllmChatClient>();
        builder.Services.AddSingleton<PromptTranslationService>();
        builder.Services.AddSingleton<PromptCurationService>();
        builder.Services.AddSingleton<RunPaths>();
        builder.Services.AddSingleton<CheckpointStore>();
        builder.Services.AddSingleton<UploadCoordinator>();
        builder.Services.AddSingleton<PipelineService>();

        IHost host = builder.Build();
        try
        {
            await host.StartAsync(cancellationToken); // Executes all ValidateOnStart validators.
            var pipeline = host.Services.GetRequiredService<PipelineService>();
            switch (commandName)
            {
                case "download":
                    await pipeline.DownloadAsync(cancellationToken);
                    break;
                case "translate":
                    await pipeline.TranslateAsync(cancellationToken);
                    break;
                case "curate":
                    await pipeline.CurateAsync(cancellationToken);
                    break;
                case "upload":
                    await pipeline.UploadAsync(cancellationToken);
                    break;
                case "run-all":
                    await pipeline.RunAllAsync(cancellationToken);
                    break;
                default:
                    throw new InvalidOperationException($"Unknown command '{commandName}'.");
            }
        }
        finally
        {
            try
            {
                await host.StopAsync(CancellationToken.None);
            }
            finally
            {
                if (host is IAsyncDisposable asyncDisposable)
                    await asyncDisposable.DisposeAsync();
                else
                    host.Dispose();
            }
        }
    }
}
