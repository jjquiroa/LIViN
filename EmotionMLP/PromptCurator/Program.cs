using System.CommandLine;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using PromptCurator.Application;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;
using PromptCurator.Infrastructure.Hardware;

return await PromptCuratorCli.RunAsync(args);

internal static class PromptCuratorCli
{
    public static async Task<int> RunAsync(string[] args)
    {
        var root = new RootCommand(
            "PromptCurator - resumable JSONL translation and narrative curation with Hugging Face checkpoints.");

        AddCommand(root, "translate", "Stream the raw dataset, translate pending prompts, and publish remote checkpoints.");
        AddCommand(root, "curate", "Curate published translations and publish remote checkpoints.");
        AddCommand(root, "run-all", "Run translation and then curation, respecting the current runtime budget.");
        return await root.Parse(args).InvokeAsync();
    }

    private static void AddCommand(RootCommand root, string name, string description)
    {
        var command = new Command(name, description);
        var hardwareOption = new Option<string?>("--hardware")
        {
            Description = "Configured inference profile: cpu, gpu or tpu. This does not allocate hardware."
        };
        var limitOption = new Option<int?>("--limit")
        {
            Description = "Process only the first N non-empty source records (separate run identity)."
        };
        var testOption = new Option<bool>("--test")
        {
            Description = "Shortcut for --limit 500."
        };
        var tokenOption = new Option<string?>("--token")
        {
            Description = "Hugging Face token fallback. HF_TOKEN environment variable takes precedence."
        };
        var runtimeOption = new Option<int?>("--max-runtime-minutes")
        {
            Description = "Soft execution budget. The current checkpoint window is committed before pausing."
        };

        command.Options.Add(hardwareOption);
        command.Options.Add(limitOption);
        command.Options.Add(testOption);
        command.Options.Add(tokenOption);
        command.Options.Add(runtimeOption);

        command.SetAction(async (parseResult, cancellationToken) =>
        {
            string? requestedHardware = parseResult.GetValue(hardwareOption);
            int? limit = parseResult.GetValue(limitOption);
            bool test = parseResult.GetValue(testOption);
            string? token = parseResult.GetValue(tokenOption);
            int? maxRuntime = parseResult.GetValue(runtimeOption);

            if (limit is <= 0)
            {
                Console.Error.WriteLine("--limit must be greater than zero.");
                return 2;
            }
            if (maxRuntime is <= 0)
            {
                Console.Error.WriteLine("--max-runtime-minutes must be greater than zero.");
                return 2;
            }
            if (test)
                limit = limit.HasValue ? Math.Min(limit.Value, 500) : 500;

            try
            {
                await ExecuteWithHostAsync(name, requestedHardware, limit, maxRuntime, token, cancellationToken);
                return 0;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                Console.Error.WriteLine(
                    "Execution cancelled. Only the last remotely confirmed checkpoint is authoritative; rerun the same command to resume.");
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
        int? maxRuntimeMinutes,
        string? cliToken,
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
            .Validate(x => !string.IsNullOrWhiteSpace(x.Revision), "Dataset:Revision is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.TranslationOutputRoot), "Dataset:TranslationOutputRoot is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.CurationOutputRoot), "Dataset:CurationOutputRoot is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.CheckpointRoot), "Dataset:CheckpointRoot is required.")
            .ValidateOnStart();

        builder.Services.AddOptions<HuggingFaceOptions>()
            .Bind(builder.Configuration.GetSection(HuggingFaceOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.RepoId), "HuggingFace:RepoId is required.")
            .Validate(x => x.RepoType == "dataset", "HuggingFace:RepoType must be 'dataset' for this project.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.Revision), "HuggingFace:Revision must identify a writable branch.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.PythonExecutable), "HuggingFace:PythonExecutable is required.")
            .Validate(x => x.CommitRetries > 0, "HuggingFace:CommitRetries must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<VllmOptions>()
            .Bind(builder.Configuration.GetSection(VllmOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.Translation.Model) && !string.IsNullOrWhiteSpace(x.Translation.BaseUrl),
                "Vllm:Translation:Model and BaseUrl are required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.Curation.Model) && !string.IsNullOrWhiteSpace(x.Curation.BaseUrl),
                "Vllm:Curation:Model and BaseUrl are required.")
            .Validate(x => x.Translation.MaxTokens > 0 && x.Curation.MaxTokens > 0,
                "vLLM MaxTokens values must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<PipelineOptions>()
            .Bind(builder.Configuration.GetSection(PipelineOptions.SectionName))
            .Validate(x => x.CheckpointEveryRecords > 0, "Pipeline:CheckpointEveryRecords must be positive.")
            .Validate(x => x.CheckpointIntervalMinutes > 0, "Pipeline:CheckpointIntervalMinutes must be positive.")
            .Validate(x => x.MaxShardBytes >= 1024, "Pipeline:MaxShardBytes must be at least 1024.")
            .Validate(x => x.MaxOutputRepairAttempts >= 0, "Pipeline:MaxOutputRepairAttempts cannot be negative.")
            .Validate(x => x.MaxRuntimeMinutes >= 0, "Pipeline:MaxRuntimeMinutes cannot be negative.")
            .ValidateOnStart();

        builder.Services.AddOptions<PromptsOptions>()
            .Bind(builder.Configuration.GetSection(PromptsOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.TranslationPath) && !string.IsNullOrWhiteSpace(x.CurationPath),
                "Both prompt paths are required.")
            .ValidateOnStart();

        builder.Services.AddOptions<HardwareOptions>()
            .Bind(builder.Configuration.GetSection(HardwareOptions.SectionName))
            .Validate(x => x.Profiles.Count > 0, "At least one Hardware profile must be configured.")
            .Validate(x => x.Profiles.Any(p => string.Equals(p.Key, hardware, StringComparison.OrdinalIgnoreCase)),
                $"Hardware profile '{hardware}' is not configured.")
            .Validate(x => x.Profiles.All(p =>
                p.Value.TranslationConcurrency >= 0 && p.Value.CurationConcurrency >= 0 &&
                p.Value.RequestTimeoutSeconds > 0 && p.Value.MaxRetries >= 0 &&
                (p.Value.AllowTranslation ? p.Value.TranslationConcurrency > 0 : true) &&
                (p.Value.AllowCuration ? p.Value.CurationConcurrency > 0 : true)),
                "Hardware profiles contain invalid concurrency, timeout or retry settings.")
            .ValidateOnStart();

        builder.Services.AddSingleton(new RuntimeSelection(hardware, limit, maxRuntimeMinutes, cliToken));
        builder.Services.AddSingleton(sp => RuntimeProfile.Create(
            sp.GetRequiredService<IOptions<HardwareOptions>>().Value,
            sp.GetRequiredService<RuntimeSelection>()));

        builder.Services.AddHttpClient("huggingface", client =>
        {
            client.Timeout = Timeout.InfiniteTimeSpan;
            client.DefaultRequestHeaders.UserAgent.ParseAdd("PromptCurator/2.0");
        }).ConfigurePrimaryHttpMessageHandler(() => new SocketsHttpHandler
        {
            MaxConnectionsPerServer = 8,
            PooledConnectionLifetime = TimeSpan.FromMinutes(10)
        });

        builder.Services.AddHttpClient("vllm", client =>
        {
            client.Timeout = Timeout.InfiniteTimeSpan;
        }).ConfigurePrimaryHttpMessageHandler(sp => new SocketsHttpHandler
        {
            MaxConnectionsPerServer = Math.Max(4, sp.GetRequiredService<RuntimeProfile>().TranslationConcurrency +
                sp.GetRequiredService<RuntimeProfile>().CurationConcurrency + 4),
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            EnableMultipleHttp2Connections = true
        });

        builder.Services.AddSingleton(sp => new HuggingFaceTokenProvider(
            sp.GetRequiredService<RuntimeSelection>().CliToken));
        builder.Services.AddSingleton<HuggingFaceHubClient>();
        builder.Services.AddSingleton<RemoteCheckpointStore>();
        builder.Services.AddSingleton<CheckpointCoordinator>();
        builder.Services.AddSingleton<PromptLoader>();
        builder.Services.AddSingleton<VllmChatClient>();
        builder.Services.AddSingleton<VllmEndpointValidator>();
        builder.Services.AddSingleton<TemporaryWorkspaceFactory>();
        builder.Services.AddSingleton<IHardwareRequirementValidator, HardwareRequirementValidator>();
        builder.Services.AddSingleton<PromptTranslationService>();
        builder.Services.AddSingleton<PromptCurationService>();
        builder.Services.AddSingleton<PipelineService>();

        IHost host = builder.Build();
        try
        {
            await host.StartAsync(cancellationToken);
            var dataset = host.Services.GetRequiredService<IOptions<DatasetOptions>>().Value;
            var huggingFace = host.Services.GetRequiredService<IOptions<HuggingFaceOptions>>().Value;
            if (!dataset.RepoId.Equals(huggingFace.RepoId, StringComparison.Ordinal))
                throw new InvalidOperationException("Dataset:RepoId and HuggingFace:RepoId must refer to the same dataset repository.");

            var pipeline = host.Services.GetRequiredService<PipelineService>();
            switch (commandName)
            {
                case "translate":
                    await pipeline.TranslateAsync(cancellationToken);
                    break;
                case "curate":
                    await pipeline.CurateAsync(cancellationToken);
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
