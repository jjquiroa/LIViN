using System.Net;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Application;
using PromptCurator.Configuration;
using PromptCurator.Infrastructure.Hardware;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;
using PromptCurator.Infrastructure.LLM;

return await PromptCuratorCli.RunAsync(args);

internal static class PromptCuratorCli
{
    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length == 0 || args[0] is "--help" or "-h" or "help")
        {
            PrintHelp();
            return 0;
        }

        string command = args[0].ToLowerInvariant();
        var parsed = ParseArguments(args.Skip(1).ToArray());
        if (parsed.Error is not null)
        {
            Console.Error.WriteLine(parsed.Error);
            PrintHelp();
            return 2;
        }
        if (parsed.Limit is <= 0 || parsed.MaxRuntimeMinutes is <= 0)
        {
            Console.Error.WriteLine("--limit and --max-runtime-minutes must be positive when supplied.");
            return 2;
        }
        if (parsed.Test)
            parsed = parsed with { Limit = parsed.Limit.HasValue ? Math.Min(parsed.Limit.Value, 500) : 500 };

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };
        try
        {
            return command switch
            {
                "setup-vllm" => await SetupVllmAsync(parsed, cts.Token),
                "hardware" => await PrintHardwareAsync(cts.Token),
                "translate" or "curate" or "run-all" => await ExecutePipelineAsync(command, parsed, cts.Token),
                _ => UnknownCommand(command)
            };
        }
        catch (OperationCanceledException) when (cts.IsCancellationRequested)
        {
            Console.Error.WriteLine("Execution cancelled. The last remotely confirmed checkpoint is authoritative; rerun the same command to resume.");
            return 130;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR: {ex.Message}");
            return 1;
        }
    }

    private static async Task<int> SetupVllmAsync(CliArguments args, CancellationToken cancellationToken)
    {
        IConfigurationRoot config = LoadConfiguration();
        VllmOptions options = config.GetSection(VllmOptions.SectionName).Get<VllmOptions>() ?? new();
        var detector = new HardwareDetector();
        HardwareInfo hardware = await detector.DetectAsync(options.BootstrapPythonExecutable, cancellationToken, options.PythonExecutable);
        using ILoggerFactory loggerFactory = LoggerFactory.Create(x => x.AddSimpleConsole());
        var installer = new VllmInstaller(Options.Create(options), loggerFactory.CreateLogger<VllmInstaller>());
        installer.PrintPlan(hardware);
        if (!args.Install && !options.AutoInstall)
        {
            Console.WriteLine("\nNo packages were installed. Re-run with --install to install supported backends.");
            return 0;
        }
        await installer.InstallAsync(hardware, cancellationToken);
        return 0;
    }

    private static async Task<int> PrintHardwareAsync(CancellationToken cancellationToken)
    {
        IConfigurationRoot config = LoadConfiguration();
        VllmOptions options = config.GetSection(VllmOptions.SectionName).Get<VllmOptions>() ?? new();
        HardwareInfo hardware = await new HardwareDetector().DetectAsync(options.BootstrapPythonExecutable, cancellationToken, options.PythonExecutable);
        Console.WriteLine($"Backend: {hardware.Backend}");
        Console.WriteLine($"OS / architecture: {hardware.OperatingSystem} / {hardware.Architecture}");
        Console.WriteLine($"CPU threads: {hardware.CpuThreads}");
        Console.WriteLine($"RAM: {hardware.RamBytes / 1024d / 1024d / 1024d:F1} GiB");
        foreach (AcceleratorInfo device in hardware.Devices)
            Console.WriteLine($"- {device.Name}: {device.TotalMemoryBytes / 1024d / 1024d / 1024d:F1} GiB total, {device.FreeMemoryBytes / 1024d / 1024d / 1024d:F1} GiB free");
        return 0;
    }

    private static async Task<int> ExecutePipelineAsync(string commandName, CliArguments args, CancellationToken cancellationToken)
    {
        var builder = Host.CreateApplicationBuilder(new HostApplicationBuilderSettings
        {
            Args = [],
            ContentRootPath = AppContext.BaseDirectory
        });
        builder.Configuration.AddEnvironmentVariables(prefix: "PROMPTCURATOR_");

        VllmOptions vllm = builder.Configuration.GetSection(VllmOptions.SectionName).Get<VllmOptions>() ?? new();
        HardwareInfo hardwareInfo = await new HardwareDetector().DetectAsync(vllm.BootstrapPythonExecutable, cancellationToken, vllm.PythonExecutable);
        string requestedHardware = !string.IsNullOrWhiteSpace(args.Hardware)
            ? args.Hardware!
            : builder.Configuration["Hardware:DefaultProfile"] ?? "auto";
        string resolvedHardware = requestedHardware.Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? hardwareInfo.ProfileName
            : requestedHardware.ToLowerInvariant();

        builder.Services.AddSingleton(hardwareInfo);
        builder.Services.AddSingleton(new RuntimeSelection(resolvedHardware, args.Limit,
            args.MaxRuntimeMinutes, args.Token));

        ConfigureOptions(builder, resolvedHardware);

        builder.Services.AddSingleton(sp => RuntimeProfile.Create(
            sp.GetRequiredService<IOptions<HardwareOptions>>().Value,
            sp.GetRequiredService<RuntimeSelection>()));

        builder.Services.AddHttpClient("huggingface", client =>
        {
            client.Timeout = Timeout.InfiniteTimeSpan;
            client.DefaultRequestHeaders.UserAgent.ParseAdd("PromptCurator/3.0");
        }).ConfigurePrimaryHttpMessageHandler(() => new SocketsHttpHandler
        {
            MaxConnectionsPerServer = 16,
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate | DecompressionMethods.Brotli
        });

        builder.Services.AddHttpClient("vllm", client => client.Timeout = Timeout.InfiniteTimeSpan)
            .ConfigurePrimaryHttpMessageHandler(sp => new SocketsHttpHandler
            {
                MaxConnectionsPerServer = Math.Max(64,
                    sp.GetRequiredService<RuntimeProfile>().TranslationConcurrency +
                    sp.GetRequiredService<RuntimeProfile>().CurationConcurrency + 16),
                PooledConnectionLifetime = TimeSpan.FromMinutes(10),
                EnableMultipleHttp2Connections = true
            });

        builder.Services.AddSingleton(sp => new HuggingFaceTokenProvider(sp.GetRequiredService<RuntimeSelection>().CliToken));
        builder.Services.AddSingleton<HuggingFaceHubClient>();
        builder.Services.AddSingleton<RemoteCheckpointStore>();
        builder.Services.AddSingleton<CheckpointCoordinator>();
        builder.Services.AddSingleton<PromptLoader>();
        builder.Services.AddSingleton<VllmChatClient>();
        builder.Services.AddSingleton<VllmEndpointValidator>();
        builder.Services.AddSingleton<VllmServerManager>();
        builder.Services.AddSingleton<VllmPerformanceMonitor>();
        builder.Services.AddSingleton<AdaptiveConcurrencyService>();
        builder.Services.AddSingleton<TemporaryWorkspaceFactory>();
        builder.Services.AddSingleton<IHardwareRequirementValidator, HardwareRequirementValidator>();
        builder.Services.AddSingleton<PromptTranslationService>();
        builder.Services.AddSingleton<PromptCurationService>();
        builder.Services.AddSingleton<PipelineService>();

        using IHost host = builder.Build();
        await host.StartAsync(cancellationToken);
        try
        {
            DatasetOptions dataset = host.Services.GetRequiredService<IOptions<DatasetOptions>>().Value;
            HuggingFaceOptions hf = host.Services.GetRequiredService<IOptions<HuggingFaceOptions>>().Value;
            if (!dataset.RepoId.Equals(hf.RepoId, StringComparison.Ordinal))
                throw new InvalidOperationException("Dataset:RepoId and HuggingFace:RepoId must refer to the same dataset repository.");

            RuntimeProfile profile = host.Services.GetRequiredService<RuntimeProfile>();
            Console.WriteLine($"Detected hardware: {hardwareInfo.Backend}; selected profile: {profile.Name}; CPU threads: {hardwareInfo.CpuThreads}; devices: {hardwareInfo.DeviceCount}.");
            PipelineService pipeline = host.Services.GetRequiredService<PipelineService>();
            switch (commandName)
            {
                case "translate": await pipeline.TranslateAsync(cancellationToken); break;
                case "curate": await pipeline.CurateAsync(cancellationToken); break;
                case "run-all": await pipeline.RunAllAsync(cancellationToken); break;
            }
            return 0;
        }
        finally
        {
            await host.StopAsync(CancellationToken.None);
        }
    }

    private static void ConfigureOptions(HostApplicationBuilder builder, string hardware)
    {
        builder.Services.AddOptions<DatasetOptions>().Bind(builder.Configuration.GetSection(DatasetOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.RepoId), "Dataset:RepoId is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.FilePathInRepo), "Dataset:FilePathInRepo is required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.Revision), "Dataset:Revision is required.")
            .ValidateOnStart();

        builder.Services.AddOptions<HuggingFaceOptions>().Bind(builder.Configuration.GetSection(HuggingFaceOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.RepoId), "HuggingFace:RepoId is required.")
            .Validate(x => x.RepoType == "dataset", "HuggingFace:RepoType must be 'dataset'.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.PythonExecutable), "HuggingFace:PythonExecutable is required.")
            .Validate(x => x.CommitRetries > 0, "HuggingFace:CommitRetries must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<VllmOptions>().Bind(builder.Configuration.GetSection(VllmOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.Translation.Model) && !string.IsNullOrWhiteSpace(x.Translation.BaseUrl), "Translation model/BaseUrl are required.")
            .Validate(x => !string.IsNullOrWhiteSpace(x.Curation.Model) && !string.IsNullOrWhiteSpace(x.Curation.BaseUrl), "Curation model/BaseUrl are required.")
            .Validate(x => x.Translation.MaxTokens > 0 && x.Curation.MaxTokens > 0, "vLLM MaxTokens must be positive.")
            .Validate(x => x.Translation.MaxConcurrentRequests > 0 && x.Curation.MaxConcurrentRequests > 0, "vLLM concurrency must be positive.")
            .Validate(x => x.Translation.MaxNumSeqs > 0 && x.Curation.MaxNumSeqs > 0, "vLLM MaxNumSeqs must be positive.")
            .Validate(x => x.Translation.MaxNumBatchedTokens > 0 && x.Curation.MaxNumBatchedTokens > 0, "vLLM MaxNumBatchedTokens must be positive.")
            .Validate(x => x.Translation.MaxNumQueuedRequests >= 0 && x.Curation.MaxNumQueuedRequests >= 0, "vLLM MaxNumQueuedRequests cannot be negative.")
            .Validate(x => x.Translation.TensorParallelSize >= 0 && x.Curation.TensorParallelSize >= 0, "TensorParallelSize must be zero (auto) or positive.")
            .Validate(x => x.Translation.CpuOffloadGb >= 0 && x.Curation.CpuOffloadGb >= 0, "CpuOffloadGb cannot be negative.")
            .Validate(x => (!x.Translation.GpuMemoryUtilization.HasValue || x.Translation.GpuMemoryUtilization is > 0 and <= 1) &&
                           (!x.Curation.GpuMemoryUtilization.HasValue || x.Curation.GpuMemoryUtilization is > 0 and <= 1),
                "GpuMemoryUtilization must be greater than zero and at most one.")
            .Validate(x => x.StartupTimeoutSeconds > 0 && x.ShutdownTimeoutSeconds > 0 && x.MetricsPollIntervalSeconds > 0, "vLLM process/monitor timeouts must be positive.")
            .ValidateOnStart();

        builder.Services.AddOptions<PipelineOptions>().Bind(builder.Configuration.GetSection(PipelineOptions.SectionName))
            .Validate(x => x.CheckpointEveryRecords > 0, "Pipeline:CheckpointEveryRecords must be positive.")
            .Validate(x => x.CheckpointIntervalMinutes > 0, "Pipeline:CheckpointIntervalMinutes must be positive.")
            .Validate(x => x.MaxShardBytes >= 1024, "Pipeline:MaxShardBytes must be at least 1024.")
            .Validate(x => x.MaxOutputRepairAttempts >= 0 && x.MaxRuntimeMinutes >= 0, "Pipeline limits are invalid.")
            .ValidateOnStart();

        builder.Services.AddOptions<PromptsOptions>().Bind(builder.Configuration.GetSection(PromptsOptions.SectionName))
            .Validate(x => !string.IsNullOrWhiteSpace(x.TranslationPath) && !string.IsNullOrWhiteSpace(x.CurationPath), "Both prompt paths are required.")
            .ValidateOnStart();

        builder.Services.AddOptions<HardwareOptions>().Bind(builder.Configuration.GetSection(HardwareOptions.SectionName))
            .Validate(x => x.Profiles.Count > 0, "At least one hardware profile must be configured.")
            .Validate(x => x.Profiles.Any(p => string.Equals(p.Key, hardware, StringComparison.OrdinalIgnoreCase)), $"Hardware profile '{hardware}' is not configured.")
            .Validate(x => x.Profiles.All(p => p.Value.TranslationConcurrency >= 0 && p.Value.CurationConcurrency >= 0 &&
                p.Value.RequestTimeoutSeconds > 0 && p.Value.MaxRetries >= 0 &&
                (!p.Value.AllowTranslation || p.Value.TranslationConcurrency > 0) &&
                (!p.Value.AllowCuration || p.Value.CurationConcurrency > 0)), "Hardware profiles contain invalid settings.")
            .ValidateOnStart();
    }

    private static IConfigurationRoot LoadConfiguration() => new ConfigurationBuilder()
        .SetBasePath(AppContext.BaseDirectory)
        .AddJsonFile("appsettings.json", optional: false, reloadOnChange: false)
        .AddEnvironmentVariables(prefix: "PROMPTCURATOR_")
        .Build();

    private static int UnknownCommand(string command)
    {
        Console.Error.WriteLine($"Unknown command '{command}'.");
        PrintHelp();
        return 2;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("PromptCurator - resumable JSONL translation and curation with local/remote vLLM.");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  setup-vllm [--install]      Detect hardware and print/install the appropriate vLLM environment.");
        Console.WriteLine("  hardware                    Print the detected CPU/RAM/accelerators.");
        Console.WriteLine("  translate                   Translate source prompts and publish durable checkpoints.");
        Console.WriteLine("  curate                      Curate the translated prompts and publish durable checkpoints.");
        Console.WriteLine("  run-all                     Run translation, then curation, reusing the same hardware sequentially.");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --hardware auto|cpu|gpu|tpu");
        Console.WriteLine("  --limit N                   Process only the first N non-empty source records.");
        Console.WriteLine("  --test                      Shortcut for --limit 500.");
        Console.WriteLine("  --token TOKEN               Hugging Face token fallback; HF_TOKEN takes precedence.");
        Console.WriteLine("  --max-runtime-minutes N     Soft execution budget; commits the active checkpoint before pausing.");
        Console.WriteLine("  --install                   With setup-vllm, perform supported installation steps.");
    }

    private static CliArguments ParseArguments(string[] args)
    {
        string? hardware = null, token = null, error = null;
        int? limit = null, runtime = null;
        bool test = false, install = false;
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            string? Next() => i + 1 < args.Length ? args[++i] : null;
            switch (arg)
            {
                case "--hardware": hardware = Next(); if (string.IsNullOrWhiteSpace(hardware)) error = "--hardware needs a value."; break;
                case "--token": token = Next(); if (string.IsNullOrWhiteSpace(token)) error = "--token needs a value."; break;
                case "--limit": if (!int.TryParse(Next(), out int l)) error = "--limit needs an integer."; else limit = l; break;
                case "--max-runtime-minutes": if (!int.TryParse(Next(), out int m)) error = "--max-runtime-minutes needs an integer."; else runtime = m; break;
                case "--test": test = true; break;
                case "--install": install = true; break;
                default: error = $"Unknown option '{arg}'."; break;
            }
            if (error is not null) break;
        }
        if (hardware is not null && hardware.ToLowerInvariant() is not ("auto" or "cpu" or "gpu" or "tpu"))
            error = "--hardware must be auto, cpu, gpu or tpu.";
        return new CliArguments(hardware, limit, runtime, token, test, install, error);
    }

    private sealed record CliArguments(string? Hardware, int? Limit, int? MaxRuntimeMinutes,
        string? Token, bool Test, bool Install, string? Error);
}
