using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.Hardware;

public sealed record InstallCommand(string Executable, IReadOnlyList<string> Arguments, string Display);
public sealed record VllmInstallPlan(string Backend, IReadOnlyList<string> Instructions,
    IReadOnlyList<InstallCommand> Commands, bool SupportsAutomatedInstall, string Notes);

/// <summary>Generates environment-specific commands; installation is opt-in via setup-vllm --install.</summary>
public sealed class VllmInstaller(IOptions<VllmOptions> options, ILogger<VllmInstaller> logger)
{
    public VllmInstallPlan CreatePlan(HardwareInfo hardware)
    {
        string root = Path.GetFullPath(options.Value.EnvironmentDirectory, Directory.GetCurrentDirectory());
        string python = PythonPath(root);
        var instructions = new List<string>();
        var commands = new List<InstallCommand>();
        bool supported = false;
        string notes = "";

        if (OperatingSystem.IsWindows())
        {
            instructions.Add("vLLM upstream no se instala nativamente en Windows. Usa WSL2 con Ubuntu y ejecuta PromptCurator dentro de WSL.");
            instructions.Add("En WSL2 con GPU NVIDIA, instala primero el driver NVIDIA compatible en Windows y después sigue la ruta Linux/CUDA.");
            notes = "El instalador no intentará instalar un fork de terceros ni modificar WSL automáticamente.";
            return new VllmInstallPlan(hardware.Backend, instructions, commands, false, notes);
        }

        if (hardware.Backend == "metal")
        {
            instructions.Add("Apple Silicon requiere vLLM-Metal, macOS compatible y modelos exportados/optimizados para MLX.");
            instructions.Add("La ruta estable documentada por el proyecto usa Homebrew:");
            instructions.Add("brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal");
            instructions.Add("brew install vllm-project/vllm-metal/vllm-metal");
            notes = "Tu modelo AWQ/Qwen4 no se debe asumir compatible con Metal; revisa la matriz de modelos antes de habilitar ManageLocalServer.";
            return new VllmInstallPlan(hardware.Backend, instructions, commands, false, notes);
        }

        bool linux = OperatingSystem.IsLinux();
        if (!linux)
        {
            instructions.Add("Esta plataforma no tiene una ruta oficial upstream automatizable para el backend detectado.");
            return new VllmInstallPlan(hardware.Backend, instructions, commands, false, "Instalación manual según la documentación oficial.");
        }

        if (hardware.Backend == "rocm")
        {
            instructions.Add("Instala una versión compatible de ROCm en el sistema antes de crear el entorno.");
            instructions.Add("La wheel de vLLM ROCm depende de la variante ROCm publicada para esa release; usa la página oficial para resolver el índice exacto.");
            instructions.Add("Consulta: https://docs.vllm.ai/en/latest/getting_started/installation/gpu/");
            instructions.Add("Ejemplo de instalación una vez resueltos VLLM_VERSION y ROCM_VARIANT:");
            instructions.Add($"uv pip install --python \"{python}\" \"vllm==${{VLLM_VERSION}}\" --extra-index-url \"https://wheels.vllm.ai/rocm/${{VLLM_VERSION}}/${{ROCM_VARIANT}}\" --index-strategy unsafe-best-match");
            notes = "La instalación automática se deshabilita para ROCm para no elegir un wheel incompatible con la versión de ROCm instalada.";
            return new VllmInstallPlan(hardware.Backend, instructions, commands, false, notes);
        }

        if (hardware.Backend == "xpu")
        {
            instructions.Add("Intel XPU: la guía actual publica wheels en el índice XPU/nightly; confirma compatibilidad de driver y Python.");
            instructions.Add($"uv pip install --python \"{python}\" vllm --extra-index-url https://wheels.vllm.ai/nightly/xpu --extra-index-url https://download.pytorch.org/whl/xpu --index-strategy unsafe-best-match");
            notes = "Se requiere validar disponibilidad/compatibilidad de wheels para tu GPU Intel concreta.";
            return new VllmInstallPlan(hardware.Backend, instructions, commands, false, notes);
        }

        if (hardware.Backend == "tpu-torch")
        {
            if (hardware.Architecture is not ("x86_64" or "amd64") || options.Value.PythonVersion != "3.12")
            {
                instructions.Add("vLLM TorchTPU requiere actualmente Linux x86_64 y Python 3.12.");
                return new VllmInstallPlan(hardware.Backend, instructions, commands, false,
                    "La arquitectura o versión de Python no coincide con los wheels de TorchTPU.");
            }
            commands.Add(new InstallCommand("uv", ["venv", root, "--python", "3.12", "--seed", "--managed-python"],
                $"uv venv \"{root}\" --python 3.12 --seed --managed-python"));
            commands.Add(new InstallCommand("uv", ["pip", "install", "--python", python, "vllm-torchtpu"],
                $"UV_TORCH_BACKEND=cpu uv pip install --python \"{python}\" vllm-torchtpu"));
            instructions.Add("Instala uv si aún no está disponible: curl -LsSf https://astral.sh/uv/install.sh | sh");
            instructions.Add("TorchTPU: Linux x86_64 + Python 3.12; instala PyTorch CPU wheels para evitar descargar dependencias CUDA innecesarias.");
            instructions.Add("En Ubuntu/Debian instala también libibverbs1 (libibverbs.so.1) requerido por algunas extensiones TPU.");
            instructions.Add($"uv venv \"{root}\" --python 3.12 --seed --managed-python");
            instructions.Add($"UV_TORCH_BACKEND=cpu uv pip install --python \"{python}\" vllm-torchtpu");
            return new VllmInstallPlan(hardware.Backend, instructions, commands, true,
                "El plugin TorchTPU usa tensor parallelism en los dispositivos TPU detectados; la topología/modelo debe estar soportada.");
        }

        commands.Add(new InstallCommand("uv", ["venv", root, "--python", options.Value.PythonVersion, "--seed", "--managed-python"],
            $"uv venv \"{root}\" --python {options.Value.PythonVersion} --seed --managed-python"));

        if (hardware.Backend == "tpu")
        {
            commands.Add(new InstallCommand("uv", ["pip", "install", "--python", python, "vllm-tpu"],
                $"uv pip install --python \"{python}\" vllm-tpu"));
            supported = true;
            notes = "La ruta TPU usa el backend JAX vLLM TPU; la compatibilidad del modelo/topología debe confirmarse al iniciar.";
        }
        else if (hardware.Backend == "cuda")
        {
            commands.Add(new InstallCommand("uv", ["pip", "install", "--python", python, "vllm", "--torch-backend=auto"],
                $"uv pip install --python \"{python}\" vllm --torch-backend=auto"));
            // Download-kernels is a best-effort, separately executable optimization step.
            commands.Add(new InstallCommand(Path.Combine(root, "bin", "vllm"), ["download-kernels"],
                $"\"{Path.Combine(root, "bin", "vllm")}\" download-kernels"));
            supported = true;
            notes = "CUDA backend: uv selecciona el backend PyTorch según el driver detectado. Asegúrate de tener un driver NVIDIA compatible.";
        }
        else if (hardware.Backend == "cpu")
        {
            string arch = hardware.Architecture;
            if (arch is not ("x86_64" or "amd64" or "aarch64" or "arm64"))
            {
                instructions.Add($"La arquitectura '{arch}' no coincide con wheels CPU publicadas conocidas; se requiere instalación manual/compilación.");
                return new VllmInstallPlan(hardware.Backend, instructions, commands, false, "Arquitectura no reconocida para wheel CPU.");
            }
            string suffix = arch is "aarch64" or "arm64" ? "_aarch64.whl" : "_x86_64.whl";
            string abi = "cp38-abi3"; // Stable-ABI wheels are compatible with supported CPython 3.8+ versions.
            string pythonCommand = "import json,urllib.request; d=json.load(urllib.request.urlopen('https://api.github.com/repos/vllm-project/vllm/releases/latest')); print(next(a['browser_download_url'] for a in d['assets'] if '+cpu-' in a['name'] and '" + abi + "-' in a['name'] and a['name'].endswith('" + suffix + "')))";
            string script = $"WHEEL=$(\"{options.Value.BootstrapPythonExecutable}\" -c \"{pythonCommand}\") && uv pip install --python \"{python}\" \"$WHEEL\" --torch-backend cpu";
            instructions.Add("Primero instala uv si todavía no está disponible: curl -LsSf https://astral.sh/uv/install.sh | sh");
            instructions.Add($"uv venv \"{root}\" --python {options.Value.PythonVersion} --seed --managed-python");
            instructions.Add("CPU Linux: resolverá la wheel CPU oficial de la última release para la arquitectura detectada.");
            instructions.Add(script);
            notes = "El rendimiento de CPU depende fuertemente de AVX2/AVX-512, RAM y tamaño del modelo.";
            return new VllmInstallPlan(hardware.Backend, instructions, commands, true, notes);
        }

        instructions.Add("Primero instala uv si todavía no está disponible:");
        instructions.Add("curl -LsSf https://astral.sh/uv/install.sh | sh");
        instructions.Add($"uv venv \"{root}\" --python {options.Value.PythonVersion} --seed --managed-python");
        foreach (InstallCommand command in commands.Skip(1)) instructions.Add(command.Display);
        return new VllmInstallPlan(hardware.Backend, instructions, commands, supported, notes);
    }

    public async Task InstallAsync(HardwareInfo hardware, CancellationToken cancellationToken)
    {
        VllmInstallPlan plan = CreatePlan(hardware);
        if (!plan.SupportsAutomatedInstall)
            throw new InvalidOperationException("Automatic installation is not enabled for this backend. Review the printed manual commands.");

        await EnsureUvAsync(cancellationToken);
        string root = Path.GetFullPath(options.Value.EnvironmentDirectory, Directory.GetCurrentDirectory());
        string python = PythonPath(root);
        await ExternalProcess.RunAsync(ResolveUvExecutable(),
            ["venv", root, "--python", options.Value.PythonVersion, "--seed", "--managed-python"], null, cancellationToken);

        if (hardware.Backend == "cpu")
        {
            string arch = hardware.Architecture is "aarch64" or "arm64" ? "aarch64" : "x86_64";
            string wheel = await ResolveCpuWheelAsync(arch, options.Value.PythonVersion, cancellationToken);
            await ExternalProcess.RunAsync(ResolveUvExecutable(), ["pip", "install", "--python", python, wheel, "--torch-backend", "cpu"], null, cancellationToken);
        }
        else if (hardware.Backend == "cuda")
        {
            await ExternalProcess.RunAsync(ResolveUvExecutable(), ["pip", "install", "--python", python, "vllm", "--torch-backend=auto"], null, cancellationToken);
            string executable = VllmExecutablePath(root);
            if (File.Exists(executable))
            {
                try { await ExternalProcess.RunAsync(executable, ["download-kernels"], null, cancellationToken); }
                catch (Exception ex) { logger.LogWarning(ex, "Kernel download was skipped; server may download/compile kernels at runtime."); }
            }
        }
        else if (hardware.Backend == "tpu-torch")
        {
            var environment = new Dictionary<string, string?> { ["UV_TORCH_BACKEND"] = "cpu" };
            await ExternalProcess.RunAsync(ResolveUvExecutable(), ["pip", "install", "--python", python, "vllm-torchtpu"], environment, cancellationToken);
        }
        else if (hardware.Backend == "tpu")
        {
            await ExternalProcess.RunAsync(ResolveUvExecutable(), ["pip", "install", "--python", python, "vllm-tpu"], null, cancellationToken);
        }
        await VerifyAsync(python, hardware.Backend, cancellationToken);
        logger.LogInformation("vLLM installation and backend verification completed for {Backend}.", hardware.Backend);
    }

    public void PrintPlan(HardwareInfo hardware)
    {
        VllmInstallPlan plan = CreatePlan(hardware);
        Console.WriteLine($"Hardware: {hardware.Backend} | OS: {hardware.OperatingSystem} | Arch: {hardware.Architecture}");
        Console.WriteLine($"CPU threads: {hardware.CpuThreads} | RAM: {hardware.RamBytes / 1024d / 1024d / 1024d:F1} GiB");
        foreach (AcceleratorInfo device in hardware.Devices)
            Console.WriteLine($"Device: {device.Name} | VRAM: {device.TotalMemoryBytes / 1024d / 1024d / 1024d:F1} GiB");
        Console.WriteLine();
        Console.WriteLine("Installation plan:");
        foreach (string instruction in plan.Instructions) Console.WriteLine($"  {instruction}");
        if (!string.IsNullOrWhiteSpace(plan.Notes)) Console.WriteLine($"Note: {plan.Notes}");
        Console.WriteLine(plan.SupportsAutomatedInstall ? "Automated installation: supported with --install" : "Automated installation: disabled for this platform/backend");
    }

    private async Task EnsureUvAsync(CancellationToken cancellationToken)
    {
        try
        {
            await ExternalProcess.RunAsync(ResolveUvExecutable(), ["--version"], null, cancellationToken);
            return;
        }
        catch (Exception) { }

        if (OperatingSystem.IsWindows())
        {
            await ExternalProcess.RunAsync("powershell", ["-NoProfile", "-ExecutionPolicy", "ByPass", "-Command",
                "irm https://astral.sh/uv/install.ps1 | iex"], null, cancellationToken);
        }
        else
        {
            await ExternalProcess.RunAsync("sh", ["-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"], null, cancellationToken);
        }
    }

    private static async Task<string> ResolveCpuWheelAsync(string architecture, string pythonVersion, CancellationToken cancellationToken)
    {
        using var client = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("PromptCurator/3.0");
        await using Stream stream = await client.GetStreamAsync(
            "https://api.github.com/repos/vllm-project/vllm/releases/latest", cancellationToken);
        using JsonDocument doc = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken);
        string suffix = architecture == "aarch64" ? "_aarch64.whl" : "_x86_64.whl";
        const string abi = "cp38-abi3"; // Python stable ABI; the wheel works with newer supported CPython versions.
        foreach (JsonElement asset in doc.RootElement.GetProperty("assets").EnumerateArray())
        {
            string name = asset.GetProperty("name").GetString() ?? "";
            if (name.Contains("+cpu-", StringComparison.OrdinalIgnoreCase) &&
                name.Contains(abi + "-", StringComparison.OrdinalIgnoreCase) &&
                name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
                return asset.GetProperty("browser_download_url").GetString()!;
        }
        throw new InvalidOperationException($"No official CPU wheel found for {architecture} / Python {pythonVersion} in the latest vLLM release.");
    }

    private async Task VerifyAsync(string python, string backend, CancellationToken cancellationToken)
    {
        string check = backend switch
        {
            "cuda" => "import torch, vllm; assert torch.cuda.is_available(), 'PyTorch cannot see CUDA'; print('vLLM', vllm.__version__, 'CUDA devices', torch.cuda.device_count())",
            "tpu" => "import jax, vllm; ds=[d for d in jax.devices() if str(getattr(d, 'platform', '')).lower() == 'tpu']; assert ds, 'JAX cannot see TPU devices'; print('vLLM', vllm.__version__, 'TPU devices', len(ds))",
            "tpu-torch" => "import torch_xla.runtime as xr, vllm; n=xr.global_runtime_device_count(); assert n > 0, 'Torch/XLA cannot see TPU devices'; print('vLLM', vllm.__version__, 'XLA devices', n)",
            "cpu" => "import vllm; print('vLLM', vllm.__version__, 'CPU backend import OK')",
            _ => "import vllm; print('vLLM', vllm.__version__)"
        };
        await ExternalProcess.RunAsync(python, ["-c", check], null, cancellationToken);
    }

    private static string ResolveUvExecutable()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates = OperatingSystem.IsWindows()
            ? [Path.Combine(home, ".local", "bin", "uv.exe"), Path.Combine(home, ".cargo", "bin", "uv.exe")]
            : [Path.Combine(home, ".local", "bin", "uv"), Path.Combine(home, ".cargo", "bin", "uv")];
        return candidates.FirstOrDefault(File.Exists) ?? "uv";
    }

    private string PythonPath(string root) => OperatingSystem.IsWindows()
        ? Path.Combine(root, "Scripts", "python.exe")
        : Path.Combine(root, "bin", "python");

    private static string VllmExecutablePath(string root) => OperatingSystem.IsWindows()
        ? Path.Combine(root, "Scripts", "vllm.exe")
        : Path.Combine(root, "bin", "vllm");
}
