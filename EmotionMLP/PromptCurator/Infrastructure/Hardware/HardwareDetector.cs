using System.Diagnostics;
using System.Text.Json;
using PromptCurator.Configuration;

namespace PromptCurator.Infrastructure.Hardware;

public sealed class HardwareDetector
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        PropertyNameCaseInsensitive = true
    };

    public async Task<HardwareInfo> DetectAsync(string pythonExecutable, CancellationToken cancellationToken,
        string? secondaryPythonExecutable = null)
    {
        string script = ResolveScriptPath();
        HardwareInfo? cpuFallback = null;
        foreach (string executable in CandidatePythonExecutables(pythonExecutable, secondaryPythonExecutable))
        {
            try
            {
                var start = new ProcessStartInfo(executable)
                {
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                start.ArgumentList.Add(script);
                using Process process = Process.Start(start)
                    ?? throw new InvalidOperationException($"Could not start '{executable}'.");
                Task<string> stdout = process.StandardOutput.ReadToEndAsync(cancellationToken);
                Task<string> stderr = process.StandardError.ReadToEndAsync(cancellationToken);
                await process.WaitForExitAsync(cancellationToken);
                string output = await stdout;
                string error = await stderr;
                if (process.ExitCode != 0)
                    throw new InvalidOperationException($"Hardware probe exited {process.ExitCode}: {error}");
                HardwareInfo? result = JsonSerializer.Deserialize<HardwareInfo>(output, JsonOptions);
                if (result is not null && !string.IsNullOrWhiteSpace(result.Backend))
                {
                    if (result.HasAccelerator)
                        return result;
                    cpuFallback ??= result;
                }
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception) { /* Try the next Python executable. */ }
        }

        if (cpuFallback is not null)
            return cpuFallback;
        string os = OperatingSystem.IsWindows() ? "Windows" : OperatingSystem.IsMacOS() ? "Darwin" : "Linux";
        string arch = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        return new HardwareInfo("cpu", os, arch, Environment.ProcessorCount, 0, []);
    }

    private static IEnumerable<string> CandidatePythonExecutables(string configured, string? secondary)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(configured) && seen.Add(configured)) yield return configured;
        if (!string.IsNullOrWhiteSpace(secondary) && seen.Add(secondary)) yield return secondary;
        string fallback = OperatingSystem.IsWindows() ? "python" : "python3";
        if (seen.Add(fallback)) yield return fallback;
        if (OperatingSystem.IsWindows() && seen.Add("py")) yield return "py";
    }

    private static string ResolveScriptPath()
    {
        string path = Path.GetFullPath("Infrastructure/Hardware/hardware_probe.py", AppContext.BaseDirectory);
        if (File.Exists(path)) return path;
        return Path.GetFullPath("Infrastructure/Hardware/hardware_probe.py", Directory.GetCurrentDirectory());
    }
}
