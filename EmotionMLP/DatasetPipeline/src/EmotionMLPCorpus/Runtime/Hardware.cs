using System.Diagnostics;
using System.Globalization;

namespace EmotionMLPCorpus.Runtime;

public enum ProcessorKind { CPU, GPU, TPU }
public enum ProviderKind { Auto, Ollama, Vllm, Torch }

/// <summary>A physical or runtime device. Configured, detected, initialized and active are distinct states.</summary>
public sealed record DeviceInfo(
    string Name,
    ProcessorKind Kind,
    double? MemoryGb,
    bool Detected,
    string Detail,
    string Id = "",
    double? AvailableMemoryGb = null,
    string? ComputeCapability = null,
    string? RuntimeVersion = null,
    bool Initialized = false,
    bool Active = false,
    bool Usable = true);

public sealed record HardwareSnapshot(
    IReadOnlyList<DeviceInfo> Devices,
    long RamGb,
    int LogicalCpus,
    IReadOnlyList<DeviceInfo>? ConfiguredDevices = null)
{
    public IReadOnlyList<DeviceInfo> Of(ProcessorKind kind) => Devices.Where(d => d.Kind == kind && d.Detected).ToArray();
    public IReadOnlyList<DeviceInfo> ConfiguredOf(ProcessorKind kind) => (ConfiguredDevices ?? []).Where(d => d.Kind == kind).ToArray();
}

public interface IHardwareProbe
{
    HardwareSnapshot Detect();
}

public static class HardwareDetector
{
    public static HardwareSnapshot Detect(string pythonExecutable = "python3") => new SystemHardwareProbe(pythonExecutable).Detect();

    private sealed class SystemHardwareProbe(string pythonExecutable) : IHardwareProbe
    {
        public HardwareSnapshot Detect()
        {
            var devices = new List<DeviceInfo>();
            var cpu = Environment.ProcessorCount;
            var ram = Math.Max(1, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024L * 1024 * 1024));
            if (OperatingSystem.IsLinux() || OperatingSystem.IsWindows())
            {
                // nvidia-smi reports each visible physical GPU independently. Its output is not
                // promoted to initialized/active; the ML worker must verify those states later.
                var query = Run("nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version --format=csv,noheader,nounits");
                foreach (var line in query.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    var p = line.Split(',').Select(x => x.Trim()).ToArray();
                    if (p.Length < 6 || !double.TryParse(p[3], CultureInfo.InvariantCulture, out var totalMb)) continue;
                    double? free = double.TryParse(p[4], CultureInfo.InvariantCulture, out var freeMb) ? freeMb / 1024d : null;
                    devices.Add(new(p[1], ProcessorKind.GPU, totalMb / 1024d, true,
                        $"nvidia-smi; driver {p[5]}", p[0], free, p[2], null, false, false,
                        p[2].Split('.').Length >= 2 && (int.TryParse(p[2].Split('.')[0], out var major) ? major > 7 || major == 7 && int.TryParse(p[2].Split('.')[1], out var minor) && minor >= 5 : false)));
                }
            }

            if (OperatingSystem.IsLinux())
            {
                // Query TorchTPU only. PyTorch/XLA is intentionally not the new TPU backend.
                var probe = Run(pythonExecutable, "-c \"import json,torch,torch_tpu; n=torch.accelerator.device_count() if torch.accelerator.is_available() else 0; print(json.dumps([{'id':str(i),'total':torch.accelerator.get_memory_info(i)[1]/2**30,'free':torch.accelerator.get_memory_info(i)[0]/2**30} for i in range(n)]))\"");
                try
                {
                    using var tpu = System.Text.Json.JsonDocument.Parse(probe);
                    foreach (var d in tpu.RootElement.EnumerateArray().Take(64))
                    {
                        var id = d.GetProperty("id").GetString() ?? "";
                        var total = d.GetProperty("total").GetDouble();
                        var free = d.GetProperty("free").GetDouble();
                        devices.Add(new($"TPU:{id}", ProcessorKind.TPU, total, true, "torch_tpu runtime reports per-device HBM; initialization not attempted", id, free));
                    }
                }
                catch { /* Missing/incompatible TorchTPU is not counted as detected hardware. */ }
            }

            if (OperatingSystem.IsMacOS() && System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64)
                devices.Add(new("Apple Metal", ProcessorKind.GPU, null, true, "Apple Silicon; not a CUDA device", "metal", null, null, null, false, false, false));
            return new(devices, ram, cpu);
        }

        private static string Run(string exe, string args)
        {
            try
            {
                using var process = Process.Start(new ProcessStartInfo(exe, args) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false });
                if (process is null) return "";
                var output = process.StandardOutput.ReadToEnd();
                process.WaitForExit(5000);
                return process.ExitCode == 0 ? output : "";
            }
            catch { return ""; }
        }
    }
}

public sealed record ResourceProfile(ProcessorKind RequestedKind, int RequestedCount, double RequestedMemoryGb, int EffectiveCount, double EffectiveMemoryGb, bool Adjusted, string Explanation)
{
    public double AggregateMemoryGb => EffectiveCount * EffectiveMemoryGb;

    public static ResourceProfile Resolve(ProcessorKind kind, int? count, double? memory, HardwareSnapshot actual)
    {
        var defaults = kind switch { ProcessorKind.CPU => (2, 16d), ProcessorKind.GPU => (2, 16d), _ => (8, 16d) };
        var requestedCount = Math.Max(1, count ?? defaults.Item1);
        var requestedMemory = Math.Max(0.1, memory ?? defaults.Item2);
        if (kind == ProcessorKind.CPU)
        {
            var effectiveCount = Math.Min(requestedCount, Math.Max(1, actual.LogicalCpus));
            var effectiveMemory = Math.Min(requestedMemory, Math.Max(1, actual.RamGb));
            return new(kind, requestedCount, requestedMemory, effectiveCount, effectiveMemory, effectiveCount != requestedCount || effectiveMemory != requestedMemory,
                $"Configured {requestedCount} CPU worker(s); host has {actual.LogicalCpus} logical CPUs and {actual.RamGb} GiB usable RAM.");
        }

        var detected = actual.Of(kind);
        if (detected.Count == 0)
            return new(kind, requestedCount, requestedMemory, 0, 0, true, $"Configured {requestedCount} {kind} device(s) at {requestedMemory:F1} GiB each; no usable {kind} device was detected. No inference will start.");

        var usable = detected.Count(d => d.Usable);
        var available = detected.Where(d => d.Usable).Select(d => d.MemoryGb ?? requestedMemory).DefaultIfEmpty(0).Min();
        var effective = Math.Min(requestedCount, usable);
        var perDevice = Math.Min(requestedMemory, available);
        var mismatch = requestedCount != detected.Count || effective != requestedCount || Math.Abs(requestedMemory - available) > 0.1;
        return new(kind, requestedCount, requestedMemory, effective, perDevice, mismatch,
            $"Configured {requestedCount} {kind} device(s) at {requestedMemory:F1} GiB each; detected {detected.Count}, usable {usable}; using {effective} x {perDevice:F1} GiB per device. Aggregate memory {effective * perDevice:F1} GiB is informational only.");
    }
}
