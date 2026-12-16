using System.Diagnostics;

namespace PromptCurator.Infrastructure.Hardware;

internal static class ExternalProcess
{
    public static async Task RunAsync(string fileName, IEnumerable<string> arguments,
        IReadOnlyDictionary<string, string?>? environment, CancellationToken cancellationToken)
    {
        var start = new ProcessStartInfo(fileName)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        foreach (string arg in arguments) start.ArgumentList.Add(arg);
        if (environment is not null)
            foreach (var pair in environment) start.Environment[pair.Key] = pair.Value;

        using Process process = Process.Start(start)
            ?? throw new InvalidOperationException($"Could not start process '{fileName}'.");
        Task stdout = PumpAsync(process.StandardOutput, Console.Out, cancellationToken);
        Task stderr = PumpAsync(process.StandardError, Console.Error, cancellationToken);
        try
        {
            await process.WaitForExitAsync(cancellationToken);
            await Task.WhenAll(stdout, stderr);
        }
        catch (OperationCanceledException)
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            throw;
        }
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"Process '{fileName}' exited with code {process.ExitCode}.");
    }

    private static async Task PumpAsync(StreamReader reader, TextWriter writer, CancellationToken cancellationToken)
    {
        while (true)
        {
            string? line = await reader.ReadLineAsync(cancellationToken);
            if (line is null) break;
            await writer.WriteLineAsync(line);
        }
    }
}
