using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using PromptCurator.Configuration;
using PromptCurator.Domain;

namespace PromptCurator.Infrastructure.Hardware;

public interface IHardwareRequirementValidator
{
    Task ValidateForStageAsync(PipelineStage stage, CancellationToken cancellationToken);
}

/// <summary>Validates local serving only. Remote inference endpoints must not require a local accelerator.</summary>
public sealed class HardwareRequirementValidator(
    RuntimeProfile profile,
    HardwareInfo hardware,
    IOptions<VllmOptions> vllmOptions,
    ILogger<HardwareRequirementValidator> logger) : IHardwareRequirementValidator
{
    public Task ValidateForStageAsync(PipelineStage stage, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        bool permitted = stage == PipelineStage.Translate
            ? profile.AllowTranslation && profile.TranslationConcurrency > 0
            : profile.AllowCuration && profile.CurationConcurrency > 0;
        if (!permitted)
            throw new InvalidOperationException($"Hardware profile '{profile.Name}' does not permit stage '{stage}'.");

        if (!vllmOptions.Value.ManageLocalServer)
        {
            logger.LogInformation("Using a remote vLLM endpoint; local hardware accelerator validation is skipped.");
            return Task.CompletedTask;
        }
        if (profile.RequiresAccelerator && !hardware.HasAccelerator)
            throw new InvalidOperationException($"Profile '{profile.Name}' requires an accelerator, but detection returned '{hardware.Backend}'. Select --hardware cpu if CPU inference is intended.");
        if (profile.Name.Equals("tpu", StringComparison.OrdinalIgnoreCase) && hardware.Backend is not ("tpu" or "tpu-torch"))
            throw new InvalidOperationException($"The TPU profile was selected, but the detected backend is '{hardware.Backend}'.");
        if (profile.Name.Equals("gpu", StringComparison.OrdinalIgnoreCase) && hardware.Backend is not ("cuda" or "rocm" or "xpu" or "metal"))
            throw new InvalidOperationException($"The GPU profile was selected, but the detected backend is '{hardware.Backend}'.");
        if (hardware.Backend == "metal")
            throw new InvalidOperationException("Apple Silicon is detected, but its vLLM-Metal package/model compatibility must be configured separately. This project will not pretend a standard CUDA vLLM server can use Metal.");
        if (OperatingSystem.IsWindows())
            throw new InvalidOperationException("vLLM upstream is not native on Windows. Run this project inside WSL2/Linux for local vLLM.");

        logger.LogInformation("Local inference hardware validated: backend={Backend}; devices={Devices}; profile={Profile}.",
            hardware.Backend, hardware.DeviceCount, profile.Name);
        return Task.CompletedTask;
    }
}
