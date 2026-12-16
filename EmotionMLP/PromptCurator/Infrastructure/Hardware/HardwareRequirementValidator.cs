using Microsoft.Extensions.Logging;
using PromptCurator.Configuration;
using PromptCurator.Domain;
using PromptCurator.Infrastructure.HuggingFace;
using PromptCurator.Infrastructure.IO;

namespace PromptCurator.Infrastructure.Hardware;

/// <summary>
/// Confirms that the current worker runtime exposes a CUDA GPU or an XLA TPU when required.
/// The inference endpoint is checked separately because it may run on another host.
/// </summary>
public sealed class HardwareRequirementValidator(
    RuntimeProfile profile,
    HuggingFaceHubClient hub,
    TemporaryWorkspaceFactory workspaceFactory,
    ILogger<HardwareRequirementValidator> logger) : IHardwareRequirementValidator
{
    public async Task ValidateForStageAsync(PipelineStage stage, CancellationToken cancellationToken)
    {
        bool permitted = stage == PipelineStage.Translate
            ? profile.AllowTranslation && profile.TranslationConcurrency > 0
            : profile.AllowCuration && profile.CurationConcurrency > 0;
        if (!permitted)
            throw new InvalidOperationException(
                $"Hardware profile '{profile.Name}' does not permit stage '{stage}'. Select a configured GPU or TPU profile.");

        if (!profile.RequiresAccelerator)
            return;

        await using TemporaryWorkspace workspace = await workspaceFactory.CreateAsync(cancellationToken);
        string accelerator = await hub.DetectAcceleratorAsync(workspace, cancellationToken);
        if (accelerator is not ("gpu" or "tpu"))
            throw new InvalidOperationException(
                $"Stage '{stage}' requires a GPU or TPU, but the current Python runtime reports '{accelerator}'. " +
                "Select an accelerated runtime in the notebook/studio and ensure PyTorch (and torch_xla for TPU) is installed.");

        logger.LogInformation("Hardware requirement satisfied: stage={Stage}; accelerator={Accelerator}; profile={Profile}.",
            stage, accelerator, profile.Name);
    }
}

/// <summary>Creates a short-lived probe workspace without exposing a persistent path.</summary>
public sealed class TemporaryWorkspaceFactory(
    Microsoft.Extensions.Options.IOptions<PromptCurator.Configuration.DatasetOptions> options)
{
    public Task<TemporaryWorkspace> CreateAsync(CancellationToken cancellationToken) =>
        TemporaryWorkspace.CreateAsync(options.Value.TemporaryDirectory, cancellationToken);
}
