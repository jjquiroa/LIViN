using PromptCurator.Domain;

namespace PromptCurator.Infrastructure.Hardware;

public interface IHardwareRequirementValidator
{
    Task ValidateForStageAsync(PipelineStage stage, CancellationToken cancellationToken);
}
