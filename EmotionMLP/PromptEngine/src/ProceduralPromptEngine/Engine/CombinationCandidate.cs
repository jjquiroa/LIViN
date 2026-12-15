using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

internal sealed record CombinationCandidate(
    World PrimaryWorld,
    World? SecondaryWorld,
    Character CharacterA,
    Character CharacterB,
    Location Location,
    Motive Motive,
    Dynamic Dynamic)
{
    public bool IsCrossover => SecondaryWorld is not null;
}
