using System.Text;
using ProceduralPromptEngine.Domain;

namespace ProceduralPromptEngine.Engine;

internal static class PromptRenderer
{
    public static string Render(CombinationCandidate candidate)
    {
        var builder = new StringBuilder(900);
        //builder.AppendLine("INSTRUCCIÓN: Genera una conversación original, natural y coherente con el contexto siguiente.");
        builder.Append("Mundo principal: ").AppendLine(candidate.PrimaryWorld.Name);

        if (candidate.SecondaryWorld is not null)
        {
            builder.Append("Segundo mundo: ").AppendLine(candidate.SecondaryWorld.Name);
            builder.AppendLine("Tipo de encuentro: crossover entre realidades distintas. No conviertas la diferencia de mundos en una simple referencia decorativa.");
        }
        else
        {
            builder.AppendLine("Tipo de encuentro: conversación dentro de un mismo mundo.");
        }

        builder.AppendLine();
        builder.AppendLine("PARTICIPANTES");
        builder.Append("Personaje A — ").Append(candidate.CharacterA.Name)
            .Append(": ").AppendLine(candidate.CharacterA.PromptText);

        var characterBWorld = candidate.SecondaryWorld?.Name ?? candidate.PrimaryWorld.Name;
        builder.Append("Personaje B — ").Append(candidate.CharacterB.Name)
            .Append(" [").Append(characterBWorld).Append("]:")
            .Append(' ').AppendLine(candidate.CharacterB.PromptText);

        builder.AppendLine();
        builder.AppendLine("SITUACIÓN");
        builder.Append("Lugar — ").Append(candidate.Location.Name).Append(": ")
            .AppendLine(candidate.Location.PromptText);
        builder.Append("Motivo — ").Append(candidate.Motive.Name).Append(": ")
            .AppendLine(candidate.Motive.PromptText);

        builder.AppendLine();
        builder.AppendLine("DINÁMICA DE LA CONVERSACIÓN");
        var dynamicText = candidate.IsCrossover
            ? candidate.Dynamic.CrossoverPromptText!
            : candidate.Dynamic.PromptText;
        builder.Append(candidate.Dynamic.Name).Append(": ").AppendLine(dynamicText);

        builder.AppendLine();
        //builder.AppendLine("CRITERIOS DE ESCRITURA");
        //builder.AppendLine("- Conserva la voz, conocimientos, límites y objetivos propios de cada personaje.");
        //builder.AppendLine("- Haz que la conversación avance mediante respuestas relacionadas entre sí, no mediante monólogos inconexos.");
        //builder.AppendLine("- No introduzcas información que los personajes no podrían conocer.");

        builder.AppendLine("- Registro del mundo principal: ").AppendLine(candidate.PrimaryWorld.LanguageGuide);
        if (candidate.SecondaryWorld is not null)
        {
            builder.AppendLine("- Registro del segundo mundo: ").AppendLine(candidate.SecondaryWorld.LanguageGuide);
            builder.AppendLine("- Cada personaje conserva el registro lingüístico de su mundo; no uniformes las voces por conveniencia.");
        }

        builder.Append("- La conversación debe desarrollar el motivo: ").Append(candidate.Motive.Name).AppendLine(".");

        return builder.ToString().TrimEnd();
    }
}
