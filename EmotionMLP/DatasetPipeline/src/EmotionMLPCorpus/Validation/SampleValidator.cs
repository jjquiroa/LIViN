using EmotionMLPCorpus.Domain;
using EmotionMLPCorpus.Validation;

namespace EmotionMLPCorpus.Validation;

public sealed class SampleValidator(LabelCatalog catalog, ITextTokenizer tokenizer)
{
    private readonly HashSet<int> _valid = catalog.Labels.Select(x => x.Id).ToHashSet();
    public void Validate(SampleRecord s)
    {
        if (s.SchemaVersion != 1) throw new InvalidDataException("Unsupported schema version.");
        if (string.IsNullOrWhiteSpace(s.Id) || string.IsNullOrWhiteSpace(s.Text)) throw new InvalidDataException("Example ID and text must be nonempty.");
        if (!s.Comprehension.IsValid) throw new InvalidDataException("Comprehension values must be finite and in [0,1].");
        if (s.LabelIds.Length == 0 || s.LabelIds.Distinct().Count() != s.LabelIds.Length || s.LabelIds.Any(i => !_valid.Contains(i))) throw new InvalidDataException("Labels must be nonempty, unique, and canonical.");
        if (!s.LabelNames.SequenceEqual(s.LabelIds.Select(i => catalog.Labels[i].Name))) throw new InvalidDataException("Label IDs and names differ from canonical order.");
        if (s.Kind == "phrase")
        { if (TextIdentity.CharacterCount(s.Text) > 69) throw new InvalidDataException("Phrase exceeds 69 Unicode scalar values."); if (s.TokenCount != tokenizer.Count("classification: " + s.Text)) throw new InvalidDataException("Phrase tokenizer count does not match ModernBERT input serialization."); }
        else if (s.Kind == "conversation")
        {
            if (s.Turns.Count < 2 || s.Turns.Any(t => t.Speaker is not ("A" or "B")) || s.Turns.Zip(s.Turns.Skip(1)).Any(p => p.First.Speaker == p.Second.Speaker)) throw new InvalidDataException("Conversation must contain >=2 strictly alternating A/B turns.");
            if (s.Turns.Any(t => string.IsNullOrWhiteSpace(t.Text) || TextIdentity.CharacterCount(t.Text) > 69)) throw new InvalidDataException("Each conversation turn must contain 1-69 Unicode scalar values.");
            if (s.TargetSpeaker != s.Turns[^1].Speaker || s.Text != s.Turns[^1].Text) throw new InvalidDataException("Target must be exactly the final turn and speaker.");
            var serialized = string.Join("\n", s.Turns.Select(t => $"{t.Speaker}: {t.Text}"));
            var n = tokenizer.Count("classification: " + serialized);
            if (n > 99 || s.TokenCount != n) throw new InvalidDataException($"Conversation token count mismatch or exceeds 99: {n}.");
        }
        else throw new InvalidDataException($"Unknown record kind {s.Kind}.");
    }
}
