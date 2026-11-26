using EmotionMLPCorpus.Domain;

namespace EmotionMLPCorpus.Generation;

public sealed class QuotaPlanner(LabelCatalog catalog, int minimum = 32222, double multiRatio = .65, ulong seed = 271828)
{
    private readonly long[] _counts = new long[catalog.Labels.Count];
    private long _single, _multi;
    private readonly Random _random = new(unchecked((int)seed));
    public IReadOnlyList<long> Counts => _counts;
    public long SingleCount => _single;
    public long MultiCount => _multi;
    public long[] Deficits() => _counts.Select(x => Math.Max(0, minimum - x)).ToArray();
    public bool QuotasMet => _counts.All(x => x >= minimum);
    public int[] ChooseTargetLabels(int count, bool? forceMulti = null)
    {
        if (count < 1 || count > catalog.Labels.Count) throw new ArgumentOutOfRangeException(nameof(count));
        if (forceMulti == true && count < 2) count = 2;
        if (forceMulti == false) count = 1;
        var selected = new List<int>();
        while (selected.Count < count)
        {
            // Weight only unmet quota, then use a small exploration floor to avoid lock-in.
            var weights = _counts.Select(c => Math.Max(1d, minimum - c)).ToArray();
            foreach (var i in selected) weights[i] = 0;
            var sum = weights.Sum(); var pick = _random.NextDouble() * sum;
            for (var i = 0; i < weights.Length; i++) { pick -= weights[i]; if (pick <= 0) { selected.Add(i); break; } }
        }
        return selected.ToArray();
    }
    public bool SampleMultitarget() => _random.NextDouble() < multiRatio;
    public void Record(SampleRecord sample)
    {
        foreach (var id in sample.LabelIds) { if (id < 0 || id >= _counts.Length) throw new InvalidDataException($"Unknown label id {id}"); _counts[id]++; }
        if (sample.IsMultitarget) _multi++; else _single++;
    }
    public void Restore(int[] ids, bool multi)
    { foreach (var id in ids) if (id >= 0 && id < _counts.Length) _counts[id]++; if (multi) _multi++; else _single++; }
    public object Snapshot() => new { minimumPerLabel = minimum, counts = catalog.Labels.Select((x, i) => new { x.Id, x.Name, active = _counts[i], deficit = Math.Max(0, minimum - _counts[i]) }), singleTarget = _single, multiTarget = _multi, requestedMultiRatio = multiRatio, observedMultiRatio = _single + _multi == 0 ? 0 : (double)_multi / (_single + _multi) };
}

public sealed class ComprehensionSampler(ulong seed)
{
    private readonly Random _random = new(unchecked((int)seed));
    private long _next;
    public Comprehension Next()
    {
        var n = _next++;
        // Explicit deterministic strata: low/medium/high, balanced, decisive winners,
        // near ties, low absolute winner, and hard domain-specific vocabulary cases.
        var mode = n % 8;
        float[] v = mode switch
        {
            0 => [Draw(.02f, .28f), Draw(.02f, .28f), Draw(.02f, .28f), Draw(.02f, .28f)],
            1 => [Draw(.38f, .62f), Draw(.38f, .62f), Draw(.38f, .62f), Draw(.38f, .62f)],
            2 => [Draw(.72f, .99f), Draw(.72f, .99f), Draw(.72f, .99f), Draw(.72f, .99f)],
            3 => [Draw(.1f, .9f), Draw(.1f, .9f), Draw(.1f, .9f), Draw(.1f, .9f)],
            4 => Winner(.72f, .99f, .10f, .55f),
            5 => Winner(.22f, .42f, .02f, .18f),
            6 => NearTie(),
            _ => Winner(.18f, .30f, .02f, .15f)
        };
        return new(v[0], v[1], v[2], v[3]);
    }
    private float Draw(float min, float max) => min + (float)_random.NextDouble() * (max - min);
    private float[] Winner(float winMin, float winMax, float otherMin, float otherMax) { var a = Enumerable.Range(0, 4).Select(_ => Draw(otherMin, otherMax)).ToArray(); a[_random.Next(4)] = Draw(winMin, winMax); return a; }
    private float[] NearTie() { var basis = Draw(.15f, .92f); return Enumerable.Range(0, 4).Select(_ => Math.Clamp(basis + Draw(-.035f, .035f), 0, 1)).ToArray(); }
}

public sealed record Scenario(string PersonaA, string PersonaB, string Relation, string Place, string Situation, string MotiveA, string MotiveB, string Register, string Domain, string Complexity);
public sealed class ScenarioComposer(ulong seed)
{
    private readonly Random _random = new(unchecked((int)seed));
    private static readonly string[] A = ["an impatient archivist", "a stranded noble", "a rookie game master", "a night-shift moderator", "a meticulous systems engineer", "a worried friend", "a smug city official", "a retired space courier", "a skeptical journalist", "a shy botanist"];
    private static readonly string[] B = ["a calm old pirate", "their blunt sibling", "a rival guild leader", "a dry-witted moderator", "a streetwise mechanic", "a patient analyst", "a nervous witness", "a veteran role-player", "a principled organizer", "a curious stranger"];
    private static readonly string[] Relations = ["old friends", "uneasy allies", "strangers with competing goals", "siblings", "negotiating partners", "rivals who respect each other", "moderator and regular", "captain and passenger"];
    private static readonly string[] Places = ["on a rain-soaked ferry", "in a crowded help channel", "beside a stalled rover", "at a late-night diner", "in a half-built fantasy keep", "under neon market signs", "in a quiet archive", "outside a council chamber", "during a tabletop session", "in a noisy station lounge"];
    private static readonly string[] Events = ["a promise was misunderstood", "a crucial item has gone missing", "someone posted an ambiguous message", "their plans suddenly conflict", "a rumor is spreading", "a deadline moved forward", "a risky choice needs agreement", "an apology may be overdue", "someone needs a way out", "a strange word has two plausible meanings"];
    private static readonly string[] Motives = ["wants a direct answer", "is hiding embarrassment", "needs help but hates asking", "wants to de-escalate", "is testing the other person's trust", "wants credit for the idea", "is worried about a friend", "wants to correct a false assumption", "is trying to leave", "wants to keep the group together"];
    private static readonly string[] Registers = ["terse chat slang with one natural typo", "careful formal English", "dry sarcasm", "warm informal speech", "advanced, precise English", "RPG table jargon", "cyberpunk street slang", "internet shorthand", "an interrupted, unfinished thought", "plain conversational English"];
    public Scenario Next(string domain, int labelId)
    {
        var place = Pick(Places); var situation = Pick(Events);
        if (domain == "cyberpunk") place = Pick(["under neon market signs", "in a crowded megacity transit hub", "inside a rain-damaged courier skiff"]);
        if (domain == "rpg") place = Pick(["in a half-built fantasy keep", "during a tabletop session", "at a guild quest briefing"]);
        if (domain == "internet") place = Pick(["in a crowded help channel", "inside a fast-moving game chat", "in a small community forum"]);
        var register = domain switch { "cyberpunk" => Pick(["cyberpunk street slang", "careful formal English", "terse chat with one natural typo"]), "rpg" => Pick(["RPG table jargon", "plain conversational English", "formal negotiation speech"]), "internet" => Pick(["internet shorthand", "slang with one natural typo", "dry sarcasm in a community chat"]), "advanced English" => Pick(["advanced, precise English", "careful formal English", "subtle, indirect phrasing"]), _ => Pick(Registers) };
        return new(Pick(A), Pick(B), Pick(Relations), place, situation, Pick(Motives), Pick(Motives), register, domain, $"label-{labelId}");
    }
    public Scenario NextCollision(string domain, int labelId) => new(Pick(A), Pick(B), Pick(Relations), domain switch { "cyberpunk" => "a neon-lit transit platform", "rpg" => "a guild quest briefing", "internet" => "a fast-moving community chat", _ => "a quiet planning room" }, "The word delta appears with deliberately sparse disambiguating context", Pick(Motives), Pick(Motives), Pick(Registers), domain, $"collision-label-{labelId}");
    public string ToPrompt(Scenario s, int[] targets, LabelCatalog labels, Comprehension c, bool conversation)
    {
        var collision = s.Situation.Contains("word delta", StringComparison.OrdinalIgnoreCase) ? " Include the ambiguous word 'delta' naturally in the target message without explaining it. Use the context and the relative RPG/cyberpunk/internet/advanced-English scores together; a high relative winner should bias interpretation, near ties should use context, and a low absolute score may leave specialized usage unknown. Do not force an interpretation or labels." : "";
        return $"Write one {(conversation ? "natural two-person English conversation" : "standalone English chat utterance")}. Context: {s.PersonaA} and {s.PersonaB} are {s.Relation}; {s.Place}. {s.Situation}. A {s.MotiveA}; B {s.MotiveB}. Register: {s.Register}. Domain focus: {s.Domain}. Target semantics to genuinely express: {string.Join(", ", targets.Select(i => labels.Labels[i].Name))}. Comprehension profile in rpg/cyberpunk/internet/advanced English order: {c.Rpg:F2}/{c.Cyberpunk:F2}/{c.Internet:F2}/{c.AdvancedEnglish:F2}; use ambiguous domain vocabulary only if context/profile supports it. {collision} Do not force incompatible labels. English only; return JSON, no commentary. For a conversation, alternate speaker A/B strictly and keep every intervention <=69 Unicode characters. Keep total conversation under 99 tokens of the configured consumer tokenizer; aim for 2-6 turns. Label only the final turn with the preceding visible context. Avoid boilerplate and vary structure.";
    }
    private string Pick(string[] values) => values[_random.Next(values.Length)];
}
