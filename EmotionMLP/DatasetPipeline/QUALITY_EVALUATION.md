# Quality evaluation and review

`evaluation/independent-seed-cases.jsonl` contains 92 independently assigned candidate annotations across the canonical 65 labels. It includes single and multitarget phrases, short conversations, RPG/cyberpunk vocabulary, slang, sarcasm, ambiguity, retractions, advanced English, and comprehension profiles. Conversation expected labels apply only to the final visible message; preceding turns are context and future turns are prohibited. The written justifications are provisional annotation rationale, not human review.

Supply model predictions as JSONL with `sample_id`, `kind`, `expected_labels`, and `predicted_labels` (integer IDs). Conversation samples also carry the complete visible conversation, final target index, and target message. The evaluator reports precision, recall, F1, support per label, macro/micro F1, exact and subset accuracy, Hamming loss, false positives, false negatives, label confusions, and separate phrase/conversation and single/multitarget groups.

```bash
cd DatasetPipeline
python3 tools/quality_evaluation.py evaluation/predictions.jsonl \
  --report evaluation/quality-report.json \
  --human-review-export evaluation/human-review.jsonl
```

To classify the independent cases against an already prepared OpenAI-compatible endpoint, pass `--endpoint`, `--model`, and the exact model identity. The evaluator sends only the final visible conversation message and its preceding context.

```bash
python3 tools/quality_evaluation.py evaluation/independent-seed-cases.jsonl \
  --endpoint http://localhost:8000/v1 --model Qwen/Qwen3-0.6B \
  --model-identity 'Qwen/Qwen3-0.6B@<immutable-revision>;dtype=half;tp=1' \
  --predictions-output evaluation/predictions.jsonl \
  --report evaluation/quality-report.json --human-review-export evaluation/human-review.jsonl
```

The export has a stable sample ID, submitted target labels, original conversation, context, target, four comprehension variables, review corrections, ambiguity notes, status, reviewer, and timestamp. Machine predictions are omitted from the blind review packet. An exported candidate is always `unreviewed`; only rows explicitly marked `reviewed` with `human_corrected_labels` count as human ground truth. The initial suite is not 20 examples per label and contains no human-reviewed ground truth yet. Model-generated provisional annotations remain separate and cannot satisfy that requirement.

## Review and import

Reviewers edit a copy of the JSONL export. For every sample, set `review_status` to `reviewed`, provide `human_corrected_labels` as canonical integer IDs (an empty list is allowed for a genuine negative), and fill `reviewed_by` and `reviewed_at`. Add `ambiguity_or_insufficient_context` and `reviewer_explanation` when useful. Do not replace or fabricate sample IDs. The importer rejects unknown IDs, duplicate review rows, missing labels, invalid label IDs, and incomplete reviewer provenance.

```bash
python3 tools/quality_evaluation.py evaluation/predictions.jsonl \
  --review-import evaluation/human-review-completed.jsonl \
  --merged-output evaluation/human-reviewed-cases.jsonl
```

The import command only validates and merges annotation data. Run evaluation on the merged file with the production model's predictions and an explicit, reviewed threshold file. Threshold values are project acceptance decisions; the evaluator does not invent them or lower them to force a pass.

```json
{"minimum_positive_support_per_label":20,"minimum_macro_f1":0.0,"minimum_per_label_f1":0.0}
```

Replace the example metric values with approved project thresholds before evaluation. Zeroes are shown only to illustrate the JSON shape and are not a recommended quality bar.

```bash
python3 tools/quality_evaluation.py evaluation/human-reviewed-cases.jsonl \
  --acceptance-thresholds evaluation/approved-thresholds.json \
  --report evaluation/quality-report.json \
  --human-review-export evaluation/human-review-next-batch.jsonl
```

The report includes per-label positive support, precision, recall, F1, macro/micro measures, exact/subset accuracy, Hamming loss, errors, confusion pairs, reviewed phrase/conversation and single/multitarget groups, plus comprehension-profile slices. Conversation evaluation must target the final visible turn and may use only its preceding turns as context. Quality readiness stays pending until every label has at least 20 reviewed positive examples and configured thresholds pass.

Conversation quality (naturalness, consistency, turn-taking, continuity, retractations, context sufficiency, and leakage) requires human rubric scores. Current generated conversation judge scores are model-assisted evidence only, not ground truth.
