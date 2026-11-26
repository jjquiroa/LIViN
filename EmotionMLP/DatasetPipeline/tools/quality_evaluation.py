#!/usr/bin/env python3
"""Evaluate multilabel annotations and export a human-review queue. No ML dependencies."""
import argparse
import collections
import json
import pathlib
import sys
import urllib.request
import urllib.error

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / "src/EmotionMLPCorpus/labels.json").read_text())


def load_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics(rows, truth_key="expected_labels", prediction_key="predicted_labels"):
    per_label = {}
    tp_total = fp_total = fn_total = hamming_errors = exact = 0
    confusion = collections.Counter()
    false_positives, false_negatives = [], []
    for label_id, label in enumerate(LABELS):
        tp = fp = fn = 0
        for row in rows:
            truth, pred = set(row.get(truth_key, [])), set(row.get(prediction_key, []))
            tp += label_id in truth and label_id in pred
            fp += label_id not in truth and label_id in pred
            fn += label_id in truth and label_id not in pred
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[str(label_id)] = {"label": label, "support": tp + fn, "predicted_support": tp + fp,
                                    "precision": precision, "recall": recall, "f1": f1}
        tp_total += tp; fp_total += fp; fn_total += fn
    for row in rows:
        truth, pred = set(row.get(truth_key, [])), set(row.get(prediction_key, []))
        exact += truth == pred
        hamming_errors += sum((label_id in truth) != (label_id in pred) for label_id in range(len(LABELS)))
        for label_id in pred - truth:
            false_positives.append({"sample_id": row.get("sample_id"), "label_id": label_id, "label": LABELS[label_id], "text": row.get("target_message", row.get("text", ""))})
        for label_id in truth - pred:
            false_negatives.append({"sample_id": row.get("sample_id"), "label_id": label_id, "label": LABELS[label_id], "text": row.get("target_message", row.get("text", ""))})
        for expected in truth:
            for predicted in pred:
                if expected != predicted:
                    confusion[f"{expected}->{predicted}"] += 1
    macro = sum(v["f1"] for v in per_label.values()) / len(LABELS)
    micro_p = tp_total / (tp_total + fp_total) if tp_total + fp_total else 0.0
    micro_r = tp_total / (tp_total + fn_total) if tp_total + fn_total else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    return {"sample_count": len(rows), "per_label": per_label, "macro_f1": macro, "micro_precision": micro_p,
            "micro_recall": micro_r, "micro_f1": micro_f1, "exact_match_accuracy": exact / len(rows) if rows else 0,
            "multilabel_subset_accuracy": exact / len(rows) if rows else 0,
            "hamming_loss": hamming_errors / (len(rows) * len(LABELS)) if rows else 0,
            "false_positives": false_positives, "false_negatives": false_negatives,
            "label_confusions": [{"expected_id": int(k.split("->")[0]), "predicted_id": int(k.split("->")[1]), "count": n}
                                  for k, n in confusion.most_common()]}


def grouped_report(rows, truth_key, prediction_key):
    groups = {}
    for kind in ("phrase", "conversation"):
        for cardinality in ("single_target", "multitarget"):
            selected = [r for r in rows if r.get("kind") == kind and
                        (len(r.get(truth_key, [])) > 1) == (cardinality == "multitarget")]
            groups[f"{kind}.{cardinality}"] = metrics(selected, truth_key, prediction_key)
    return groups


def comprehension_report(rows, truth_key, prediction_key):
    result = {}
    for profile in ("rpg", "cyberpunk", "internet", "advanced_english"):
        for band, low, high in (("low", 0.0, 1 / 3), ("medium", 1 / 3, 2 / 3), ("high", 2 / 3, 1.000001)):
            selected = []
            for row in rows:
                value = (row.get("comprehension") or {}).get(profile)
                if isinstance(value, (float, int)) and low <= value < high:
                    selected.append(row)
            result[f"{profile}.{band}"] = metrics(selected, truth_key, prediction_key)
    return result


def export_review(rows, path):
    result = []
    for row in rows:
        # The final visible message and its prefix are explicit. Future turns are never input to the evaluator.
        conversation = row.get("conversation", [])
        target = row.get("target_message") or (conversation[-1].get("text", "") if conversation else row.get("text", ""))
        context = conversation[:-1] if conversation else []
        result.append({"sample_id": row.get("sample_id"), "kind": row.get("kind", "phrase"),
                       "original_text_or_conversation": row.get("conversation", row.get("text", "")),
                       "context": context, "target_message": target,
                       # Predictions are deliberately omitted from the default review packet so
                       # they cannot anchor the first human annotation.
                       "submitted_target_labels": row.get("expected_labels", []),
                       "predicted_labels": None,
                       "comprehension": row.get("comprehension", {"rpg": None, "cyberpunk": None, "internet": None, "advanced_english": None}),
                       "model_identity": row.get("model_identity"), "human_corrections": row.get("human_corrected_labels", row.get("human_corrections")),
                       "ambiguity_or_insufficient_context": row.get("ambiguity_or_insufficient_context"),
                       "review_status": row.get("review_status", "unreviewed"),
                       "reviewed_by": row.get("reviewed_by"), "reviewed_at": row.get("reviewed_at"),
                       "justification": row.get("justification", "")})
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    coverage = collections.Counter(i for row in result for i in row["submitted_target_labels"])
    return {"exported": len(result), "reviewed": 0, "status": "candidate_export_only",
            "target_per_label": 20, "candidate_support_by_label": {str(i): coverage[i] for i in range(len(LABELS))},
            "labels_below_20_candidates": [i for i in range(len(LABELS)) if coverage[i] < 20]}


def import_human_reviews(rows, review_path):
    """Merge completed reviews by stable sample ID. Conflicting/duplicate submissions fail closed."""
    indexed = {row.get("sample_id"): row for row in rows}
    if None in indexed or len(indexed) != len(rows):
        raise ValueError("Input samples must have unique, nonempty stable sample_id values.")
    reviews = load_jsonl(review_path)
    seen = set()
    for review in reviews:
        sample_id = review.get("sample_id")
        if sample_id not in indexed:
            raise ValueError(f"Review references unknown sample_id: {sample_id!r}")
        if sample_id in seen:
            raise ValueError(f"Duplicate review for sample_id: {sample_id}")
        seen.add(sample_id)
        if review.get("review_status") != "reviewed":
            raise ValueError(f"Review {sample_id} is not marked reviewed.")
        labels = review.get("human_corrected_labels")
        if not isinstance(labels, list):
            raise ValueError(f"Review {sample_id} is missing human_corrected_labels.")
        if any(not isinstance(i, int) or i < 0 or i >= len(LABELS) for i in labels):
            raise ValueError(f"Review {sample_id} contains an unknown label ID.")
        if len(set(labels)) != len(labels):
            raise ValueError(f"Review {sample_id} contains duplicate label IDs.")
        if not review.get("reviewed_by") or not review.get("reviewed_at"):
            raise ValueError(f"Review {sample_id} must include reviewer identity and timestamp.")
        target = indexed[sample_id]
        target["human_corrected_labels"] = sorted(labels)
        target["review_status"] = "reviewed"
        target["reviewed_by"] = review["reviewed_by"]
        target["reviewed_at"] = review["reviewed_at"]
        target["ambiguity_or_insufficient_context"] = review.get("ambiguity_or_insufficient_context")
        target["reviewer_explanation"] = review.get("reviewer_explanation")
    return len(seen)


def infer_predictions(rows, endpoint, model, model_identity, api_key=None):
    label_text = ", ".join(f"{i}:{name}" for i, name in enumerate(LABELS))
    for row in rows:
        conversation = row.get("conversation", [])
        target = row.get("target_message") or (conversation[-1].get("text", "") if conversation else row.get("text", ""))
        context = conversation[:-1] if conversation else []
        prompt = (f"Classify only the target message into zero or more exact label IDs. Return JSON {{\"label_ids\":[integers]}}. "
                  f"Labels: {label_text}\nPreceding context only: {json.dumps(context, ensure_ascii=False)}\nTarget: {target}")
        body = json.dumps({"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}).encode()
        headers = {"Content-Type": "application/json"}
        if api_key: headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.loads(response.read())
        content = payload["choices"][0]["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end < start: raise ValueError(f"No JSON response for sample {row.get('sample_id')}")
        parsed = json.loads(content[start:end + 1])
        row["predicted_labels"] = sorted(set(parsed.get("label_ids", [])))
        row["model_identity"] = model_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="JSONL samples with expected_labels and predicted_labels")
    parser.add_argument("--report", default="quality-report.json")
    parser.add_argument("--human-review-export", default="human-review.jsonl")
    parser.add_argument("--model-generated-provisional", action="store_true",
                        help="Keep model-generated expected annotations separate from reviewed ground truth")
    parser.add_argument("--endpoint", help="Optional OpenAI-compatible base endpoint, for example http://localhost:8000/v1")
    parser.add_argument("--model", help="Served model name; requires --endpoint")
    parser.add_argument("--model-identity", help="Exact repository@revision and engine configuration to record")
    parser.add_argument("--predictions-output", help="Optional JSONL copy of input samples with model predictions attached")
    parser.add_argument("--api-key-env", help="Environment variable containing the endpoint API key")
    parser.add_argument("--review-import", help="Completed blind review JSONL to validate and import into the input sample set")
    parser.add_argument("--merged-output", help="Destination JSONL for imported reviews (required with --review-import)")
    parser.add_argument("--acceptance-thresholds", help="JSON containing reviewed-quality minimums; absent means thresholds are unconfigured and cannot pass")
    args = parser.parse_args()
    rows = load_jsonl(args.input)
    if args.review_import:
        if not args.merged_output: parser.error("--merged-output is required with --review-import")
        imported = import_human_reviews(rows, args.review_import)
        destination = pathlib.Path(args.merged_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        print(json.dumps({"merged_output": str(destination), "imported_reviews": imported}, indent=2))
        return
    for row in rows:
        if "human_corrected_labels" not in row and row.get("human_corrections") is not None:
            row["human_corrected_labels"] = row["human_corrections"]
    if args.endpoint:
        if not args.model: parser.error("--model is required when --endpoint is supplied")
        import os
        infer_predictions(rows, args.endpoint, args.model, args.model_identity or args.model,
                          os.environ.get(args.api_key_env) if args.api_key_env else None)
    if args.predictions_output:
        destination = pathlib.Path(args.predictions_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for row in rows:
        turns = row.get("conversation", [])
        if turns and row.get("target_turn_index", len(turns) - 1) != len(turns) - 1:
            raise ValueError("Conversation evaluation must target the final visible turn.")
        if any(i < 0 or i >= len(LABELS) for i in row.get("expected_labels", []) + row.get("predicted_labels", [])):
            raise ValueError("Label ID outside the canonical taxonomy.")
    review = export_review(rows, args.human_review_export)
    reviewed = [r for r in rows if r.get("review_status") == "reviewed" and r.get("human_corrected_labels") is not None]
    provisional = [r for r in rows if r not in reviewed]
    reviewed_support = {str(i): sum(i in r["human_corrected_labels"] for r in reviewed) for i in range(len(LABELS))}
    reviewed_metrics = metrics(reviewed, "human_corrected_labels", "predicted_labels")
    thresholds = json.loads(pathlib.Path(args.acceptance_thresholds).read_text()) if args.acceptance_thresholds else None
    threshold_support = int((thresholds or {}).get("minimum_positive_support_per_label", 20))
    support_ok = bool(reviewed) and all(n >= threshold_support for n in reviewed_support.values())
    thresholds_passed = bool(thresholds and support_ok and
        reviewed_metrics["macro_f1"] >= float(thresholds["minimum_macro_f1"]) and
        all(value["f1"] >= float(thresholds["minimum_per_label_f1"]) for value in reviewed_metrics["per_label"].values()))
    report = {"schema_version": 1, "sample_source": "model_generated_provisional" if args.model_generated_provisional else "independently_authored_or_imported",
              "ground_truth_status": "human_reviewed" if reviewed else "no_human_reviewed_ground_truth",
              "reviewed_ground_truth": reviewed_metrics,
              "human_review_support_by_label": reviewed_support,
              "human_review_labels_below_20": [int(i) for i, count in reviewed_support.items() if count < 20],
              "configured_acceptance_thresholds": thresholds,
              "thresholds_passed": thresholds_passed,
              "quality_thresholds": {"minimum_reviewed_positive_support_per_label": threshold_support, "passed": thresholds_passed},
              "provisional_annotations": metrics(provisional, "expected_labels", "predicted_labels"),
              "by_kind_and_target_cardinality": grouped_report(rows, "expected_labels", "predicted_labels"),
              "reviewed_by_kind_and_target_cardinality": grouped_report(reviewed, "human_corrected_labels", "predicted_labels"),
              "reviewed_by_comprehension_profile": comprehension_report(reviewed, "human_corrected_labels", "predicted_labels"),
              "human_review_export": review, "human_review_export_path": args.human_review_export,
              "conversation_protocol": "only final visible turn and preceding context; future turns rejected"}
    pathlib.Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": args.report, "human_review_export": args.human_review_export,
                      "human_reviewed_samples": len(reviewed), "candidate_samples": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
