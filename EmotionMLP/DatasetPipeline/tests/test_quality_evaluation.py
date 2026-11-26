import importlib.util
import json
import pathlib
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).parents[1] / "tools" / "quality_evaluation.py"
SPEC = importlib.util.spec_from_file_location("quality_evaluation", SCRIPT)
quality = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quality)


class QualityEvaluationTests(unittest.TestCase):
    def test_multilabel_metrics_include_support_and_false_positives(self):
        rows = [
            {"sample_id": "a", "expected_labels": [0, 1], "predicted_labels": [0, 2]},
            {"sample_id": "b", "expected_labels": [3], "predicted_labels": [3]},
        ]
        report = quality.metrics(rows)
        self.assertEqual(3, report["per_label"]["0"]["support"] + report["per_label"]["1"]["support"] + report["per_label"]["3"]["support"])
        self.assertAlmostEqual(0.5, report["exact_match_accuracy"])
        self.assertEqual(1, len(report["false_positives"]))
        self.assertEqual(1, len(report["false_negatives"]))
        self.assertGreater(report["hamming_loss"], 0)

    def test_report_separates_phrase_conversation_and_target_cardinality(self):
        rows = [
            {"kind": "phrase", "expected_labels": [1], "predicted_labels": [1]},
            {"kind": "phrase", "expected_labels": [1, 2], "predicted_labels": [1]},
            {"kind": "conversation", "expected_labels": [2], "predicted_labels": [2]},
        ]
        report = quality.grouped_report(rows, "expected_labels", "predicted_labels")
        self.assertEqual(1, report["phrase.single_target"]["sample_count"])
        self.assertEqual(1, report["phrase.multitarget"]["sample_count"])
        self.assertEqual(1, report["conversation.single_target"]["sample_count"])

    def test_human_review_export_preserves_review_status_and_corrections(self):
        rows = [{"sample_id": "reviewed", "kind": "phrase", "text": "Hello", "expected_labels": [23],
                 "predicted_labels": [24], "human_corrected_labels": [23], "review_status": "reviewed",
                 "reviewed_by": "annotator", "reviewed_at": "2026-11-25T00:00:00Z"}]
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp) / "review.jsonl"
            quality.export_review(rows, out)
            exported = __import__("json").loads(out.read_text())
            self.assertEqual("reviewed", exported["review_status"])
            self.assertEqual([23], exported["human_corrections"])
            self.assertEqual("annotator", exported["reviewed_by"])

    def test_blind_review_export_hides_machine_predictions(self):
        rows = [{"sample_id": "blind-1", "kind": "phrase", "text": "hello", "expected_labels": [2], "predicted_labels": [3]}]
        with tempfile.TemporaryDirectory() as temp:
            out = pathlib.Path(temp) / "review.jsonl"
            quality.export_review(rows, out)
            exported = quality.load_jsonl(out)[0]
            self.assertEqual([2], exported["submitted_target_labels"])
            self.assertIsNone(exported["predicted_labels"])

    def test_review_import_validates_and_preserves_human_provenance(self):
        rows = [{"sample_id": "s1", "expected_labels": [0], "predicted_labels": [0]}]
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "review.jsonl"
            path.write_text(json.dumps({"sample_id": "s1", "review_status": "reviewed", "human_corrected_labels": [1], "reviewed_by": "reviewer-a", "reviewed_at": "2026-01-01T00:00:00Z"}) + "\n")
            self.assertEqual(1, quality.import_human_reviews(rows, path))
            self.assertEqual([1], rows[0]["human_corrected_labels"])
            self.assertEqual("reviewer-a", rows[0]["reviewed_by"])

    def test_review_import_rejects_unknown_ids_and_duplicate_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "review.jsonl"
            row = {"sample_id": "s1", "review_status": "reviewed", "human_corrected_labels": [], "reviewed_by": "a", "reviewed_at": "now"}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate review"):
                quality.import_human_reviews([{"sample_id": "s1"}], path)
            path.write_text(json.dumps({**row, "sample_id": "unknown"}) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown sample_id"):
                quality.import_human_reviews([{"sample_id": "s1"}], path)


if __name__ == "__main__": unittest.main()
