import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parents[1]


class ProductionReadinessTests(unittest.TestCase):
    def test_missing_hardware_and_human_review_never_pass_production(self):
        with tempfile.TemporaryDirectory() as temp:
            report = pathlib.Path(temp) / "readiness.json"
            result = subprocess.run([sys.executable, str(ROOT / "tools/production_readiness.py"),
                                     "--root", str(ROOT), "--tests-passed", "--release-build-passed",
                                     "--report", str(report)], capture_output=True, text=True, check=True)
            data = json.loads(report.read_text())
            self.assertEqual("NOT_PRODUCTION_READY", data["overall"])
            self.assertEqual("NOT_READY", data["status"])
            self.assertFalse(data["production_approved"])
            self.assertTrue(data["evidence"]["adaptive_scheduler"]["integrated"])
            self.assertFalse(data["evidence"]["adaptive_scheduler"]["passed"])
            self.assertFalse(data["evidence"]["stage_isolation"]["passed"])
            self.assertFalse(data["evidence"]["initialization_failure_quarantine"]["passed"])
            self.assertEqual("PENDING_PHYSICAL_TEST_OR_RESOURCE_MEASUREMENTS", data["readiness"]["hardware"])
            self.assertEqual("PENDING_PHYSICAL_TEST_OR_RESOURCE_MEASUREMENTS", data["readiness"]["gpu"])
            self.assertEqual("PENDING_PHYSICAL_TEST_OR_RESOURCE_MEASUREMENTS", data["readiness"]["tpu"])
            self.assertEqual("GPU", data["readiness"]["production_backend"])
            self.assertEqual("PENDING_REMOTE_VERIFICATION", data["readiness"]["backup"])
            self.assertIn("human_review", data["missing_critical_evidence"])
            self.assertIn("hardware_execution", data["missing_critical_evidence"])


if __name__ == "__main__": unittest.main()
