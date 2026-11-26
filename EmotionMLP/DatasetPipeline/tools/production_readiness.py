#!/usr/bin/env python3
"""Conservative evidence aggregator. Missing evidence remains pending and blocks production."""
import argparse
import json
import pathlib
import subprocess
from datetime import datetime, timezone


def evidence(path):
    return json.loads(path.read_text()) if path and path.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--report", default="production-readiness-report.json")
    p.add_argument("--production-backend", choices=("GPU", "TPU"), default="GPU",
                   help="Hardware backend selected for the intended production run; GPU and TPU evidence is still reported independently")
    p.add_argument("--hardware-report", help="One actual GPU or TPU smoke report; mock telemetry is never hardware evidence")
    p.add_argument("--gpu-report", help="Actual managed GPU smoke report")
    p.add_argument("--tpu-report", help="Actual managed TPU smoke report")
    p.add_argument("--quality-report")
    p.add_argument("--pilot-report")
    p.add_argument("--backup-report")
    p.add_argument("--model-compatibility-report")
    p.add_argument("--failure-injection-report", help="CPU failure-injection evidence covering SQLite, Parquet, manifests, remote backup, and process restarts")
    p.add_argument("--tests-passed", action="store_true", help="Set only after recording successful CPU test output")
    p.add_argument("--mock-tests-passed", action="store_true", help="Set only after recording successful mock backend tests")
    p.add_argument("--release-build-passed", action="store_true", help="Set only after recording successful Release build output")
    p.add_argument("--dotnet-test-count", type=int, help="Observed passing .NET test count from this verification run")
    p.add_argument("--python-test-count", type=int, help="Observed passing Python test count from this verification run")
    a = p.parse_args()
    root = pathlib.Path(a.root).resolve()
    hardware, gpu, tpu, quality, pilot, backup, compatibility, crash = [evidence(pathlib.Path(x) if x else None) for x in
        (a.hardware_report, a.gpu_report, a.tpu_report, a.quality_report, a.pilot_report, a.backup_report, a.model_compatibility_report, a.failure_injection_report)]
    hardware_reports = [item for item in (hardware, gpu, tpu) if item]
    ledger = root / "request-ledger.sqlite"
    eval_rows = root / "evaluation/independent-seed-cases.jsonl"
    label_count = len(json.loads((root / "src/EmotionMLPCorpus/labels.json").read_text()))
    generation_source = (root / "src/EmotionMLPCorpus/Generation/GenerationEngine.cs").read_text()
    ledger_source = (root / "src/EmotionMLPCorpus/Persistence/RequestLedger.cs").read_text()
    backend_source = (root / "tools/backend_runtime.py").read_text()
    backup_queue_source = (root / "src/EmotionMLPCorpus/Persistence/RemoteBackupQueue.cs").read_text() if (root / "src/EmotionMLPCorpus/Persistence/RemoteBackupQueue.cs").exists() else ""
    stage_implemented = all(token in generation_source for token in ("Channel<ClassificationWork>", "Channel<VerificationWork>", "Channel<PersistenceWork>", "ClassificationWorkerAsync", "VerificationWorkerAsync", "PersistenceWorkerAsync"))
    quarantine_implemented = all(token in ledger_source for token in ("engine_quarantine", "RecordPermanentEngineFailureAsync", "ResetEngineQuarantineAsync"))
    tpu_profile_implemented = all(token in backend_source for token in ("/start_profile", "/stop_profile", "*.xplane.pb", "rank_trace_artifacts"))
    crash_checks = ("sqlite_process_restart", "parquet_interruptions", "manifest_reconciliation", "remote_backup_failures", "separate_process_restart")
    crash_recovery_passed = bool(crash and all(crash.get("checks", {}).get(name, {}).get("passed") is True for name in crash_checks))
    crash_results = {name: (crash.get("checks", {}).get(name, {}).get("status", "not_tested") if crash else "not_tested") for name in crash_checks}
    trace_analysis_implemented = all(token in backend_source for token in ("def analyze_xplane", "def collect_tpu_profile_evidence", "traceEvents", "missing_rank_ids", "synthetic_session"))
    def physical_pass(report, processor):
        if not report or report.get("processor", report.get("backendTelemetry", {}).get("processor")) != processor:
            return False
        telemetry = report.get("backendTelemetry") or {}
        if processor == "GPU":
            routes = telemetry.get("request_routes", [])
            successful = [route for route in routes if route.get("response_success") is True and route.get("gpu_uuid")]
            return (report.get("hardware_execution_proven", report.get("hardwareExecutionProven")) is True and
                    report.get("responses_valid", report.get("responsesValid")) is True and
                    len({route.get("gpu_uuid") for route in successful}) >= 2)
        return (report.get("tpu_distributed_execution_proven") is True and
                report.get("responses_valid", report.get("responsesValid")) is True)
    gpu_proven = physical_pass(gpu or hardware, "GPU")
    tpu_proven = physical_pass(tpu or hardware, "TPU")
    selected_hardware_proven = gpu_proven if a.production_backend == "GPU" else tpu_proven
    gpu_evidence = gpu or (hardware if hardware and hardware.get("processor") == "GPU" else None)
    tpu_evidence = tpu or (hardware if hardware and hardware.get("processor") == "TPU" else None)
    selected_evidence = gpu_evidence if a.production_backend == "GPU" else tpu_evidence
    reviewed_count = int((quality or {}).get("reviewed_ground_truth", {}).get("sample_count", 0))
    min_review_support = int((quality or {}).get("quality_thresholds", {}).get("minimum_reviewed_positive_support_per_label", 20))
    quality_reviewed = bool(reviewed_count >= 20 and all(v.get("support", 0) >= min_review_support for v in
        (quality or {}).get("reviewed_ground_truth", {}).get("per_label", {}).values()))
    checks = {
        "ledger_implementation": {"implemented": ledger.exists() or (root / "src/EmotionMLPCorpus/Persistence/RequestLedger.cs").exists(), "runtime_evidence": ledger.exists()},
        "independent_evaluation_dataset": {"implemented": eval_rows.exists(), "examples": sum(1 for _ in eval_rows.open()) if eval_rows.exists() else 0, "all_65_labels": label_count == 65},
        "human_review": {"implemented": True, "reviewed_samples": reviewed_count, "passed": quality_reviewed},
        "unit_tests": {"passed": a.tests_passed},
        "mock_tests": {"passed": a.mock_tests_passed},
        "release_build": {"passed": a.release_build_passed},
        "adaptive_scheduler": {"implemented": True, "integrated": True, "passed": bool(stage_implemented and a.tests_passed and a.mock_tests_passed),
                               "live_role_concurrency": True, "shared_submission_window": True,
                               "stage_isolation": stage_implemented, "passed_tests": a.mock_tests_passed,
                               "detail": "Generation uses adaptive role gates; bounded classification, verification and persistence workers are integrated. Queue capacities are independently configured per run; persistence worker concurrency remains one."},
        "stage_isolation": {"implemented": stage_implemented, "passed": bool(stage_implemented and a.tests_passed and a.mock_tests_passed),
                            "detail": "GenerationEngine owns separate bounded classification, verification and persistence channels; structural validation, dedupe and durable checkpoint insertion run in persistence workers. Stage responses replay by stable ledger request IDs."},
        "typed_backend_errors": {"implemented": (root / "src/EmotionMLPCorpus/Inference/BackendErrors.cs").exists(),
                                 "passed": a.mock_tests_passed,
                                 "detail": "Unknown backend codes remain explicit; runtime-specific accelerator codes depend on backend evidence."},
        "initialization_failure_quarantine": {"implemented": quarantine_implemented, "passed": bool(quarantine_implemented and a.tests_passed and a.mock_tests_passed),
                                              "detail": "SQLite stores canonical engine failures and operator reset timestamps. Only structured permanent startup failures are quarantined; unknown startup failures remain unclassified."},
        "request_replay": {"implemented": (root / "src/EmotionMLPCorpus/Persistence/RequestLedger.cs").exists(), "passed": a.tests_passed},
        "idempotent_persistence": {"implemented": (root / "src/EmotionMLPCorpus/Persistence/CheckpointStore.cs").exists(), "passed": a.tests_passed},
        "remote_backup_queue": {"implemented": "Channel<byte>" in backup_queue_source and "CompleteAndDrainAsync" in backup_queue_source,
            "passed": bool(a.tests_passed and "RemoteBackupQueueDoesNotBlockLocalEnqueueAndDrainsBeforeShutdown" in (root / "tests/EmotionMLPCorpus.Tests/ReadinessTests.cs").read_text()),
            "detail": "Remote sync runs on a bounded background queue; local batches remain committed if upload fails."},
        "crash_recovery_failure_injection": {"implemented": True, "passed": crash_recovery_passed,
            "evidence_file_supplied": crash is not None, "required_checks": list(crash_checks), "checks": crash_results,
            "detail": "Requires explicit failure-injection report evidence for SQLite, Parquet, manifest, mocked remote backup, and a separate-process restart."},
        "tpu_instrumentation": {"implemented": tpu_profile_implemented, "passed": bool(tpu_profile_implemented and a.mock_tests_passed),
                                "profiler": "vLLM TorchTPU server-side torch profiler endpoints; worker XPlane and Chrome trace artifacts",
                                "rank_to_device": "not exposed by the supervisor API",
                                "physical_chip_id": "not exposed; device ordinals are not physical IDs",
                                "peak_per_chip_hbm": "not exposed; free/total device inventory retained separately"},
        "tpu_trace_analysis": {"implemented": trace_analysis_implemented, "passed": bool(trace_analysis_implemented and a.mock_tests_passed),
                               "synthetic_trace_tests": a.mock_tests_passed, "physical_evidence_from_synthetic": False,
                               "xplane_parser": "optional TensorFlow-generated XSpace protobuf in requirements-tpu-diagnostics.txt",
                               "chrome_parser": "gzip/plain Chrome Trace Event JSON contents"},
        "shutdown_recovery": {"implemented": "CompleteAndDrainAsync" in backup_queue_source and "shutdown-drain-seconds" in (root / "src/EmotionMLPCorpus/Program.cs").read_text(),
                              "status": "passed" if (a.tests_passed and "ShutdownDeadlineCancelsBlockedWorkersAndLeavesRequestsRecoverable" in (root / "tests/EmotionMLPCorpus.Tests/PipelineTests.cs").read_text()) else "not_tested",
                              "passed": bool(a.tests_passed and "CancellationStopsProducerThenDrainsQueuedStagesBeforeReturning" in (root / "tests/EmotionMLPCorpus.Tests/PipelineTests.cs").read_text() and "ShutdownDeadlineCancelsBlockedWorkersAndLeavesRequestsRecoverable" in (root / "tests/EmotionMLPCorpus.Tests/PipelineTests.cs").read_text()),
                              "successful_queue_drain": bool(a.tests_passed and "RemoteBackupQueueDoesNotBlockLocalEnqueueAndDrainsBeforeShutdown" in (root / "tests/EmotionMLPCorpus.Tests/ReadinessTests.cs").read_text()),
                              "cancellation_pending_work_recovery": bool(a.tests_passed),
                              "configurable_generation_drain_deadline": "--shutdown-drain-seconds; deadline cancellation preserves remaining ledger work for restart"},
        "hardware_execution": {"passed": selected_hardware_proven, "selected_backend": a.production_backend,
                                "gpu_passed": gpu_proven, "tpu_passed": tpu_proven,
                                "gpu_report_supplied": gpu is not None or bool(hardware and hardware.get("processor") == "GPU"),
                                "tpu_report_supplied": tpu is not None or bool(hardware and hardware.get("processor") == "TPU")},
        "production_model_validation": {"passed": bool(selected_evidence and selected_evidence.get("intended_production_model") is True)},
        "model_compatibility": {"passed": bool(compatibility and compatibility.get("compatible") is True)},
        "resource_measurements": {"passed": bool(
            (gpu_proven and gpu_evidence and len((gpu_evidence.get("backendTelemetry") or {}).get("detected_hardware", {}).get("gpu", {}).get("devices", [])) >= 2)
            if a.production_backend == "GPU" else
            (tpu_proven and tpu_evidence and len((tpu_evidence.get("backendTelemetry") or {}).get("detected_hardware", {}).get("tpu", {}).get("devices", [])) == 8)),
            "gpu_topology_and_execution_passed": bool(gpu_proven and gpu_evidence and len((gpu_evidence.get("backendTelemetry") or {}).get("detected_hardware", {}).get("gpu", {}).get("devices", [])) >= 2),
            "tpu_topology_and_execution_passed": bool(tpu_proven and tpu_evidence and len((tpu_evidence.get("backendTelemetry") or {}).get("detected_hardware", {}).get("tpu", {}).get("devices", [])) == 8),
            "gpu_peak_allocated_memory": "pending_runtime_exposure" if gpu else "pending_hardware",
            "tpu_peak_allocated_memory": "pending_runtime_exposure" if tpu else "pending_hardware"},
        "smoke_test_results": {"passed": selected_hardware_proven},
        "schema_validation": {"passed": bool(pilot and pilot.get("validation", {}).get("passed") is True)},
        "quota_validation": {"passed": bool(pilot and pilot.get("compliance", {}).get("labelQuotasMet") is True and
            pilot.get("compliance", {}).get("exactCountsMet") is True)},
        "ledger_recovery_deduplication_tests": {"passed": bool(a.tests_passed and crash_recovery_passed)},
        "pilot": {"passed": bool(pilot and pilot.get("validation", {}).get("passed") is True)},
        "backup_integrity": {"passed": bool(backup and backup.get("integrity_verified") is True)},
        "quality_thresholds": {"passed": quality_reviewed and bool(quality and quality.get("thresholds_passed") is True)},
    }
    software_checks = ("adaptive_scheduler", "stage_isolation", "typed_backend_errors", "initialization_failure_quarantine",
                       "request_replay", "idempotent_persistence", "remote_backup_queue", "crash_recovery_failure_injection", "tpu_instrumentation", "tpu_trace_analysis", "shutdown_recovery")
    software = "SOFTWARE_READY" if (a.tests_passed and a.mock_tests_passed and a.release_build_passed and
        checks["ledger_implementation"]["implemented"] and all(checks[key].get("passed") is True for key in software_checks)) else "NOT_READY"
    gpu_state = "READY" if gpu_proven and checks["resource_measurements"]["gpu_topology_and_execution_passed"] else "PENDING_PHYSICAL_TEST_OR_RESOURCE_MEASUREMENTS"
    tpu_state = "READY" if tpu_proven and checks["resource_measurements"]["tpu_topology_and_execution_passed"] else "PENDING_PHYSICAL_TEST_OR_RESOURCE_MEASUREMENTS"
    hardware_state = gpu_state if a.production_backend == "GPU" else tpu_state
    model_state = "READY" if checks["production_model_validation"]["passed"] and checks["model_compatibility"]["passed"] else "PENDING_INTENDED_MODEL_TEST_OR_COMPATIBILITY"
    data_state = "READY" if checks["human_review"]["passed"] and checks["quality_thresholds"]["passed"] else "NOT_READY_HUMAN_QUALITY_EVIDENCE"
    required = ("unit_tests", "mock_tests", "release_build", "hardware_execution", "production_model_validation",
                "model_compatibility", "resource_measurements", "smoke_test_results", "schema_validation",
                "quota_validation", "ledger_recovery_deduplication_tests", "pilot", "backup_integrity", "quality_thresholds")
    full = all(state == "READY" for state in (software, hardware_state, model_state, data_state)) and all(checks[key]["passed"] for key in required)
    final_status = ("PRODUCTION_READY" if full else "NOT_READY" if software == "NOT_READY" else
                    "HARDWARE_VALIDATION_PENDING" if hardware_state != "READY" else
                    "MODEL_VALIDATION_PENDING" if model_state != "READY" else
                    "QUALITY_VALIDATION_PENDING" if data_state != "READY" else "HARDWARE_VALIDATION_PENDING")
    report = {"schema_version": 2, "generated_at": datetime.now(timezone.utc).isoformat(),
              "status": final_status,
              "overall": "PRODUCTION_APPROVED" if full else "NOT_PRODUCTION_READY",
              "production_approved": full,
              "verification_levels": {"implemented": True, "compiled": a.release_build_passed,
                  "unit_tested": a.tests_passed, "mock_tested": a.mock_tests_passed,
                  "synthetic_trace_tested": bool(trace_analysis_implemented and a.mock_tests_passed),
                  "failure_injection_tested": bool(crash and any(crash.get("checks", {}).get(name, {}).get("passed") is True for name in crash_checks)),
                  "shutdown_recovery_tested": bool(checks["shutdown_recovery"]["passed"]),
                  "actual_hardware_tested": selected_hardware_proven,
                  "gpu_hardware_tested": gpu_proven, "tpu_hardware_tested": tpu_proven,
                  "intended_production_models_tested": bool(selected_evidence and selected_evidence.get("intended_production_model") is True),
                  "human_reviewed": quality_reviewed, "production_approved": full},
              "readiness": {"software": software,
                            "hardware": hardware_state, "gpu": gpu_state, "tpu": tpu_state,
                            "production_backend": a.production_backend, "model": model_state,
                            "data_quality": data_state,
                            "backup": "READY" if checks["backup_integrity"]["passed"] else "PENDING_REMOTE_VERIFICATION",
                            "full_generation": "READY" if full else "BLOCKED"},
              "test_totals": {"dotnet_tests_passed": a.dotnet_test_count,
                              "python_tests_passed": a.python_test_count},
              "evidence": checks,
              "missing_critical_evidence": [k for k, v in checks.items() if not v.get("passed", v.get("implemented", False))]}
    destination = pathlib.Path(a.report)
    if not destination.is_absolute(): destination = root / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(destination), "overall": report["overall"], "readiness": report["readiness"]}, indent=2))


if __name__ == "__main__": main()
