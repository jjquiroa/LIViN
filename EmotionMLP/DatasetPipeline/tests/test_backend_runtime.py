import importlib.util
import pathlib
import json
import gzip
import sys
import types
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).parents[1] / "tools" / "backend_runtime.py"
SPEC = importlib.util.spec_from_file_location("backend_runtime", SCRIPT)
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


class BackendRuntimeTests(unittest.TestCase):
    @patch.object(runtime, "_package_version", return_value="0.32.0")
    @patch.object(runtime, "_cuda_inventory")
    def test_two_simulated_t4_devices_are_seen_individually(self, inventory, _version):
        inventory.return_value = {"torch_available": True, "torch_cuda_available": True,
            "torch_version": "2.x", "torch_cuda_version": "12.9", "nccl_available": True,
            "devices": [{"id": str(i), "name": "Tesla T4", "compute_capability": "7.5",
                         "memory_total_gib": 16, "memory_available_gib": 15, "usable": True} for i in range(2)]}
        with patch.object(runtime, "sys", SimpleNamespace(version_info=(3, 12, 0))):
            report = runtime.preflight("GPU", "model", None)
        self.assertEqual(["0", "1"], [d["id"] for d in report["detected"]["gpu"]["devices"]])
        self.assertEqual([], report["initialized"])
        self.assertEqual([], report["active"])
        self.assertEqual("ready-to-initialize", report["status"])

    @patch.object(runtime, "_package_version", return_value="0.33.0")
    @patch.object(runtime, "_tpu_inventory")
    def test_eight_simulated_tpu_chips_have_per_chip_memory(self, inventory, _version):
        inventory.return_value = {"torch_tpu_available": True, "libibverbs": True,
            "vllm_torchtpu_version": "0.33.0", "devices": [
                {"id": str(i), "name": f"TPU:{i}", "memory_total_gib": 16,
                 "memory_available_gib": None, "usable": True} for i in range(8)]}
        with patch.object(runtime, "sys", SimpleNamespace(version_info=(3, 12, 0))):
            report = runtime.preflight("TPU", "Qwen/Qwen3-8B", "Qwen3ForCausalLM")
        devices = report["detected"]["tpu"]["devices"]
        self.assertEqual(8, len(devices))
        self.assertEqual(16, sum(x["memory_total_gib"] for x in devices) / 8)
        self.assertEqual([], report["initialized"])
        self.assertEqual([], report["active"])
        self.assertEqual("ready-to-initialize", report["status"])

    @patch.object(runtime, "_tpu_inventory", return_value={"torch_tpu_available": False,
        "libibverbs": False, "vllm_torchtpu_version": None, "devices": []})
    def test_missing_tpu_runtime_reports_specific_prerequisites(self, _inventory):
        report = runtime.preflight("TPU", None, None)
        self.assertEqual("failed", report["status"])
        joined = " ".join(report["errors"])
        self.assertIn("TorchTPU", joined)
        self.assertIn("vllm-torchtpu", joined)
        self.assertIn("libibverbs.so.1", joined)

    def test_tpu_architecture_allowlist_rejects_unknown_models(self):
        self.assertTrue(runtime.architecture_allowed("Qwen3ForCausalLM"))
        self.assertFalse(runtime.architecture_allowed("UnknownForCausalLM"))

    def test_initialized_and_active_device_states_are_separate(self):
        server = runtime.Router(("127.0.0.1", 0), ["http://127.0.0.1:1"], [["0", "1"]])
        try:
            self.assertEqual(["0", "1"], server.telemetry()["initialized_devices"])
            self.assertEqual([], server.telemetry()["active_devices"])
            server.begin_work(0)
            self.assertEqual(["0", "1"], server.telemetry()["active_devices"])
            server.end_work(0, True)
            self.assertEqual([], server.telemetry()["active_devices"])
            self.assertEqual(["0", "1"], server.telemetry()["last_inference_devices"])
        finally:
            server.server_close()

    def test_unhealthy_replica_is_removed_while_other_replica_stays_available(self):
        server = runtime.Router(("127.0.0.1", 0), ["worker0", "worker1"], [["0"], ["1"]])
        try:
            server.set_worker_healthy(0, False)
            self.assertEqual((1, "worker1"), server.next_endpoint())
            self.assertEqual(1, server.telemetry()["healthy_workers"])
            self.assertEqual(["1"], server.telemetry()["initialized_devices"])
            server.set_worker_restart_state(0, 5, quarantined=True)
            self.assertEqual([True, False], server.telemetry()["quarantined_workers"])
        finally:
            server.server_close()

    def test_gpu_telemetry_proves_distinct_smoke_requests_reached_both_devices(self):
        server = runtime.Router(("127.0.0.1", 0), ["worker0", "worker1"], [["0"], ["1"]],
                                static_metadata={"processor": "GPU"})
        try:
            for index, request_id in enumerate(("1111aaaa", "2222bbbb")):
                route = server.record_request(index, f"SMOKE_REQUEST_ID={request_id}".encode())
                server.complete_request(route, True, b'{"usage":{"prompt_tokens":4,"completion_tokens":2}}')
                server.end_work(index, True, 10)
            telemetry = server.telemetry()
            self.assertTrue(telemetry["hardware_execution_proven"])
            self.assertEqual(["1111aaaa", "2222bbbb"], [x["request_id"] for x in telemetry["request_routes"]])
            self.assertEqual([True, True], [x["response_success"] for x in telemetry["request_routes"]])
            self.assertEqual([4, 4], telemetry["input_tokens_by_worker"])
            self.assertEqual([2, 2], telemetry["output_tokens_by_worker"])
        finally:
            server.server_close()

    def test_failed_gpu_smoke_response_does_not_count_as_device_execution(self):
        server = runtime.Router(("127.0.0.1", 0), ["worker0", "worker1"], [["0"], ["1"]],
                                static_metadata={"processor": "GPU"})
        try:
            for index, request_id in enumerate(("1111aaaa", "2222bbbb")):
                route = server.record_request(index, f"SMOKE_REQUEST_ID={request_id}".encode())
                server.complete_request(route, index == 0)
            self.assertFalse(server.telemetry()["hardware_execution_proven"])
        finally:
            server.server_close()

    def test_replica_router_uses_least_loaded_worker_and_rejects_overload(self):
        server = runtime.Router(("127.0.0.1", 0), ["worker0", "worker1"], [["0"], ["1"]], max_inflight_per_worker=1)
        try:
            first, _ = server.next_endpoint()
            second, _ = server.next_endpoint()
            self.assertNotEqual(first, second)
            self.assertEqual((None, None), server.next_endpoint())
            self.assertEqual(1, server.telemetry()["overload_rejections"])
            server.end_work(first, True, 25)
            self.assertEqual(first, server.next_endpoint()[0])
        finally:
            server.server_close()

    def test_tpu_http_completion_does_not_claim_rank_or_chip_execution(self):
        metadata = {"processor": "TPU", "tensor_parallel_size": 8,
                    "detected_hardware": {"tpu": {"devices": [
                        {"id": str(i), "memory_total_gib": 16, "memory_available_gib": None} for i in range(8)]}}}
        server = runtime.Router(("127.0.0.1", 0), ["engine"], [list(map(str, range(8)))], static_metadata=metadata)
        try:
            server.begin_work(0)
            server.end_work(0, True, 10)
            report = server.telemetry()
            self.assertEqual([], report["initialized_devices"])
            self.assertEqual([], report["active_devices"])
            self.assertFalse(report["tpu_distributed_execution_proven"])
            self.assertIn("rank-local", report["tpu_instrumentation"]["rank_execution_events"])
            self.assertIsNone(report["tpu_instrumentation"]["devices_detected"][0]["physical_chip_id"])
            self.assertEqual("unavailable", report["tpu_instrumentation"]["memory"]["peak_allocation"])
        finally:
            server.server_close()

    def test_tpu_profile_artifact_summary_reports_partial_rank_evidence_without_fabricating_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            directory=pathlib.Path(root);(directory/"profile-configured.json").write_text('{"configured":true,"synthetic":true}')
            xplane=directory/"plugins/profile/run/rank0_worker.xplane.pb";xplane.parent.mkdir(parents=True);xplane.write_bytes(b"synthetic opaque protobuf fixture")
            rank=directory/"rank_0";rank.mkdir();(rank/"worker.pt.trace.json.gz").write_bytes(gzip.compress(json.dumps({"traceEvents":[{"name":"aten::matmul","cat":"cpu_op","ph":"X","ts":1,"dur":3}]}).encode()))
            rank2=directory/"rank_2";rank2.mkdir();(rank2/"worker.pt.trace.json.gz").write_bytes(gzip.compress(json.dumps({"traceEvents":[{"name":"tpu.execute","cat":"XLA device","ph":"X","ts":4,"dur":2}]}).encode()))
            evidence=runtime.collect_tpu_profile_evidence(directory,8,"0.33.0","stopped",8)
            self.assertEqual(2,evidence["ranks_with_artifacts"]);self.assertEqual(3,evidence["trace_file_count"])
            self.assertEqual([0,2],[entry["global_rank"] for entry in evidence["rank_trace_artifacts"]])
            self.assertEqual([1,0],[entry["host_event_count"] for entry in evidence["rank_trace_artifacts"]])
            self.assertEqual([0,1],[entry["device_event_count"] for entry in evidence["rank_trace_artifacts"]])
            self.assertEqual([1,3,4,5,6,7],evidence["missing_rank_ids"])
            self.assertFalse(evidence["rank_trace_artifacts"][0]["evidence"]["PHYSICAL_CHIP_ID_AVAILABLE"])
            self.assertFalse(evidence["rank_trace_artifacts"][1]["evidence"]["MEMORY_METRICS_AVAILABLE"])
            self.assertTrue(evidence["synthetic_session"])
            self.assertFalse(evidence["physical_tpu_execution_evidence"]) # synthetic fixtures never become physical evidence
            self.assertIn("unavailable",evidence["rank_to_device"]);self.assertIn("unavailable",evidence["physical_chip_id"])
            self.assertIn("process_peak",evidence["memory"]);self.assertEqual("stopped",evidence["profiling_response"])
        with tempfile.TemporaryDirectory() as missing:
            evidence=runtime.collect_tpu_profile_evidence(missing,0,"0.33.0")
            self.assertEqual(0,evidence["ranks_with_artifacts"]);self.assertEqual([],evidence["rank_trace_artifacts"])

    def test_tpu_trace_parser_reports_invalid_json_duplicate_files_and_host_only(self):
        with tempfile.TemporaryDirectory() as root:
            directory=pathlib.Path(root);(directory/"profile-configured.json").write_text('{"configured":true,"synthetic":true}')
            for name, content in (("a.pt.trace.json", {"traceEvents":[{"name":"python call","cat":"host","ph":"X","ts":7,"dur":2}]}),
                                  ("b.pt.trace.json", {"traceEvents":[{"name":"aten::linear","cat":"cpu_op","ph":"X","ts":9,"dur":1}]})):
                folder=directory/"rank_1";folder.mkdir(exist_ok=True);(folder/name).write_text(json.dumps(content))
            (directory/"rank_3").mkdir();(directory/"rank_3"/"broken.pt.trace.json").write_text("{")
            report=runtime.collect_tpu_profile_evidence(directory,8,"0.33.0","stopped",4)
            self.assertEqual(4,report["expected_world_size"]);self.assertEqual([0,2],report["missing_rank_ids"])
            rank1=next(x for x in report["rank_trace_artifacts"] if x["global_rank"]==1)
            self.assertEqual("HOST_EVENTS_PRESENT",rank1["status"])
            self.assertEqual(2,rank1["host_event_count"])
            self.assertEqual(2,report["duplicate_rank_artifacts"][1])
            rank3=next(x for x in report["rank_trace_artifacts"] if x["global_rank"]==3)
            self.assertTrue(rank3["parse_errors"])
            self.assertFalse(rank3["evidence"]["HOST_EVENTS_PRESENT"])

    def test_xplane_parser_uses_optional_official_xspace_protobuf_api(self):
        class Event: metadata_id=1; stats=[]
        class Line: events=[Event()]
        class Meta: name="PallasKernel"
        class Plane: name="/device:TPU:0"; lines=[Line()]; event_metadata={1:Meta()}; stat_metadata={}
        class Space:
            planes=[Plane()]
            def ParseFromString(self, data): self.data=data
        schema=types.ModuleType("tensorflow.tsl.profiler.protobuf.xplane_pb2");schema.XSpace=Space
        protobuf=types.ModuleType("tensorflow.tsl.profiler.protobuf");protobuf.xplane_pb2=schema
        modules={name:types.ModuleType(name) for name in ("tensorflow","tensorflow.tsl","tensorflow.tsl.profiler")}
        modules["tensorflow.tsl.profiler.protobuf"]=protobuf;modules[schema.__name__]=schema
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules,modules):
            path=pathlib.Path(directory)/"rank0_host.xplane.pb";path.write_bytes(b"protobuf fixture bytes")
            parsed=runtime.analyze_xplane(path)
        self.assertEqual("parsed",parsed["parse_status"])
        self.assertEqual(1,parsed["device_event_count"])
        self.assertEqual(1,parsed["tpu_operation_event_count"])
        self.assertTrue(parsed["device_plane_names_are_not_physical_chip_ids"])

    def test_error_contract_keeps_unknown_type_explicit_and_includes_identity(self):
        server = runtime.Router(("127.0.0.1", 0), ["worker"], [["0"]], static_metadata={
            "processor": "GPU", "model": "model@revision",
            "detected_hardware": {"gpu": {"physical_devices": [{"index": "0", "uuid": "GPU-123"}]}}})
        try:
            # Exercise the serializer without opening an HTTP connection.
            handler = object.__new__(runtime.RouterHandler)
            handler.server = server
            payload = handler.error_payload("UNKNOWN_BACKEND_ERROR", 0, "diagnostic", True, "stable-1", "classification")
            fields = payload["error"]
            self.assertEqual("UNKNOWN_BACKEND_ERROR", fields["code"])
            self.assertEqual("GPU-123", fields["device_identity"])
            self.assertEqual("worker-0", fields["worker_identity"])
            self.assertEqual("model@revision", fields["model_identity"])
            self.assertEqual("stable-1", fields["request_id"])
            self.assertEqual("classification", fields["execution_stage"])
            self.assertTrue(fields["retryable"])
        finally:
            server.server_close()

    def test_metadata_memory_estimate_uses_kv_heads_window_sequences_and_tp(self):
        config = {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
                  "hidden_size": 512, "head_dim": 64, "sliding_window": 500, "torch_dtype": "float16"}
        result = runtime.estimate_memory_from_metadata(config, 1024 ** 3, "GPU", 2, 1000, 3)
        expected_per_chip = (2 * 4 * 2 * 64 * 2 * 500 * 3 / 2) / 1024 ** 3
        self.assertAlmostEqual(expected_per_chip, result["kv_cache_memory_gib_per_device"])
        self.assertAlmostEqual(expected_per_chip * 2, result["kv_cache_memory_gib"])
        self.assertAlmostEqual(1.25, result["weight_memory_gib"])

    def test_local_model_inspection_reads_metadata_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as root:
            path = pathlib.Path(root)
            (path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "hidden_size": 256, "max_position_embeddings": 2048, "torch_dtype": "float16"}))
            (path / "model.safetensors").write_bytes(bytes(1024))
            result = runtime.inspect_model_memory(root, "TPU", 8, 4096, 2)
            self.assertEqual("Qwen3ForCausalLM", result["architecture"])
            self.assertEqual(2048, result["max_model_len"])
            self.assertTrue(result["weight_memory_gib"] > 0)
            self.assertIn("local", result["source"])


if __name__ == "__main__":
    unittest.main()
