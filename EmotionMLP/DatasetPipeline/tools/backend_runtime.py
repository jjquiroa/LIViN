#!/usr/bin/env python3
"""Accelerator preflight and vLLM supervisor for the .NET DatasetPipeline.

This module never downloads a model during preflight. GPU replicas are separate vLLM
processes with one explicitly assigned CUDA device each. TPU tensor parallelism is owned
by one vLLM-TorchTPU process; the supervisor does not create competing TPU ranks.
"""
from __future__ import annotations

import argparse
import gzip
import http.server
import importlib.metadata
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


class BackendStartupFailure(RuntimeError):
    def __init__(self, code: str, diagnostic: str, recommended_recovery: str):
        super().__init__(diagnostic)
        self.code = code
        self.recommended_recovery = recommended_recovery


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_tpu_profile_evidence(root: str | pathlib.Path, device_count: int,
                                backend_version: str | None, stop_response: str = "",
                                expected_world_size: int | None = None) -> dict:
    """Inspect worker-local Chrome traces; XPlane remains an opaque protobuf unless an
    official XProf parser is installed. Filenames alone never prove execution."""
    root = pathlib.Path(root)
    try:
        synthetic_session = json.loads((root / "profile-configured.json").read_text()).get("synthetic") is True
    except (OSError, json.JSONDecodeError):
        synthetic_session = False
    xplanes = sorted(root.rglob("*.xplane.pb")) if root.exists() else []
    traces = sorted([*root.rglob("*.pt.trace.json.gz"), *root.rglob("*.pt.trace.json")]) if root.exists() else []
    rank_files: dict[int, list[dict]] = {}
    unranked = []
    for path in xplanes + traces:
        match = re.search(r"rank[_-]?(\d+)", str(path))
        artifact = {"path": str(path), "format": "xplane" if path.name.endswith(".xplane.pb") else "chrome_trace"}
        if not match:
            unranked.append(artifact)
            continue
        rank_files.setdefault(int(match.group(1)), []).append(artifact)
    ranks = []
    for rank, files in sorted(rank_files.items()):
        host_events = device_events = tpu_ops = 0
        timestamps = []
        worker_metadata = []
        physical_ids = set()
        memory_values = []
        parse_errors = []
        for artifact in files:
            path = pathlib.Path(artifact["path"])
            if artifact["format"] == "xplane":
                parsed = analyze_xplane(path)
                artifact.update(parsed)
                if parsed.get("parse_status") == "parsed":
                    host_events += parsed["host_event_count"]
                    device_events += parsed["device_event_count"]
                    tpu_ops += parsed["tpu_operation_event_count"]
                    worker_metadata.extend(parsed.get("plane_metadata", []))
                    physical_ids.update(parsed.get("physical_chip_ids", []))
                    memory_values.extend(parsed.get("trace_memory_values", []))
                elif parsed.get("parse_status") == "invalid":
                    parse_errors.append(f"{path.name}: {parsed.get('diagnostic', 'invalid XPlane')}")
                continue
            try:
                opener = gzip.open if path.name.endswith(".gz") else open
                with opener(path, "rt", encoding="utf-8") as stream:
                    payload = json.load(stream)
                events = payload.get("traceEvents", []) if isinstance(payload, dict) else []
                if not isinstance(events, list):
                    raise ValueError("traceEvents is not an array")
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    name = str(event.get("name", "")); cat = str(event.get("cat", ""))
                    args = event.get("args") if isinstance(event.get("args"), dict) else {}
                    if event.get("ph") == "M" or name in {"process_name", "process_labels", "thread_name"}:
                        worker_metadata.append({"name": name, "args": args})
                    if isinstance(event.get("ts"), (int, float)):
                        timestamps.append(event["ts"])
                    lowered = (name + " " + cat + " " + " ".join(map(str, args.keys()))).lower()
                    physical_id = args.get("physical_chip_id") or args.get("chip_id")
                    if physical_id is not None:
                        physical_ids.add(str(physical_id))
                    for key, value in args.items():
                        key_lower = str(key).lower()
                        if any(marker in key_lower for marker in ("memory", "hbm", "allocation")) and isinstance(value, (int, float)):
                            memory_values.append({"key": str(key), "value": value, "timestamp_us": event.get("ts")})
                    if event.get("ph") != "M":
                        if any(token in lowered for token in ("xla", "tpu", "pallas", "pjrt")):
                            tpu_ops += 1
                        has_device_marker = ("device" in cat.lower() or "device_kernel" in lowered or
                                             any(k in args for k in ("device_id", "device_type", "device")))
                        if has_device_marker:
                            device_events += 1
                        elif any(token in lowered for token in ("cpu", "host", "aten", "python", "user_annotation")):
                            host_events += 1
                artifact["event_count"] = len(events)
                artifact["content_analysis"] = "parsed"
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                parse_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
                artifact["content_analysis"] = "invalid"
        statuses = {
            "TRACE_CONFIGURED": tpu_profile_configured(root),
            "TRACE_CAPTURED": bool(files),
            "HOST_EVENTS_PRESENT": host_events > 0,
            "TPU_DEVICE_EVENTS_PRESENT": device_events > 0,
            "PHYSICAL_CHIP_ID_AVAILABLE": bool(physical_ids),
            "MEMORY_METRICS_AVAILABLE": bool(memory_values),
        }
        ranks.append({"global_rank": rank, "trace_files": files, "worker_process_metadata": worker_metadata,
            "host_event_count": host_events, "device_event_count": device_events, "tpu_operation_event_count": tpu_ops,
            "physical_chip_ids": sorted(physical_ids), "trace_memory_values": memory_values,
            "event_timestamp_range_us": [min(timestamps), max(timestamps)] if timestamps else None,
            "evidence": statuses, "status": "TPU_DEVICE_EVENTS_PRESENT" if device_events else "HOST_EVENTS_PRESENT" if host_events else "TRACE_CAPTURED" if files else "TRACE_CONFIGURED",
            "parse_errors": parse_errors, "synthetic": synthetic_session})
    expected = expected_world_size if expected_world_size is not None else device_count
    found = [r["global_rank"] for r in ranks]
    duplicates = {rank: count for rank, files in rank_files.items()
                  for count in [max(sum(f["format"] == kind for f in files) for kind in {f["format"] for f in files})]
                  if count > 1}
    missing = sorted(set(range(expected)) - set(found)) if expected else []
    return {"backend": "vllm-torchtpu", "pinned_backend_version": backend_version,
        "profiling_api": "vLLM Torch profiler via POST /start_profile and /stop_profile",
        "trace_formats": {"xplane": "*.xplane.pb (opaque unless official parser installed)", "chrome": "rank_<N>/*.pt.trace.json.gz or .json"},
        "profile_window_stopped": bool(stop_response), "expected_world_size": expected,
        "configured_world_size": expected, "expected_world_size_source": "launcher tensor_parallel_size configuration; actual rank world size is not exposed",
        "actual_world_size": None,
        "actual_world_size_source": "unavailable: supervisor exposes configured tensor parallel size, not initialized rank world size",
        "rank_ids": found, "missing_rank_ids": missing, "duplicate_rank_artifacts": duplicates,
        "rank_trace_artifacts": ranks, "unranked_artifacts": unranked,
        "synthetic_session": synthetic_session,
        "trace_file_count": len(xplanes) + len(traces), "ranks_with_artifacts": len(found),
        "ranks_with_tpu_device_events": sum(r["evidence"]["TPU_DEVICE_EVENTS_PRESENT"] for r in ranks),
        "physical_tpu_execution_evidence": not synthetic_session and any(r["evidence"]["TPU_DEVICE_EVENTS_PRESENT"] for r in ranks),
        "device_detected_count": device_count, "initialized_rank_count": None,
        "rank_initialization_evidence": "unavailable from supervisor; artifact-producing ranks are reported separately",
        "rank_to_device": "unavailable: supervisor API does not expose worker-local device ordinals",
        "physical_chip_id": ("available only from explicit physical_chip_id/chip_id trace metadata; rank and device ordinals are not physical chip identifiers"
                             if any(r["physical_chip_ids"] for r in ranks) else "unavailable: no explicit physical_chip_id/chip_id metadata in captured traces; rank and device ordinals are not physical chip identifiers"),
        "memory": {"capacity_and_free": "torch.accelerator.get_memory_info inventory only",
                   "current_allocation": "unavailable", "per_process_allocation": "unavailable",
                   "process_peak": "unavailable: no supported model-process per-chip peak API exposed",
                   "aggregate": "unavailable"},
        "raw_artifacts_preserved": True, "profiling_response": stop_response, "unranked_files_are_not_rank_evidence": True}


def tpu_profile_configured(root: pathlib.Path) -> bool:
    marker = root / "profile-configured.json"
    try:
        return json.loads(marker.read_text()).get("configured") is True
    except (OSError, json.JSONDecodeError):
        return False


def analyze_xplane(path: pathlib.Path) -> dict:
    """Parse XSpace with TensorFlow's generated XPlane protobuf when the
    optional diagnostics environment is installed; never inspect raw bytes."""
    try:
        try:
            from tensorflow.tsl.profiler.protobuf import xplane_pb2
        except ImportError:
            from tensorflow.core.profiler.protobuf import xplane_pb2
    except ImportError:
        return {"content_analysis": "not parsed: install requirements-tpu-diagnostics.txt",
                "parse_status": "parser_unavailable"}
    try:
        space = xplane_pb2.XSpace()
        space.ParseFromString(path.read_bytes())
        host = device = ops = 0
        planes = []
        memory = []
        for plane in space.planes:
            name = str(plane.name)
            is_tpu = "device:tpu" in name.lower() or "tpu" in name.lower()
            event_count = sum(len(line.events) for line in plane.lines)
            if is_tpu:
                device += event_count
            elif "host" in name.lower() or "cpu" in name.lower():
                host += event_count
            planes.append({"name": name, "event_count": event_count})
            metadata = plane.event_metadata
            for line in plane.lines:
                for event in line.events:
                    meta = metadata.get(event.metadata_id)
                    event_name = str(meta.name) if meta else ""
                    if is_tpu and any(word in event_name.lower() for word in ("tpu", "xla", "pallas", "pjrt", "kernel")):
                        ops += 1
                    for stat in getattr(event, "stats", []):
                        stat_meta = plane.stat_metadata.get(stat.metadata_id)
                        stat_name = str(stat_meta.name) if stat_meta else ""
                        if any(word in stat_name.lower() for word in ("memory", "hbm", "allocation")):
                            memory.append({"key": stat_name, "value": str(stat.value), "plane": name})
        return {"content_analysis": "parsed XSpace protobuf", "parse_status": "parsed",
                "host_event_count": host, "device_event_count": device,
                "tpu_operation_event_count": ops, "plane_metadata": planes,
                "physical_chip_ids": [], "trace_memory_values": memory,
                "device_plane_names_are_not_physical_chip_ids": True}
    except Exception as exc:
        return {"content_analysis": "invalid XSpace protobuf", "parse_status": "invalid",
                "diagnostic": f"{type(exc).__name__}: {exc}"}


def terminate_process_group(process: subprocess.Popen, timeout: float = 10) -> None:
    """Stop a vLLM launcher and its distributed children before replaying an engine."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        if process.poll() is None:
            process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            process.kill()
        process.wait()


def _cuda_inventory() -> dict:
    result = {"torch_available": False, "torch_cuda_available": False, "torch_version": None,
              "torch_cuda_version": None, "nccl_available": False, "devices": [], "nvidia_smi": None}
    try:
        import torch
        result["torch_available"] = True
        result["torch_version"] = torch.__version__
        result["torch_cuda_version"] = torch.version.cuda
        result["torch_cuda_available"] = bool(torch.cuda.is_available())
        result["nccl_available"] = bool(torch.distributed.is_nccl_available()) if hasattr(torch, "distributed") else False
        for index in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            result["devices"].append({"id": str(index), "name": p.name,
                "compute_capability": f"{p.major}.{p.minor}", "memory_total_gib": round(total / 2**30, 3),
                "memory_available_gib": round(free / 2**30, 3),
                "usable": (p.major, p.minor) >= (7, 5)})
    except Exception as exc:
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    if shutil.which("nvidia-smi"):
        try:
            result["nvidia_smi"] = subprocess.check_output([
                "nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5).strip().splitlines()
            result["driver_versions"] = sorted({row.split(",")[-1].strip() for row in result["nvidia_smi"] if len(row.split(",")) >= 7})
            result["physical_devices"] = [{"index": row.split(",")[0].strip(), "uuid": row.split(",")[1].strip(),
                                             "name": row.split(",")[2].strip(), "compute_capability": row.split(",")[3].strip(),
                                             "memory_total_mib": row.split(",")[4].strip(), "memory_free_mib": row.split(",")[5].strip(),
                                             "driver_version": row.split(",")[6].strip()} for row in result["nvidia_smi"] if len(row.split(",")) >= 7]
        except Exception as exc:
            result["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
    result["driver_runtime_compatible"] = result["torch_cuda_available"]
    return result


def _tpu_inventory() -> dict:
    result = {"torch_tpu_available": False, "devices": [], "vllm_torchtpu_version": _package_version("vllm-torchtpu"),
              "torch_tpu_version": _package_version("torch-tpu"), "vllm_version": _package_version("vllm"),
              "libibverbs": False}
    try:
        import ctypes
        ctypes.CDLL("libibverbs.so.1")
        result["libibverbs"] = True
    except Exception as exc:
        result["libibverbs_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import torch
        import torch_tpu  # noqa: F401 - registers the PyTorch TPU backend
        result["torch_tpu_available"] = True
        count = torch.accelerator.device_count() if hasattr(torch, "accelerator") and torch.accelerator.is_available() else 0
        for index in range(count):
            free, total = torch.accelerator.get_memory_info(index)
            result["devices"].append({"id": str(index), "name": f"TPU:{index}",
                                      "memory_total_gib": round(total / 2**30, 3),
                                      "memory_available_gib": round(free / 2**30, 3), "usable": total > 0})
    except Exception as exc:
        result["torch_tpu_error"] = f"{type(exc).__name__}: {exc}"
    return result


def preflight(processor: str, model: str | None, architecture: str | None) -> dict:
    report = {"configured": {"processor": processor}, "detected": {}, "initialized": [], "active": [],
              "model_loading": False, "model_download": False, "status": "failed", "errors": [], "warnings": []}
    if processor == "GPU":
        info = _cuda_inventory()
        report["detected"]["gpu"] = info
        if not info["torch_cuda_available"]:
            detail = info.get("torch_error") or info.get("nvidia_smi_error")
            report["errors"].append("PyTorch CUDA is unavailable. Install the GPU environment and check the NVIDIA driver/CUDA runtime compatibility." + (f" Probe detail: {detail}" if detail else ""))
        elif not info["devices"]:
            report["errors"].append("CUDA reports no visible GPU devices.")
        if info.get("torch_cuda_available") and _package_version("vllm") is None:
            report["errors"].append("vLLM is not installed in this Python environment.")
        if info.get("torch_cuda_available") and info.get("vllm_version"):
            report["detected"]["vllm_version"] = _package_version("vllm")
        if info.get("torch_cuda_available") and not info["nccl_available"]:
            report["warnings"].append("NCCL is unavailable. GPU replicas can run independently; tensor parallelism may not initialize.")
        usable = [d for d in info["devices"] if d["usable"]]
        if tuple(sys.version_info[:2]) != (3, 12):
            report["errors"].append(f"GPU environment requires Python 3.12 for this pinned vLLM runtime; found {sys.version_info[0]}.{sys.version_info[1]}.")
        vllm_version = info.get("vllm_version") or _package_version("vllm")
        if vllm_version != "0.32.0":
            report["errors"].append(f"GPU environment expects vLLM 0.32.0 with CUDA 12.9 wheels; found {vllm_version}.")
        cuda_runtime = info.get("torch_cuda_version") or ""
        if not str(cuda_runtime).startswith("12.9"):
            report["errors"].append(f"GPU environment expects a CUDA 12.9 PyTorch runtime for vLLM 0.32.0; found {cuda_runtime or 'unknown'}.")
        driver_versions = info.get("driver_versions", [])
        if driver_versions:
            def version_tuple(value):
                return tuple(int(part) for part in value.split(".")[:3])
            if min(version_tuple(value) for value in driver_versions) < (575, 51, 3):
                report["errors"].append(f"NVIDIA driver must be at least 575.51.03 for the pinned CUDA 12.9 profile; found {driver_versions}.")
        if len(usable) != 2:
            report["warnings"].append(f"Expected profile is 2x NVIDIA T4; detected {len(usable)} usable CUDA device(s). Detected devices take precedence.")
        if any(d["compute_capability"] == "7.5" for d in usable):
            report["warnings"].append("T4 uses FP16. BF16, FP8, FlashAttention/FlashInfer, and newer-architecture kernels are not assumed available.")
    elif processor == "TPU":
        info = _tpu_inventory()
        report["detected"]["tpu"] = info
        if tuple(sys.version_info[:2]) != (3, 12):
            report["errors"].append(f"TorchTPU wheels require Python 3.12; found {sys.version_info[0]}.{sys.version_info[1]}.")
        if not info["torch_tpu_available"]:
            report["errors"].append("TorchTPU (torch_tpu) is unavailable. This runtime cannot provide the requested TPU backend; PyTorch/XLA is not used as fallback.")
        elif not info["devices"]:
            report["errors"].append("TorchTPU imported, but torch.accelerator reports no visible TPU devices.")
        if not info["vllm_torchtpu_version"]:
            report["errors"].append("vllm-torchtpu is not installed. The supported serving route requires its isolated Python 3.12 environment.")
        elif info["vllm_torchtpu_version"] != "0.33.0":
            report["errors"].append(f"This TPU environment pins vllm-torchtpu 0.33.0; found {info['vllm_torchtpu_version']}.")
        if not info["libibverbs"]:
            report["errors"].append("libibverbs.so.1 is missing; vllm-torchtpu's tpu-sync-torch runtime requires it.")
        if info["torch_tpu_available"] and len(info["devices"]) != 8:
            report["warnings"].append(f"Expected Kaggle v5e-8 profile has 8 chips; TorchTPU reports {len(info['devices'])}. Detected topology takes precedence.")
        if architecture is None:
            if model:
                report["errors"].append("TPU model architecture is required for a compatibility decision; supply the Hugging Face config architectures value.")
            else:
                report["warnings"].append("Model architecture was not supplied; architecture support cannot be established in preflight.")
        elif not architecture_allowed(architecture):
            report["errors"].append(f"Architecture '{architecture}' is not in this worker's conservative vLLM-TorchTPU allowlist. Check the installed release's supported-model matrix.")
        report["warnings"].append("Kaggle-managed TPU runtime compatibility is separate from Cloud TPU VM support and has not been established by this preflight.")
    else:
        report["errors"].append("Accelerator preflight requires processor GPU or TPU.")
    if model:
        report["configured"]["model"] = model
        report["warnings"].append("Model files and kernels were not loaded; model-specific runtime execution is not verified.")
    report["status"] = "ready-to-initialize" if not report["errors"] else "failed"
    return report


def architecture_allowed(architecture: str) -> bool:
    # Conservative explicit architecture identifiers supported by published vLLM-TorchTPU docs.
    supported = {"Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "LlamaForCausalLM", "Gemma2ForCausalLM",
                 "Gemma3ForCausalLM", "MixtralForCausalLM", "DeepseekV2ForCausalLM"}
    return architecture in supported


def estimate_memory_from_metadata(config: dict, weight_bytes: int | None, processor: str,
                                  tensor_parallel_size: int, max_model_len: int = 4096,
                                  max_num_seqs: int = 1, kv_bytes_per_element: int = 2) -> dict:
    """Conservative architecture-aware estimate; estimates remain explicitly uncertain."""
    if tensor_parallel_size < 1 or max_model_len < 1 or max_num_seqs < 1:
        raise ValueError("parallelism, context length, and sequence count must be positive")
    layers = config.get("num_hidden_layers") or config.get("n_layer")
    heads = config.get("num_attention_heads") or config.get("n_head")
    kv_heads = config.get("num_key_value_heads") or config.get("num_kv_heads") or heads
    hidden = config.get("hidden_size") or config.get("n_embd")
    head_dim = config.get("head_dim") or (hidden // heads if hidden and heads else None)
    if not layers or not kv_heads or not head_dim:
        kv_gib = None
        kv_note = "architecture metadata lacks layer/head dimensions"
    else:
        layer_types = config.get("layer_types") or config.get("layers_block_type")
        if layer_types and len(layer_types) == layers:
            full_layers = sum(1 for kind in layer_types if str(kind).lower() in {"full_attention", "attention", "global"})
            # Unknown/hybrid layer kinds use a conservative full-attention estimate.
            full_layers += sum(1 for kind in layer_types if str(kind).lower() not in {"full_attention", "attention", "global", "linear_attention", "linear", "gated_delta_net"})
        else:
            full_layers = layers
        window = config.get("sliding_window") or config.get("attention_chunk_size")
        cached_tokens = min(max_model_len, int(window)) if window else max_model_len
        per_device = (2 * full_layers * kv_heads * head_dim * kv_bytes_per_element * cached_tokens * max_num_seqs)
        if kv_heads % tensor_parallel_size == 0:
            per_device /= tensor_parallel_size
        else:
            kv_note = "KV heads are not evenly divisible by tensor parallel size; reported estimate is unsharded/conservative"
        kv_gib = per_device / (1024 ** 3)
        kv_note = locals().get("kv_note", "attention cache estimated from architecture metadata")
    if weight_bytes:
        dtype = str(config.get("torch_dtype", config.get("dtype", ""))).lower()
        quantized = bool(config.get("quantization_config"))
        runtime_factor = 1.25
        if not quantized and processor == "GPU" and dtype in {"float32", "fp32"}:
            runtime_factor *= 0.5  # T4 serving explicitly loads FP16 weights.
        weight_gib = weight_bytes / (1024 ** 3) * runtime_factor
        weight_note = "checkpoint shard bytes adjusted for runtime cast/engine overhead; not measured VRAM/HBM"
    else:
        weight_gib = None
        weight_note = "checkpoint shard sizes unavailable; weight memory is unknown"
    return {"weight_memory_gib": weight_gib, "kv_cache_memory_gib": None if kv_gib is None else kv_gib * tensor_parallel_size,
            "kv_cache_memory_gib_per_device": kv_gib,
            "tensor_parallel_size": tensor_parallel_size, "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs, "kv_cache_bytes_per_element": kv_bytes_per_element,
            "uncertainty": "high" if weight_gib is None or kv_gib is None else "medium",
            "notes": [weight_note, kv_note]}


def inspect_model_memory(model: str, processor: str, tensor_parallel_size: int,
                         max_model_len: int, max_num_seqs: int) -> dict:
    """Fetch only small config/index metadata and Hub file sizes, never weight contents."""
    config_path = None
    try:
        candidate = pathlib.Path(model)
        if candidate.is_dir():
            config_path = candidate / "config.json"
        else:
            from huggingface_hub import hf_hub_download, HfApi
            config_path = pathlib.Path(hf_hub_download(repo_id=model, filename="config.json"))
            model_info = HfApi().model_info(model, files_metadata=True)
            weight_bytes = sum(getattr(item, "size", 0) or 0 for item in model_info.siblings
                               if item.rfilename.endswith((".safetensors", ".bin", ".pt"))) or None
            config = json.loads(config_path.read_text())
            configured_context = config.get("max_position_embeddings") or config.get("max_sequence_length")
            if configured_context:
                max_model_len = min(max_model_len, int(configured_context))
            result = estimate_memory_from_metadata(config, weight_bytes, processor, tensor_parallel_size,
                                                   max_model_len, max_num_seqs)
            result["config_path"] = str(config_path)
            result["architecture"] = (config.get("architectures") or [None])[0]
            result["source"] = "Hugging Face config + repository file metadata"
            return result
        config = json.loads(config_path.read_text())
        configured_context = config.get("max_position_embeddings") or config.get("max_sequence_length")
        if configured_context:
            max_model_len = min(max_model_len, int(configured_context))
        weight_files = list(candidate.glob("*.safetensors")) + list(candidate.glob("*.bin")) + list(candidate.glob("*.pt"))
        weight_bytes = sum(item.stat().st_size for item in weight_files) or None
        result = estimate_memory_from_metadata(config, weight_bytes, processor, tensor_parallel_size,
                                               max_model_len, max_num_seqs)
        result["config_path"] = str(config_path)
        result["architecture"] = (config.get("architectures") or [None])[0]
        result["source"] = "local config + shard file sizes"
        return result
    except Exception as exc:
        return {"weight_memory_gib": None, "kv_cache_memory_gib": None, "kv_cache_memory_gib_per_device": None,
                "uncertainty": "unknown", "error": f"{type(exc).__name__}: {exc}",
                "notes": ["automatic model inspection failed; provide explicit memory overrides"]}


def serve(args) -> int:
    if args.tpu_profile_dir and args.processor != "TPU":
        raise ValueError("--tpu-profile-dir is only supported for processor TPU.")
    if args.tpu_profile_dir:
        profile_root = pathlib.Path(args.tpu_profile_dir)
        profile_root.mkdir(parents=True, exist_ok=True)
        (profile_root / "profile-configured.json").write_text(json.dumps({
            "configured": True, "profiler": "torch", "backend": "vllm-torchtpu",
            "backend_version": _package_version("vllm-torchtpu"), "synthetic": False}, indent=2) + "\n")
    auto_kv_estimated = args.kv_cache_memory_gb is None
    if args.model_memory_gb is None or args.kv_cache_memory_gb is None:
        estimate = inspect_model_memory(args.model, args.processor, 1, args.max_model_len, args.max_num_seqs)
        print(json.dumps({"event": "model_memory_estimate", **estimate}), flush=True)
        if args.model_memory_gb is None:
            args.model_memory_gb = estimate.get("weight_memory_gib")
        if args.kv_cache_memory_gb is None:
            args.kv_cache_memory_gb = estimate.get("kv_cache_memory_gib_per_device")
        if args.model_memory_gb is None or args.kv_cache_memory_gb is None:
            raise RuntimeError("Automatic memory estimation lacks required metadata. Supply --model-memory-gb and --kv-cache-memory-gb overrides; estimate report explains the uncertainty.")
    if args.model_memory_gb <= 0 or args.kv_cache_memory_gb < 0:
        raise RuntimeError("Model memory must be positive and KV-cache memory cannot be negative.")
    report = preflight(args.processor, args.model, args.architecture)
    if report["status"] != "ready-to-initialize":
        print(json.dumps(report, indent=2), file=sys.stderr)
        if any("not in this worker's conservative vLLM-TorchTPU allowlist" in error for error in report["errors"]):
            raise BackendStartupFailure("UnsupportedArchitecture", "; ".join(report["errors"]), "select_a_supported_model_architecture")
        if any("architecture is required" in error.lower() for error in report["errors"]):
            raise BackendStartupFailure("InvalidModelConfiguration", "; ".join(report["errors"]), "provide_the_model_architecture_from_config")
        capability_markers = ("TorchTPU (torch_tpu) is unavailable", "vllm-torchtpu is not installed", "libibverbs.so.1 is missing", "vLLM is not installed")
        if any(marker in error for error in report["errors"] for marker in capability_markers):
            raise BackendStartupFailure("MissingBackendCapability", "; ".join(report["errors"]), "install_the_pinned_backend_runtime_and_required_capabilities")
        return 2
    vllm = shutil.which("vllm")
    if not vllm:
        print("vllm executable not found", file=sys.stderr)
        return 2
    devices = args.device_ids.split(",") if args.device_ids != "auto" else None
    children: list[subprocess.Popen] = []
    worker_specs: list[tuple[list[str], dict, str]] = []
    endpoints: list[str] = []
    device_groups: list[list[str]] = []
    try:
        strategy = args.parallelism_mode
        if args.processor == "GPU" and strategy == "auto":
            if args.model_memory_gb is None or args.kv_cache_memory_gb is None:
                raise RuntimeError("GPU auto strategy requires --model-memory-gb and --kv-cache-memory-gb estimates. No device has been allocated.")
            inventory = report["detected"]["gpu"]["devices"]
            selected_for_plan = [d for d in inventory if d["usable"] and (devices is None or d["id"] in devices)]
            if not selected_for_plan:
                raise RuntimeError("No usable selected CUDA device.")
            budgets = [min(d["memory_available_gib"], d["memory_total_gib"]) * 0.85 - 1.0 for d in selected_for_plan]
            per_replica_demand = args.model_memory_gb + args.kv_cache_memory_gb
            tp_demand = args.model_memory_gb + args.kv_cache_memory_gb * len(selected_for_plan)
            if per_replica_demand <= min(budgets):
                strategy = "replica"
            elif tp_demand <= sum(budgets) and report["detected"]["gpu"]["nccl_available"]:
                strategy = "tensor-parallel"
            else:
                    raise BackendStartupFailure("ImpossibleMemoryRequirements", f"Estimated per-replica demand {per_replica_demand:.1f} GiB or TP demand {tp_demand:.1f} GiB does not fit the safety-adjusted device budgets, or NCCL is unavailable.", "reduce_model_or_cache_requirements_or_select_a_supported_topology")
        if args.processor == "TPU" and strategy == "auto":
            strategy = "tensor-parallel"  # TPU replica serving is not exposed by this launcher.
        if args.processor == "GPU" and strategy == "replica":
            inventory = report["detected"]["gpu"]["devices"]
            selected = [d["id"] for d in inventory if d["usable"]]
            if devices is not None:
                selected = [d for d in selected if d in devices]
            if not selected:
                raise RuntimeError("No usable selected CUDA device.")
            if args.model_memory_gb is not None and args.kv_cache_memory_gb is not None:
                selected_info = [d for d in inventory if d["id"] in selected]
                budget = min(min(d["memory_available_gib"], d["memory_total_gib"]) * 0.85 - 1.0 for d in selected_info)
                if args.model_memory_gb + args.kv_cache_memory_gb > budget:
                    raise BackendStartupFailure("ImpossibleMemoryRequirements", "Replica mode rejected: estimated weights plus KV cache exceed one device's safety-adjusted memory budget.", "reduce_model_or_cache_requirements_or_select_tensor_parallelism")
            for slot, device_id in enumerate(selected):
                port = args.port + slot + 1
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = device_id
                env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
                cmd = [vllm, "serve", args.model, "--host", "127.0.0.1", "--port", str(port),
                       "--tensor-parallel-size", "1", "--dtype", args.dtype,
                       "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                       "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.max_num_seqs),
                       "--kv-cache-dtype", args.kv_cache_dtype]
                if args.revision: cmd.extend(["--revision", args.revision])
                if args.tokenizer: cmd.extend(["--tokenizer", args.tokenizer])
                if args.tokenizer_revision: cmd.extend(["--tokenizer-revision", args.tokenizer_revision])
                if args.quantization != "none": cmd.extend(["--quantization", args.quantization])
                endpoint = f"http://127.0.0.1:{port}"
                children.append(subprocess.Popen(cmd, env=env))
                worker_specs.append((cmd, env, endpoint))
                endpoints.append(endpoint)
                device_groups.append([device_id])
        else:
            if args.processor == "GPU":
                inventory = report["detected"]["gpu"]["devices"]
                selected = [d["id"] for d in inventory if d["usable"]]
                if devices is not None:
                    selected = [d for d in selected if d in devices]
                if not selected:
                    raise RuntimeError("No usable selected CUDA device.")
                world = len(selected)
                if auto_kv_estimated:
                    args.kv_cache_memory_gb *= world
                if args.model_memory_gb is not None and args.kv_cache_memory_gb is not None:
                    selected_info = [d for d in inventory if d["id"] in selected]
                    budgets = [min(d["memory_available_gib"], d["memory_total_gib"]) * 0.85 - 1.0 for d in selected_info]
                    if args.model_memory_gb + args.kv_cache_memory_gb > sum(budgets):
                        raise RuntimeError("Tensor-parallel mode rejected: estimated weights plus KV cache exceed aggregate safety-adjusted device budgets.")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
            else:
                tpu_devices = report["detected"]["tpu"]["devices"]
                world = len(tpu_devices)
                if auto_kv_estimated:
                    args.kv_cache_memory_gb *= world
                env = os.environ.copy()
                if devices is not None:
                    requested_ids = sorted(int(x) for x in devices)
                    if requested_ids != list(range(world)):
                        raise RuntimeError("TPU device selection must include the complete detected single-host topology. Partial TPU chip assignment is not supported by this launcher.")
                if args.model_memory_gb is not None and args.kv_cache_memory_gb is not None:
                    budgets = [min(d["memory_available_gib"], d["memory_total_gib"]) * 0.85 - 1.0 for d in tpu_devices]
                    if not budgets or (args.model_memory_gb + args.kv_cache_memory_gb) / world > min(budgets):
                        raise BackendStartupFailure("ImpossibleMemoryRequirements", "TPU tensor-parallel mode rejected: estimated weights plus KV cache exceed safety-adjusted per-chip HBM budgets.", "reduce_model_or_cache_requirements_or_select_a_larger_topology")
            # vLLM owns distributed process creation, rank assignment and cleanup.
            cmd = [vllm, "serve", args.model, "--host", "127.0.0.1", "--port", str(args.port + 1),
                   "--tensor-parallel-size", str(world), "--dtype", args.dtype,
                   "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.max_num_seqs),
                   "--kv-cache-dtype", args.kv_cache_dtype]
            if args.revision:
                cmd.extend(["--revision", args.revision])
            if args.tokenizer: cmd.extend(["--tokenizer", args.tokenizer])
            if args.tokenizer_revision: cmd.extend(["--tokenizer-revision", args.tokenizer_revision])
            if args.quantization != "none": cmd.extend(["--quantization", args.quantization])
            if args.processor == "TPU" and args.tpu_profile_dir:
                cmd.extend(["--profiler-config.profiler", "torch", "--profiler-config.torch_profiler_dir", args.tpu_profile_dir, "--profiler-config.ignore_frontend", "true"])
            endpoint = f"http://127.0.0.1:{args.port + 1}"
            children.append(subprocess.Popen(cmd, env=env, start_new_session=True))
            worker_specs.append((cmd, env, endpoint))
            endpoints.append(endpoint)
            device_groups.append(selected if args.processor == "GPU" else [str(i) for i in range(world)])
        if not wait_healthy(endpoints, args.startup_timeout):
            raise RuntimeError("Inference server did not become healthy before the startup timeout.")
        print(json.dumps({"event": "initialized", "processor": args.processor, "provider": "vllm",
                          "strategy": strategy,
                          "endpoints": endpoints, "initialized_devices": devices, "active_devices": [],
                          "note": "Initialized does not mean active; activity is reported only after an inference request."}), flush=True)
        static_metadata = {"processor": args.processor, "model": args.model, "model_revision": args.revision,
                           "parallelism_mode": strategy, "tensor_parallel_size": len(device_groups[0]) if strategy == "tensor-parallel" else 1,
                           "detected_hardware": report.get("detected"), "runtime_versions": {"python": sys.version,
                           "vllm": _package_version("vllm"), "torch": _package_version("torch"),
                           "cuda": report.get("detected", {}).get("gpu", {}).get("torch_cuda_version"),
                           "torch_tpu": _package_version("torch-tpu"),
                           "vllm_torchtpu": _package_version("vllm-torchtpu")}}
        static_metadata["tpu_profile_dir"] = args.tpu_profile_dir if args.processor == "TPU" else None
        router = Router((args.host, args.port), endpoints, device_groups, args.max_inflight_per_worker, static_metadata)
        stopping = threading.Event()
        threading.Thread(target=supervise_workers, args=(children, worker_specs, router, stopping), daemon=True).start()
        router.serve_forever()
        stopping.set()
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            terminate_process_group(child, timeout=15)
    return 0


def wait_healthy(endpoints: list[str], timeout: int) -> bool:
    deadline = time.monotonic() + timeout
    pending = set(endpoints)
    while pending and time.monotonic() < deadline:
        for endpoint in list(pending):
            try:
                urllib.request.urlopen(endpoint + "/v1/models", timeout=2).close()
                pending.remove(endpoint)
            except Exception:
                pass
        if pending:
            time.sleep(1)
    return not pending


def supervise_workers(children, worker_specs, router, stopping):
    restarts = [0] * len(children)
    while not stopping.wait(1):
        for index, child in enumerate(list(children)):
            if child.poll() is None:
                continue
            if stopping.is_set():
                return
            restarts[index] += 1
            cmd, env, endpoint = worker_specs[index]
            router.set_worker_healthy(index, False)
            router.set_worker_restart_state(index, restarts[index])
            terminate_process_group(child)
            if restarts[index] > 5:
                router.set_worker_restart_state(index, restarts[index] - 1, quarantined=True)
                print(json.dumps({"event": "worker_quarantined", "worker": index,
                                  "attempts": restarts[index] - 1, "reason": "bounded_restart_limit_exceeded"}), flush=True)
                continue
            delay = min(60, 2 ** min(restarts[index] - 1, 6))
            print(json.dumps({"event": "worker_restart", "worker": index, "attempt": restarts[index],
                              "delay_seconds": delay, "exit_code": child.returncode}), flush=True)
            if stopping.wait(delay):
                return
            replacement = subprocess.Popen(cmd, env=env, start_new_session=True)
            children[index] = replacement
            if wait_healthy([endpoint], 600):
                router.set_worker_healthy(index, True)
                router.set_worker_restart_state(index, restarts[index])
                # Keep the consecutive restart count: repeated crash/recovery cycles are
                # bounded instead of resetting the circuit breaker after one health check.
            else:
                print(json.dumps({"event": "worker_restart_unhealthy", "worker": index}), flush=True)
                terminate_process_group(replacement, timeout=5)


class Router(http.server.ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, endpoints, device_groups, max_inflight_per_worker=4, static_metadata=None):
        super().__init__(address, RouterHandler)
        self.endpoints = endpoints
        self.device_groups = device_groups
        self._next = 0
        self._lock = threading.Lock()
        self._active = {device: 0 for group in device_groups for device in group}
        self._last_inference_devices: list[str] = []
        self._healthy = [True] * len(endpoints)
        self._restart_attempts = [0] * len(endpoints)
        self._quarantined = [False] * len(endpoints)
        self._inflight = [0] * len(endpoints)
        self._completed = [0] * len(endpoints)
        self._latency_ms = [0.0] * len(endpoints)
        self.max_inflight_per_worker = max(1, max_inflight_per_worker)
        self._rejected_overload = 0
        self._failed = [0] * len(endpoints)
        self._request_routes = []
        self._input_tokens = [0] * len(endpoints)
        self._output_tokens = [0] * len(endpoints)
        self._static_metadata = static_metadata or {}

    def next_endpoint(self):
        with self._lock:
            available = [i for i, healthy in enumerate(self._healthy)
                         if healthy and self._inflight[i] < self.max_inflight_per_worker]
            if not available:
                self._rejected_overload += 1
                return None, None
            # Least outstanding work first; measured latency breaks ties. This keeps replicas
            # busy without creating an unbounded proxy-side queue ahead of vLLM continuous batching.
            index = min(available, key=lambda i: (self._inflight[i], self._latency_ms[i], (i-self._next) % len(self.endpoints)))
            self._next += 1
            self._inflight[index] += 1
            return index, self.endpoints[index]

    def set_worker_healthy(self, index, healthy):
        with self._lock:
            self._healthy[index] = healthy

    def set_worker_restart_state(self, index, attempts, quarantined=False):
        with self._lock:
            self._restart_attempts[index] = attempts
            self._quarantined[index] = quarantined

    def begin_work(self, index):
        with self._lock:
            # The proxy can attribute replica activity for GPU. One TPU request passes
            # through a tensor-parallel engine; it is not evidence that every assigned rank
            # or physical chip executed an operation.
            if self._static_metadata.get("processor") != "TPU":
                for device in self.device_groups[index]: self._active[device] += 1

    def end_work(self, index, completed, latency_ms=0.0):
        with self._lock:
            self._inflight[index] = max(0, self._inflight[index] - 1)
            if self._static_metadata.get("processor") != "TPU":
                for device in self.device_groups[index]: self._active[device] = max(0, self._active[device] - 1)
            self._latency_ms[index] = latency_ms if self._completed[index] == 0 else self._latency_ms[index] * 0.8 + latency_ms * 0.2
            if completed:
                if self._static_metadata.get("processor") != "TPU":
                    self._last_inference_devices = list(self.device_groups[index])
                self._completed[index] += 1
            else:
                self._failed[index] += 1

    def record_request(self, index, body):
        match = re.search(rb"SMOKE_REQUEST_ID=([a-fA-F0-9-]+)", body)
        if match:
            with self._lock:
                physical = self._static_metadata.get("detected_hardware", {}).get("gpu", {}).get("physical_devices", [])
                physical_by_index = {str(item.get("index")): item for item in physical}
                device = physical_by_index.get(self.device_groups[index][0], {}) if self.device_groups[index] else {}
                self._request_routes.append({"request_id": match.group(1).decode(), "worker_index": index,
                                             "device_ids": list(self.device_groups[index]),
                                             "gpu_uuid": device.get("uuid"), "gpu_name": device.get("name"),
                                             "response_success": None})
                return len(self._request_routes) - 1
        return None

    def complete_request(self, route_id, success, payload=b""):
        if route_id is None: return
        with self._lock:
            route = self._request_routes[route_id]
            route["response_success"] = bool(success)
            if success:
                try:
                    usage = json.loads(payload).get("usage", {})
                    index = route["worker_index"]
                    self._input_tokens[index] += int(usage.get("prompt_tokens", 0))
                    self._output_tokens[index] += int(usage.get("completion_tokens", 0))
                except (ValueError, TypeError, AttributeError):
                    pass

    def telemetry(self):
        with self._lock:
            configured = sorted(self._active)
            initialized = [] if self._static_metadata.get("processor") == "TPU" else sorted(
                device for index, group in enumerate(self.device_groups) if self._healthy[index] for device in group)
            active = sorted(device for device, count in self._active.items() if count > 0)
            healthy_workers = sum(self._healthy)
            detected_tpu = self._static_metadata.get("detected_hardware", {}).get("tpu", {}).get("devices", [])
            processor = self._static_metadata.get("processor")
            tpu_instrumentation = None
            if processor == "TPU":
                tpu_instrumentation = {
                    "devices_detected": [{"device_ordinal": d.get("id"), "capacity_gib": d.get("memory_total_gib"),
                                          "available_at_preflight_gib": d.get("memory_available_gib"),
                                          "physical_chip_id": None} for d in detected_tpu],
                    "devices_configured_for_engine": list(self.device_groups[0]) if self.device_groups else [],
                    "configured_tensor_parallel_size": self._static_metadata.get("tensor_parallel_size"),
                    "process_count_observed": len(self.endpoints), "rank_mapping": "unavailable: vLLM-TorchTPU creates and assigns distributed ranks internally; supervisor has no rank-local mapping hook",
                    "rank_execution_events": "unavailable: request completion is engine-level and is not rank-local execution evidence",
                    "physical_chip_activity": "unavailable: TorchTPU device ordinal does not expose a physical chip identifier through the supervisor API",
                    "memory": {"per_chip_capacity": "runtime inventory", "available_at_preflight": "runtime inventory",
                               "current_allocation": "unavailable", "peak_allocation": "unavailable",
                               "reserved": "unavailable", "runtime_overhead": "unavailable",
                               "limitation": "TorchTPU inventory exposes free/total through torch.accelerator.get_memory_info; no per-chip peak or reserved metric is exposed here."},
                    "tpu_distributed_execution_proven": False}
            return {"configured_devices": configured, "initialized_devices": initialized, "active_devices": active,
                    "last_inference_devices": list(self._last_inference_devices), "healthy_workers": healthy_workers,
                    "worker_restart_attempts": list(self._restart_attempts), "quarantined_workers": list(self._quarantined),
                    "inflight_by_worker": list(self._inflight), "completed_by_worker": list(self._completed),
                    "worker_average_latency_ms": list(self._latency_ms), "failed_by_worker": list(self._failed),
                    "input_tokens_by_worker": list(self._input_tokens), "output_tokens_by_worker": list(self._output_tokens),
                    "request_routes": list(self._request_routes), "overload_rejections": self._rejected_overload,
                    "hardware_execution_proven": self._static_metadata.get("processor") == "GPU" and
                        len({r["worker_index"] for r in self._request_routes if r["response_success"] is True}) == len(self.endpoints),
                    "tpu_instrumentation": tpu_instrumentation,
                    "tpu_distributed_execution_proven": False if processor == "TPU" else None,
                    **self._static_metadata}

    def profile_control(self, start: bool) -> dict:
        if self._static_metadata.get("processor") != "TPU" or not self._static_metadata.get("tpu_profile_dir"):
            raise RuntimeError("TPU profiling was not enabled at server startup; relaunch with --tpu-profile-smoke.")
        url=self.endpoints[0]+("/start_profile" if start else "/stop_profile")
        request=urllib.request.Request(url,data=b"{}",method="POST",headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request,timeout=30) as response: body=response.read().decode("utf-8",errors="replace")
        if start: return {"status":"profiling_armed","endpoint":url,"response":body}
        root=pathlib.Path(self._static_metadata["tpu_profile_dir"])
        world=self._static_metadata.get("tensor_parallel_size") or len(self._static_metadata.get("detected_hardware",{}).get("tpu",{}).get("devices",[]))
        evidence=collect_tpu_profile_evidence(root,len(self._static_metadata.get("detected_hardware",{}).get("tpu",{}).get("devices",[])),_package_version("vllm-torchtpu"),body,world)
        root.mkdir(parents=True,exist_ok=True);(root/"profile-evidence.json").write_text(json.dumps(evidence,indent=2)+"\n");return evidence


class RouterHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(json.dumps({"event": "http", "message": fmt % args}), flush=True)
    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "provider": "vllm-supervisor", "replicas": len(self.server.endpoints), **self.server.telemetry()})
            return
        self.forward()
    def do_POST(self):
        if self.path in ("/admin/profile/start", "/admin/profile/stop"):
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self.send_json(403, {"error": "loopback only"}); return
            try: self.send_json(200, self.server.profile_control(self.path.endswith("start")))
            except Exception as exc: self.send_json(503, {"error": f"{type(exc).__name__}: {exc}"})
            return
        if self.path == "/admin/shutdown" and self.client_address[0] in ("127.0.0.1", "::1"):
            self.send_json(200, {"status": "shutting-down"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        self.forward()
    def forward(self):
        request_id = self.headers.get("X-Request-ID")
        execution_stage = self.headers.get("X-Execution-Stage", "inference")
        index, endpoint = self.server.next_endpoint()
        if endpoint is None:
            self.send_json(503, self.error_payload("REQUEST_QUEUE_FULL", None,
                "all inference workers are unhealthy or at their configured in-flight limit", True, request_id, execution_stage))
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        route_id = self.server.record_request(index, body)
        request = urllib.request.Request(endpoint + self.path, data=body or None, method=self.command,
                                         headers={k: v for k, v in self.headers.items() if k.lower() not in {"host", "content-length"}})
        completed = False
        started = time.monotonic()
        try:
            if self.path.endswith("/chat/completions"):
                self.server.begin_work(index)
            with urllib.request.urlopen(request, timeout=480) as response:
                payload = response.read()
                completed = self.path.endswith("/chat/completions") and 200 <= response.status < 300
                self.server.complete_request(route_id, 200 <= response.status < 300, payload)
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            self.server.complete_request(route_id, False, payload)
            # Preserve a backend supplied structured code. Otherwise label the category
            # unknown; diagnostic strings are never used to guess OOM/compatibility types.
            try:
                upstream = json.loads(payload)
                error = upstream.get("error") if isinstance(upstream, dict) else None
                if isinstance(error, dict) and isinstance(error.get("code"), str):
                    wrapped = dict(error)
                    for key, value in self.error_payload("UNKNOWN_BACKEND_ERROR", index, "", False, request_id, execution_stage)["error"].items():
                        wrapped.setdefault(key, value)
                else:
                    wrapped = self.error_payload("UNKNOWN_BACKEND_ERROR", index,
                        payload.decode("utf-8", errors="replace"), exc.code >= 500, request_id, execution_stage)["error"]
                raw = json.dumps({"error": wrapped}).encode()
            except Exception:
                raw = json.dumps({"error": self.error_payload("UNKNOWN_BACKEND_ERROR", index,
                    payload.decode("utf-8", errors="replace"), exc.code >= 500, request_id, execution_stage)["error"]}).encode()
            self.send_json(exc.code, json.loads(raw))
        except Exception as exc:
            self.server.complete_request(route_id, False)
            self.send_json(503, self.error_payload("UNKNOWN_BACKEND_ERROR", index,
                f"{type(exc).__name__}: {exc}", True, request_id, execution_stage))
        finally:
            self.server.end_work(index, completed, (time.monotonic() - started) * 1000)
    def send_json(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error_payload(self, code, worker, diagnostic, retryable, request_id=None, execution_stage="inference"):
        metadata = self.server._static_metadata
        group = self.server.device_groups[worker] if worker is not None and worker < len(self.server.device_groups) else []
        physical = metadata.get("detected_hardware", {}).get("gpu", {}).get("physical_devices", [])
        gpu_by_index = {str(item.get("index")): item for item in physical}
        device_identity = (gpu_by_index.get(group[0], {}).get("uuid") if metadata.get("processor") == "GPU" and group
                           else group[0] if len(group) == 1 and metadata.get("processor") != "TPU" else None)
        return {"error": {"code": code, "backend": metadata.get("processor", "unknown"),
            "device_identity": device_identity,
            "worker_identity": f"worker-{worker}" if worker is not None else None,
            "model_identity": metadata.get("model"), "model_initialization_state": "initialized",
            "request_id": request_id, "batch_id": None, "execution_stage": execution_stage,
            "retryable": retryable, "permanent": False,
            "diagnostic": diagnostic, "recommended_recovery": "bounded_same_id_retry" if retryable else "operator_intervention"}}


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("preflight")
    check.add_argument("--processor", choices=("GPU", "TPU"), required=True)
    check.add_argument("--model")
    check.add_argument("--architecture")
    runner = sub.add_parser("serve")
    runner.add_argument("--processor", choices=("GPU", "TPU"), required=True)
    runner.add_argument("--model", required=True)
    runner.add_argument("--revision", default="main")
    runner.add_argument("--dtype", default="auto")
    runner.add_argument("--quantization", default="none")
    runner.add_argument("--tokenizer")
    runner.add_argument("--tokenizer-revision", default="main")
    runner.add_argument("--kv-cache-dtype", default="auto")
    runner.add_argument("--architecture")
    runner.add_argument("--host", default="127.0.0.1")
    runner.add_argument("--port", type=int, default=8000, help="Router port; backend ports begin at port+1")
    runner.add_argument("--device-ids", default="auto")
    runner.add_argument("--parallelism-mode", choices=("auto", "replica", "tensor-parallel"), default="auto")
    runner.add_argument("--model-memory-gb", type=float)
    runner.add_argument("--kv-cache-memory-gb", type=float)
    runner.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    runner.add_argument("--startup-timeout", type=int, default=600)
    runner.add_argument("--max-inflight-per-worker", type=int, default=4)
    runner.add_argument("--max-model-len", type=int, default=4096)
    runner.add_argument("--max-num-seqs", type=int, default=4)
    runner.add_argument("--tpu-profile-dir", help="Opt-in vLLM TorchTPU worker-profiler output directory")
    traces = sub.add_parser("analyze-tpu-traces", help="Offline analysis of saved vLLM TorchTPU profile artifacts")
    traces.add_argument("--trace-dir", required=True)
    traces.add_argument("--expected-world-size", type=int, default=8)
    traces.add_argument("--device-count", type=int, default=0, help="Detected device count from the matching hardware report; never inferred from traces")
    traces.add_argument("--report", help="Optional output JSON report path")
    args = parser.parse_args()
    if args.command == "analyze-tpu-traces":
        report = collect_tpu_profile_evidence(args.trace_dir, args.device_count, _package_version("vllm-torchtpu"),
                                               "", args.expected_world_size)
        report["profiling_window_stopped"] = None
        report["profiling_response"] = "offline analysis; no endpoint invoked"
        report["analysis_mode"] = "offline"
        report["physical_tpu_evidence"] = False if report["synthetic_session"] else bool(report["ranks_with_tpu_device_events"])
        raw = json.dumps(report, indent=2) + "\n"
        if args.report:
            destination = pathlib.Path(args.report)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(raw)
        print(raw, end="")
        return 0
    if args.command == "preflight":
        report = preflight(args.processor, args.model, args.architecture)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "ready-to-initialize" else 2
    try:
        return serve(args)
    except Exception as exc:
        permanent = isinstance(exc, BackendStartupFailure)
        retryable = isinstance(exc, (TimeoutError, ConnectionError))
        error = {"code": exc.code if permanent else "NetworkError" if retryable else "UNKNOWN_BACKEND_ERROR", "backend": args.processor, "device_identity": None,
                 "worker_identity": None, "model_identity": f"{args.model}@{args.revision}",
                 "model_initialization_state": "failed", "request_id": None, "batch_id": None,
                 "execution_stage": "initialization", "retryable": retryable, "permanent": permanent,
                 "diagnostic": f"{type(exc).__name__}: {exc}",
                 "recommended_recovery": exc.recommended_recovery if permanent else "bounded_retry" if retryable else "operator_inspection_before_manual_retry"}
        print(json.dumps({"event": "startup_failed", "error": error}), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
