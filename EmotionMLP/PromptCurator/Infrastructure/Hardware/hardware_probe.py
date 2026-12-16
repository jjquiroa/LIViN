#!/usr/bin/env python3
"""Best-effort hardware inventory. Optional ML packages are probed, never installed here."""
from __future__ import annotations
import json, math, os, platform, re, subprocess


def ram_bytes() -> int:
    host_total = 0
    try:
        if hasattr(os, "sysconf"):
            host_total = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    if not host_total:
        try:
            import psutil
            host_total = int(psutil.virtual_memory().total)
        except Exception:
            pass

    # In containers, cap host RAM by the cgroup memory limit when one is configured.
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path, "r", encoding="ascii").read().strip()
            if raw and raw != "max":
                limit = int(raw)
                if 0 < limit < (1 << 60):
                    host_total = min(host_total, limit) if host_total else limit
        except (OSError, ValueError):
            pass
    return host_total


def cpu_threads() -> int:
    available = int(os.cpu_count() or 1)
    try:
        available = min(available, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    # Respect cgroup v2 CPU quotas (quota/period is the effective CPU ceiling).
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max", "r", encoding="ascii").read().split()[:2]
        if quota != "max":
            available = min(available, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, available)


def main() -> None:
    system = platform.system()
    machine = platform.machine().lower()
    backend = "cpu"
    devices = []

    # CUDA and ROCm are both exposed by torch.cuda; torch.version.hip distinguishes ROCm.
    try:
        import torch
        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            count = torch.cuda.device_count()
            for index in range(count):
                try:
                    props = torch.cuda.get_device_properties(index)
                    total = int(getattr(props, "total_memory", 0) or 0)
                    free = 0
                    try:
                        free, _ = torch.cuda.mem_get_info(index)
                    except Exception:
                        pass
                    devices.append({"name": str(props.name), "totalMemoryBytes": total, "freeMemoryBytes": int(free)})
                except Exception:
                    devices.append({"name": f"GPU {index}", "totalMemoryBytes": 0, "freeMemoryBytes": 0})
        elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            backend = "xpu"
            for index in range(torch.xpu.device_count()):
                try:
                    props = torch.xpu.get_device_properties(index)
                    free = 0
                    try:
                        free, _ = torch.xpu.mem_get_info(index)
                    except Exception:
                        pass
                    devices.append({"name": str(props.name), "totalMemoryBytes": int(getattr(props, "total_memory", 0) or 0), "freeMemoryBytes": int(free)})
                except Exception:
                    devices.append({"name": f"Intel XPU {index}", "totalMemoryBytes": 0, "freeMemoryBytes": 0})
    except Exception:
        pass

    # PyTorch-native TorchTPU plugin (vllm-torchtpu) uses torch_xla/torch_tpu.
    if backend == "cpu":
        try:
            import torch_xla.runtime as xr
            count = int(xr.global_runtime_device_count())
            if count > 0:
                backend = "tpu-torch"
                devices = [{"name": f"TorchTPU device {i}", "totalMemoryBytes": 0, "freeMemoryBytes": 0}
                           for i in range(count)]
        except Exception:
            pass

    # JAX-based vLLM TPU plugin (vllm-tpu) is a separate supported installation route.
    if backend == "cpu":
        try:
            import jax
            tpu_devices = [d for d in jax.devices() if str(getattr(d, "platform", "")).lower() == "tpu"]
            if tpu_devices:
                backend = "tpu"
                devices = [{"name": str(d), "totalMemoryBytes": 0, "freeMemoryBytes": 0} for d in tpu_devices]
        except Exception:
            pass

    # Fallback to nvidia-smi when system Python has no PyTorch.
    if backend == "cpu":
        try:
            output = subprocess.check_output([
                "nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"
            ], text=True, stderr=subprocess.DEVNULL, timeout=5)
            rows = [line.strip() for line in output.splitlines() if line.strip()]
            if rows:
                backend = "cuda"
                for row in rows:
                    parts = [p.strip() for p in row.split(",")]
                    total = int(parts[1]) * 1024 * 1024 if len(parts) > 1 and parts[1].isdigit() else 0
                    free = int(parts[2]) * 1024 * 1024 if len(parts) > 2 and parts[2].isdigit() else 0
                    devices.append({"name": parts[0], "totalMemoryBytes": total, "freeMemoryBytes": free})
        except Exception:
            pass

    # Intel XPU system tooling can identify a discrete/Arc GPU before PyTorch XPU is installed.
    if backend == "cpu":
        try:
            output = subprocess.check_output(["xpu-smi", "discovery"], text=True, stderr=subprocess.DEVNULL, timeout=5)
            gpu_lines = [line.strip() for line in output.splitlines() if "gpu" in line.lower() or "intel" in line.lower()]
            if gpu_lines:
                backend = "xpu"
                devices = [{"name": line, "totalMemoryBytes": 0, "freeMemoryBytes": 0} for line in gpu_lines]
        except Exception:
            pass

    # ROCm system tooling can identify AMD accelerators before PyTorch is installed.
    if backend == "cpu":
        try:
            output = subprocess.check_output(["rocm-smi", "--showproductname"], text=True, stderr=subprocess.DEVNULL, timeout=5)
            if "GPU" in output.upper() or "AMD" in output.upper() or "RADEON" in output.upper():
                backend = "rocm"
                ids = sorted(set(re.findall(r"GPU\[(\d+)\]", output)))
                if ids:
                    devices = [{"name": f"AMD GPU {index}", "totalMemoryBytes": 0, "freeMemoryBytes": 0} for index in ids]
                else:
                    devices = [{"name": "AMD ROCm GPU", "totalMemoryBytes": 0, "freeMemoryBytes": 0}]
        except Exception:
            pass

    # Apple Silicon uses the separate vLLM-Metal backend, not upstream CUDA/CPU wheels.
    if backend == "cpu" and system == "Darwin" and machine in ("arm64", "aarch64"):
        backend = "metal"
        devices = [{"name": "Apple Silicon GPU (Metal; verify macOS/plugin/model support)", "totalMemoryBytes": 0, "freeMemoryBytes": 0}]

    print(json.dumps({
        "backend": backend,
        "operatingSystem": system,
        "architecture": machine,
        "cpuThreads": cpu_threads(),
        "ramBytes": ram_bytes(),
        "devices": devices,
    }))


if __name__ == "__main__":
    main()
