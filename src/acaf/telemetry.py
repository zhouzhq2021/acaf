"""Hardware-independent model cost telemetry and GPU contention detection."""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass
class CostTracker:
    """Tracks model forward/backward/force-autograd evaluations and total atom evaluations."""

    n_model_forwards: int = 0
    n_model_backwards: int = 0
    n_force_autograd_passes: int = 0
    total_atom_evals: int = 0
    enabled: bool = True

    def reset(self) -> None:
        self.n_model_forwards = 0
        self.n_model_backwards = 0
        self.n_force_autograd_passes = 0
        self.total_atom_evals = 0

    def record_forward(self, n_atoms: int) -> None:
        if self.enabled:
            self.n_model_forwards += 1
            self.total_atom_evals += int(n_atoms)

    def record_backward(self, n: int = 1) -> None:
        if self.enabled:
            self.n_model_backwards += int(n)

    def record_force_autograd(self, n: int = 1) -> None:
        if self.enabled:
            self.n_force_autograd_passes += int(n)

    @contextmanager
    def paused(self) -> Iterator[None]:
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def to_dict(self) -> dict[str, int]:
        return {
            "n_model_forwards": int(self.n_model_forwards),
            "n_model_backwards": int(self.n_model_backwards),
            "n_force_autograd_passes": int(self.n_force_autograd_passes),
            "total_atom_evals": int(self.total_atom_evals),
        }


def _query_gpu_index_uuid_map() -> dict[str, int]:
    """Return mapping from GPU UUID string to physical integer index via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return {}
    mapping: dict[str, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                mapping[parts[1]] = int(parts[0])
            except ValueError:
                continue
    return mapping


def resolve_physical_gpu_index(device: str | torch.device = "cuda") -> int | None:
    """Resolve logical torch device to physical GPU index honoring CUDA_VISIBLE_DEVICES."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    logical_idx = 0 if dev.index is None else int(dev.index)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return logical_idx
    entries = [e.strip() for e in cvd.split(",") if e.strip()]
    if logical_idx >= len(entries):
        return logical_idx
    entry = entries[logical_idx]
    if entry.isdigit():
        return int(entry)
    uuid_map = _query_gpu_index_uuid_map()
    if entry in uuid_map:
        return uuid_map[entry]
    for uuid_str, idx in uuid_map.items():
        if entry in uuid_str or uuid_str in entry:
            return idx
    return logical_idx


def _parse_int(text: str, default: int = 0) -> int:
    try:
        return int(float(text.strip()))
    except Exception:
        return default


def query_gpu_competing_procs(
    device: str | torch.device = "cuda",
    *,
    pre_cuda_init: bool = False,
) -> dict[str, object]:
    """Detect competing compute processes on the target physical GPU.

    Combines PID inspection (pynvml or nvidia-smi compute-apps) with a memory/utilization
    heuristic so sandboxed PID namespaces still reliably flag external GPU occupancy.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return {
            "competing_gpu_procs": 0,
            "competing_pid_count": 0,
            "physical_gpu_index": None,
            "gpu_mem_used_mib": 0,
            "gpu_util_pct": 0,
            "external_mem_mib_est": 0.0,
            "is_clean": True,
            "detection_method": "cpu",
        }

    phys_idx = resolve_physical_gpu_index(dev)
    own_pid = os.getpid()
    gpu_uuid = ""
    gpu_mem_used_mib = 0
    gpu_util_pct = 0
    competing_pid_count = 0
    detection_method = "none"

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(phys_idx or 0))
            raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
            gpu_uuid = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu_mem_used_mib = int(mem_info.used // (1024 * 1024))
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util_pct = int(util.gpu)
            procs = []
            if hasattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v3"):
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses_v3(handle)
            elif hasattr(pynvml, "nvmlDeviceGetComputeRunningProcesses"):
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            competing_pid_count = sum(1 for p in procs if int(p.pid) != own_pid)
            detection_method = "pynvml+mem_heuristic"
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        try:
            gpu_out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            found = False
            for line in gpu_out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4 and _parse_int(parts[0], -1) == int(phys_idx or 0):
                    gpu_uuid = parts[1]
                    gpu_mem_used_mib = _parse_int(parts[2], 0)
                    gpu_util_pct = _parse_int(parts[3], 0)
                    found = True
                    break
            apps_out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            for line in apps_out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    app_uuid = parts[0]
                    app_pid = _parse_int(parts[1], -1)
                    if (not gpu_uuid or app_uuid == gpu_uuid) and app_pid != -1 and app_pid != own_pid:
                        competing_pid_count += 1
            detection_method = "nvidia_smi+mem_heuristic" if found else "nvidia_smi_missing_gpu"
        except Exception:
            detection_method = "unavailable"

    cuda_active = (not pre_cuda_init) and torch.cuda.is_initialized()
    if not cuda_active:
        external_mem_mib = float(gpu_mem_used_mib)
        heuristic_busy = (gpu_mem_used_mib > 256) or (gpu_util_pct > 5)
    else:
        logical_dev = torch.device(f"cuda:{0 if dev.index is None else dev.index}")
        own_reserved_mib = float(torch.cuda.memory_reserved(logical_dev)) / (1024.0 ** 2)
        external_mem_mib = max(0.0, float(gpu_mem_used_mib) - own_reserved_mib - 900.0)
        heuristic_busy = external_mem_mib > 1000.0

    competing_gpu_procs = competing_pid_count if competing_pid_count > 0 else (1 if heuristic_busy else 0)
    is_clean = competing_gpu_procs == 0

    return {
        "competing_gpu_procs": int(competing_gpu_procs),
        "competing_pid_count": int(competing_pid_count),
        "physical_gpu_index": phys_idx,
        "gpu_mem_used_mib": int(gpu_mem_used_mib),
        "gpu_util_pct": int(gpu_util_pct),
        "external_mem_mib_est": float(external_mem_mib),
        "is_clean": bool(is_clean),
        "detection_method": detection_method,
    }
