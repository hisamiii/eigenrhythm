"""Unified compute device selection and safe mixed-precision helpers.

Supports:
- NVIDIA CUDA (`cuda`)
- AMD ROCm HIP (`cuda` in PyTorch, detected via `torch.version.hip`)
- Apple Silicon Metal (`mps`)
- CPU fallback (`cpu`)
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any

import torch

log = logging.getLogger(__name__)


def physical_cpu_count(max_cores: int = 16) -> int:
    """Return physical-core count heuristic (capped at `max_cores`) for BLAS/PyTorch GEMMs."""
    n_cpu = os.cpu_count() or 4
    phys = n_cpu // 2 if n_cpu >= 8 else n_cpu
    return max(1, min(int(max_cores), phys))


def configure_cpu_threads(
    *,
    blas_threads: int | None = None,
    torch_threads: int | None = None,
) -> dict[str, int]:
    """Configure PyTorch OpenMP and NumPy/SciPy BLAS thread pools to physical cores (avoids SMT livelocks)."""
    n_blas = int(blas_threads) if blas_threads is not None else physical_cpu_count()
    n_torch = int(torch_threads) if torch_threads is not None else physical_cpu_count()
    torch.set_num_threads(max(1, n_torch))
    with contextlib.suppress(ImportError, RuntimeError):
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=max(1, n_blas), user_api="blas")
    return {"blas_threads": n_blas, "torch_threads": int(torch.get_num_threads())}


def is_rocm() -> bool:
    """True when PyTorch is built with AMD ROCm / HIP."""
    return bool(getattr(torch.version, "hip", None))


def mps_available() -> bool:
    """True when Apple Silicon MPS backend is available."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(requested: str | None = "auto") -> str:
    """Resolve a configured device string (`auto`, `cuda`, `cuda:0`, `mps`, `cpu`) to an available device.

    Priority for `auto`: `cuda` (NVIDIA CUDA or AMD ROCm HIP) -> `mps` -> `cpu`.
    """
    req = (requested or "auto").strip().lower()
    if req in ("", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        if mps_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return req
        log.warning("requested device %r but CUDA/ROCm is not available; falling back to cpu", requested)
        return "cpu"
    if req == "mps":
        if mps_available():
            return "mps"
        log.warning("requested device 'mps' is not available; falling back to cpu")
        return "cpu"
    return req


def autocast_dtype(device: str, amp: str = "auto") -> torch.dtype | None:
    """Return a safe autocast dtype for the given resolved device, or None for fp32.

    Gates fp16/bf16 autocast safely:
    - CPU or amp='fp32': None
    - ROCm (`cuda` + `torch.version.hip`): bf16 if supported else fp16
    - NVIDIA CUDA: bf16 when sm >= 80 and supported; fp16 when sm >= 70 (or explicit fp16)
    - Apple MPS: fp16
    """
    dev = resolve_device(device)
    mode = (amp or "auto").strip().lower()
    if dev == "cpu" or mode == "fp32":
        return None
    if dev.startswith("cuda"):
        if is_rocm():
            if mode == "fp16":
                return torch.float16
            if mode in ("auto", "bf16"):
                try:
                    if torch.cuda.is_bf16_supported():
                        return torch.bfloat16
                except Exception:  # noqa: BLE001
                    pass
                return torch.float16
            return None
        try:
            major, _ = torch.cuda.get_device_capability()
        except Exception:  # noqa: BLE001
            major = 0
        if mode == "bf16":
            if major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                return torch.bfloat16
            return torch.float16 if major >= 7 else None
        if mode == "fp16":
            return torch.float16 if major >= 7 else None
        # mode == "auto"
        if major >= 8:
            try:
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
            except Exception:  # noqa: BLE001
                pass
            return torch.float16
        return None
    if dev == "mps":
        return torch.float16 if mode in ("auto", "fp16", "bf16") else None
    return None


def autocast_ctx(device: str, amp: str = "auto"):
    """Context manager for safe mixed-precision autocast on the resolved device."""
    dev = resolve_device(device)
    dtype = autocast_dtype(dev, amp=amp)
    if dtype is None:
        return contextlib.nullcontext()
    dev_type = dev.split(":")[0]
    return torch.amp.autocast(device_type=dev_type, dtype=dtype)


def device_info(requested: str | None = "auto") -> dict[str, Any]:
    """Diagnostic summary of the resolved device (used by `eigenrhythm init` and logs)."""
    dev = resolve_device(requested)
    backend = "cpu"
    name = "cpu"
    if dev.startswith("cuda"):
        backend = "rocm" if is_rocm() else "cuda"
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            name = backend
    elif dev == "mps":
        backend = "mps"
        name = "Apple Silicon MPS"
    dtype = autocast_dtype(dev, "auto")
    return {
        "requested": requested or "auto",
        "device": dev,
        "backend": backend,
        "name": name,
        "autocast": str(dtype).replace("torch.", "") if dtype else "fp32",
    }
