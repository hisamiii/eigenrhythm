"""Unified compute device selection and safe mixed-precision helpers.

Supports:
- NVIDIA CUDA (`cuda`)
- AMD ROCm HIP (`cuda` in PyTorch, detected via `torch.version.hip`)
- Google Cloud / Colab TPU via PyTorch/XLA (`xla`, e.g. Trillium `V6E1` / `V5E1`)
- Apple Silicon Metal (`mps`)
- CPU fallback (`cpu`)
"""

from __future__ import annotations

import contextlib
import inspect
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


def _import_torch_xla() -> tuple[Any | None, Any | None]:
    """Import `(torch_xla, torch_xla.core.xla_model)` lazily without failing when absent."""
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm

        return torch_xla, xm
    except Exception:  # noqa: BLE001
        return None, None


def is_xla_device(device: str | torch.device | None) -> bool:
    """True when `device` refers to a PyTorch/XLA device."""
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type == "xla"
    return str(device).strip().lower().startswith(("xla", "tpu"))


def xla_available(*, allow_cpu_pjrt: bool = False) -> bool:
    """True when `torch_xla` is installed and backed by a hardware TPU/XLA device.

    When `allow_cpu_pjrt=False` (default for `auto` discovery), returns False on pure-CPU
    hosts where `torch_xla` is installed without TPU hardware so `auto` stays on native CPU.
    """
    torch_xla, xm = _import_torch_xla()
    if torch_xla is None or xm is None:
        return False
    if allow_cpu_pjrt:
        return True
    try:
        rt = getattr(torch_xla, "runtime", None)
        if rt is not None and hasattr(rt, "device_type"):
            dt = str(rt.device_type() or "").upper()
            if dt in ("TPU", "NEURON", "CUDA"):
                return True
            if dt == "CPU":
                return False
    except Exception:  # noqa: BLE001
        pass
    try:
        hw = str(xm.xla_device_hw(get_xla_device()) or "").upper()
        if hw in ("TPU", "NEURON", "CUDA"):
            return True
        if hw == "CPU":
            return False
    except Exception:  # noqa: BLE001
        pass
    pjrt = os.environ.get("PJRT_DEVICE", "").strip().upper()
    if pjrt in ("TPU", "NEURON"):
        return True
    if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME") or os.environ.get("TPU_ACCELERATOR_TYPE"):
        return True
    return False


def get_xla_device() -> torch.device:
    """Return the active PyTorch/XLA `torch.device` (`torch_xla.device()` or `xm.xla_device()`)."""
    torch_xla, xm = _import_torch_xla()
    if torch_xla is None or xm is None:
        raise RuntimeError("PyTorch/XLA (`torch_xla`) is not installed in this environment")
    dev_fn = getattr(torch_xla, "device", None)
    if callable(dev_fn):
        return dev_fn()
    return xm.xla_device()


def _accepts_wait_kwarg(fn: Any) -> bool:
    """Return True iff `fn` accepts a `wait` keyword argument (ignoring local variables)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get("wait")
    if p is not None and p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def xla_sync(*, wait: bool = False) -> None:
    """Trigger one XLA step barrier (`torch_xla.sync()` / `xm.mark_step()`), optionally waiting for device ops."""
    torch_xla, xm = _import_torch_xla()
    if torch_xla is None or xm is None:
        return
    sync_fn = getattr(torch_xla, "sync", None)
    if callable(sync_fn):
        if _accepts_wait_kwarg(sync_fn):
            sync_fn(wait=wait)
        else:
            sync_fn()
        if wait and hasattr(xm, "wait_device_ops"):
            xm.wait_device_ops()
        return
    xm.mark_step()
    if wait and hasattr(xm, "wait_device_ops"):
        xm.wait_device_ops()


def xla_hardware_info(device: torch.device | None = None) -> tuple[str, float]:
    """Return `(accelerator_name, hbm_gb)` for the active PyTorch/XLA device."""
    torch_xla, xm = _import_torch_xla()
    name = (
        os.environ.get("TPU_ACCELERATOR_TYPE")
        or os.environ.get("COLAB_TPU_TYPE")
        or ""
    ).strip()
    hbm_gb = 0.0
    if torch_xla is not None and xm is not None:
        try:
            dev = device if device is not None else get_xla_device()
            mem_fn = getattr(xm, "get_memory_info", None)
            if callable(mem_fn):
                mem = mem_fn(dev)
                if isinstance(mem, dict):
                    b_lim = float(mem.get("bytes_limit") or mem.get("kb_total", 0.0) * 1024.0)
                    if b_lim > 0.0:
                        hbm_gb = b_lim / (1024.0 ** 3)
        except Exception:  # noqa: BLE001
            pass
        if not name:
            try:
                hw = str(xm.xla_device_hw(device if device is not None else get_xla_device()) or "").upper()
                if hw == "TPU":
                    if hbm_gb >= 28.0:
                        name = "TPU v6e-1"
                    elif hbm_gb >= 14.0:
                        name = "TPU v5e-1"
                    else:
                        name = "TPU"
                elif hw:
                    name = f"XLA:{hw}"
            except Exception:  # noqa: BLE001
                pass
    if not name:
        name = "TPU v6e-1" if hbm_gb >= 28.0 else ("XLA" if torch_xla is not None else "CPU")
    elif name.upper() in ("V6E1", "V6E-1", "TPU_V6E1", "TPU-V6E-1"):
        name = "TPU v6e-1"
        if hbm_gb <= 0.0:
            hbm_gb = 32.0
    elif name.upper() in ("V5E1", "V5E-1", "TPU_V5E1", "TPU-V5E-1"):
        name = "TPU v5e-1"
        if hbm_gb <= 0.0:
            hbm_gb = 16.0
    return name, float(hbm_gb)


def amp_device_type(device_or_tensor: torch.Tensor | torch.device | str) -> str:
    """Return the canonical `torch.amp.autocast(device_type=...)` string (`cuda`, `xla`, `mps`, or `cpu`)."""
    if isinstance(device_or_tensor, torch.Tensor):
        dt = device_or_tensor.device.type
    elif isinstance(device_or_tensor, torch.device):
        dt = device_or_tensor.type
    else:
        dt = str(device_or_tensor).strip().lower().split(":", 1)[0]
    if dt == "tpu":
        return "xla"
    if dt in ("cuda", "xla", "mps"):
        return dt
    return "cpu"


def resolve_device(requested: str | None = "auto") -> str:
    """Resolve a configured device string (`auto`, `cuda`, `cuda:0`, `xla`, `tpu`, `mps`, `cpu`) to an available device.

    Priority for `auto`: `cuda` (NVIDIA CUDA or AMD ROCm HIP) -> `xla` (TPU) -> `mps` -> `cpu`.
    """
    req = (requested or "auto").strip().lower()
    if req in ("", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        if xla_available():
            return "xla"
        if mps_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return req
        log.warning("requested device %r but CUDA/ROCm is not available; falling back to cpu", requested)
        return "cpu"
    if req in ("xla", "tpu") or req.startswith("xla:"):
        if xla_available(allow_cpu_pjrt=True):
            return "xla" if req == "tpu" else req
        log.warning("requested device %r but torch_xla is not available; falling back to cpu", requested)
        return "cpu"
    if req == "mps":
        if mps_available():
            return "mps"
        log.warning("requested device 'mps' is not available; falling back to cpu")
        return "cpu"
    return req


def resolve_torch_device(requested: str | None = "auto") -> torch.device:
    """Resolve `requested` (`auto`, `cuda`, `xla`, `tpu`, `mps`, `cpu`) directly to a live `torch.device`."""
    dev = resolve_device(requested)
    if dev == "xla" or dev.startswith("xla:"):
        return get_xla_device()
    return torch.device(dev)


def autocast_dtype(device: str | torch.device, amp: str = "auto") -> torch.dtype | None:
    """Return a safe autocast dtype for the given resolved device, or None for fp32.

    Gates fp16/bf16 autocast safely:
    - CPU or amp='fp32': None
    - PyTorch/XLA (`xla`): bf16 (TPU native MXU precision)
    - ROCm (`cuda` + `torch.version.hip`): bf16 if supported else fp16
    - NVIDIA CUDA: bf16 when sm >= 80 and supported; fp16 when sm >= 70 (or explicit fp16)
    - Apple MPS: fp16
    """
    dev = device.type if isinstance(device, torch.device) else resolve_device(device)
    mode = (amp or "auto").strip().lower()
    if dev == "cpu" or mode == "fp32":
        return None
    if dev.startswith("xla"):
        return torch.bfloat16 if mode in ("auto", "bf16") else None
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


def autocast_ctx(device: str | torch.device, amp: str = "auto"):
    """Context manager for safe mixed-precision autocast on the resolved device."""
    dev = device.type if isinstance(device, torch.device) else resolve_device(device)
    dtype = autocast_dtype(dev, amp=amp)
    if dtype is None:
        return contextlib.nullcontext()
    dev_type = amp_device_type(dev)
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
    elif dev.startswith("xla"):
        backend = "xla"
        name, _ = xla_hardware_info()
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
