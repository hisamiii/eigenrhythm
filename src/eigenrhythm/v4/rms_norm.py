"""Deterministic single-pass `-16 dBFS` RMS normalization with smooth tanh soft-limiting.

Designed to cure the verified `Qwen3-ASR-1.7B AuT` `vocal_orth` loudness confound
(`max |r(PC1..3, mix_db)| = 0.5862 > 0.50`, `outputs/bet12_vocal_shootout/REPORT.md`)
while preventing hard clipping on high-crest-factor acoustic/jazz tracks and staying
100% NaN-safe on digital silence (`rms < 1e-8`).

Soft-limiter transfer curve (C1-smooth at `|u| = knee`, strictly bounded in `(-ceiling, +ceiling)`):
  - For `|u| <= knee`: `y = u` (exact linear gain, zero harmonic distortion, exact target RMS)
  - For `|u| > knee`:  `y = sign(u) * (knee + (ceiling - knee) * tanh((|u| - knee) / (ceiling - knee)))`
"""

from __future__ import annotations

import math

import numpy as np
import torch

from eigenrhythm.device import is_tpu_or_xla_device

DEFAULT_RMS_TARGET_DBFS: float = -16.0
DEFAULT_LIMITER_KNEE: float = 0.70
DEFAULT_LIMITER_CEILING: float = 0.99
DEFAULT_SILENCE_RMS_FLOOR: float = 1e-8


def dbfs_to_linear(dbfs: float) -> float:
    """Convert decibels relative to full scale (`dBFS`) to linear amplitude."""
    val = float(dbfs)
    if not math.isfinite(val):
        raise ValueError(f"FAIL-CLOSED: non-finite dBFS value: {dbfs!r}")
    return float(10.0 ** (val / 20.0))


def linear_to_dbfs(amp: float, *, floor_db: float = -160.0) -> float:
    """Convert non-negative linear RMS amplitude to `dBFS` (clamped at `floor_db` on silence)."""
    val = float(amp)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"FAIL-CLOSED: invalid linear amplitude: {amp!r}")
    if val <= 0.0:
        return float(floor_db)
    return float(max(floor_db, 20.0 * math.log10(val)))


def _validate_norm_params(
    target_dbfs: float,
    knee: float,
    ceiling: float,
    silence_floor: float,
) -> tuple[float, float, float, float]:
    target_rms = dbfs_to_linear(target_dbfs)
    k = float(knee)
    c = float(ceiling)
    sf = float(silence_floor)
    if not (math.isfinite(k) and math.isfinite(c) and math.isfinite(sf)):
        raise ValueError("FAIL-CLOSED: non-finite RMS normalization parameter")
    if not (0.0 < k < c <= 1.0):
        raise ValueError(f"FAIL-CLOSED: require 0 < knee < ceiling <= 1.0, got knee={k}, ceiling={c}")
    if target_rms >= c:
        raise ValueError(
            f"FAIL-CLOSED: target_dbfs={target_dbfs} (rms={target_rms:.4f}) must be below ceiling={c}"
        )
    if sf < 0.0:
        raise ValueError(f"FAIL-CLOSED: silence_floor must be >= 0, got {sf}")
    return target_rms, k, c, sf


def soft_limit_tanh_numpy(
    x: np.ndarray,
    *,
    knee: float = DEFAULT_LIMITER_KNEE,
    ceiling: float = DEFAULT_LIMITER_CEILING,
) -> np.ndarray:
    """Apply C1-smooth knee-based tanh soft-limiter in float64 precision, returning float32."""
    k = float(knee)
    c = float(ceiling)
    if not (0.0 < k < c <= 1.0):
        raise ValueError(f"FAIL-CLOSED: require 0 < knee < ceiling <= 1.0, got knee={k}, ceiling={c}")
    arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples passed to soft_limit_tanh_numpy")
    headroom = c - k
    abs_x = np.abs(arr)
    excess = np.maximum(abs_x - k, 0.0)
    limited_mag = np.where(abs_x > k, k + headroom * np.tanh(excess / headroom), abs_x)
    out = np.copysign(limited_mag, arr).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples produced by soft_limit_tanh_numpy")
    return out


def rms_normalize_tanh(
    wav: np.ndarray,
    *,
    target_dbfs: float = DEFAULT_RMS_TARGET_DBFS,
    knee: float = DEFAULT_LIMITER_KNEE,
    ceiling: float = DEFAULT_LIMITER_CEILING,
    silence_floor: float = DEFAULT_SILENCE_RMS_FLOOR,
) -> np.ndarray:
    """Single-pass deterministic RMS normalization to `target_dbfs` with smooth tanh soft-limiting.

    Supports 1D `(T,)`, 2D `(C, T)` (single shared gain preserves stereo balance), and
    3D `(B, C, T)` (independent per-batch gain). Fails closed on empty or non-finite input,
    and returns exact zeros (zero NaN/Inf) whenever waveform RMS `< silence_floor`.
    """
    target_rms, k, c, sf = _validate_norm_params(target_dbfs, knee, ceiling, silence_floor)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("FAIL-CLOSED: empty waveform passed to rms_normalize_tanh")
    if arr.ndim not in (1, 2, 3):
        raise ValueError(f"FAIL-CLOSED: expected 1D/2D/3D waveform, got shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise RuntimeError("FAIL-CLOSED: non-finite samples passed to rms_normalize_tanh")

    arr64 = arr.astype(np.float64, copy=False)
    reduce_axes = (0,) if arr.ndim == 1 else ((0, 1) if arr.ndim == 2 else (1, 2))
    rms = np.sqrt(np.mean(arr64 * arr64, axis=reduce_axes, keepdims=True))
    active = rms >= sf
    safe_rms = np.where(active, rms, 1.0)
    gain = np.where(active, target_rms / safe_rms, 0.0)
    scaled = arr64 * gain
    out = soft_limit_tanh_numpy(scaled, knee=k, ceiling=c)
    return np.ascontiguousarray(out, dtype=np.float32)


def soft_limit_tanh_torch(
    x: torch.Tensor,
    *,
    knee: float = DEFAULT_LIMITER_KNEE,
    ceiling: float = DEFAULT_LIMITER_CEILING,
) -> torch.Tensor:
    """Differentiable, XLA-static-shape C1-smooth knee-based tanh soft-limiter in FP32."""
    k = float(knee)
    c = float(ceiling)
    if not (0.0 < k < c <= 1.0):
        raise ValueError(f"FAIL-CLOSED: require 0 < knee < ceiling <= 1.0, got knee={k}, ceiling={c}")
    orig_dtype = x.dtype
    xf = x.float()
    headroom = c - k
    abs_x = xf.abs()
    excess = (abs_x - k).clamp_min(0.0)
    limited_mag = torch.where(abs_x > k, k + headroom * torch.tanh(excess / headroom), abs_x)
    # Preserve exact sign with 0 -> 0 (avoids NaN grad at 0 while staying smooth everywhere)
    out = torch.where(xf >= 0.0, limited_mag, -limited_mag)
    return out.to(dtype=orig_dtype) if orig_dtype != torch.float32 else out


def rms_normalize_tanh_torch(
    wav: torch.Tensor,
    *,
    target_dbfs: float = DEFAULT_RMS_TARGET_DBFS,
    knee: float = DEFAULT_LIMITER_KNEE,
    ceiling: float = DEFAULT_LIMITER_CEILING,
    silence_floor: float = DEFAULT_SILENCE_RMS_FLOOR,
    check_finite: bool = True,
) -> torch.Tensor:
    """PyTorch / XLA-safe single-pass `-16 dBFS` RMS normalization with smooth tanh soft-limiting.

    Supports `(T,)`, `(C, T)`, and `(B, C, T)`. Uses branchless `torch.where` so XLA/TPU tracing
    stays 100% static-shape with zero host syncs; `check_finite` is automatically skipped on XLA/TPU.
    """
    target_rms, k, c, sf = _validate_norm_params(target_dbfs, knee, ceiling, silence_floor)
    if wav.numel() == 0:
        raise ValueError("FAIL-CLOSED: empty waveform tensor passed to rms_normalize_tanh_torch")
    if wav.ndim not in (1, 2, 3):
        raise ValueError(f"FAIL-CLOSED: expected 1D/2D/3D waveform tensor, got shape={tuple(wav.shape)}")

    run_finite_check = bool(check_finite) and not is_tpu_or_xla_device(wav.device)
    if run_finite_check and not bool(torch.isfinite(wav).all().item()):
        raise RuntimeError("FAIL-CLOSED: non-finite samples passed to rms_normalize_tanh_torch")

    orig_dtype = wav.dtype
    xf = wav.float()
    reduce_dims = (0,) if xf.ndim == 1 else ((0, 1) if xf.ndim == 2 else (1, 2))
    mean_sq = (xf * xf).mean(dim=reduce_dims, keepdim=True)
    # Safe sqrt: clamp inside sqrt so backward wrt zero-silence never divides by 0!
    rms = torch.sqrt(mean_sq.clamp_min(1e-24))
    active = mean_sq >= (sf * sf)
    safe_rms = torch.where(active, rms, torch.ones_like(rms))
    gain = torch.where(active, target_rms / safe_rms, torch.zeros_like(rms))
    scaled = xf * gain
    out = soft_limit_tanh_torch(scaled, knee=k, ceiling=c)
    if run_finite_check and not bool(torch.isfinite(out).all().item()):
        raise RuntimeError("FAIL-CLOSED: non-finite samples produced by rms_normalize_tanh_torch")
    return out.to(dtype=orig_dtype) if orig_dtype != torch.float32 else out
