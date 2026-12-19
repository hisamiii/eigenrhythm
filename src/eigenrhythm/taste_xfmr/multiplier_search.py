"""Phase 3 Compute-Multiplier Search Loop for TasteXfmr + #622 GradCache.

Standalone rapid-iteration harness integrated inside `eigenrhythm.taste_xfmr` with:
  1. `InMemoryStage2Catalog`: pre-loads 141.8k Stage-2 embeddings into RAM (< 500 MB
     enforced hard ceiling, finite-checked fail-closed) for zero I/O stalls.
  2. `ComputeMultiplierHarness`: 5-min equal-wall-clock micro-runs, exact FLOPs
     accounting (reusing `estimate_taste_xfmr_step_flops`), strict `MFU >= 0.30` gate
     (never silently lowered), append-only JSONL ledger, atomic `best_recipe.json`,
     equal-budget fairness check, and mandatory 3x scale-transfer confirmation.
  3. Fail-closed artist- and track-disjoint validation guard (`zero_track_overlap_verified=True`
     AND `zero_artist_overlap_verified=True`, verified from actual ID sets at runtime
     using shared `eigenrhythm.textnorm.norm_artist_nfkd`).
  4. Toggleable zero-sync candidate multipliers:
       - `MuonAdamWHybrid` (5-step quintic Newton-Schulz on 2D TasteXfmr/trunk weights)
       - `SigLIPPairwiseLoss` vs InfoNCE (`TasteXfmrLoss`)
       - dwell-time / completion soft-label reliability weighting
       - hard-negative curriculum schedule (static-shape smooth ramp)
       - `#622` `GradCache` chunking configuration hook
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigenrhythm.taste_xfmr.model import TasteXfmrConfig
from eigenrhythm.textnorm import norm_artist_nfkd, split_artists

# Non-negotiable Phase-3 search constants (never silently lower STRICT_MFU_FLOOR).
STRICT_MFU_FLOOR: float = 0.30
DEFAULT_MICRO_WALL_CLOCK_S: float = 300.0
DEFAULT_SCALE_TRANSFER_FACTOR: float = 3.0
DEFAULT_MAX_CATALOG_RAM_MB: float = 500.0

DEFAULT_NO_DECAY_SUBSTRINGS: tuple[str, ...] = (
    "bias",
    "norm",
    "layernorm",
    "rmsnorm",
    "ln_",
    "embed",
    "log_logit_scale",
    "log_temperature",
    "logit_scale",
    "logit_bias",
)


# ---------------------------------------------------------------------------
# Leakage & MFU Guards (Fail-Closed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeakageGuardReport:
    """Explicit attestation that train/val (and optional test) splits have zero overlap."""

    verified: bool
    zero_track_overlap_verified: bool
    zero_artist_overlap_verified: bool
    track_overlap_count: int = 0
    artist_overlap_count: int = 0
    split_id: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_id_set(
    ids: Sequence[Any],
    split_name: str,
    *,
    canonicalize_artist: bool = False,
) -> set[str]:
    if len(ids) == 0:
        raise ValueError(f"{split_name} id list is empty; failing closed")
    out: set[str] = set()
    for raw in ids:
        if raw is None:
            raise ValueError(f"{split_name} contains None id; failing closed")
        s = str(raw).strip()
        if not s:
            raise ValueError(f"{split_name} contains blank id; failing closed")
        if canonicalize_artist:
            parts = split_artists(s)
            if not parts:
                norm = norm_artist_nfkd(s)
                out.add(norm if norm else s.lower())
            else:
                for part in parts:
                    norm = norm_artist_nfkd(part)
                    if norm:
                        out.add(norm)
        else:
            out.add(s.lower())
    return out


def assert_zero_leakage(report: LeakageGuardReport | None) -> None:
    """Strictly reject any run without verified zero track AND zero artist overlap."""
    if report is None:
        raise ValueError("leakage guard missing: run must provide LeakageGuardReport")
    if report.verified is not True:
        raise ValueError(
            f"leakage guard not verified (verified={report.verified!r}, note={report.note!r})"
        )
    if report.zero_track_overlap_verified is not True:
        raise ValueError(
            f"zero_track_overlap_verified must be True, got {report.zero_track_overlap_verified!r}"
        )
    if report.zero_artist_overlap_verified is not True:
        raise ValueError(
            f"zero_artist_overlap_verified must be True, got {report.zero_artist_overlap_verified!r}"
        )
    for field_name, val in (
        ("track_overlap_count", report.track_overlap_count),
        ("artist_overlap_count", report.artist_overlap_count),
    ):
        if not isinstance(val, int) or isinstance(val, bool):
            raise ValueError(f"{field_name} must be int, got {val!r}")
        if val != 0:
            raise ValueError(
                f"leakage detected: {field_name}={val} (must be 0, note={report.note!r})"
            )


def assert_artist_and_track_disjoint_split(
    train_track_ids: Sequence[Any],
    val_track_ids: Sequence[Any],
    train_artist_ids: Sequence[Any],
    val_artist_ids: Sequence[Any],
    *,
    test_track_ids: Sequence[Any] | None = None,
    test_artist_ids: Sequence[Any] | None = None,
    canonicalize_artists: bool = True,
    split_id: str = "phase3_artist_track_disjoint",
) -> LeakageGuardReport:
    """Fail-closed runtime verifier of actual track AND artist ID disjointness."""
    tr_t = _normalize_id_set(train_track_ids, "train_track")
    va_t = _normalize_id_set(val_track_ids, "val_track")
    tr_a = _normalize_id_set(train_artist_ids, "train_artist", canonicalize_artist=canonicalize_artists)
    va_a = _normalize_id_set(val_artist_ids, "val_artist", canonicalize_artist=canonicalize_artists)

    track_ov = len(tr_t & va_t)
    artist_ov = len(tr_a & va_a)
    parts = [f"tv_track_ov={track_ov}", f"tv_artist_ov={artist_ov}"]

    if test_track_ids is not None or test_artist_ids is not None:
        if test_track_ids is None or test_artist_ids is None:
            raise ValueError("must provide both test_track_ids and test_artist_ids when auditing test split")
        te_t = _normalize_id_set(test_track_ids, "test_track")
        te_a = _normalize_id_set(test_artist_ids, "test_artist", canonicalize_artist=canonicalize_artists)
        tt_ov = len(tr_t & te_t)
        vt_ov = len(va_t & te_t)
        ta_ov = len(tr_a & te_a)
        va_test_ov = len(va_a & te_a)
        track_ov += tt_ov + vt_ov
        artist_ov += ta_ov + va_test_ov
        parts.extend([
            f"tr_te_track_ov={tt_ov}",
            f"va_te_track_ov={vt_ov}",
            f"tr_te_artist_ov={ta_ov}",
            f"va_te_artist_ov={va_test_ov}",
        ])

    report = LeakageGuardReport(
        verified=(track_ov == 0 and artist_ov == 0),
        zero_track_overlap_verified=(track_ov == 0),
        zero_artist_overlap_verified=(artist_ov == 0),
        track_overlap_count=track_ov,
        artist_overlap_count=artist_ov,
        split_id=split_id,
        note=", ".join(parts),
    )
    assert_zero_leakage(report)
    return report


def assert_valid_mfu(mfu: float | None, floor: float = STRICT_MFU_FLOOR) -> float:
    """Strictly reject bool, missing, non-finite, below-floor, or unphysical (>1.0) MFU."""
    if not math.isfinite(floor) or floor < STRICT_MFU_FLOOR:
        raise ValueError(
            f"mfu floor {floor!r} is invalid or below STRICT_MFU_FLOOR={STRICT_MFU_FLOOR:.2f}; "
            "refusing to silently lower the gate"
        )
    if mfu is None:
        raise ValueError(f"MFU missing (None); required finite value in [{floor:.3f}, 1.0]")
    if isinstance(mfu, bool):
        raise ValueError(f"MFU must be numeric, got bool ({mfu!r})")
    mfu_f = float(mfu)
    if not math.isfinite(mfu_f):
        raise ValueError(f"MFU is non-finite ({mfu!r}); required finite value in [{floor:.3f}, 1.0]")
    if mfu_f < floor:
        raise ValueError(f"MFU {mfu_f:.4f} < strict floor {floor:.3f}")
    if mfu_f > 1.0:
        raise ValueError(f"MFU {mfu_f:.4f} > 1.0 (unphysical >100% MFU); failing closed")
    return mfu_f


# ---------------------------------------------------------------------------
# In-RAM Stage-2 Catalog (< 500 MB Budget Enforced)
# ---------------------------------------------------------------------------


class InMemoryStage2Catalog:
    """Pre-loaded Stage-2 catalog embeddings in contiguous RAM for zero I/O stalls.

    Stores embeddings strictly under `max_ram_mb` (default 500 MB). For 141.8k tracks:
      - 512-d float16 = 145.2 MB
      - 512-d float32 = 290.4 MB
      - 768-d float16 = 217.8 MB
    Fails closed on NaN/Inf values or budget violations.
    """

    def __init__(
        self,
        embeddings: torch.Tensor | np.ndarray,
        *,
        track_ids: Sequence[str] | None = None,
        artist_ids: Sequence[str] | None = None,
        dtype: torch.dtype = torch.float16,
        max_ram_mb: float = DEFAULT_MAX_CATALOG_RAM_MB,
    ) -> None:
        if max_ram_mb <= 0.0 or not math.isfinite(max_ram_mb):
            raise ValueError(f"max_ram_mb must be positive finite, got {max_ram_mb!r}")
        if isinstance(embeddings, np.ndarray):
            arr = embeddings
            if arr.ndim != 2:
                raise ValueError(f"expected 2D catalog array (N, D), got shape {arr.shape}")
            n_items, dim = int(arr.shape[0]), int(arr.shape[1])
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            est_bytes = n_items * dim * elem_bytes
            if est_bytes > max_ram_mb * 1024.0 * 1024.0:
                raise MemoryError(
                    f"Stage-2 catalog requires {est_bytes / (1024.0 * 1024.0):.1f} MB "
                    f"> max_ram_mb={max_ram_mb:.1f} MB; use float16 or shard"
                )
            if not np.isfinite(arr).all():
                raise ValueError("Stage-2 catalog embeddings contain NaN/Inf; failing closed")
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=dtype).contiguous()
        elif isinstance(embeddings, torch.Tensor):
            if embeddings.ndim != 2:
                raise ValueError(f"expected 2D catalog tensor (N, D), got shape {tuple(embeddings.shape)}")
            n_items, dim = int(embeddings.shape[0]), int(embeddings.shape[1])
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            est_bytes = n_items * dim * elem_bytes
            if est_bytes > max_ram_mb * 1024.0 * 1024.0:
                raise MemoryError(
                    f"Stage-2 catalog requires {est_bytes / (1024.0 * 1024.0):.1f} MB "
                    f"> max_ram_mb={max_ram_mb:.1f} MB; use float16 or shard"
                )
            if not bool(torch.isfinite(embeddings).all().item()):
                raise ValueError("Stage-2 catalog embeddings contain NaN/Inf; failing closed")
            t = embeddings.detach().to(device="cpu", dtype=dtype).contiguous()
        else:
            raise TypeError(f"unsupported embeddings type: {type(embeddings).__name__}")

        if n_items <= 0 or dim <= 0:
            raise ValueError(f"catalog must be non-empty 2D, got ({n_items}, {dim})")
        if track_ids is not None and len(track_ids) != n_items:
            raise ValueError(f"track_ids length {len(track_ids)} != catalog n_items {n_items}")
        if artist_ids is not None and len(artist_ids) != n_items:
            raise ValueError(f"artist_ids length {len(artist_ids)} != catalog n_items {n_items}")

        self.embeddings = t
        self.n_items = n_items
        self.dim = dim
        self.dtype = dtype
        self.track_ids = tuple(str(x) for x in track_ids) if track_ids is not None else None
        self.artist_ids = tuple(str(x) for x in artist_ids) if artist_ids is not None else None
        self.ram_bytes = int(t.numel() * t.element_size())
        self.ram_mb = float(self.ram_bytes) / (1024.0 * 1024.0)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        key: str | None = None,
        dtype: torch.dtype = torch.float16,
        max_ram_mb: float = DEFAULT_MAX_CATALOG_RAM_MB,
    ) -> InMemoryStage2Catalog:
        """Load Stage-2 embeddings from `.npy` or `.npz` strictly within `max_ram_mb`."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Stage-2 catalog file not found: {p}")
        track_ids: list[str] | None = None
        artist_ids: list[str] | None = None
        if p.suffix == ".npy":
            arr = np.load(p, mmap_mode="r")
            return cls(arr, dtype=dtype, max_ram_mb=max_ram_mb)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                target_key = key
                if target_key is None:
                    for cand in ("cf_emb", "embeddings", "emb", "z_cf"):
                        if cand in z.files:
                            target_key = cand
                            break
                if target_key is None or target_key not in z.files:
                    raise KeyError(f"no Stage-2 embedding array found in {p}; keys={z.files}")
                arr = np.asarray(z[target_key])
                if "track_ids" in z.files:
                    track_ids = [str(x) for x in z["track_ids"].tolist()]
                if "artist_ids" in z.files:
                    artist_ids = [str(x) for x in z["artist_ids"].tolist()]
            return cls(arr, track_ids=track_ids, artist_ids=artist_ids, dtype=dtype, max_ram_mb=max_ram_mb)
        raise ValueError(f"unsupported catalog extension {p.suffix!r} (expected .npy or .npz)")

    def gather(
        self,
        indices: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Zero-sync gather by index tensor (CPU or device-resident)."""
        if self.embeddings.device != indices.device and device is None:
            idx_src = indices.to(device=self.embeddings.device, dtype=torch.long)
            out = F.embedding(idx_src, self.embeddings)
        else:
            out = F.embedding(indices.to(device=self.embeddings.device, dtype=torch.long), self.embeddings)
        if device is not None:
            out = out.to(device=device)
        if out_dtype is not None and out.dtype != out_dtype:
            out = out.to(dtype=out_dtype)
        return out

    def to(self, device: torch.device | str) -> InMemoryStage2Catalog:
        self.embeddings = self.embeddings.to(device=device)
        return self


# ---------------------------------------------------------------------------
# Zero-Sync Candidate Multipliers
# ---------------------------------------------------------------------------


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1:
        return True
    lname = name.lower()
    return any(tok in lname for tok in DEFAULT_NO_DECAY_SUBSTRINGS)


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Muon polar factor approx).

    BF16/FP32 safe, preserves input shape and dtype, zero host synchronizations.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects 2D tensor, got shape {tuple(G.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    compute_dtype = torch.bfloat16 if orig_dtype in (torch.bfloat16, torch.float16) else torch.float32
    X = G.to(dtype=compute_dtype)

    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)

    norm = X.norm(p="fro").clamp_min(eps)
    X = X / norm

    for _ in range(steps):
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)
    return X.to(dtype=orig_dtype)


class MuonAdamWHybrid(torch.optim.Optimizer):
    """Hybrid Muon (2D matrices via 5-step Newton-Schulz) + AdamW (1D/bias/norm/excluded).

    Zero `.item()` / `.cpu()` / `.numpy()` host synchronizations inside `step()`.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 6e-4,
        muon_lr_mult: float = 1.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        aspect_scale: bool = True,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive finite, got {lr!r}")
        if muon_lr_mult <= 0.0 or not math.isfinite(muon_lr_mult):
            raise ValueError(f"muon_lr_mult must be positive finite, got {muon_lr_mult!r}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas!r}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay!r}")

        defaults = {
            "lr": float(lr),
            "muon_lr_mult": float(muon_lr_mult),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "aspect_scale": bool(aspect_scale),
            "use_muon": True,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            muon_lr_mult = float(group["muon_lr_mult"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            aspect_scale = bool(group["aspect_scale"])
            group_use_muon = bool(group.get("use_muon", True))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                use_muon = group_use_muon and (p.ndim == 2) and (min(p.size(0), p.size(1)) >= 2)
                if use_muon:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    g_cast = grad.to(dtype=buf.dtype)
                    buf.mul_(momentum).add_(g_cast)
                    upd = g_cast.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    scale = 1.0
                    if aspect_scale:
                        scale = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1))))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * muon_lr_mult * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * muon_lr_mult * scale)
                else:
                    if "step" not in state:
                        state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    step_t = state["step"]
                    if not isinstance(step_t, torch.Tensor):
                        step_t = torch.tensor(float(step_t), dtype=torch.float32, device=p.device)
                        state["step"] = step_t
                    step_t.add_(1.0)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    g_f = grad.float()

                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

                    bc1 = 1.0 - torch.pow(step_t.new_full((), beta1), step_t)
                    bc2 = 1.0 - torch.pow(step_t.new_full((), beta2), step_t)
                    step_size_t = lr / bc1
                    denom = (exp_avg_sq.sqrt() / bc2.sqrt()).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    update = (exp_avg / denom) * step_size_t
                    p.add_(update.to(dtype=p.dtype), alpha=-1.0)

        return loss


def build_muon_param_groups(
    model: nn.Module,
    *,
    lr: float = 6e-4,
    weight_decay: float = 0.01,
    muon_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    """Split trainable params into Muon (2D decayed matrices), AdamW decay (>=3D/non-Muon), and AdamW no-decay."""
    decay_2d: list[nn.Parameter] = []
    decay_adamw: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if _is_no_decay_param(name, p):
            no_decay.append(p)
        elif p.ndim == 2 and min(p.size(0), p.size(1)) >= 2:
            decay_2d.append(p)
        else:
            decay_adamw.append(p)
    groups: list[dict[str, Any]] = []
    if decay_2d:
        groups.append({
            "name": "muon_2d_decay",
            "params": decay_2d,
            "lr": float(lr),
            "muon_lr_mult": float(muon_lr_mult),
            "weight_decay": float(weight_decay),
            "use_muon": True,
        })
    if decay_adamw:
        groups.append({
            "name": "adamw_decay",
            "params": decay_adamw,
            "lr": float(lr),
            "muon_lr_mult": 1.0,
            "weight_decay": float(weight_decay),
            "use_muon": False,
        })
    if no_decay:
        groups.append({
            "name": "adamw_no_decay",
            "params": no_decay,
            "lr": float(lr),
            "muon_lr_mult": 1.0,
            "weight_decay": 0.0,
            "use_muon": False,
        })
    return groups


def compute_dwell_time_weights(
    dwell_seconds: torch.Tensor,
    *,
    skip_dwell_max_s: float = 45.0,
    bounce_dwell_min_s: float = 5.0,
    full_dwell_s: float = 180.0,
    bounce_weight: float = 0.25,
    min_weight: float = 0.1,
) -> torch.Tensor:
    """Static-shape dwell-time reliability weights for listening events (zero host syncs).

    - `< bounce_dwell_min_s`: `min_weight` (instant skip noise)
    - `[bounce_dwell_min_s, skip_dwell_max_s]`: `bounce_weight`
    - `(skip_dwell_max_s, full_dwell_s]`: linear ramp to `1.0`
    """
    if full_dwell_s <= skip_dwell_max_s:
        raise ValueError("full_dwell_s must exceed skip_dwell_max_s")
    if bounce_dwell_min_s < 0.0 or skip_dwell_max_s < bounce_dwell_min_s:
        raise ValueError("invalid dwell window thresholds")
    if not (0.0 <= min_weight <= bounce_weight <= 1.0):
        raise ValueError("weights must satisfy 0 <= min_weight <= bounce_weight <= 1")

    d = dwell_seconds.float().clamp_min(0.0)
    span = float(full_dwell_s - skip_dwell_max_s)
    ramp = ((d - float(skip_dwell_max_s)) / span).clamp(0.0, 1.0)
    pos_w = float(bounce_weight) + (1.0 - float(bounce_weight)) * ramp
    is_instant = d < float(bounce_dwell_min_s)
    is_bounce = (d >= float(bounce_dwell_min_s)) & (d <= float(skip_dwell_max_s))
    w = torch.where(is_bounce, torch.full_like(d, float(bounce_weight)), pos_w)
    w = torch.where(is_instant, torch.full_like(d, float(min_weight)), w)
    return w


class SigLIPPairwiseLoss(nn.Module):
    """Symmetric sigmoid pairwise contrastive loss with optional dwell-time soft weighting.

    Zero host synchronizations inside `forward()`.
    """

    def __init__(
        self,
        logit_scale_init: float = math.log(10.0),
        logit_bias_init: float = -10.0,
    ) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(logit_bias_init), dtype=torch.float32))

    def forward(
        self,
        query_emb: torch.Tensor,
        item_emb: torch.Tensor,
        *,
        dwell_weights: torch.Tensor | None = None,
        soft_targets: torch.Tensor | None = None,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q = F.normalize(query_emb.float(), p=2, dim=-1)
        k = F.normalize(item_emb.float(), p=2, dim=-1)
        bsz = q.size(0)
        scale = self.logit_scale.exp().clamp(1e-2, 100.0)
        logits = (q @ k.transpose(0, 1)) * scale + self.logit_bias

        if soft_targets is not None:
            targets = soft_targets.float().clamp(0.0, 1.0)
        else:
            targets = torch.eye(bsz, device=logits.device, dtype=torch.float32)
        # Proper cross-entropy: exact SigLIP for binary {0, 1} targets and proper
        # optimum logit = log(p / (1 - p)) for soft targets p in (0, 1).
        per_pair = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        if dwell_weights is not None:
            dw = dwell_weights.float().clamp_min(0.0)
            pair_w = 0.5 * (dw.unsqueeze(1) + dw.unsqueeze(0))
            loss = (per_pair * pair_w).sum() / (pair_w.sum().clamp_min(1e-6) / float(bsz))
        else:
            loss = per_pair.sum() / float(bsz)

        if not return_metrics:
            return loss, {}
        pos_prob = torch.sigmoid(torch.diag(logits)).mean().detach()
        return loss, {
            "siglip_loss": loss.detach(),
            "logit_scale": scale.detach(),
            "pos_prob": pos_prob,
        }


@dataclass(frozen=True)
class HardNegCurriculumSchedule:
    """Smooth static-shape curriculum schedule for hard-negative ratio & hardness weight."""

    start_hard_frac: float = 0.10
    end_hard_frac: float = 0.65
    start_weight: float = 0.15
    end_weight: float = 0.60
    mode: str = "cosine"  # "cosine" | "linear"

    def __post_init__(self) -> None:
        if not (0.0 <= self.start_hard_frac <= self.end_hard_frac <= 1.0):
            raise ValueError("hard-negative fractions must satisfy 0 <= start <= end <= 1")
        if self.start_weight < 0.0 or self.end_weight < self.start_weight:
            raise ValueError("hard-negative weights must satisfy 0 <= start_weight <= end_weight")
        if self.mode not in ("cosine", "linear"):
            raise ValueError(f"mode must be 'cosine' or 'linear', got {self.mode!r}")

    def progress(self, step: int, total_steps: int) -> float:
        if total_steps <= 1:
            return 1.0
        t = max(0.0, min(1.0, float(step) / float(max(1, total_steps - 1))))
        if self.mode == "cosine":
            return 0.5 * (1.0 - math.cos(math.pi * t))
        return t

    def get(self, step: int, total_steps: int) -> tuple[float, float]:
        """Return `(hard_frac, hard_neg_weight)` at `step`."""
        p = self.progress(step, total_steps)
        frac = self.start_hard_frac + (self.end_hard_frac - self.start_hard_frac) * p
        w = self.start_weight + (self.end_weight - self.start_weight) * p
        return float(frac), float(w)

    def apply_soft_mask(
        self,
        neg_scores: torch.Tensor,
        step: int,
        total_steps: int,
        *,
        valid_neg_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Static fixed-shape sort/rank curriculum mask over negatives (zero host syncs, no dynamic topk k)."""
        _B, C = neg_scores.shape
        frac, _ = self.get(step, total_steps)
        k = max(1, min(C, int(round(C * frac))))
        masked = neg_scores.detach()
        if valid_neg_mask is not None:
            masked = masked.masked_fill(~valid_neg_mask.to(device=neg_scores.device, dtype=torch.bool), -1e9)
        # Fixed-shape argsort + rank threshold keeps tensor shapes identical across every step on XLA.
        order = torch.argsort(masked, dim=-1, descending=True)
        ranks = torch.argsort(order, dim=-1)
        k_t = masked.new_full((), float(k))
        out = (ranks.to(dtype=masked.dtype) < k_t).to(dtype=masked.dtype)
        if valid_neg_mask is not None:
            out = out * valid_neg_mask.to(device=out.device, dtype=out.dtype)
        return out


# ---------------------------------------------------------------------------
# Phase-3 Config, Optimizer Factory, FLOPs & Default 30-min Candidate Suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase3MultiplierConfig:
    """Toggleable candidate multiplier recipe for Phase-3 TasteXfmr + #622 GradCache."""

    name: str = "baseline_adamw_infonce"
    loss_type: str = "infonce"  # "infonce" | "siglip"
    use_muon: bool = False
    muon_lr_mult: float = 1.0
    muon_ns_steps: int = 5
    use_dwell_weighting: bool = False
    skip_dwell_max_s: float = 45.0
    bounce_dwell_min_s: float = 5.0
    full_dwell_s: float = 180.0
    bounce_weight: float = 0.25
    use_hard_neg_curriculum: bool = False
    hard_neg_start_frac: float = 0.10
    hard_neg_end_frac: float = 0.65
    use_gradcache: bool = False
    gradcache_u_static: int = 2048
    gradcache_micro_bs: int = 64
    lr: float = 6e-4
    weight_decay: float = 0.01
    siglip_logit_scale_init: float = math.log(10.0)
    siglip_logit_bias_init: float = -10.0

    def __post_init__(self) -> None:
        if self.loss_type not in ("infonce", "siglip"):
            raise ValueError(f"loss_type must be 'infonce' or 'siglip', got {self.loss_type!r}")
        if self.lr <= 0.0 or not math.isfinite(self.lr):
            raise ValueError(f"lr must be positive finite, got {self.lr!r}")
        if self.muon_ns_steps < 1:
            raise ValueError(f"muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.use_gradcache:
            if self.gradcache_micro_bs <= 0 or self.gradcache_u_static <= 0:
                raise ValueError("gradcache dimensions must be positive")
            if self.gradcache_u_static % self.gradcache_micro_bs != 0:
                raise ValueError(
                    f"gradcache_u_static ({self.gradcache_u_static}) must be divisible by "
                    f"gradcache_micro_bs ({self.gradcache_micro_bs})"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_phase3_optimizer(
    model: nn.Module,
    cfg: Phase3MultiplierConfig,
) -> torch.optim.Optimizer:
    """Build either `MuonAdamWHybrid` or decoupled `AdamW` from `Phase3MultiplierConfig`."""
    if cfg.use_muon:
        groups = build_muon_param_groups(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            muon_lr_mult=cfg.muon_lr_mult,
        )
        return MuonAdamWHybrid(
            groups,
            lr=cfg.lr,
            muon_lr_mult=cfg.muon_lr_mult,
            ns_steps=cfg.muon_ns_steps,
            weight_decay=cfg.weight_decay,
        )
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_no_decay_param(name, p):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": cfg.lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def estimate_phase3_step_flops(
    model_cfg: TasteXfmrConfig,
    mult_cfg: Phase3MultiplierConfig,
    *,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    model: nn.Module | None = None,
    encoder_params: int | None = None,
    encoder_fwd_flops_per_track: float | None = None,
) -> float:
    """Exact analytical FLOPs per Phase-3 step, reusing `estimate_taste_xfmr_step_flops`.

    Includes:
      - Muon 5-step quintic Newton-Schulz orthogonalization FLOPs when `use_muon=True`.
      - GradCache Pass 1 (`no_grad` fwd) + Pass 3 (fwd+bwd recompute) FLOPs over
        `gradcache_u_static` tracks when `use_gradcache=True`.
    """
    from eigenrhythm.taste_xfmr.train import estimate_taste_xfmr_step_flops

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) if model is not None else None
    base_flops = float(
        estimate_taste_xfmr_step_flops(
            model_cfg,
            batch_size=batch_size,
            hist_len=hist_len,
            n_candidates=n_candidates,
            n_params=n_params,
        )
    )
    # Muon quintic Newton-Schulz overhead: 3 matrix multiplies per step * ns_steps on 2D matrices.
    muon_flops = 0.0
    if mult_cfg.use_muon and model is not None:
        for name, p in model.named_parameters():
            if not p.requires_grad or _is_no_decay_param(name, p) or p.ndim != 2:
                continue
            r, c = int(p.size(0)), int(p.size(1))
            short, long_ = (r, c) if r <= c else (c, r)
            if short >= 2:
                # A = X@X^T (2*s^2*l), A@A (2*s^3), B@X (2*s^2*l) per NS iteration
                muon_flops += float(mult_cfg.muon_ns_steps) * (4.0 * short * short * long_ + 2.0 * short * short * short)

    gradcache_flops = 0.0
    if mult_cfg.use_gradcache:
        u_static = float(mult_cfg.gradcache_u_static)
        if encoder_fwd_flops_per_track is not None and encoder_fwd_flops_per_track > 0.0:
            # Pass 1 (1x fwd) + Pass 3 (1x fwd + 2x bwd) = 4x forward FLOPs per unique track
            gradcache_flops = 4.0 * u_static * float(encoder_fwd_flops_per_track)
        elif encoder_params is not None and int(encoder_params) > 0:
            # Pass 1 (2 FLOPs/param) + Pass 3 (6 FLOPs/param) = 8 FLOPs/param per unique track
            gradcache_flops = 8.0 * u_static * float(encoder_params)
        else:
            # Conservative Pass-3 activation recompute factor when encoder size is omitted
            gradcache_flops = (1.0 / 3.0) * base_flops

    return base_flops + muon_flops + gradcache_flops


def build_default_phase3_candidates() -> list[tuple[str, dict[str, Any]]]:
    """Canonical 30-min Phase-3 sweep (1x 5-min baseline + 5x 5-min multiplier probes)."""
    specs = [
        Phase3MultiplierConfig(name="muon_adamw_hybrid", use_muon=True),
        Phase3MultiplierConfig(name="siglip_pairwise", loss_type="siglip"),
        Phase3MultiplierConfig(name="dwell_soft_labels", loss_type="siglip", use_dwell_weighting=True),
        Phase3MultiplierConfig(name="hard_neg_curriculum", use_hard_neg_curriculum=True),
        Phase3MultiplierConfig(name="gradcache_chunked", use_gradcache=True, gradcache_u_static=2048, gradcache_micro_bs=64),
    ]
    return [(s.name, s.to_dict()) for s in specs]


# ---------------------------------------------------------------------------
# Equal-Wall-Clock + Exact-FLOPs Harness (MFU >= 0.30, Mandatory 3x Transfer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """Measured telemetry returned by a baseline or candidate run callable."""

    val_metric: float
    wall_clock_s: float
    total_flops: float
    steps: int
    mfu: float | None
    leakage_guard: LeakageGuardReport | None
    train_loss: float | None = None
    wall_to_target_s: float | None = None
    flops_to_target: float | None = None
    metrics_extra: dict[str, float] = field(default_factory=dict)
    artifact_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["leakage_guard"] = (
            self.leakage_guard.to_dict() if self.leakage_guard is not None else None
        )
        return out


@dataclass(frozen=True)
class LedgerRecord:
    """Immutable append-only record written to `experiments.jsonl`."""

    run_id: str
    timestamp_s: float
    candidate_name: str
    role: str  # "baseline" | "candidate" | "scale_transfer"
    scale_factor: float
    parent_baseline_id: str | None
    config_hash: str
    config: dict[str, Any]
    metric_name: str
    metric_direction: str
    val_metric: float | None
    train_loss: float | None
    wall_clock_s: float | None
    total_flops: float | None
    steps: int | None
    mfu: float | None
    leakage_guard: dict[str, Any] | None
    wall_to_target_s: float | None
    flops_to_target: float | None
    wall_to_target_ratio: float | None
    flops_to_target_ratio: float | None
    metric_gain_at_equal_budget: float | None
    wall_budget_ratio: float | None
    flops_budget_ratio: float | None
    decision: str
    reason: str
    metrics_extra: dict[str, float] = field(default_factory=dict)
    artifact_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BestRecipe:
    """Persisted state of the promoted best Phase-3 recipe in `best_recipe.json`."""

    version: int = 1
    metric_name: str = "ndcg_at_10"
    metric_direction: str = "higher_is_better"
    micro_wall_clock_s: float = DEFAULT_MICRO_WALL_CLOCK_S
    scale_transfer_factor: float = DEFAULT_SCALE_TRANSFER_FACTOR
    mfu_floor: float = STRICT_MFU_FLOOR
    active_name: str | None = None
    active_run_id: str | None = None
    active_config: dict[str, Any] = field(default_factory=dict)
    active_config_hash: str = ""
    active_scale_factor: float = 1.0
    active_val_metric_1x: float | None = None
    active_val_metric_3x: float | None = None
    active_wall_to_target_ratio_1x: float | None = None
    active_wall_to_target_ratio_3x: float | None = None
    active_metric_gain_1x: float | None = None
    active_metric_gain_3x: float | None = None
    baseline_1x_run_id: str | None = None
    baseline_3x_run_id: str | None = None
    pending_scale_transfer: list[str] = field(default_factory=list)
    promoted_history: list[dict[str, Any]] = field(default_factory=list)
    reverted_candidates: list[dict[str, Any]] = field(default_factory=list)
    updated_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BestRecipe:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class FinalTestGuard:
    """Seals the untouched `final_test` split during iterative multiplier search."""

    def __init__(self, items: Sequence[Any], split_id: str) -> None:
        self._items = tuple(items)
        self.split_id = split_id
        self._unlocked = False
        self._audit_reason: str | None = None

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    def __len__(self) -> int:
        return len(self._items)

    def unlock_for_final_audit(self, reason: str) -> tuple[Any, ...]:
        if not reason or not reason.strip():
            raise ValueError("final_test unlock requires a non-empty audit reason")
        self._unlocked = True
        self._audit_reason = reason.strip()
        return self._items

    def peek_items(self) -> tuple[Any, ...]:
        if not self._unlocked:
            raise RuntimeError(
                f"final_test split {self.split_id!r} is sealed during search; "
                "call unlock_for_final_audit(reason=...) only after promotion"
            )
        return self._items


def _hash_config(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _validate_direction(metric_direction: str) -> str:
    if metric_direction not in ("higher_is_better", "lower_is_better"):
        raise ValueError(
            f"metric_direction must be 'higher_is_better' or 'lower_is_better', got {metric_direction!r}"
        )
    return metric_direction


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _signed_improvement(
    baseline_metric: float,
    candidate_metric: float,
    metric_direction: str,
) -> float:
    if metric_direction == "higher_is_better":
        return float(candidate_metric) - float(baseline_metric)
    return float(baseline_metric) - float(candidate_metric)


def compute_multiplier_metrics(
    baseline: RunResult,
    candidate: RunResult,
    metric_direction: str = "higher_is_better",
) -> dict[str, float | None]:
    """Compute compute-multiplier speedups and equal-budget fairness ratios."""
    _validate_direction(metric_direction)

    wall_to_target_ratio: float | None = None
    if (
        baseline.wall_to_target_s is not None
        and candidate.wall_to_target_s is not None
        and math.isfinite(baseline.wall_to_target_s)
        and math.isfinite(candidate.wall_to_target_s)
        and baseline.wall_to_target_s > 0.0
        and candidate.wall_to_target_s > 0.0
    ):
        wall_to_target_ratio = float(baseline.wall_to_target_s) / float(candidate.wall_to_target_s)

    flops_to_target_ratio: float | None = None
    if (
        baseline.flops_to_target is not None
        and candidate.flops_to_target is not None
        and math.isfinite(baseline.flops_to_target)
        and math.isfinite(candidate.flops_to_target)
        and baseline.flops_to_target > 0.0
        and candidate.flops_to_target > 0.0
    ):
        flops_to_target_ratio = float(baseline.flops_to_target) / float(candidate.flops_to_target)

    metric_gain: float | None = None
    if math.isfinite(baseline.val_metric) and math.isfinite(candidate.val_metric):
        metric_gain = _signed_improvement(baseline.val_metric, candidate.val_metric, metric_direction)

    wall_budget_ratio: float | None = None
    if baseline.wall_clock_s > 0.0 and math.isfinite(baseline.wall_clock_s) and math.isfinite(candidate.wall_clock_s):
        wall_budget_ratio = float(candidate.wall_clock_s) / float(baseline.wall_clock_s)

    flops_budget_ratio: float | None = None
    if baseline.total_flops > 0.0 and math.isfinite(baseline.total_flops) and math.isfinite(candidate.total_flops):
        flops_budget_ratio = float(candidate.total_flops) / float(baseline.total_flops)

    return {
        "wall_to_target_ratio": wall_to_target_ratio,
        "flops_to_target_ratio": flops_to_target_ratio,
        "metric_gain_at_equal_budget": metric_gain,
        "wall_budget_ratio": wall_budget_ratio,
        "flops_budget_ratio": flops_budget_ratio,
    }


class ComputeMultiplierHarness:
    """Equal-wall-clock + exact-FLOPs Phase-3 search runner with MFU >= 0.30 & 3x transfer."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        metric_name: str = "ndcg_at_10",
        metric_direction: str = "higher_is_better",
        micro_wall_clock_s: float = DEFAULT_MICRO_WALL_CLOCK_S,
        scale_transfer_factor: float = DEFAULT_SCALE_TRANSFER_FACTOR,
        mfu_floor: float = STRICT_MFU_FLOOR,
        wall_tolerance_pct: float = 0.10,
        flops_tolerance_pct: float = 0.10,
        min_gain_epsilon: float = 1e-6,
        require_target_for_ratio: bool = False,
        on_revert: Callable[[str, str], None] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.output_dir / "experiments.jsonl"
        self.best_recipe_path = self.output_dir / "best_recipe.json"

        self.metric_name = metric_name
        self.metric_direction = _validate_direction(metric_direction)
        if micro_wall_clock_s <= 0.0 or not math.isfinite(micro_wall_clock_s):
            raise ValueError(f"micro_wall_clock_s must be positive finite, got {micro_wall_clock_s!r}")
        if scale_transfer_factor < 3.0 or not math.isfinite(scale_transfer_factor):
            raise ValueError(
                f"scale_transfer_factor must be >= 3.0 (mandatory 3x transfer gate), got {scale_transfer_factor!r}"
            )
        if not math.isfinite(mfu_floor) or mfu_floor < STRICT_MFU_FLOOR:
            raise ValueError(
                f"mfu_floor {mfu_floor!r} is below STRICT_MFU_FLOOR={STRICT_MFU_FLOOR:.2f}; "
                "refusing to silently lower the gate"
            )
        if wall_tolerance_pct < 0.0 or flops_tolerance_pct < 0.0:
            raise ValueError("budget tolerances must be non-negative")

        self.micro_wall_clock_s = float(micro_wall_clock_s)
        self.scale_transfer_factor = float(scale_transfer_factor)
        self.mfu_floor = float(mfu_floor)
        self.wall_tolerance_pct = float(wall_tolerance_pct)
        self.flops_tolerance_pct = float(flops_tolerance_pct)
        self.min_gain_epsilon = float(min_gain_epsilon)
        self.require_target_for_ratio = bool(require_target_for_ratio)
        self.on_revert = on_revert

        self._baselines: dict[float, tuple[str, RunResult]] = {}
        self._pending_1x: dict[str, tuple[LedgerRecord, RunResult]] = {}

        if self.best_recipe_path.exists():
            data = json.loads(self.best_recipe_path.read_text(encoding="utf-8"))
            self.best = BestRecipe.from_dict(data)
        else:
            self.best = BestRecipe(
                metric_name=self.metric_name,
                metric_direction=self.metric_direction,
                micro_wall_clock_s=self.micro_wall_clock_s,
                scale_transfer_factor=self.scale_transfer_factor,
                mfu_floor=self.mfu_floor,
                updated_at_s=time.time(),
            )
            self._save_best()

    def _save_best(self) -> None:
        self.best.updated_at_s = time.time()
        _atomic_write_json(self.best_recipe_path, self.best.to_dict())

    def _append_ledger(self, record: LedgerRecord) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read_ledger(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        return [json.loads(line) for line in self.ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _make_run_id(self, candidate_name: str, scale_factor: float) -> str:
        safe = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in candidate_name)[:32]
        return f"{safe}_s{scale_factor:g}_{uuid.uuid4().hex[:8]}"

    def _empty_ratios(self) -> dict[str, float | None]:
        return {
            "wall_to_target_ratio": None,
            "flops_to_target_ratio": None,
            "metric_gain_at_equal_budget": None,
            "wall_budget_ratio": None,
            "flops_budget_ratio": None,
        }

    def _check_gates(self, result: RunResult) -> tuple[str | None, str]:
        try:
            assert_zero_leakage(result.leakage_guard)
        except ValueError as exc:
            return "rejected_leakage", str(exc)

        try:
            assert_valid_mfu(result.mfu, floor=self.mfu_floor)
        except ValueError as exc:
            return "rejected_mfu", str(exc)

        if not math.isfinite(result.val_metric):
            return "rejected_nonfinite", f"val_metric is non-finite ({result.val_metric!r})"
        if result.train_loss is not None and not math.isfinite(result.train_loss):
            return "rejected_nonfinite", f"train_loss is non-finite ({result.train_loss!r})"
        if not math.isfinite(result.wall_clock_s) or result.wall_clock_s <= 0.0:
            return "rejected_invalid_budget", f"wall_clock_s must be positive finite, got {result.wall_clock_s!r}"
        if not math.isfinite(result.total_flops) or result.total_flops <= 0.0:
            return "rejected_invalid_budget", f"total_flops must be positive finite, got {result.total_flops!r}"
        if result.steps <= 0:
            return "rejected_invalid_budget", f"steps must be positive int, got {result.steps!r}"
        if result.wall_to_target_s is not None and (
            not math.isfinite(result.wall_to_target_s) or result.wall_to_target_s <= 0.0
        ):
            return (
                "rejected_invalid_budget",
                f"wall_to_target_s must be positive finite when set, got {result.wall_to_target_s!r}",
            )
        if result.flops_to_target is not None and (
            not math.isfinite(result.flops_to_target) or result.flops_to_target <= 0.0
        ):
            return (
                "rejected_invalid_budget",
                f"flops_to_target must be positive finite when set, got {result.flops_to_target!r}",
            )
        for k, v in result.metrics_extra.items():
            if not math.isfinite(v):
                return "rejected_nonfinite", f"metrics_extra[{k!r}] is non-finite ({v!r})"
        return None, ""

    def _check_budget_fairness(self, ratios: dict[str, float | None]) -> tuple[str | None, str]:
        wr = ratios["wall_budget_ratio"]
        fr = ratios["flops_budget_ratio"]
        if wr is None or not math.isfinite(wr) or abs(wr - 1.0) > self.wall_tolerance_pct:
            return (
                "rejected_budget_skew",
                f"wall_clock budget ratio {wr!r} exceeds tolerance +/-{self.wall_tolerance_pct:.2%}",
            )
        if fr is None or not math.isfinite(fr) or abs(fr - 1.0) > self.flops_tolerance_pct:
            return (
                "rejected_budget_skew",
                f"FLOPs budget ratio {fr!r} exceeds tolerance +/-{self.flops_tolerance_pct:.2%}",
            )
        return None, ""

    def _build_record(
        self,
        *,
        run_id: str,
        candidate_name: str,
        role: str,
        scale_factor: float,
        parent_baseline_id: str | None,
        config: Mapping[str, Any],
        result: RunResult | None,
        ratios: dict[str, float | None],
        decision: str,
        reason: str,
    ) -> LedgerRecord:
        return LedgerRecord(
            run_id=run_id,
            timestamp_s=time.time(),
            candidate_name=candidate_name,
            role=role,
            scale_factor=float(scale_factor),
            parent_baseline_id=parent_baseline_id,
            config_hash=_hash_config(config),
            config=dict(config),
            metric_name=self.metric_name,
            metric_direction=self.metric_direction,
            val_metric=result.val_metric if result is not None else None,
            train_loss=result.train_loss if result is not None else None,
            wall_clock_s=result.wall_clock_s if result is not None else None,
            total_flops=result.total_flops if result is not None else None,
            steps=result.steps if result is not None else None,
            mfu=result.mfu if result is not None else None,
            leakage_guard=(
                result.leakage_guard.to_dict()
                if (result is not None and result.leakage_guard is not None)
                else None
            ),
            wall_to_target_s=result.wall_to_target_s if result is not None else None,
            flops_to_target=result.flops_to_target if result is not None else None,
            wall_to_target_ratio=ratios.get("wall_to_target_ratio"),
            flops_to_target_ratio=ratios.get("flops_to_target_ratio"),
            metric_gain_at_equal_budget=ratios.get("metric_gain_at_equal_budget"),
            wall_budget_ratio=ratios.get("wall_budget_ratio"),
            flops_budget_ratio=ratios.get("flops_budget_ratio"),
            decision=decision,
            reason=reason,
            metrics_extra=dict(result.metrics_extra) if result is not None else {},
            artifact_path=result.artifact_path if result is not None else "",
        )

    def _record_and_revert(self, record: LedgerRecord, *, trigger_callback: bool = False) -> LedgerRecord:
        self._append_ledger(record)
        if trigger_callback:
            self.best.reverted_candidates.append({
                "candidate_name": record.candidate_name,
                "run_id": record.run_id,
                "scale_factor": record.scale_factor,
                "decision": record.decision,
                "reason": record.reason,
            })
            self._save_best()
            if self.on_revert is not None:
                self.on_revert(record.candidate_name, record.reason)
        return record

    def _is_win(self, gain: float | None, wall_to_target_ratio: float | None) -> tuple[bool, str]:
        if self.require_target_for_ratio:
            if wall_to_target_ratio is not None and wall_to_target_ratio > 1.0 + self.min_gain_epsilon:
                return True, f"wall_to_target_ratio={wall_to_target_ratio:.3f}x"
            return False, f"wall_to_target_ratio={wall_to_target_ratio!r} did not beat 1.0x"
        if gain is not None and gain > self.min_gain_epsilon:
            if wall_to_target_ratio is not None and wall_to_target_ratio < 1.0 - self.min_gain_epsilon:
                return (
                    False,
                    f"metric_gain={gain:.6g} positive but wall_to_target_ratio={wall_to_target_ratio:.3f}x regressed",
                )
            return True, f"metric_gain={gain:.6g}"
        return False, f"metric_gain={gain!r} <= epsilon {self.min_gain_epsilon}"

    def record_baseline(
        self,
        name: str,
        config: Mapping[str, Any],
        result: RunResult,
        *,
        scale_factor: float = 1.0,
    ) -> LedgerRecord:
        if scale_factor <= 0.0 or not math.isfinite(scale_factor):
            raise ValueError(f"scale_factor must be positive finite, got {scale_factor!r}")

        if scale_factor >= self.scale_transfer_factor and 1.0 in self._baselines:
            _, base_1x = self._baselines[1.0]
            min_wall_ref = max(base_1x.wall_clock_s, self.micro_wall_clock_s)
            wall_ok = result.wall_clock_s >= scale_factor * min_wall_ref * (
                1.0 - self.wall_tolerance_pct
            )
            flops_ok = result.total_flops >= scale_factor * base_1x.total_flops * (
                1.0 - self.flops_tolerance_pct
            )
            if not (wall_ok and flops_ok):
                rec = self._build_record(
                    run_id=self._make_run_id(name, scale_factor),
                    candidate_name=name,
                    role="baseline",
                    scale_factor=scale_factor,
                    parent_baseline_id=self._baselines[1.0][0],
                    config=config,
                    result=result,
                    ratios=self._empty_ratios(),
                    decision="rejected_insufficient_scale",
                    reason=(
                        f"scaled baseline at {scale_factor:g}x must have BOTH "
                        f"wall_clock >= {scale_factor:g}x micro_wall_clock_s AND "
                        f"total_flops >= {scale_factor:g}x 1x baseline FLOPs"
                    ),
                )
                return self._record_and_revert(rec, trigger_callback=False)

        run_id = self._make_run_id(name, scale_factor)
        reject_dec, reject_reason = self._check_gates(result)
        if reject_dec is not None:
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="baseline",
                scale_factor=scale_factor,
                parent_baseline_id=None,
                config=config,
                result=result,
                ratios=self._empty_ratios(),
                decision=reject_dec,
                reason=reject_reason,
            )
            return self._record_and_revert(rec, trigger_callback=False)

        self._baselines[float(scale_factor)] = (run_id, result)
        if math.isclose(scale_factor, 1.0):
            self.best.baseline_1x_run_id = run_id
            if self.best.active_name is None:
                self.best.active_name = name
                self.best.active_run_id = run_id
                self.best.active_config = dict(config)
                self.best.active_config_hash = _hash_config(config)
                self.best.active_scale_factor = 1.0
                self.best.active_val_metric_1x = result.val_metric
        elif math.isclose(scale_factor, self.scale_transfer_factor):
            self.best.baseline_3x_run_id = run_id
            if self.best.active_run_id == self.best.baseline_1x_run_id:
                self.best.active_val_metric_3x = result.val_metric
        self._save_best()

        rec = self._build_record(
            run_id=run_id,
            candidate_name=name,
            role="baseline",
            scale_factor=scale_factor,
            parent_baseline_id=None,
            config=config,
            result=result,
            ratios=self._empty_ratios(),
            decision="baseline_accepted",
            reason=f"registered baseline at {scale_factor:g}x scale",
        )
        self._append_ledger(rec)
        return rec

    def evaluate_candidate(
        self,
        name: str,
        config: Mapping[str, Any],
        result: RunResult,
    ) -> LedgerRecord:
        if 1.0 not in self._baselines:
            raise RuntimeError("must call record_baseline(..., scale_factor=1.0) before evaluate_candidate")
        base_id, base_res = self._baselines[1.0]
        run_id = self._make_run_id(name, 1.0)

        reject_dec, reject_reason = self._check_gates(result)
        if reject_dec is not None:
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="candidate",
                scale_factor=1.0,
                parent_baseline_id=base_id,
                config=config,
                result=result,
                ratios=self._empty_ratios(),
                decision=reject_dec,
                reason=reject_reason,
            )
            return self._record_and_revert(rec, trigger_callback=True)

        ratios = compute_multiplier_metrics(base_res, result, metric_direction=self.metric_direction)
        budget_dec, budget_reason = self._check_budget_fairness(ratios)
        if budget_dec is not None:
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="candidate",
                scale_factor=1.0,
                parent_baseline_id=base_id,
                config=config,
                result=result,
                ratios=ratios,
                decision=budget_dec,
                reason=budget_reason,
            )
            return self._record_and_revert(rec, trigger_callback=True)

        won_base, base_why = self._is_win(ratios["metric_gain_at_equal_budget"], ratios["wall_to_target_ratio"])
        won_active = True
        active_why = ""
        if self.best.active_val_metric_1x is not None and self.best.active_run_id != base_id:
            gain_vs_active = _signed_improvement(
                self.best.active_val_metric_1x, result.val_metric, self.metric_direction
            )
            if gain_vs_active <= self.min_gain_epsilon:
                won_active = False
                active_why = f"did not beat active promoted 1x metric ({self.best.active_val_metric_1x:.6g})"

        if won_base and won_active:
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="candidate",
                scale_factor=1.0,
                parent_baseline_id=base_id,
                config=config,
                result=result,
                ratios=ratios,
                decision="pending_scale_transfer",
                reason=f"won 1x ({base_why}); requires {self.scale_transfer_factor:g}x confirmation before promotion",
            )
            self._pending_1x[name] = (rec, result)
            if name not in self.best.pending_scale_transfer:
                self.best.pending_scale_transfer.append(name)
            self._save_best()
            self._append_ledger(rec)
            return rec

        why = base_why if not won_base else active_why
        rec = self._build_record(
            run_id=run_id,
            candidate_name=name,
            role="candidate",
            scale_factor=1.0,
            parent_baseline_id=base_id,
            config=config,
            result=result,
            ratios=ratios,
            decision="reverted_no_gain",
            reason=f"1x did not win ({why}); auto-reverted",
        )
        return self._record_and_revert(rec, trigger_callback=True)

    def confirm_scale_transfer(
        self,
        name: str,
        config: Mapping[str, Any],
        result: RunResult,
        *,
        scale_factor: float = DEFAULT_SCALE_TRANSFER_FACTOR,
    ) -> LedgerRecord:
        if scale_factor < self.scale_transfer_factor or not math.isfinite(scale_factor):
            raise ValueError(
                f"scale_factor {scale_factor!r} < required {self.scale_transfer_factor:g}x transfer gate"
            )
        if name not in self._pending_1x:
            raise RuntimeError(f"candidate {name!r} has no passing 1x run pending scale-transfer confirmation")
        if float(scale_factor) not in self._baselines:
            raise RuntimeError(f"must call record_baseline(..., scale_factor={scale_factor:g}) first")
        if 1.0 not in self._baselines:
            raise RuntimeError("missing 1x baseline required to verify 3x scaling")

        rec_1x, _ = self._pending_1x[name]
        _, base_1x = self._baselines[1.0]
        base_id_3x, base_3x = self._baselines[float(scale_factor)]
        run_id = self._make_run_id(name, scale_factor)

        def _clear_pending() -> None:
            self._pending_1x.pop(name, None)
            if name in self.best.pending_scale_transfer:
                self.best.pending_scale_transfer.remove(name)

        min_wall_ref = max(base_1x.wall_clock_s, self.micro_wall_clock_s)
        wall_scaled = result.wall_clock_s >= scale_factor * min_wall_ref * (1.0 - self.wall_tolerance_pct)
        flops_scaled = result.total_flops >= scale_factor * base_1x.total_flops * (1.0 - self.flops_tolerance_pct)
        if not (wall_scaled and flops_scaled):
            _clear_pending()
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="scale_transfer",
                scale_factor=scale_factor,
                parent_baseline_id=base_id_3x,
                config=config,
                result=result,
                ratios=self._empty_ratios(),
                decision="rejected_insufficient_scale",
                reason=(
                    f"scale-transfer run must have BOTH wall_clock >= {scale_factor:g}x "
                    f"micro_wall_clock_s AND total_flops >= {scale_factor:g}x 1x baseline FLOPs"
                ),
            )
            return self._record_and_revert(rec, trigger_callback=True)

        reject_dec, reject_reason = self._check_gates(result)
        if reject_dec is not None:
            _clear_pending()
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="scale_transfer",
                scale_factor=scale_factor,
                parent_baseline_id=base_id_3x,
                config=config,
                result=result,
                ratios=self._empty_ratios(),
                decision=reject_dec,
                reason=reject_reason,
            )
            return self._record_and_revert(rec, trigger_callback=True)

        ratios = compute_multiplier_metrics(base_3x, result, metric_direction=self.metric_direction)
        budget_dec, budget_reason = self._check_budget_fairness(ratios)
        if budget_dec is not None:
            _clear_pending()
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="scale_transfer",
                scale_factor=scale_factor,
                parent_baseline_id=base_id_3x,
                config=config,
                result=result,
                ratios=ratios,
                decision=budget_dec,
                reason=budget_reason,
            )
            return self._record_and_revert(rec, trigger_callback=True)

        won_base, base_why = self._is_win(ratios["metric_gain_at_equal_budget"], ratios["wall_to_target_ratio"])
        won_active = True
        active_why = ""
        if self.best.active_val_metric_3x is not None and self.best.active_run_id != self.best.baseline_1x_run_id:
            gain_vs_active = _signed_improvement(
                self.best.active_val_metric_3x, result.val_metric, self.metric_direction
            )
            if gain_vs_active <= self.min_gain_epsilon:
                won_active = False
                active_why = f"did not beat active promoted {scale_factor:g}x metric ({self.best.active_val_metric_3x:.6g})"

        _clear_pending()
        if won_base and won_active:
            rec = self._build_record(
                run_id=run_id,
                candidate_name=name,
                role="scale_transfer",
                scale_factor=scale_factor,
                parent_baseline_id=base_id_3x,
                config=config,
                result=result,
                ratios=ratios,
                decision="promoted",
                reason=f"confirmed {scale_factor:g}x transfer ({base_why}); promoted to best_recipe.json",
            )
            self.best.active_name = name
            self.best.active_run_id = run_id
            self.best.active_config = dict(config)
            self.best.active_config_hash = rec.config_hash
            self.best.active_scale_factor = float(scale_factor)
            self.best.active_val_metric_1x = rec_1x.val_metric
            self.best.active_val_metric_3x = result.val_metric
            self.best.active_wall_to_target_ratio_1x = rec_1x.wall_to_target_ratio
            self.best.active_wall_to_target_ratio_3x = ratios["wall_to_target_ratio"]
            self.best.active_metric_gain_1x = rec_1x.metric_gain_at_equal_budget
            self.best.active_metric_gain_3x = ratios["metric_gain_at_equal_budget"]
            self.best.promoted_history.append({
                "candidate_name": name,
                "run_id": run_id,
                "scale_factor": float(scale_factor),
                "val_metric_1x": rec_1x.val_metric,
                "val_metric_3x": result.val_metric,
                "wall_to_target_ratio_3x": ratios["wall_to_target_ratio"],
                "metric_gain_3x": ratios["metric_gain_at_equal_budget"],
            })
            self._save_best()
            self._append_ledger(rec)
            return rec

        why = base_why if not won_base else active_why
        rec = self._build_record(
            run_id=run_id,
            candidate_name=name,
            role="scale_transfer",
            scale_factor=scale_factor,
            parent_baseline_id=base_id_3x,
            config=config,
            result=result,
            ratios=ratios,
            decision="reverted_scale_transfer_fail",
            reason=f"{scale_factor:g}x transfer failed ({why}); auto-reverted",
        )
        return self._record_and_revert(rec, trigger_callback=True)

    def run_search(
        self,
        baseline_name: str,
        baseline_config: Mapping[str, Any],
        candidates: Sequence[tuple[str, Mapping[str, Any]]],
        run_fn: Callable[[str, Mapping[str, Any], float], RunResult],
    ) -> dict[str, Any]:
        """End-to-end 1x 5-min micro-run sweep + mandatory 3x scale-transfer confirmation."""
        base_1x_rec = self.record_baseline(
            baseline_name,
            baseline_config,
            run_fn(baseline_name, baseline_config, 1.0),
            scale_factor=1.0,
        )
        if base_1x_rec.decision != "baseline_accepted":
            raise RuntimeError(f"1x baseline failed gates: {base_1x_rec.decision} ({base_1x_rec.reason})")

        records_1x: list[LedgerRecord] = []
        winners_1x: list[tuple[str, Mapping[str, Any]]] = []
        for cand_name, cand_cfg in candidates:
            rec = self.evaluate_candidate(cand_name, cand_cfg, run_fn(cand_name, cand_cfg, 1.0))
            records_1x.append(rec)
            if rec.decision == "pending_scale_transfer":
                winners_1x.append((cand_name, cand_cfg))

        records_3x: list[LedgerRecord] = []
        if winners_1x:
            base_3x_rec = self.record_baseline(
                baseline_name,
                baseline_config,
                run_fn(baseline_name, baseline_config, self.scale_transfer_factor),
                scale_factor=self.scale_transfer_factor,
            )
            if base_3x_rec.decision != "baseline_accepted":
                raise RuntimeError(
                    f"{self.scale_transfer_factor:g}x baseline failed gates: "
                    f"{base_3x_rec.decision} ({base_3x_rec.reason})"
                )
            for cand_name, cand_cfg in winners_1x:
                rec3 = self.confirm_scale_transfer(
                    cand_name,
                    cand_cfg,
                    run_fn(cand_name, cand_cfg, self.scale_transfer_factor),
                    scale_factor=self.scale_transfer_factor,
                )
                records_3x.append(rec3)

        return {
            "baseline_1x": base_1x_rec,
            "records_1x": records_1x,
            "records_3x": records_3x,
            "best_recipe": self.best.to_dict(),
        }
