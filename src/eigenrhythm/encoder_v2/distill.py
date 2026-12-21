"""Wave 3 `encoder_v2` Stage-1 & Non-Forgetting Stage-2 Distillation Pipeline (`#550`).

Upgrades over `encoder_v1/distill.py`:
  1. **Per-head failure masking (`sanitize_teacher_target`)**: cleanly masks invalid, `NaN`/`Inf`,
     zero-norm, hubness-outlier, or non-vocal stem teacher targets per head without dropping whole
     tracks and with zero `NaN` gradient leakage.
  2. **Explicit `OMAR-RQ` / stem non-starvation loss-floor & balanced head weights**: raises
     `mix_omar` and `stem_omar` priors from `0.5` -> `1.8`, tightens `log_var_bounds` to
     `(-0.5, 0.7)`, and enforces hard per-head effective-weight floors (`>= 1.0` for `mix_omar`,
     `stem_omar`, `mert`, `clap2`, `mulan`) so `OMAR-RQ`/stems never starve.
  3. **Promoted `#573` teachers**: distills `MERT-v2-30s` (`EP/ALF` + depth groups),
     `CLAP2-L` mid-layers `[7,8,9,10]` (`EP/ALF` + whitened 512-d), `MuQ-MuLan`, `OMAR-RQ`
     full-mix + `htdemucs_ft` 4-stems, `stem_active`, and `dynamics_16` (`dynamics[:, 8] = mix_db`).
  4. **Non-forgetting Stage-2 CF training**: freezes 100% of the Stage-1 acoustic trunk & heads
     and trains ONLY `model.cf_branch` with Matryoshka (`MRL`) `d64/128/256` SigLIP 2 + FALCON
     false-negative downweighting (using frozen Stage-1 `mulan`/`clap2`/`mert` cosines with zero
     extra anchor forward pass!).
  5. **GPU-friendly augmentations**: vectorized `FeatureSpecAugment` (for cached `fp16` frontends)
     and `CommercialMasteringAugmentor` (LUFS loudness / mastering limiter / EQ tilt / codec /
     stereo width) + raw-audio unmasked parity tail scheduling.
  6. **Exact atomic checkpoint save/resume** including model, optimizer, scheduler, criterion, EMA,
     and full RNG states.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.device import _import_torch_xla, tpu_available, tpu_sync, xla_sync
from eigenrhythm.encoder_v1.augs import CODEC_PROFILES
from eigenrhythm.encoder_v1.distill import (
    ModelEMA,
    Stage2SigLIPTasteLoss,
    build_adamw_param_groups,
    build_wsd_lr_lambda,
    build_wsd_scheduler as _build_v1_wsd_scheduler,
    cosine_smooth_l1_loss,
    dispersive_loss,
    safe_smooth_l1_loss,
)
from eigenrhythm.encoder_v1.frontend import SAMPLE_RATE
from eigenrhythm.encoder_v2.model import MRL_CF_DIMS, EncoderV2Base

ALL4_WHITENED_TEACHER_KEYS: tuple[str, ...] = (
    "mulan",
    "clap2_mid",
    "clap2",
    "clap2_l",
    "mert_ep_alf",
    "mert_groups",
    "omar_mix_k",
    "omar_mix_g",
    "omar_stems",
)

STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES: tuple[str, ...] = (
    "pool_clap2_l.",
    "clap2_l_head.",
    "head_norms.clap2_l.",
    "layer_weights.clap2_l.",
)

# ---------------------------------------------------------------------------
# 1. Per-Head Target Sanitization & Masking (Zero-NaN Guarantee)
# ---------------------------------------------------------------------------


def sanitize_teacher_target(
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    min_norm: float = 1e-6,
    max_norm: float = 1e4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace any non-finite values with 0.0 and return `(clean_target, item_valid_mask)`.

    `item_valid_mask` has shape `target.shape[:-1]` (bool) and is True iff every element along
    the last dimension is finite, its L2 norm lies in `(min_norm, max_norm]`, and any caller-
    supplied `valid_mask` (shape `(B,)` or `target.shape[:-1]`) is True.
    """
    t = target.float()
    finite_elem = torch.isfinite(t)
    clean = torch.where(finite_elem, t, torch.zeros_like(t))
    finite_vec = finite_elem.all(dim=-1)
    norms = clean.norm(dim=-1)
    norm_ok = (norms > float(min_norm)) & (norms <= float(max_norm))
    ok = finite_vec & norm_ok

    if valid_mask is not None:
        vm = valid_mask.to(device=t.device, dtype=torch.bool)
        while vm.ndim < ok.ndim:
            vm = vm.unsqueeze(-1)
        ok = ok & vm.expand_as(ok)
    return clean, ok


def sanitize_scalar_target(
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    max_abs: float = 1e4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sanitize non-embedding scalar targets (e.g. `dynamics_16`, `stem_active`) per item."""
    t = target.float()
    finite_elem = torch.isfinite(t) & (t.abs() <= float(max_abs))
    clean = torch.where(finite_elem, t, torch.zeros_like(t))
    ok = finite_elem.all(dim=-1) if t.ndim >= 2 else finite_elem
    if valid_mask is not None:
        vm = valid_mask.to(device=t.device, dtype=torch.bool)
        while vm.ndim < ok.ndim:
            vm = vm.unsqueeze(-1)
        ok = ok & vm.expand_as(ok)
    return clean, ok


def _amp_dev_type(t: torch.Tensor) -> str:
    dt = t.device.type
    if dt in ("cuda", "tpu", "xla"):
        return dt
    return "cpu"


def _to_cpu_recursive(obj: Any) -> Any:
    """Recursively detach and move tensors to CPU for device-agnostic checkpoint serialization."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_recursive(v) for v in obj)
    return obj


def _all_grads_finite(params: list[nn.Parameter]) -> bool:
    """Return True iff every non-None `.grad` tensor across `params` is completely finite."""
    for p in params:
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            return False
    return True


def _ema_lerp_update(
    dsts: list[torch.Tensor],
    srcs: list[torch.Tensor],
    weight: float,
    *,
    use_foreach: bool | None = None,
) -> None:
    """Apply `dst.lerp_(src, weight)` using `_foreach_lerp_` on CUDA/CPU and XLA-safe tensor `lerp_` on XLA."""
    if not dsts:
        return
    dev = dsts[0].device
    allow_foreach = (dev.type != "xla") if use_foreach is None else bool(use_foreach)
    if allow_foreach:
        torch._foreach_lerp_(dsts, srcs, float(weight))
        return
    # CPU->device 0-d tensor creates a parameterized DeviceData HLO input on XLA (0 graph recompiles
    # as EMA decay ramps across steps) and avoids `_foreach_lerp_` CPU fallbacks.
    w_t = torch.tensor(float(weight), dtype=dsts[0].dtype).to(device=dev)
    for dst, src in zip(dsts, srcs, strict=True):
        dst.lerp_(src, w_t)


def _extract_xla_lr_groups(
    optimizer: torch.optim.Optimizer,
) -> list[tuple[dict[str, Any], torch.device, torch.dtype]]:
    """Temporarily replace XLA tensor `group['lr']` with Python float so `LambdaLR` stays pure-Python."""
    meta: list[tuple[dict[str, Any], torch.device, torch.dtype]] = []
    for g in optimizer.param_groups:
        lr_obj = g.get("lr")
        if isinstance(lr_obj, torch.Tensor) and lr_obj.device.type == "xla":
            meta.append((g, lr_obj.device, lr_obj.dtype))
            g["lr"] = float(g.get("_xla_lr_float", float(lr_obj.detach().cpu().item())))
    return meta


def _rebind_xla_lr_groups(meta: list[tuple[dict[str, Any], torch.device, torch.dtype]]) -> None:
    """Rebind Python float `group['lr']` as CPU->XLA `DeviceData` 0-d tensor (zero HLO constant baking)."""
    for g, dev, dt in meta:
        lr_val = float(g["lr"])
        g["_xla_lr_float"] = lr_val
        g["lr"] = torch.tensor(lr_val, dtype=dt).to(device=dev)


def _step_scheduler_device_safe(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    optimizer: torch.optim.Optimizer,
    *,
    is_xla: bool,
) -> None:
    """Step LR scheduler without calling `xla_tensor.fill_(python_float)` (prevents per-step HLO recompiles)."""
    if not is_xla:
        scheduler.step()
        return
    meta = _extract_xla_lr_groups(optimizer)
    try:
        scheduler.step()
    finally:
        _rebind_xla_lr_groups(meta)


def _step_optimizer_skip_zero_lr_groups(optimizer: torch.optim.Optimizer) -> None:
    """Run eager `optimizer.step()` while skipping `lr <= 0.0` param groups so frozen groups keep clean moments/step."""
    saved_grads: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for group in optimizer.param_groups:
        if "_xla_lr_float" in group:
            lr_f = float(group["_xla_lr_float"])
        else:
            lr_val = group.get("lr", 0.0)
            lr_f = float(lr_val.item()) if isinstance(lr_val, torch.Tensor) else float(lr_val)
        if lr_f <= 0.0:
            for p in group["params"]:
                if p.grad is not None:
                    saved_grads.append((p, p.grad))
                    p.grad = None
    try:
        pre_cwd = snapshot_cautious_wd_params(optimizer)
        optimizer.step()
        if pre_cwd:
            apply_cautious_weight_decay_from_update(optimizer, pre_cwd)
    finally:
        for p, g in saved_grads:
            p.grad = g


# ---------------------------------------------------------------------------
# 1b. Train-Split All-4 Teacher ZCA Whitener + Oblique Loudness-PC Removal (`v2.2`)
# ---------------------------------------------------------------------------


def _deterministic_stratified_subsample_positions(
    valid_idx: np.ndarray,
    prefix_shape: tuple[int, ...],
    max_samples: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Select up to `max_samples` positions in `[0, len(valid_idx))` without stride aliasing.

    When `prefix_shape` has trailing group/segment axes `(N, G)` or `(N, K, G)`, stratifies
    proportionally across every trailing slot `valid_idx % prod(prefix_shape[1:])` and samples
    uniformly without replacement across tracks using a deterministic RNG.
    """
    n_valid = int(valid_idx.size)
    if n_valid <= max_samples:
        return np.arange(n_valid, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    n_slots = int(np.prod(prefix_shape[1:])) if len(prefix_shape) > 1 else 1
    if n_slots <= 1 or n_slots > max_samples:
        pos = rng.choice(n_valid, size=int(max_samples), replace=False)
        pos.sort()
        return pos.astype(np.int64, copy=False)

    slots = valid_idx % n_slots
    buckets = [np.nonzero(slots == s)[0] for s in range(n_slots)]
    non_empty = [b for b in buckets if b.size > 0]
    if len(non_empty) <= 1:
        pos = rng.choice(n_valid, size=int(max_samples), replace=False)
        pos.sort()
        return pos.astype(np.int64, copy=False)

    sizes = np.array([b.size for b in non_empty], dtype=np.int64)
    raw_quotas = sizes * (float(max_samples) / float(n_valid))
    quotas = np.minimum(np.floor(raw_quotas).astype(np.int64), sizes)
    rem = int(max_samples - int(quotas.sum()))
    if rem > 0:
        fracs = raw_quotas - quotas
        order = np.argsort(-fracs, kind="mergesort")
        for idx_b in order:
            if rem <= 0:
                break
            if quotas[idx_b] < sizes[idx_b]:
                quotas[idx_b] += 1
                rem -= 1
        while rem > 0:
            progressed = False
            for idx_b in range(len(non_empty)):
                if rem <= 0:
                    break
                if quotas[idx_b] < sizes[idx_b]:
                    quotas[idx_b] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break

    parts = [
        b if int(q) >= b.size else rng.choice(b, size=int(q), replace=False)
        for b, q in zip(non_empty, quotas)
        if int(q) > 0
    ]
    pos = np.concatenate(parts, axis=0)
    pos.sort()
    return pos.astype(np.int64, copy=False)


class TeacherZCAWhitener:
    """Zero-leakage train-split-only teacher whitener with ZCA + oblique loudness-PC removal (`v2.2`).

    Fits strictly on Stage-1 train-split embeddings (and optional train `mix_db` loudness scalar
    from `dynamics[:, 8]`):
      1. Centers valid finite non-zero train vectors (`x_c = x - mu`).
      2. **Oblique loudness-PC removal** (when `remove_loudness_pc=True` and non-constant finite
         train `loudness` is supplied): fits the OLS loudness direction `b = Cov(x_c, l) / Var(l)`
         and regularized minimum-distortion oblique dual `w ~ (Sigma + lam * I)^-1 b` normalized
         so `w^T b = 1`, then projects `x_p = x_c - (x_c @ w) * b^T`. This guarantees
         `Cov(x_p, l) == 0` identically (and preserved under any subsequent linear ZCA map!) while
         preserving non-loudness vocal/melodic content in anisotropic teacher cones.
      3. **Regularized ZCA whitening** (`mode="zca"`): `W_zca = V diag((Lambda + eps)^-p) V^T`,
         safely handling rank-deficient covariances, small sample counts, constant `mix_db`, and
         `NaN`/`Inf` rows. Legacy `mode="pc1"` reproduces `v2.1` center + PC1-drop behavior.
      4. L2-renormalizes valid rows (zeroing out invalid/zero-norm inputs).
    """

    def __init__(
        self,
        *,
        mode: str = "zca",
        remove_loudness_pc: bool = True,
        drop_pc1: bool = False,
        zca_eps_ratio: float = 0.05,
        zca_eps_ratio_by_key: dict[str, float] | None = None,
        zca_power: float = 0.5,
        loudness_ridge_ratio: float = 0.05,
        max_loud_w_norm: float | None = None,
        max_fit_samples: int = 32_768,
        per_slot: bool = False,
    ):
        if mode not in ("zca", "pc1"):
            raise ValueError(f"Unsupported TeacherZCAWhitener mode={mode!r}; expected 'zca' or 'pc1'")
        if max_loud_w_norm is not None and (not math.isfinite(float(max_loud_w_norm)) or float(max_loud_w_norm) <= 0.0):
            raise ValueError(f"max_loud_w_norm must be finite and > 0.0, got {max_loud_w_norm}")
        self.mode = str(mode)
        self.remove_loudness_pc = bool(remove_loudness_pc)
        self.drop_pc1 = bool(drop_pc1)
        self.zca_eps_ratio = float(zca_eps_ratio)
        self.zca_eps_ratio_by_key: dict[str, float] = {
            str(k): float(v) for k, v in (zca_eps_ratio_by_key or {}).items()
        }
        for k, v in self.zca_eps_ratio_by_key.items():
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"zca_eps_ratio_by_key[{k!r}] must be finite and > 0.0, got {v}")
        self.zca_power = float(zca_power)
        self.loudness_ridge_ratio = float(loudness_ridge_ratio)
        self.max_loud_w_norm: float | None = None if max_loud_w_norm is None else float(max_loud_w_norm)
        self.max_fit_samples = int(max_fit_samples)
        self.per_slot = bool(per_slot)
        self.stats: dict[str, dict[str, np.ndarray]] = {}

    def resolve_zca_eps_ratio(self, key: str) -> float:
        """Resolve per-head `zca_eps_ratio` (exact key first, then glob/prefix patterns like `'omar_*'`)."""
        if key in self.zca_eps_ratio_by_key:
            return float(self.zca_eps_ratio_by_key[key])
        for pat, val in self.zca_eps_ratio_by_key.items():
            if fnmatch.fnmatchcase(key, pat):
                return float(val)
        return float(self.zca_eps_ratio)

    @staticmethod
    def _regularize_loud_w(
        loud_w: np.ndarray,
        b: np.ndarray,
        max_norm: float | None,
    ) -> np.ndarray:
        """Cap extreme oblique `loud_w` norms without breaking zero-covariance when feasible.

        When `||loud_w|| > max_norm`:
          1. If the minimum-norm exact orthogonal projector `w_orth = b / ||b||^2` satisfies
             `||w_orth|| <= max_norm`, solve along the exact zero-covariance affine segment
             `w(alpha) = (1 - alpha) * loud_w + alpha * w_orth` (where `w(alpha)^T b == 1` for
             every `alpha`) so `||w(alpha)|| == max_norm` while preserving `Cov(x_p, l) == 0`.
          2. Otherwise (tiny `||b||`, e.g. `omar_stems`), shrink `w_orth` smoothly to `max_norm`
             so `||loud_w|| <= max_norm` strictly and noise amplification is bounded.
        """
        if max_norm is None:
            return loud_w
        cap = float(max_norm)
        wn = float(np.linalg.norm(loud_w))
        if wn <= cap or wn <= 1e-12:
            return loud_w
        b_norm_sq = float(np.dot(b, b))
        if b_norm_sq <= 1e-16:
            return loud_w * (cap / wn)
        w_orth = b / b_norm_sq
        w_orth_norm = float(np.linalg.norm(w_orth))
        if w_orth_norm <= cap:
            # Because w_orth is parallel to b and (loud_w - w_orth) is orthogonal to b (since loud_w^T b = 1),
            # ||w_orth + (1 - alpha) * d||^2 = ||w_orth||^2 + (1 - alpha)^2 * ||d||^2 = cap^2.
            d = loud_w - w_orth
            d_norm_sq = float(np.dot(d, d))
            if d_norm_sq > 1e-16:
                scale_d = math.sqrt(max(0.0, cap * cap - w_orth_norm * w_orth_norm) / d_norm_sq)
                cand = w_orth + min(1.0, scale_d) * d
                cand_n = float(np.linalg.norm(cand))
                return cand * (cap / cand_n) if cand_n > cap else cand
            return w_orth
        return w_orth * (cap / max(w_orth_norm, 1e-12))

    def _fit_flat_subset(
        self,
        safe: np.ndarray,
        fin: np.ndarray,
        prefix_shape: tuple[int, ...],
        loud_flat: np.ndarray | None,
        *,
        norm_flat: np.ndarray | None = None,
        subtract_non_norm_only: bool | None = None,
        zca_eps_ratio_override: float | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        D = int(safe.shape[-1])
        valid_idx = np.nonzero(fin)[0]
        if valid_idx.size < 4:
            st = {
                "mean": np.zeros((D,), dtype=np.float32),
                "pc1": np.zeros((D,), dtype=np.float32),
                "loud_w": np.zeros((D,), dtype=np.float32),
                "loud_b": np.zeros((D,), dtype=np.float32),
                "zca_mat": np.eye(D, dtype=np.float32) if self.mode == "zca" else np.zeros((0, 0), dtype=np.float32),
            }
            return st, {"n_valid": float(valid_idx.size), "loudness_removed": 0.0, "loudness_fit_n": 0.0}

        if valid_idx.size > self.max_fit_samples:
            pos = _deterministic_stratified_subsample_positions(
                valid_idx, prefix_shape, int(self.max_fit_samples), seed=0
            )
            valid_idx = valid_idx[pos]

        valid_x = safe[valid_idx]  # (N_v, D) float64
        mu = valid_x.mean(axis=0)
        xc = valid_x - mu

        loud_w = np.zeros((D,), dtype=np.float64)
        loud_b = np.zeros((D,), dtype=np.float64)
        loud_removed = 0.0
        loud_fit_n = 0.0
        if self.remove_loudness_pc and loud_flat is not None:
            l_sub = loud_flat[valid_idx]
            l_fin = np.isfinite(l_sub)
            non_norm_sub: np.ndarray | None = None
            if norm_flat is not None:
                non_norm_sub = ~norm_flat[valid_idx]
                l_fit_mask = l_fin & non_norm_sub
            else:
                l_fit_mask = l_fin
            loud_fit_n = float(int(l_fit_mask.sum()))
            if int(l_fit_mask.sum()) >= 4:
                l_ok = l_sub[l_fit_mask]
                l_c = l_ok - l_ok.mean()
                l_ss = float(np.dot(l_c, l_c))
                if l_ss > 1e-10 * float(l_c.size):
                    xc_l = xc[l_fit_mask]
                    xc_l_c = xc_l - xc_l.mean(axis=0)
                    b = (xc_l_c.T @ l_c) / l_ss  # exact OLS loudness slope (D,)
                    b_norm = float(np.linalg.norm(b))
                    if b_norm > 1e-8:
                        cov_l = (xc_l_c.T @ xc_l_c) / float(max(1, l_c.size - 1))
                        cov_l = 0.5 * (cov_l + cov_l.T)
                        tr_l = float(np.mean(np.diag(cov_l)))
                        lam = max(self.loudness_ridge_ratio * max(tr_l, 0.0), 1e-6)
                        try:
                            w_raw = np.linalg.solve(cov_l + lam * np.eye(D, dtype=np.float64), b)
                            denom = float(np.dot(w_raw, b))
                            wn = float(np.linalg.norm(w_raw))
                            if np.isfinite(denom) and denom > 1e-8 * max(wn * b_norm, 1e-12):
                                loud_w = w_raw / denom
                            else:
                                loud_w = b / (b_norm * b_norm)
                        except np.linalg.LinAlgError:
                            loud_w = b / (b_norm * b_norm)
                        loud_w = self._regularize_loud_w(loud_w, b, self.max_loud_w_norm)
                        loud_b = b
                        # Apply oblique projection on train embeddings before ZCA fit.
                        # Default to subtracting ONLY on non-normalized rows when `norm_flat` is supplied so
                        # already-normalized tracks (e.g. Wave-4) never contaminate ZCA covariance.
                        sub_non_norm = (
                            (norm_flat is not None)
                            if subtract_non_norm_only is None
                            else bool(subtract_non_norm_only)
                        )
                        if sub_non_norm and non_norm_sub is not None:
                            xc_nn = xc[non_norm_sub]
                            xc[non_norm_sub] = xc_nn - np.outer(xc_nn @ loud_w, loud_b)
                        else:
                            xc = xc - np.outer(xc @ loud_w, loud_b)
                        loud_removed = 1.0

        eps_ratio_eff = (
            float(self.zca_eps_ratio) if zca_eps_ratio_override is None else float(zca_eps_ratio_override)
        )
        pc1 = np.zeros((D,), dtype=np.float64)
        if self.mode == "zca":
            cov_y = (xc.T @ xc) / float(max(1, xc.shape[0] - 1))
            cov_y = 0.5 * (cov_y + cov_y.T)
            evals, evecs = np.linalg.eigh(cov_y)
            evals = np.maximum(evals, 0.0)
            tr_mean = float(np.mean(evals))
            if self.drop_pc1 and evals[-1] > 1e-12:
                pc1 = evecs[:, -1]
                pc1_n = float(np.linalg.norm(pc1))
                if pc1_n > 1e-8:
                    pc1 = pc1 / pc1_n
                    xc = xc - np.outer(xc @ pc1, pc1)
                    cov_y = (xc.T @ xc) / float(max(1, xc.shape[0] - 1))
                    cov_y = 0.5 * (cov_y + cov_y.T)
                    evals, evecs = np.linalg.eigh(cov_y)
                    evals = np.maximum(evals, 0.0)
                    tr_mean = float(np.mean(evals))
            if tr_mean > 1e-10:
                eps = max(eps_ratio_eff * tr_mean, 1e-6)
                scale = (tr_mean + eps) ** self.zca_power
                inv_pow = np.power(evals + eps, -self.zca_power) * scale
                zca_mat = (evecs * inv_pow[None, :]) @ evecs.T
                zca_mat = 0.5 * (zca_mat + zca_mat.T)
            else:
                zca_mat = np.eye(D, dtype=np.float64)
            zca_out = zca_mat.astype(np.float32)
        else:
            if self.drop_pc1:
                # Deterministic stratified subsample (zero stride-aliasing across slots!)
                if xc.shape[0] <= 16_384:
                    sub = xc
                else:
                    pos_pc1 = _deterministic_stratified_subsample_positions(
                        valid_idx, prefix_shape, 16_384, seed=0
                    )
                    sub = xc[pos_pc1]
                _u, _s, vt = np.linalg.svd(sub, full_matrices=False)
                pc1 = vt[0]
                pc1_n = float(np.linalg.norm(pc1))
                if pc1_n > 1e-8:
                    pc1 = pc1 / pc1_n
            zca_out = np.zeros((0, 0), dtype=np.float32)

        st = {
            "mean": mu.astype(np.float32),
            "pc1": pc1.astype(np.float32),
            "loud_w": loud_w.astype(np.float32),
            "loud_b": loud_b.astype(np.float32),
            "zca_mat": zca_out,
        }
        return st, {
            "n_valid": float(valid_idx.size),
            "loudness_removed": loud_removed,
            "loudness_fit_n": loud_fit_n,
            "loud_w_norm": float(np.linalg.norm(loud_w)),
            "zca_eps_ratio_used": float(eps_ratio_eff),
        }

    def fit_key(
        self,
        key: str,
        train_vecs: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
        loudness: np.ndarray | None = None,
        loudness_norm_mask: np.ndarray | None = None,
        loudness_subtract_non_norm_only: bool | None = None,
    ) -> dict[str, float]:
        """Fit whitening + optional oblique loudness projection for `key` strictly on train rows.

        When `loudness_norm_mask` is supplied (boolean array where `True` marks loudness-normalized
        tracks such as Wave-4 and `False` marks raw-loudness tracks such as Wave-3), the loudness PC
        is estimated strictly on non-normalized (`~loudness_norm_mask`) rows and by default
        (`loudness_subtract_non_norm_only=None -> True`) subtracted ONLY on non-normalized rows
        before ZCA covariance estimation so normalized subsets never dilute the loudness slope or
        contaminate ZCA covariance. Exact backward compatibility is preserved when `loudness_norm_mask is None`.
        """
        x = np.asarray(train_vecs, dtype=np.float64)
        D = int(x.shape[-1])
        prefix_shape = x.shape[:-1]
        eps_ratio_key = self.resolve_zca_eps_ratio(key)

        if self.per_slot and x.ndim >= 3:
            slot_shape = x.shape[1:-1]
            N = int(x.shape[0])
            S = int(np.prod(slot_shape))
            xs = x.reshape(N, S, D)
            vm_s = (
                np.broadcast_to(np.asarray(valid_mask, dtype=bool), prefix_shape).reshape(N, S)
                if valid_mask is not None
                else None
            )
            loud_s: np.ndarray | None = None
            if loudness is not None:
                l_arr = np.asarray(loudness, dtype=np.float64)
                if l_arr.ndim == 1 and l_arr.shape[0] == N:
                    l_arr = l_arr.reshape((N,) + (1,) * (len(prefix_shape) - 1))
                loud_s = np.broadcast_to(l_arr, prefix_shape).reshape(N, S)
            norm_s: np.ndarray | None = None
            if loudness_norm_mask is not None:
                nm_arr = np.asarray(loudness_norm_mask, dtype=bool)
                if nm_arr.ndim == 1 and nm_arr.shape[0] == N:
                    nm_arr = nm_arr.reshape((N,) + (1,) * (len(prefix_shape) - 1))
                norm_s = np.broadcast_to(nm_arr, prefix_shape).reshape(N, S)

            mus = np.zeros((S, D), dtype=np.float32)
            pc1s = np.zeros((S, D), dtype=np.float32)
            lws = np.zeros((S, D), dtype=np.float32)
            lbs = np.zeros((S, D), dtype=np.float32)
            zcas = np.zeros((S, D, D), dtype=np.float32) if self.mode == "zca" else np.zeros((0, 0), dtype=np.float32)
            n_val_tot = 0.0
            loud_rem_any = 0.0
            loud_fit_tot = 0.0
            loud_w_norm_max = 0.0
            for s_i in range(S):
                flat_s = xs[:, s_i, :]
                fin_elem = np.isfinite(flat_s)
                safe_s = np.where(fin_elem, flat_s, 0.0)
                fin_s = np.all(fin_elem, axis=1) & (np.linalg.norm(safe_s, axis=1) > 1e-6)
                if vm_s is not None:
                    fin_s = fin_s & vm_s[:, s_i]
                l_col = loud_s[:, s_i] if loud_s is not None else None
                nm_col = norm_s[:, s_i] if norm_s is not None else None
                st_s, rep_s = self._fit_flat_subset(
                    safe_s,
                    fin_s,
                    (N,),
                    l_col,
                    norm_flat=nm_col,
                    subtract_non_norm_only=loudness_subtract_non_norm_only,
                    zca_eps_ratio_override=eps_ratio_key,
                )
                mus[s_i] = st_s["mean"]
                pc1s[s_i] = st_s["pc1"]
                lws[s_i] = st_s["loud_w"]
                lbs[s_i] = st_s["loud_b"]
                if self.mode == "zca":
                    zcas[s_i] = st_s["zca_mat"]
                n_val_tot += rep_s["n_valid"]
                loud_rem_any = max(loud_rem_any, rep_s["loudness_removed"])
                loud_fit_tot += rep_s.get("loudness_fit_n", 0.0)
                loud_w_norm_max = max(loud_w_norm_max, float(rep_s.get("loud_w_norm", 0.0)))

            self.stats[key] = {
                "mean": mus.reshape(*slot_shape, D),
                "pc1": pc1s.reshape(*slot_shape, D),
                "loud_w": lws.reshape(*slot_shape, D),
                "loud_b": lbs.reshape(*slot_shape, D),
                "zca_mat": zcas.reshape(*slot_shape, D, D) if self.mode == "zca" else zcas,
            }
            return {
                "n_valid": n_val_tot,
                "loudness_removed": loud_rem_any,
                "loudness_fit_n": loud_fit_tot,
                "loud_w_norm": loud_w_norm_max,
                "zca_eps_ratio_used": float(eps_ratio_key),
            }

        flat = x.reshape(-1, D)
        fin_elem = np.isfinite(flat)
        safe = np.where(fin_elem, flat, 0.0)
        fin = np.all(fin_elem, axis=1) & (np.linalg.norm(safe, axis=1) > 1e-6)
        if valid_mask is not None:
            vm = np.broadcast_to(np.asarray(valid_mask, dtype=bool), prefix_shape).reshape(-1)
            fin = fin & vm

        loud_flat: np.ndarray | None = None
        if loudness is not None:
            l_arr = np.asarray(loudness, dtype=np.float64)
            if l_arr.ndim == 1 and len(prefix_shape) > 1 and l_arr.shape[0] == prefix_shape[0]:
                l_arr = l_arr.reshape((prefix_shape[0],) + (1,) * (len(prefix_shape) - 1))
            loud_flat = np.broadcast_to(l_arr, prefix_shape).reshape(-1)

        norm_flat: np.ndarray | None = None
        if loudness_norm_mask is not None:
            nm_arr = np.asarray(loudness_norm_mask, dtype=bool)
            if nm_arr.ndim == 1 and len(prefix_shape) > 1 and nm_arr.shape[0] == prefix_shape[0]:
                nm_arr = nm_arr.reshape((prefix_shape[0],) + (1,) * (len(prefix_shape) - 1))
            norm_flat = np.broadcast_to(nm_arr, prefix_shape).reshape(-1)

        st, rep = self._fit_flat_subset(
            safe,
            fin,
            prefix_shape,
            loud_flat,
            norm_flat=norm_flat,
            subtract_non_norm_only=loudness_subtract_non_norm_only,
            zca_eps_ratio_override=eps_ratio_key,
        )
        self.stats[key] = st
        return rep

    def transform_key(
        self,
        key: str,
        vecs: np.ndarray,
        *,
        normalize: bool = True,
        loudness_norm_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform `(..., D)` numpy embeddings using train-fitted stats for `key` (shared or per-slot)."""
        if key not in self.stats:
            raise KeyError(f"TeacherZCAWhitener has not been fit on key {key!r}")
        st = self.stats[key]
        x = np.asarray(vecs, dtype=np.float32)
        fin = np.all(np.isfinite(x), axis=-1, keepdims=True)
        safe = np.where(np.isfinite(x), x, 0.0)
        orig_nz = np.linalg.norm(safe, axis=-1, keepdims=True) > 1e-6
        y = safe - st["mean"]
        loud_w = st["loud_w"]
        loud_b = st["loud_b"]
        if float(np.max(np.linalg.norm(loud_w, axis=-1))) > 1e-8 and float(np.max(np.linalg.norm(loud_b, axis=-1))) > 1e-8:
            proj = np.sum(y * loud_w, axis=-1, keepdims=True)
            if loudness_norm_mask is not None:
                nm = np.asarray(loudness_norm_mask, dtype=bool)
                prefix_shape = x.shape[:-1]
                if nm.ndim == 1 and len(prefix_shape) > 1 and nm.shape[0] == prefix_shape[0]:
                    nm = nm.reshape((prefix_shape[0],) + (1,) * (len(prefix_shape) - 1))
                apply_loud = (~np.broadcast_to(nm, prefix_shape))[..., None]
                y = np.where(apply_loud, y - proj * loud_b, y)
            else:
                y = y - proj * loud_b
        pc1 = st["pc1"]
        if self.drop_pc1 and float(np.max(np.linalg.norm(pc1, axis=-1))) > 1e-6:
            y = y - np.sum(y * pc1, axis=-1, keepdims=True) * pc1
        zca_mat = st["zca_mat"]
        if self.mode == "zca" and zca_mat.ndim >= 2 and zca_mat.shape[-2] == y.shape[-1] and zca_mat.shape[-1] == y.shape[-1]:
            if zca_mat.ndim == 2:
                y = y @ zca_mat
            else:
                y = np.matmul(y[..., None, :], zca_mat)[..., 0, :]
        if normalize:
            norms = np.linalg.norm(y, axis=-1, keepdims=True)
            y = y / np.maximum(norms, 1e-6)
        return np.where(fin & orig_nz, y, 0.0).astype(np.float32)

    def transform_tensor(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        normalize: bool = True,
        device_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
        loudness_norm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform `(..., D)` PyTorch tensor on CPU/GPU matching `transform_key` (compile-safe, zero `.item()`)."""
        if key not in self.stats:
            raise KeyError(f"TeacherZCAWhitener has not been fit on key {key!r}")
        x = tensor.float()
        dev = x.device
        ck = (key, str(dev))
        if device_cache is not None and ck in device_cache:
            ct = device_cache[ck]
        else:
            st = self.stats[key]
            has_loud = bool(
                float(np.max(np.linalg.norm(st["loud_w"], axis=-1))) > 1e-8
                and float(np.max(np.linalg.norm(st["loud_b"], axis=-1))) > 1e-8
            )
            has_pc1 = bool(self.drop_pc1 and float(np.max(np.linalg.norm(st["pc1"], axis=-1))) > 1e-6)
            zca_np = st["zca_mat"].astype(np.float32)
            D = int(st["mean"].shape[-1])
            has_zca = bool(self.mode == "zca" and zca_np.ndim >= 2 and zca_np.shape[-2] == D and zca_np.shape[-1] == D)
            ct = {
                "mean": torch.from_numpy(st["mean"].astype(np.float32)).to(device=dev),
                "pc1": torch.from_numpy(st["pc1"].astype(np.float32)).to(device=dev),
                "loud_w": torch.from_numpy(st["loud_w"].astype(np.float32)).to(device=dev),
                "loud_b": torch.from_numpy(st["loud_b"].astype(np.float32)).to(device=dev),
                "zca_mat": torch.from_numpy(zca_np).to(device=dev),
                "has_loud": has_loud,
                "has_pc1": has_pc1,
                "has_zca": has_zca,
                "zca_per_slot": bool(has_zca and zca_np.ndim > 2),
            }
            if device_cache is not None:
                device_cache[ck] = ct

        fin = torch.isfinite(x).all(dim=-1, keepdim=True)
        safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        orig_nz = torch.linalg.vector_norm(safe, dim=-1, keepdim=True) > 1e-6
        y = safe - ct["mean"]
        if ct["has_loud"]:
            loud_sub = torch.sum(y * ct["loud_w"], dim=-1, keepdim=True) * ct["loud_b"]
            if loudness_norm_mask is not None:
                nm_t = loudness_norm_mask.to(device=dev) != 0
                if nm_t.ndim == 1 and x.ndim > 2:
                    nm_t = nm_t.reshape((x.shape[0],) + (1,) * (x.ndim - 2))
                apply_loud = (~nm_t).unsqueeze(-1)
                y = torch.where(apply_loud, y - loud_sub, y)
            else:
                y = y - loud_sub
        if ct["has_pc1"]:
            y = y - torch.sum(y * ct["pc1"], dim=-1, keepdim=True) * ct["pc1"]
        if ct["has_zca"]:
            if ct["zca_per_slot"]:
                y = torch.matmul(y.unsqueeze(-2), ct["zca_mat"]).squeeze(-2)
            else:
                y = y @ ct["zca_mat"]
        if normalize:
            norms = torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp(min=1e-6)
            y = y / norms
        return torch.where(fin & orig_nz, y, torch.zeros_like(y)).to(dtype=tensor.dtype)

    def apply_to_targets_torch(
        self,
        targets: dict[str, torch.Tensor],
        *,
        device_cache: dict[tuple[str, str], dict[str, torch.Tensor]] | None = None,
        loudness_norm_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply train-fitted whitening to all matching keys in a Stage-1 target dict."""
        if not self.stats:
            return targets
        out = dict(targets)
        nm = loudness_norm_mask if loudness_norm_mask is not None else out.get("loudness_norm_mask")
        for k in self.stats:
            if k in out and out[k] is not None:
                out[k] = self.transform_tensor(
                    k, out[k], normalize=True, device_cache=device_cache, loudness_norm_mask=nm
                )
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "__meta_mode": np.asarray(self.mode),
            "__meta_remove_loudness_pc": np.asarray(int(self.remove_loudness_pc), dtype=np.int64),
            "__meta_drop_pc1": np.asarray(int(self.drop_pc1), dtype=np.int64),
            "__meta_zca_eps_ratio": np.asarray(self.zca_eps_ratio, dtype=np.float64),
            "__meta_zca_power": np.asarray(self.zca_power, dtype=np.float64),
            "__meta_loudness_ridge_ratio": np.asarray(self.loudness_ridge_ratio, dtype=np.float64),
            "__meta_per_slot": np.asarray(int(self.per_slot), dtype=np.int64),
        }
        if self.zca_eps_ratio_by_key:
            payload["__meta_zca_eps_ratio_by_key"] = np.asarray(
                json.dumps(self.zca_eps_ratio_by_key, sort_keys=True)
            )
        if self.max_loud_w_norm is not None:
            payload["__meta_max_loud_w_norm"] = np.asarray(float(self.max_loud_w_norm), dtype=np.float64)
        for k, d in self.stats.items():
            payload[f"{k}__mean"] = d["mean"]
            payload[f"{k}__pc1"] = d["pc1"]
            payload[f"{k}__loud_w"] = d["loud_w"]
            payload[f"{k}__loud_b"] = d["loud_b"]
            payload[f"{k}__zca_mat"] = d["zca_mat"]
        np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> TeacherZCAWhitener:
        with np.load(Path(path), allow_pickle=False) as z:
            mode = str(z["__meta_mode"].item()) if "__meta_mode" in z.files else "pc1"
            remove_loud = bool(int(z["__meta_remove_loudness_pc"].item())) if "__meta_remove_loudness_pc" in z.files else False
            drop_pc1 = bool(int(z["__meta_drop_pc1"].item())) if "__meta_drop_pc1" in z.files else True
            eps_ratio = float(z["__meta_zca_eps_ratio"].item()) if "__meta_zca_eps_ratio" in z.files else 0.05
            zca_power = float(z["__meta_zca_power"].item()) if "__meta_zca_power" in z.files else 0.5
            loud_ridge = float(z["__meta_loudness_ridge_ratio"].item()) if "__meta_loudness_ridge_ratio" in z.files else 0.05
            per_slot = bool(int(z["__meta_per_slot"].item())) if "__meta_per_slot" in z.files else False
            eps_by_key: dict[str, float] | None = None
            if "__meta_zca_eps_ratio_by_key" in z.files:
                raw_eps_map = json.loads(str(z["__meta_zca_eps_ratio_by_key"].item()))
                if isinstance(raw_eps_map, dict):
                    eps_by_key = {str(k): float(v) for k, v in raw_eps_map.items()}
            max_loud_w: float | None = None
            if "__meta_max_loud_w_norm" in z.files:
                mlw = float(z["__meta_max_loud_w_norm"].item())
                if math.isfinite(mlw) and mlw > 0.0:
                    max_loud_w = mlw
            w = cls(
                mode=mode,
                remove_loudness_pc=remove_loud,
                drop_pc1=drop_pc1,
                zca_eps_ratio=eps_ratio,
                zca_eps_ratio_by_key=eps_by_key,
                zca_power=zca_power,
                loudness_ridge_ratio=loud_ridge,
                max_loud_w_norm=max_loud_w,
                per_slot=per_slot,
            )
            keys = sorted({f.rsplit("__", 1)[0] for f in z.files if "__" in f and not f.startswith("__meta_")})
            for k in keys:
                mu = z[f"{k}__mean"].astype(np.float32)
                mu_shape = mu.shape
                w.stats[k] = {
                    "mean": mu,
                    "pc1": z[f"{k}__pc1"].astype(np.float32) if f"{k}__pc1" in z.files else np.zeros(mu_shape, dtype=np.float32),
                    "loud_w": z[f"{k}__loud_w"].astype(np.float32) if f"{k}__loud_w" in z.files else np.zeros(mu_shape, dtype=np.float32),
                    "loud_b": z[f"{k}__loud_b"].astype(np.float32) if f"{k}__loud_b" in z.files else np.zeros(mu_shape, dtype=np.float32),
                    "zca_mat": z[f"{k}__zca_mat"].astype(np.float32) if f"{k}__zca_mat" in z.files else np.zeros((0, 0), dtype=np.float32),
                }
        return w


# ---------------------------------------------------------------------------
# 2. Stage-1 Multi-Teacher Loss with Non-Starvation Floors & Failure Masking
# ---------------------------------------------------------------------------


def compute_koleo_loss(
    student: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eps: float = 1e-4,
    same_track_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape KoLeo anti-hubness loss `-mean(log(min_dist + eps))` masking self, invalid, & same-track pairs."""
    B = student.shape[0]
    device = student.device
    zero = student.new_zeros((), dtype=torch.float32)
    if B < 2:
        return zero, zero
    vm = valid_mask.to(device=device, dtype=torch.bool)
    vm_row = vm.unsqueeze(-1)
    s_f = student.float()
    s_clean = torch.where(vm_row, s_f, torch.zeros_like(s_f))
    z = F.normalize(s_clean, dim=-1)
    dot = (z @ z.T).clamp(-1.0, 1.0)
    sq_dist = (2.0 - 2.0 * dot).clamp(min=0.0)
    dist = torch.sqrt(sq_dist + 1e-8)
    eye = torch.eye(B, device=device, dtype=torch.bool)
    excl = eye if same_track_mask is None else (eye | same_track_mask.to(device=device, dtype=torch.bool))
    valid_pair = vm.unsqueeze(1) & vm.unsqueeze(0) & (~excl)
    row_has_nbr = vm & valid_pair.any(dim=1)
    large = dist.new_full((), 1e6)
    dist_masked = torch.where(valid_pair, dist, large)
    min_dist = dist_masked.amin(dim=1)
    safe_min_dist = torch.where(row_has_nbr, min_dist, dist.new_ones(()))
    row_loss = -torch.log(safe_min_dist + float(eps))
    n_rows = row_has_nbr.float().sum()
    has_rows = n_rows > 0.0
    raw_loss = (row_loss * row_has_nbr.float()).sum() / n_rows.clamp(min=1.0)
    return torch.where(has_rows, raw_loss, zero), has_rows.float()


def compute_cross_head_vicreg_loss(
    head_entries: list[tuple[str, torch.Tensor, torch.Tensor]],
    *,
    cov_weight: float = 1.0,
    var_weight: float = 1.0,
    var_gamma: float = 1.0,
    mean_norm_weight: float = 1.0,
    corr_eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape cone-safe cross-head VICReg correlation + mean-norm + variance floor.

    Rescales each L2-normalized head by `sqrt(D_h)` so isotropic unit-sphere coordinates have unit
    variance (calibrating `var_gamma=1.0` across 256/512/960-d heads).

    Uses per-dimension standardized (Pearson correlation) off-diagonal blocks plus an explicit
    hypersphere mean-norm penalty (`||mean(unit_vec)||^2`, in `[0, 1]`) instead of raw centered
    covariance so mean-shift cone collapse cannot shrink `l_cov` quadratically via `1 - ||mu||^2`.
    Computes per-pair correlation blocks with exact joint validity masks `vm_i & vm_j`.
    """
    if len(head_entries) == 0:
        raise ValueError("compute_cross_head_vicreg_loss requires at least one head entry")
    if float(corr_eps) <= 0.0:
        raise ValueError(f"corr_eps must be > 0, got {corr_eps}")
    if float(mean_norm_weight) < 0.0:
        raise ValueError(f"mean_norm_weight must be >= 0, got {mean_norm_weight}")
    ref = head_entries[0][1]
    B = ref.shape[0]
    device = ref.device
    zero = ref.new_zeros((), dtype=torch.float32)
    if B < 2:
        return zero, zero

    eps = float(corr_eps)
    want_cov = float(cov_weight) > 0.0
    want_var = float(var_weight) > 0.0
    want_mu = want_cov and float(mean_norm_weight) > 0.0

    scaled_z: list[torch.Tensor] = []
    valid_masks: list[torch.Tensor] = []
    dims: list[int] = []
    var_num = zero
    var_den = zero
    mu_num = zero
    mu_den = zero

    for _hname, s_t, vm_t in head_entries:
        vm = vm_t.to(device=device, dtype=torch.bool)
        d_h = int(s_t.shape[-1])
        s_f = s_t.float()
        s_clean = torch.where(vm.unsqueeze(-1), s_f, torch.zeros_like(s_f))
        z_h = F.normalize(s_clean, dim=-1) * math.sqrt(float(d_h))
        scaled_z.append(z_h)
        valid_masks.append(vm)
        dims.append(d_h)

        if want_var or want_mu:
            w_h = vm.float().unsqueeze(-1)
            cnt_h = vm.float().sum()
            mu_h = (z_h * w_h).sum(dim=0, keepdim=True) / cnt_h.clamp(min=1.0)
            ok_h = (cnt_h >= 2.0).float()
            if want_var:
                c_h = (z_h - mu_h) * w_h
                var_h = c_h.pow(2).sum(dim=0) / (cnt_h - 1.0).clamp(min=1.0)
                std_h = torch.sqrt(var_h + eps)
                l_vh = F.relu(float(var_gamma) - std_h).mean()
                var_num = var_num + torch.where(cnt_h >= 2.0, l_vh, zero)
                var_den = var_den + ok_h
            if want_mu:
                # mu_h.pow(2).mean() == ||mean(unit_vec_h)||^2 in [0, 1] (0=zero-mean, 1=full cone collapse)
                mu_num = mu_num + torch.where(cnt_h >= 2.0, mu_h.pow(2).mean(), zero)
                mu_den = mu_den + ok_h

    l_var = torch.where(var_den > 0.0, var_num / var_den.clamp(min=1.0), zero)
    l_cov = zero
    if want_cov:
        # Audit #6 P0-2: Per-head batch-dual Gram uniformity loss (zero cross-head i!=j orthogonalization
        # so multi-teacher agreement is preserved, and O(1/D_i) isotropic Gaussian noise floor independent
        # of batch size B instead of the O(D_cat / B) Marchenko-Pastur rank-deficiency explosion).
        n_heads = len(scaled_z)
        cov_num = zero
        cov_den = zero
        for i in range(n_heads):
            zi = scaled_z[i]
            vmi = valid_masks[i]
            di = dims[i]
            n_i = vmi.float().sum()
            wi = vmi.float().unsqueeze(-1)
            denom_i = (n_i - 1.0).clamp(min=1.0)
            ci = (zi - (zi * wi).sum(dim=0, keepdim=True) / n_i.clamp(min=1.0)) * wi
            var_i = ci.pow(2).sum(dim=0, keepdim=True) / denom_i
            ui = ci / torch.sqrt(var_i + eps)
            # Dual Gram G_i = (1 / D_i) U_i U_i^T has expectation P_center = I_n - (1/n) 1 1^T on valid rows.
            # On isotropic Gaussian: E[||G_i - P_center||_F^2 / (n*(n-1))] ~= 1 / D_i (independent of B!).
            # On rank-r collapse: loss ~= 1 / r (e.g. ~1.0 for rank-1 collapse).
            valid_pair = vmi.unsqueeze(1) & vmi.unsqueeze(0)
            eye_b = torch.eye(B, device=device, dtype=torch.float32)
            p_center = torch.where(
                valid_pair,
                eye_b - (1.0 / n_i.clamp(min=1.0)),
                torch.zeros((B, B), device=device, dtype=torch.float32),
            )
            gram_i = (ui @ ui.T) / float(max(di, 1))
            diff_i = torch.where(valid_pair, gram_i - p_center, torch.zeros_like(gram_i))
            blk = diff_i.pow(2).sum() / (n_i * denom_i).clamp(min=1.0)
            ok_i = (n_i >= 2.0).float()
            cov_num = cov_num + torch.where(n_i >= 2.0, blk, zero)
            cov_den = cov_den + ok_i
        l_mu = torch.where(mu_den > 0.0, mu_num / mu_den.clamp(min=1.0), zero)
        l_gram = torch.where(cov_den > 0.0, cov_num / cov_den.clamp(min=1.0), zero)
        l_cov = l_gram + float(mean_norm_weight) * l_mu
    return l_cov, l_var


class EncoderV2Stage1Loss(nn.Module):
    """Wave 3 Stage-1 distillation loss for `#573` promoted teachers with non-starvation floors.

    Guarantees:
      1. `mix_omar` and `stem_omar` never starve (`DEFAULT_TEACHER_WEIGHTS = 1.8`, hard floor
         `>= 1.0`, tightened uncertainty `log_var_bounds = (-0.5, 0.7)`).
      2. Invalid / `NaN` / hubness-outlier / non-vocal teacher targets are cleanly masked per head
         without dropping whole tracks or polluting gradients.
    """

    TEACHER_KEYS: tuple[str, ...] = (
        "mulan",
        "clap2",
        "mert",
        "mix_omar",
        "stem_omar",
        "stem_gate",
        "compact_rel",
        "dynamics",
    )
    DEFAULT_TEACHER_WEIGHTS: ClassVar[dict[str, float]] = {
        "mulan": 2.0,
        "clap2": 2.0,
        "mert": 2.0,
        "mix_omar": 1.8,
        "stem_omar": 1.8,
        "stem_gate": 1.2,
        "compact_rel": 1.2,
        "dynamics": 0.8,
    }
    DEFAULT_WEIGHT_FLOORS: ClassVar[dict[str, float]] = {
        "mulan": 1.0,
        "clap2": 1.0,
        "mert": 1.0,
        "mix_omar": 1.0,
        "stem_omar": 1.0,
        "stem_gate": 0.7,
        "compact_rel": 0.6,
        "dynamics": 0.4,
    }
    DISPERSION_KEYS: tuple[str, ...] = (
        "mulan",
        "clap2",
        "clap2_mid",
        "mert",
        "mert_ep",
        "mert_groups",
        "mix_omar",
        "stem_omar",
    )

    def __init__(
        self,
        *,
        use_uncertainty_weighting: bool = True,
        teacher_weights: dict[str, float] | None = None,
        weight_floors: dict[str, float] | None = None,
        log_var_bounds: tuple[float, float] = (-0.5, 0.7),
        log_var_upper_bounds: dict[str, float] | None = None,
        use_angular_dispersion_norm: bool = True,
        disp_momentum: float = 0.05,
        dispersive_weight: float = 0.03,
        mulan_dispersive_weight: float = 0.0,
        clap2_dispersive_weight: float = 0.0,
        dispersive_temperature: float = 0.5,
        rel_cos_weight: float = 0.0,
        rel_cos_loss_type: str = "mse",
        rel_cos_huber_beta: float = 0.1,
        w_clap2_l: float = 0.0,
        koleo_weight: float = 0.0,
        koleo_heads: tuple[str, ...] = ("mulan", "clap2", "clap2_l", "mert"),
        koleo_eps: float = 1e-4,
        rel_kl_weight: float = 0.0,
        rel_kl_temp: float = 0.1,
        cross_head_cov_weight: float = 0.0,
        vicreg_var_weight: float = 0.0,
        vicreg_var_gamma: float = 1.0,
        chunk_consistency_weight: float = 0.0,
        chunk_consistency_heads: tuple[str, ...] = ("mulan", "clap2", "clap2_l"),
        chunk_consistency_delta_weight: float = 1.0,
        chunk_consistency_spread_weight: float = 1.0,
        acoustic_mrl_weight: float = 1.5,
        acoustic_mrl_dims: tuple[int, ...] = MRL_CF_DIMS,
        acoustic_mrl_weights: tuple[float, ...] = (0.45, 0.30, 0.25),
        acoustic_mrl_dispersive_weight: float = 0.0,
        center_relational_teachers: bool = True,
    ):
        super().__init__()
        if float(rel_cos_weight) < 0.0 or not math.isfinite(float(rel_cos_weight)):
            raise ValueError(f"rel_cos_weight must be finite and >= 0.0, got {rel_cos_weight}")
        rc_type = str(rel_cos_loss_type).strip().lower()
        if rc_type not in ("mse", "huber"):
            raise ValueError(f"rel_cos_loss_type must be 'mse' or 'huber', got {rel_cos_loss_type!r}")
        if float(rel_cos_huber_beta) <= 0.0 or not math.isfinite(float(rel_cos_huber_beta)):
            raise ValueError(f"rel_cos_huber_beta must be finite and > 0.0, got {rel_cos_huber_beta}")
        for _wname, _wval in (
            ("w_clap2_l", w_clap2_l),
            ("koleo_weight", koleo_weight),
            ("rel_kl_weight", rel_kl_weight),
            ("cross_head_cov_weight", cross_head_cov_weight),
            ("vicreg_var_weight", vicreg_var_weight),
            ("chunk_consistency_weight", chunk_consistency_weight),
            ("chunk_consistency_delta_weight", chunk_consistency_delta_weight),
            ("chunk_consistency_spread_weight", chunk_consistency_spread_weight),
        ):
            if float(_wval) < 0.0 or not math.isfinite(float(_wval)):
                raise ValueError(f"{_wname} must be finite and >= 0.0, got {_wval}")
        for _pname, _pval in (
            ("koleo_eps", koleo_eps),
            ("rel_kl_temp", rel_kl_temp),
            ("vicreg_var_gamma", vicreg_var_gamma),
        ):
            if float(_pval) <= 0.0 or not math.isfinite(float(_pval)):
                raise ValueError(f"{_pname} must be finite and > 0.0, got {_pval}")
        self.use_uncertainty_weighting = bool(use_uncertainty_weighting)
        self.lo, self.hi = float(log_var_bounds[0]), float(log_var_bounds[1])

        tw_in = dict(teacher_weights or {})
        wf_in = dict(weight_floors or {})
        eff_w_clap2_l = float(tw_in["clap2_l"]) if "clap2_l" in tw_in else float(w_clap2_l)
        if eff_w_clap2_l < 0.0 or not math.isfinite(eff_w_clap2_l):
            raise ValueError(f"teacher_weights['clap2_l'] must be finite and >= 0.0, got {eff_w_clap2_l}")
        self.w_clap2_l = eff_w_clap2_l
        self.use_clap2_l = self.w_clap2_l > 0.0
        self._active_teacher_keys: tuple[str, ...] = (
            self.TEACHER_KEYS + ("clap2_l",) if self.use_clap2_l else self.TEACHER_KEYS
        )
        self._active_dispersion_keys: tuple[str, ...] = (
            self.DISPERSION_KEYS + ("clap2_l",) if self.use_clap2_l else self.DISPERSION_KEYS
        )

        self.log_var_upper_bounds: dict[str, float] = {}
        for k in self._active_teacher_keys:
            raw_hi = float((log_var_upper_bounds or {}).get(k, self.hi))
            if not math.isfinite(raw_hi) or raw_hi < self.lo:
                raise ValueError(
                    f"log_var_upper_bounds[{k!r}]={raw_hi} must be finite and >= log_var_bounds[0]={self.lo}"
                )
            self.log_var_upper_bounds[k] = min(self.hi, raw_hi)
        self.use_angular_dispersion_norm = bool(use_angular_dispersion_norm)
        self.disp_momentum = float(disp_momentum)
        self.dispersive_weight = float(dispersive_weight)
        self.mulan_dispersive_weight = float(mulan_dispersive_weight)
        self.clap2_dispersive_weight = float(clap2_dispersive_weight)
        self.dispersive_temperature = float(dispersive_temperature)
        self.rel_cos_weight = float(rel_cos_weight)
        self.rel_cos_loss_type = rc_type
        self.rel_cos_huber_beta = float(rel_cos_huber_beta)
        self.koleo_weight = float(koleo_weight)
        self.koleo_heads = tuple(str(h).strip().lower() for h in koleo_heads)
        self.koleo_eps = float(koleo_eps)
        self.rel_kl_weight = float(rel_kl_weight)
        self.rel_kl_temp = float(rel_kl_temp)
        self.cross_head_cov_weight = float(cross_head_cov_weight)
        self.vicreg_var_weight = float(vicreg_var_weight)
        self.vicreg_var_gamma = float(vicreg_var_gamma)
        self.chunk_consistency_weight = float(chunk_consistency_weight)
        self.chunk_consistency_heads = tuple(str(h).strip().lower() for h in chunk_consistency_heads)
        self.chunk_consistency_delta_weight = float(chunk_consistency_delta_weight)
        self.chunk_consistency_spread_weight = float(chunk_consistency_spread_weight)
        self.acoustic_mrl_weight = float(acoustic_mrl_weight)
        self.acoustic_mrl_dims = tuple(int(d) for d in acoustic_mrl_dims)
        w_mrl = [float(w) for w in acoustic_mrl_weights]
        w_mrl_sum = sum(w_mrl) or 1.0
        self.acoustic_mrl_weights = tuple(w / w_mrl_sum for w in w_mrl)
        self.acoustic_mrl_dispersive_weight = float(acoustic_mrl_dispersive_weight)
        self.center_relational_teachers = bool(center_relational_teachers)

        self.teacher_weights = {
            k: float(tw_in.get(k, self.DEFAULT_TEACHER_WEIGHTS[k]))
            for k in self.TEACHER_KEYS
        }
        self.weight_floors = {
            k: float(wf_in.get(k, self.DEFAULT_WEIGHT_FLOORS[k]))
            for k in self.TEACHER_KEYS
        }
        if self.use_clap2_l:
            self.teacher_weights["clap2_l"] = self.w_clap2_l
            self.weight_floors["clap2_l"] = float(wf_in.get("clap2_l", min(1.0, self.w_clap2_l)))
        self.log_vars = nn.ParameterDict({
            k: nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            for k in self._active_teacher_keys
        })
        for k in self._active_dispersion_keys:
            self.register_buffer(f"disp_ema_{k}", torch.tensor(1.0, dtype=torch.float32))
        for k in self._active_teacher_keys:
            static_w = max(self.teacher_weights.get(k, 1.0), self.weight_floors.get(k, 0.0))
            self.register_buffer(
                f"_static_eff_w_{k}",
                torch.tensor(float(static_w), dtype=torch.float32),
                persistent=False,
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backwards-compatible v2.1 state-dict loading: seed split disp_ema buffers from parent when absent
        fallback_map = {
            "disp_ema_clap2_mid": "disp_ema_clap2",
            "disp_ema_mert_ep": "disp_ema_mert",
            "disp_ema_mert_groups": "disp_ema_mert",
        }
        if self.use_clap2_l:
            fallback_map["disp_ema_clap2_l"] = "disp_ema_clap2"
        for child, parent in fallback_map.items():
            ck = prefix + child
            if ck not in state_dict:
                pk = prefix + parent
                if pk in state_dict:
                    state_dict[ck] = state_dict[pk].clone()
                else:
                    state_dict[ck] = getattr(self, child).detach().clone()
        if self.use_clap2_l:
            lv_c2l_key = prefix + "log_vars.clap2_l"
            if lv_c2l_key not in state_dict:
                state_dict[lv_c2l_key] = self.log_vars["clap2_l"].detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def bounded_log_var(self, key: str) -> torch.Tensor:
        """Smoothly bounded log-variance in `(lo, hi_k)` avoiding hard-clamp zero-gradient deadlock."""
        raw = self.log_vars[key]
        hi = self.log_var_upper_bounds.get(key, self.hi)
        mid = 0.5 * (self.lo + hi)
        half = 0.5 * (hi - self.lo)
        if half <= 1e-6:
            return raw.new_full((), mid)
        return mid + half * torch.tanh(raw / half)

    def _pairwise_rel_cos_loss(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        same_track_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape batch relational-cosine loss (masks diagonal, invalid rows & same-track pairs; 0 Dynamo graph breaks)."""
        B = student.shape[0]
        device = student.device
        vm = valid_mask.to(device=device, dtype=torch.bool)
        vm_row = vm.unsqueeze(-1)
        # Mask/zero invalid rows BEFORE F.normalize (scrubbing NaN/Inf on masked-out rows only so
        # direct calls with NaN in invalid teacher rows never produce NaN, while valid-row NaN still fails closed).
        s_f = student.float()
        t_f = teacher.float()
        s_clean = torch.where(vm_row, s_f, torch.zeros_like(s_f))
        t_clean = torch.where(
            vm_row,
            t_f,
            torch.nan_to_num(t_f, nan=0.0, posinf=0.0, neginf=0.0).mul(0.0),
        )
        s_n = F.normalize(s_clean, dim=-1)
        t_n = F.normalize(t_clean, dim=-1)
        s_sim = s_n @ s_n.T
        t_sim = t_n @ t_n.T
        eye = torch.eye(B, device=device, dtype=torch.bool)
        excl = eye if same_track_mask is None else (eye | same_track_mask.to(device=device, dtype=torch.bool))
        pair_mask = (vm.unsqueeze(1) & vm.unsqueeze(0) & (~excl)).float()
        n_pairs = pair_mask.sum()
        has_pairs = n_pairs > 0.0
        if self.rel_cos_loss_type == "huber":
            diff = F.smooth_l1_loss(s_sim, t_sim, beta=self.rel_cos_huber_beta, reduction="none")
        else:
            diff = (s_sim - t_sim).pow(2)
        raw_loss = (diff * pair_mask).sum() / n_pairs.clamp(min=1.0)
        zero = student.new_zeros((), dtype=torch.float32)
        return torch.where(has_pairs, raw_loss, zero), has_pairs.float()

    def _koleo_loss(
        self,
        student: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        same_track_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape KoLeo anti-hubness loss `-mean(log(min_dist + eps))` masking self, invalid, & same-track pairs."""
        return compute_koleo_loss(
            student,
            valid_mask,
            eps=self.koleo_eps,
            same_track_mask=same_track_mask,
        )

    def _pairwise_rel_kl_loss(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        same_track_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape batch relational-KL `KL(softmax(T_sim/tau) || softmax(S_sim/tau))` (0 Dynamo graph breaks)."""
        B = student.shape[0]
        device = student.device
        zero = student.new_zeros((), dtype=torch.float32)
        if B < 2:
            return zero, zero
        vm = valid_mask.to(device=device, dtype=torch.bool)
        vm_row = vm.unsqueeze(-1)
        s_f = student.float()
        t_f = teacher.detach().float()
        s_clean = torch.where(vm_row, s_f, torch.zeros_like(s_f))
        t_clean = torch.where(
            vm_row,
            t_f,
            torch.nan_to_num(t_f, nan=0.0, posinf=0.0, neginf=0.0).mul(0.0),
        )
        s_n = F.normalize(s_clean, dim=-1)
        t_n = F.normalize(t_clean, dim=-1)
        inv_tau = 1.0 / self.rel_kl_temp
        s_logits = (s_n @ s_n.T) * inv_tau
        t_logits = (t_n @ t_n.T) * inv_tau
        eye = torch.eye(B, device=device, dtype=torch.bool)
        excl = eye if same_track_mask is None else (eye | same_track_mask.to(device=device, dtype=torch.bool))
        pair_ok = vm.unsqueeze(1) & vm.unsqueeze(0) & (~excl)
        row_ok = vm & pair_ok.any(dim=1)
        safe_col_mask = torch.where(row_ok.unsqueeze(1), pair_ok, eye)
        neg_large = s_logits.new_full((), -1e9)
        s_masked = torch.where(safe_col_mask, s_logits, neg_large)
        t_masked = torch.where(safe_col_mask, t_logits, neg_large)
        log_p_s = F.log_softmax(s_masked, dim=-1)
        log_p_t = F.log_softmax(t_masked, dim=-1)
        p_t = torch.exp(log_p_t)
        kl_elem = torch.where(pair_ok, p_t * (log_p_t - log_p_s), torch.zeros_like(log_p_s))
        row_kl = kl_elem.sum(dim=-1)
        n_rows = row_ok.float().sum()
        has_rows = n_rows > 0.0
        raw_kl = (row_kl * row_ok.float()).sum() / n_rows.clamp(min=1.0)
        return torch.where(has_rows, raw_kl, zero), has_rows.float()

    def _cross_head_vicreg_loss(
        self,
        head_entries: list[tuple[str, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape cross-head VICReg off-diagonal covariance + variance floor across active student heads."""
        return compute_cross_head_vicreg_loss(
            head_entries,
            cov_weight=self.cross_head_cov_weight,
            var_weight=self.vicreg_var_weight,
            var_gamma=self.vicreg_var_gamma,
        )

    def _chunk_consistency_loss(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        valid_mask: torch.Tensor,
        pair_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape intra-track chunk consistency: delta MSE + excess spread penalty `ReLU(d_s - d_t)`."""
        B = student.shape[0]
        device = student.device
        zero = student.new_zeros((), dtype=torch.float32)
        if B < 2 or (B % 2) != 0:
            return zero, zero
        vm = valid_mask.to(device=device, dtype=torch.bool)
        vm_row = vm.unsqueeze(-1)
        s_f = student.float()
        t_f = teacher.detach().float()
        s_clean = torch.where(vm_row, s_f, torch.zeros_like(s_f))
        t_clean = torch.where(
            vm_row,
            t_f,
            torch.nan_to_num(t_f, nan=0.0, posinf=0.0, neginf=0.0).mul(0.0),
        )
        s_n = F.normalize(s_clean, dim=-1)
        t_n = F.normalize(t_clean, dim=-1)
        s_a, s_b = s_n[0::2], s_n[1::2]
        t_a, t_b = t_n[0::2], t_n[1::2]
        p_ok = pair_valid.to(device=device, dtype=torch.bool) & vm[0::2] & vm[1::2]
        s_dist = torch.sqrt((s_a - s_b).pow(2).sum(dim=-1).clamp(min=0.0) + 1e-8)
        t_dist = torch.sqrt((t_a - t_b).pow(2).sum(dim=-1).clamp(min=0.0) + 1e-8)
        spread_pen = F.relu(s_dist - t_dist)
        pair_loss = self.chunk_consistency_spread_weight * spread_pen
        if int(student.shape[-1]) == int(teacher.shape[-1]) and self.chunk_consistency_delta_weight > 0.0:
            delta_mse = ((s_a - s_b) - (t_a - t_b)).pow(2).sum(dim=-1)
            pair_loss = pair_loss + self.chunk_consistency_delta_weight * delta_mse
        n_ok = p_ok.float().sum()
        has_ok = n_ok > 0.0
        raw = (pair_loss * p_ok.float()).sum() / n_ok.clamp(min=1.0)
        return torch.where(has_ok, raw, zero), has_ok.float()

    def effective_weight_tensor(self, key: str) -> torch.Tensor:
        """Compute floor-protected effective weight for head `key` with zero H2D allocation."""
        prior_w = self.teacher_weights.get(key, 1.0)
        floor_w = self.weight_floors.get(key, 0.0)
        if not self.use_uncertainty_weighting:
            buf_name = f"_static_eff_w_{key}"
            dev = self.log_vars[key].device
            static_w = float(max(prior_w, floor_w))
            if hasattr(self, buf_name):
                buf: torch.Tensor = getattr(self, buf_name)
                if buf.device != dev or buf.dtype != torch.float32:
                    buf = buf.to(device=dev, dtype=torch.float32)
                return buf
            return self.log_vars[key].new_full((), static_w, dtype=torch.float32)
        lv = self.bounded_log_var(key)
        raw_eff = prior_w * torch.exp(-lv)
        return torch.clamp(raw_eff, min=floor_w)

    def _angular_disp_scale(
        self,
        key: str,
        clean_target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        buf: torch.Tensor = getattr(self, f"disp_ema_{key}")
        if not self.use_angular_dispersion_norm:
            return buf.new_ones(())
        t = clean_target.detach().float()
        vm = valid_mask.detach().bool()
        if t.ndim > 2:
            B = t.shape[0]
            t_flat = t.reshape(B, -1, t.shape[-1])
            vm_flat = vm.reshape(B, -1)
            w = vm_flat.float().unsqueeze(-1)
            t = (t_flat * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
            vm = vm_flat.any(dim=1)
        # Branchless static-shape off-diagonal cosine dispersion (zero `.item()` sync / zero graph break)
        vm_f = vm.float()
        n_valid = vm_f.sum()
        enough = n_valid >= 4.0
        tv = F.normalize(t, dim=-1) * vm_f.unsqueeze(-1)
        sim = tv @ tv.T
        off_sum = sim.sum() - sim.diagonal().sum()
        denom = (n_valid * (n_valid - 1.0)).clamp(min=1.0)
        mean_cos = off_sum / denom
        batch_disp = (1.0 - mean_cos).clamp(0.15, 1.50)
        if self.training:
            m = self.disp_momentum
            updated = buf * (1.0 - m) + m * batch_disp
            buf.copy_(torch.where(enough, updated, buf))
        return buf.clamp(0.15, 1.50)

    def _combine(
        self,
        losses: dict[str, torch.Tensor],
        active_flags: dict[str, torch.Tensor],
        *,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total: torch.Tensor | None = None
        weights: dict[str, float] = {}
        for k, raw_l in losses.items():
            prior_w = self.teacher_weights.get(k, 1.0)
            act = active_flags.get(k)
            eff_w = self.effective_weight_tensor(k)
            if self.use_uncertainty_weighting:
                lv = self.bounded_log_var(k)
                term = eff_w * raw_l + 0.5 * prior_w * (lv - self.lo)
            else:
                term = eff_w * raw_l

            if act is not None:
                term = term * act
                if return_metrics:
                    weights[k] = float((eff_w * act).detach().item())
            elif return_metrics:
                weights[k] = float(eff_w.detach().item())
            total = term if total is None else (total + term)
        assert total is not None
        return total, weights

    def forward(
        self,
        out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        *,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if "stream_teacher_groups" not in out:
            raise ValueError("Stage 1 distillation requires encoder forward(..., return_teacher=True)")
        with torch.amp.autocast(device_type=_amp_dev_type(out["stream_teacher_groups"]), enabled=False):
            return self._forward_fp32(out, targets, return_metrics=return_metrics)

    def _forward_fp32(
        self,
        out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        *,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        t_grp = out["stream_teacher_groups"].float()  # (B, 5, K, G, 1024)
        t_mean = out["stream_teacher"].float()        # (B, 5, K, 1024)
        B, _, K, G, _ = t_grp.shape
        device = t_grp.device
        zero = t_grp.new_zeros(())
        active_flags: dict[str, torch.Tensor] = {}
        valid_frac_tensors: dict[str, torch.Tensor] = {}

        # 1. MuQ-MuLan (512-d)
        tgt_mulan_raw = targets.get("mulan_whitened", targets.get("mulan"))
        if tgt_mulan_raw is not None:
            mu_clean, mu_ok = sanitize_teacher_target(tgt_mulan_raw, targets.get("valid_mulan"))
            mu_has = (mu_ok.float().sum() > 0.0).float()
            l_mulan = cosine_smooth_l1_loss(out["mulan_emb"], mu_clean, mask=mu_ok)
            l_mulan = l_mulan / self._angular_disp_scale("mulan", mu_clean, mu_ok)
            active_flags["mulan"] = mu_has
            if return_metrics:
                valid_frac_tensors["mulan"] = mu_ok.float().mean()
        else:
            mu_clean = None
            mu_ok = torch.zeros(B, dtype=torch.bool, device=device)
            l_mulan = zero
            active_flags["mulan"] = zero
            if return_metrics:
                valid_frac_tensors["mulan"] = zero

        # 2. CLAP2-L mid-layers [7,8,9,10] + EP/ALF (1024-d) and/or 512-d whitened
        tgt_clap2_mid = targets.get("clap2_mid")
        tgt_clap2_512 = targets.get("clap2_whitened", targets.get("clap2"))
        c2_vm = targets.get("valid_clap2")
        clap2_terms: list[torch.Tensor] = []
        c2_ok_any = torch.zeros(B, dtype=torch.bool, device=device)
        c2_rel_vec: torch.Tensor | None = None
        c2_rel_ok: torch.Tensor | None = None
        c2m_clean: torch.Tensor | None = None
        c2m_ok: torch.Tensor | None = None
        c2s_clean: torch.Tensor | None = None
        c2s_ok: torch.Tensor | None = None
        if tgt_clap2_mid is not None and "clap2_mid_teacher" in out:
            c2m_clean, c2m_ok = sanitize_teacher_target(tgt_clap2_mid, c2_vm)
            c2_ok_any = c2_ok_any | c2m_ok
            c2_rel_vec = c2m_clean
            c2_rel_ok = c2m_ok
            lm = cosine_smooth_l1_loss(out["clap2_mid_teacher"], c2m_clean, mask=c2m_ok)
            clap2_terms.append(lm / self._angular_disp_scale("clap2_mid", c2m_clean, c2m_ok))
        if tgt_clap2_512 is not None and "clap2_emb" in out:
            c2s_clean, c2s_ok = sanitize_teacher_target(tgt_clap2_512, c2_vm)
            c2_ok_any = c2_ok_any | c2s_ok
            if c2_rel_vec is None:
                c2_rel_vec = c2s_clean
                c2_rel_ok = c2s_ok
            ls = cosine_smooth_l1_loss(out["clap2_emb"], c2s_clean, mask=c2s_ok)
            clap2_terms.append(ls / self._angular_disp_scale("clap2", c2s_clean, c2s_ok))
        if clap2_terms:
            l_clap2 = sum(clap2_terms) / float(len(clap2_terms))
            active_flags["clap2"] = (c2_ok_any.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["clap2"] = c2_ok_any.float().mean()
        else:
            l_clap2 = zero
            active_flags["clap2"] = zero
            if return_metrics:
                valid_frac_tensors["clap2"] = zero

        # 2b. Optional 960-d text-aligned CLAP2-L head (`F1`, `#626`)
        tgt_clap2_l_raw = targets.get("clap2_l_whitened", targets.get("clap2_l"))
        c2l_clean: torch.Tensor | None = None
        c2l_ok: torch.Tensor | None = None
        l_clap2_l = zero
        if self.use_clap2_l:
            if tgt_clap2_l_raw is not None and "clap2_l_emb" in out:
                c2l_clean, c2l_ok = sanitize_teacher_target(tgt_clap2_l_raw, targets.get("valid_clap2_l"))
                c2l_has = (c2l_ok.float().sum() > 0.0).float()
                l_clap2_l = cosine_smooth_l1_loss(out["clap2_l_emb"], c2l_clean, mask=c2l_ok)
                l_clap2_l = l_clap2_l / self._angular_disp_scale("clap2_l", c2l_clean, c2l_ok)
                active_flags["clap2_l"] = c2l_has
                if return_metrics:
                    valid_frac_tensors["clap2_l"] = c2l_ok.float().mean()
            else:
                c2l_ok = torch.zeros(B, dtype=torch.bool, device=device)
                active_flags["clap2_l"] = zero
                if return_metrics:
                    valid_frac_tensors["clap2_l"] = zero
        elif tgt_clap2_l_raw is not None and "clap2_l_emb" in out:
            c2l_clean, c2l_ok = sanitize_teacher_target(tgt_clap2_l_raw, targets.get("valid_clap2_l"))

        # 3. MERT-v2-30s (EP/ALF 1024-d + optional 3-group 1024-d + optional 512-d whitened)
        tgt_mert_ep = targets.get("mert_ep_alf")
        tgt_mert_grp = targets.get("mert_groups", targets.get("mert"))
        tgt_mert_512 = targets.get("mert_whitened")
        mert_vm = targets.get("valid_mert")
        mert_terms: list[torch.Tensor] = []
        mert_ok_any = torch.zeros(B, dtype=torch.bool, device=device)
        mert_rel_vec: torch.Tensor | None = None
        mert_rel_ok: torch.Tensor | None = None
        me_clean: torch.Tensor | None = None
        me_ok: torch.Tensor | None = None
        ms_clean: torch.Tensor | None = None
        ms_ok: torch.Tensor | None = None
        if tgt_mert_ep is not None and "mert_teacher_ep_alf" in out:
            me_clean, me_ok = sanitize_teacher_target(tgt_mert_ep, mert_vm)
            mert_ok_any = mert_ok_any | me_ok
            mert_rel_vec = me_clean
            mert_rel_ok = me_ok
            l_me = cosine_smooth_l1_loss(out["mert_teacher_ep_alf"], me_clean, mask=me_ok)
            mert_terms.append(l_me / self._angular_disp_scale("mert_ep", me_clean, me_ok))
        if tgt_mert_grp is not None and "mert_teacher_groups" in out:
            mg_clean, mg_ok = sanitize_teacher_target(tgt_mert_grp, mert_vm)
            mg_ok_item = mg_ok.any(dim=-1) if mg_ok.ndim > 1 else mg_ok
            mert_ok_any = mert_ok_any | mg_ok_item
            if mert_rel_vec is None:
                if mg_clean.ndim == 3:
                    mg_w = mg_ok.float().unsqueeze(-1)
                    mert_rel_vec = (mg_clean * mg_w).sum(dim=1) / mg_w.sum(dim=1).clamp(min=1.0)
                else:
                    mert_rel_vec = mg_clean
                mert_rel_ok = mg_ok_item
            pred_mg = out["mert_teacher_groups"] if mg_clean.ndim == 3 else out["mert_teacher_groups"].mean(dim=1)
            l_mg = cosine_smooth_l1_loss(pred_mg, mg_clean, mask=mg_ok)
            mert_terms.append(l_mg / self._angular_disp_scale("mert_groups", mg_clean, mg_ok))
        if tgt_mert_512 is not None and "mert_emb" in out:
            ms_clean, ms_ok = sanitize_teacher_target(tgt_mert_512, mert_vm)
            mert_ok_any = mert_ok_any | ms_ok
            if mert_rel_vec is None:
                mert_rel_vec = ms_clean
                mert_rel_ok = ms_ok
            l_ms = cosine_smooth_l1_loss(out["mert_emb"], ms_clean, mask=ms_ok)
            mert_terms.append(l_ms / self._angular_disp_scale("mert", ms_clean, ms_ok))
        if mert_terms:
            l_mert = sum(mert_terms) / float(len(mert_terms))
            active_flags["mert"] = (mert_ok_any.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["mert"] = mert_ok_any.float().mean()
        else:
            l_mert = zero
            active_flags["mert"] = zero
            if return_metrics:
                valid_frac_tensors["mert"] = zero

        # 4. Full-mix OMAR-RQ (supports full (B, K, G, 1024), mean (B, K, 1024), or factorized K + G)
        tgt_mix_raw = targets.get("omar_mix")
        tgt_mix_k_raw = targets.get("omar_mix_k")
        tgt_mix_g_raw = targets.get("omar_mix_g")
        om_vm = targets.get("valid_omar_mix")
        mix_pool_rel: torch.Tensor | None = None
        mix_ok_item = torch.zeros(B, dtype=torch.bool, device=device)
        if tgt_mix_raw is not None:
            mx_clean, mx_ok = sanitize_teacher_target(tgt_mix_raw, om_vm)
            if mx_clean.ndim == 4:
                l_mix_raw = cosine_smooth_l1_loss(t_grp[:, 0], mx_clean, mask=mx_ok)
                mx_w = mx_ok.float().unsqueeze(-1)
                mix_pool_rel = (mx_clean * mx_w).sum(dim=(1, 2)) / mx_w.sum(dim=(1, 2)).clamp(min=1.0)
                mix_ok_item = mx_ok.any(dim=(1, 2))
            else:
                l_mix_raw = cosine_smooth_l1_loss(t_mean[:, 0], mx_clean, mask=mx_ok)
                mx_w = mx_ok.float().unsqueeze(-1)
                mix_pool_rel = (mx_clean * mx_w).sum(dim=1) / mx_w.sum(dim=1).clamp(min=1.0)
                mix_ok_item = mx_ok.any(dim=1)
            l_mix = l_mix_raw / self._angular_disp_scale("mix_omar", mx_clean, mx_ok)
            active_flags["mix_omar"] = (mx_ok.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["mix_omar"] = mix_ok_item.float().mean()
        elif tgt_mix_k_raw is not None:
            mk_clean, mk_ok = sanitize_teacher_target(tgt_mix_k_raw, om_vm)
            l_mk = cosine_smooth_l1_loss(t_mean[:, 0], mk_clean, mask=mk_ok)
            l_mix_raw = l_mk
            if tgt_mix_g_raw is not None:
                mg_clean, mg_ok = sanitize_teacher_target(tgt_mix_g_raw, om_vm)
                pred_mix_g = t_grp[:, 0].mean(dim=1)  # (B, G, 1024)
                l_mg = cosine_smooth_l1_loss(pred_mix_g, mg_clean, mask=mg_ok)
                l_mix_raw = 0.65 * l_mk + 0.35 * l_mg
            mk_w = mk_ok.float().unsqueeze(-1)
            mix_pool_rel = (mk_clean * mk_w).sum(dim=1) / mk_w.sum(dim=1).clamp(min=1.0)
            mix_ok_item = mk_ok.any(dim=1)
            l_mix = l_mix_raw / self._angular_disp_scale("mix_omar", mk_clean, mk_ok)
            active_flags["mix_omar"] = (mk_ok.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["mix_omar"] = mix_ok_item.float().mean()
        else:
            l_mix = zero
            active_flags["mix_omar"] = zero
            if return_metrics:
                valid_frac_tensors["mix_omar"] = zero

        # 5. 4-stem OMAR-RQ + HTDemucs activity gates (with per-stem failure/non-vocal masking!)
        tgt_stems_raw = targets.get("omar_stems")
        tgt_act_raw = targets.get("stem_active")
        valid_stems_item = targets.get("valid_omar_stems", targets.get("has_stems"))
        stem_valid_mask = targets.get("stem_valid_mask")  # optional (B, 4) bool (e.g. non-vocal mask)
        if tgt_stems_raw is not None and tgt_act_raw is not None:
            act_clean, act_item_ok = sanitize_scalar_target(tgt_act_raw, targets.get("valid_stem_active", valid_stems_item))
            if act_clean.ndim == 2:
                act_k = act_clean.unsqueeze(1).expand(B, K, 4)
                act_chunk = act_clean
                act_ok_b = act_item_ok
            else:
                act_k = act_clean
                act_chunk = act_clean.mean(dim=1)
                act_ok_b = act_item_ok.all(dim=1)

            if valid_stems_item is not None:
                item_stem_ok = valid_stems_item.to(device=device, dtype=torch.bool) & act_ok_b
            else:
                item_stem_ok = act_ok_b

            per_stem_ok = item_stem_ok[:, None].expand(B, 4)
            if stem_valid_mask is not None:
                per_stem_ok = per_stem_ok & stem_valid_mask.to(device=device, dtype=torch.bool)

            st_clean, st_vec_ok = sanitize_teacher_target(tgt_stems_raw)
            if st_clean.ndim == 4:
                # (B, 4, G, 1024)
                pred_stems = t_grp[:, 1:5].mean(dim=2)
                st_mask = ((act_chunk > 0.1) & per_stem_ok).unsqueeze(-1).expand(B, 4, G) & st_vec_ok
                l_stem_raw = cosine_smooth_l1_loss(pred_stems, st_clean, mask=st_mask)
            elif st_clean.ndim == 5:
                # (B, 4, K, G, 1024)
                st_mask = ((act_k.transpose(1, 2) > 0.1) & per_stem_ok[:, :, None]).unsqueeze(-1).expand(B, 4, K, G) & st_vec_ok
                l_stem_raw = cosine_smooth_l1_loss(t_grp[:, 1:5], st_clean, mask=st_mask)
            else:
                # (B, 4, 1024)
                pred_stems = t_mean[:, 1:5].mean(dim=2)
                st_mask = (act_chunk > 0.1) & per_stem_ok & st_vec_ok
                l_stem_raw = cosine_smooth_l1_loss(pred_stems, st_clean, mask=st_mask)

            l_stem = l_stem_raw / self._angular_disp_scale("stem_omar", st_clean, st_mask)
            active_flags["stem_omar"] = (st_mask.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["stem_omar"] = st_mask.float().mean()

            # Per-stem RMS activity gate (masked by act_ok_b)
            w_st = act_ok_b.float()[:, None, None]
            denom_st = (w_st.sum() * float(K * 4)).clamp(min=1.0)
            act_clamped = act_k.clamp(0.0, 1.0)
            bce_gate = (
                F.binary_cross_entropy_with_logits(out["stem_active_logits"].float(), act_clamped, reduction="none") * w_st
            ).sum() / denom_st
            mse_gate = (
                F.mse_loss(out["stem_active"].float(), act_clamped, reduction="none") * w_st
            ).sum() / denom_st
            l_gate = 0.65 * bce_gate + 0.35 * mse_gate
            active_flags["stem_gate"] = (act_ok_b.float().sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["stem_gate"] = act_ok_b.float().mean()
        else:
            l_stem = zero
            l_gate = zero
            active_flags["stem_omar"] = zero
            active_flags["stem_gate"] = zero
            if return_metrics:
                valid_frac_tensors["stem_omar"] = zero
                valid_frac_tensors["stem_gate"] = zero

        # 6. Dynamics (16-d, dynamics[:, 8] = mix_db) + optional trajectory (6-d)
        tgt_dyn_raw = targets.get("dynamics")
        if tgt_dyn_raw is not None:
            dyn_clean, dyn_ok = sanitize_scalar_target(tgt_dyn_raw, targets.get("valid_dynamics", targets.get("dynamics_mask")))
            raw_dyn_elem = safe_smooth_l1_loss(out["dynamics_16"].float(), dyn_clean, beta=0.1, reduction="none")
            dyn_dim_mask = dyn_ok.float().unsqueeze(-1).expand_as(raw_dyn_elem)
            spec_ok = targets.get("valid_dynamics_spectral")
            if spec_ok is not None and raw_dyn_elem.shape[-1] >= 16:
                sp_f = spec_ok.to(device=device, dtype=torch.bool).float().unsqueeze(-1)
                tail_d = int(raw_dyn_elem.shape[-1]) - 16
                parts_d = [
                    torch.ones((B, 12), dtype=torch.float32, device=device),
                    sp_f.expand(B, 4),
                ]
                if tail_d > 0:
                    parts_d.append(torch.ones((B, tail_d), dtype=torch.float32, device=device))
                dyn_dim_mask = dyn_dim_mask * torch.cat(parts_d, dim=-1)
            l_dyn = (raw_dyn_elem * dyn_dim_mask).sum() / dyn_dim_mask.sum().clamp(min=1.0)
            active_flags["dynamics"] = (dyn_dim_mask.sum() > 0.0).float()
            if return_metrics:
                valid_frac_tensors["dynamics"] = dyn_dim_mask.mean()
        else:
            l_dyn = zero
            active_flags["dynamics"] = zero
            if return_metrics:
                valid_frac_tensors["dynamics"] = zero

        if "trajectory" in targets and targets["trajectory"] is not None:
            tr_clean, tr_ok = sanitize_scalar_target(targets["trajectory"])
            tr_w = tr_ok.float()
            tr_has = (tr_w.sum() > 0.0).float()
            raw_tr = safe_smooth_l1_loss(out["trajectory"].float(), tr_clean, beta=0.1, reduction="none").mean(dim=-1)
            l_dyn = l_dyn + 0.5 * tr_has * ((raw_tr * tr_w).sum() / tr_w.sum().clamp(min=1.0))

        # 7. Compact 256-d relational geometry preservation across valid teachers (branchless static-shape!)
        compact_mix_pool = out["stream_compact"][:, 0].mean(dim=1).float()
        rel_mask = torch.ones(B, dtype=torch.bool, device=device)
        ones_b_bool = torch.ones(B, dtype=torch.bool, device=device)
        rel_candidates: list[tuple[float, torch.Tensor, torch.Tensor]] = []
        if mu_clean is not None:
            rel_candidates.append((0.70, mu_clean, mu_ok))
        if c2_rel_vec is not None and c2_rel_ok is not None:
            rel_candidates.append((0.65, c2_rel_vec, c2_rel_ok))
        if mix_pool_rel is not None:
            rel_candidates.append((0.50, mix_pool_rel, mix_ok_item))

        if rel_candidates:
            use_flags: list[torch.Tensor] = []
            any_teacher_used = torch.zeros((), dtype=torch.bool, device=device)
            for _w_rel, _vec, ok_v in rel_candidates:
                use_t = ok_v.float().sum() >= 4.0
                use_flags.append(use_t)
                any_teacher_used = any_teacher_used | use_t
                rel_mask = rel_mask & torch.where(use_t, ok_v, ones_b_bool)

            rel_ok_f = rel_mask.float()
            n_rel = rel_ok_f.sum()
            rel_active = any_teacher_used & (n_rel >= 4.0)
            rel_w = rel_ok_f.unsqueeze(-1)
            rel_cnt = n_rel.clamp(min=1.0)

            fused_list: list[torch.Tensor] = []
            for (w_rel, vec, _ok_v), use_t in zip(rel_candidates, use_flags):
                v = vec.float()
                if self.center_relational_teachers:
                    v_mu = (v * rel_w).sum(dim=0, keepdim=True) / rel_cnt
                    v = (v - v_mu) * rel_w
                else:
                    v = v * rel_w
                v_n = F.normalize(v, dim=-1) * rel_w
                fused_list.append((w_rel * use_t.float()) * v_n)

            fused_teacher = F.normalize(torch.cat(fused_list, dim=-1), dim=-1) * rel_w
            s_n = F.normalize(compact_mix_pool, dim=-1) * rel_w
            s_sim = s_n @ s_n.T
            t_sim = fused_teacher @ fused_teacher.T
            pair_mask = (rel_mask.unsqueeze(1) & rel_mask.unsqueeze(0)).float()
            l_rel_raw = ((s_sim - t_sim).pow(2) * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)
            l_rel = torch.where(rel_active, l_rel_raw, zero)
            active_flags["compact_rel"] = rel_active.float()
            if return_metrics:
                valid_frac_tensors["compact_rel"] = torch.where(rel_active, rel_ok_f.mean(), zero)
        else:
            l_rel = zero
            active_flags["compact_rel"] = zero
            if return_metrics:
                valid_frac_tensors["compact_rel"] = zero

        losses: dict[str, torch.Tensor] = {
            "mulan": l_mulan,
            "clap2": l_clap2,
            "mert": l_mert,
            "mix_omar": l_mix,
            "stem_omar": l_stem,
            "stem_gate": l_gate,
            "compact_rel": l_rel,
            "dynamics": l_dyn,
        }
        if self.use_clap2_l:
            losses["clap2_l"] = l_clap2_l
        total, weights = self._combine(losses, active_flags=active_flags, return_metrics=return_metrics)

        same_track_mask = targets.get("same_track_mask")
        pair_valid = targets.get("pair_valid")

        # Dispersive repulsion on active serving heads (prevents anisotropic cone collapse)
        # Audit2 P1-2: Pass same_track_mask so c0/c1 mates are never pushed apart 5.95x harder!
        l_disp = zero
        l_disp_mulan = zero
        l_disp_clap2 = zero
        temp = self.dispersive_temperature
        if self.dispersive_weight > 0.0 and B >= 4:
            d_compact = dispersive_loss(compact_mix_pool, temperature=temp, same_track_mask=same_track_mask)
            d_mulan = dispersive_loss(out["mulan_emb"], temperature=temp, same_track_mask=same_track_mask)
            d_clap2 = dispersive_loss(out["clap2_emb"], temperature=temp, same_track_mask=same_track_mask)
            d_mert = dispersive_loss(out["mert_emb"], temperature=temp, same_track_mask=same_track_mask)
            l_disp_mulan = d_mulan
            l_disp_clap2 = d_clap2
            l_disp = (d_compact + d_mulan + d_clap2 + d_mert) / 4.0
            total = total + self.dispersive_weight * l_disp
            # Audit3 P0-2: Explicit per-head mean-norm regularization on ALL serving heads during Stage-1
            mu_terms = [
                F.normalize(out[k].float(), dim=-1).mean(dim=0).pow(2).sum()
                for k in ("mulan_emb", "clap2_emb", "mert_emb", "clap2_l_emb")
                if k in out
            ]
            if mu_terms:
                total = total + (0.5 * self.dispersive_weight) * (sum(mu_terms) / float(len(mu_terms)))
        elif B >= 4 and (self.mulan_dispersive_weight > 0.0 or self.clap2_dispersive_weight > 0.0):
            if self.mulan_dispersive_weight > 0.0:
                l_disp_mulan = dispersive_loss(out["mulan_emb"], temperature=temp, same_track_mask=same_track_mask)
            if self.clap2_dispersive_weight > 0.0:
                l_disp_clap2 = dispersive_loss(out["clap2_emb"], temperature=temp, same_track_mask=same_track_mask)

        if self.mulan_dispersive_weight > 0.0 and B >= 4:
            total = total + self.mulan_dispersive_weight * l_disp_mulan
        if self.clap2_dispersive_weight > 0.0 and B >= 4:
            total = total + self.clap2_dispersive_weight * l_disp_clap2

        # 7b. Optional `v2.3.1` batch relational-cosine loss on MuLan, CLAP2 & optional CLAP2-L heads
        l_rel_cos = zero
        l_rel_cos_mulan = zero
        l_rel_cos_clap2 = zero
        l_rel_cos_clap2_l = zero
        if self.rel_cos_weight > 0.0 and B >= 2:
            rc_num = zero
            rc_den = zero
            if mu_clean is not None and "mulan_emb" in out:
                l_rc_mu, act_rc_mu = self._pairwise_rel_cos_loss(
                    out["mulan_emb"], mu_clean, mu_ok, same_track_mask=same_track_mask
                )
                l_rel_cos_mulan = l_rc_mu
                rc_num = rc_num + act_rc_mu * l_rc_mu
                rc_den = rc_den + act_rc_mu
            if c2_rel_vec is not None and c2_rel_ok is not None and "clap2_emb" in out:
                l_rc_c2, act_rc_c2 = self._pairwise_rel_cos_loss(
                    out["clap2_emb"], c2_rel_vec, c2_rel_ok, same_track_mask=same_track_mask
                )
                l_rel_cos_clap2 = l_rc_c2
                rc_num = rc_num + act_rc_c2 * l_rc_c2
                rc_den = rc_den + act_rc_c2
            if c2l_clean is not None and c2l_ok is not None and "clap2_l_emb" in out:
                l_rc_c2l, act_rc_c2l = self._pairwise_rel_cos_loss(
                    out["clap2_l_emb"], c2l_clean, c2l_ok, same_track_mask=same_track_mask
                )
                l_rel_cos_clap2_l = l_rc_c2l
                rc_num = rc_num + act_rc_c2l * l_rc_c2l
                rc_den = rc_den + act_rc_c2l
            l_rel_cos = torch.where(rc_den > 0.0, rc_num / rc_den.clamp(min=1.0), zero)
            total = total + self.rel_cos_weight * l_rel_cos

        # 7c. Optional `#626` KoLeo anti-hubness uniformity loss (masks self, invalid, & same-track pairs)
        l_koleo = zero
        koleo_per_head: dict[str, torch.Tensor] = {}
        if self.koleo_weight > 0.0 and B >= 2:
            all_true_b = torch.ones(B, dtype=torch.bool, device=device)
            ko_num = zero
            ko_den = zero
            head_lookup: dict[str, tuple[torch.Tensor | None, torch.Tensor]] = {
                "mulan": (out.get("mulan_emb"), mu_ok if mu_clean is not None else all_true_b),
                "clap2": (out.get("clap2_emb"), c2_rel_ok if c2_rel_ok is not None else all_true_b),
                "clap2_l": (out.get("clap2_l_emb"), c2l_ok if c2l_clean is not None else all_true_b),
                "mert": (out.get("mert_emb"), mert_rel_ok if mert_rel_ok is not None else all_true_b),
                "stream_compact": (compact_mix_pool, mix_ok_item if mix_pool_rel is not None else all_true_b),
            }
            for h_name in self.koleo_heads:
                entry = head_lookup.get(h_name)
                if entry is None or entry[0] is None:
                    continue
                l_kh, act_kh = self._koleo_loss(entry[0], entry[1], same_track_mask=same_track_mask)
                koleo_per_head[h_name] = l_kh
                ko_num = ko_num + act_kh * l_kh
                ko_den = ko_den + act_kh
            l_koleo = torch.where(ko_den > 0.0, ko_num / ko_den.clamp(min=1.0), zero)
            total = total + self.koleo_weight * l_koleo

        # 7d. Optional `#626` batch relational-KL distillation on MuLan, CLAP2 & CLAP2-L
        l_rel_kl = zero
        l_rel_kl_mulan = zero
        l_rel_kl_clap2 = zero
        l_rel_kl_clap2_l = zero
        if self.rel_kl_weight > 0.0 and B >= 2:
            rk_num = zero
            rk_den = zero
            if mu_clean is not None and "mulan_emb" in out:
                l_rk_mu, act_rk_mu = self._pairwise_rel_kl_loss(
                    out["mulan_emb"], mu_clean, mu_ok, same_track_mask=same_track_mask
                )
                l_rel_kl_mulan = l_rk_mu
                rk_num = rk_num + act_rk_mu * l_rk_mu
                rk_den = rk_den + act_rk_mu
            if c2_rel_vec is not None and c2_rel_ok is not None and "clap2_emb" in out:
                l_rk_c2, act_rk_c2 = self._pairwise_rel_kl_loss(
                    out["clap2_emb"], c2_rel_vec, c2_rel_ok, same_track_mask=same_track_mask
                )
                l_rel_kl_clap2 = l_rk_c2
                rk_num = rk_num + act_rk_c2 * l_rk_c2
                rk_den = rk_den + act_rk_c2
            if c2l_clean is not None and c2l_ok is not None and "clap2_l_emb" in out:
                l_rk_c2l, act_rk_c2l = self._pairwise_rel_kl_loss(
                    out["clap2_l_emb"], c2l_clean, c2l_ok, same_track_mask=same_track_mask
                )
                l_rel_kl_clap2_l = l_rk_c2l
                rk_num = rk_num + act_rk_c2l * l_rk_c2l
                rk_den = rk_den + act_rk_c2l
            l_rel_kl = torch.where(rk_den > 0.0, rk_num / rk_den.clamp(min=1.0), zero)
            total = total + self.rel_kl_weight * l_rel_kl

        # 7e. Optional `#626` cross-head VICReg covariance decorrelation & variance floor (`F2`)
        l_cross_cov = zero
        l_vicreg_var = zero
        if (self.cross_head_cov_weight > 0.0 or self.vicreg_var_weight > 0.0) and B >= 2:
            all_true_v = torch.ones(B, dtype=torch.bool, device=device)
            vic_entries: list[tuple[str, torch.Tensor, torch.Tensor]] = []
            if "mulan_emb" in out:
                vic_entries.append(("mulan", out["mulan_emb"], mu_ok if mu_clean is not None else all_true_v))
            if "clap2_emb" in out:
                vic_entries.append(("clap2", out["clap2_emb"], c2_rel_ok if c2_rel_ok is not None else all_true_v))
            if "clap2_l_emb" in out:
                vic_entries.append(("clap2_l", out["clap2_l_emb"], c2l_ok if c2l_clean is not None else all_true_v))
            if "mert_emb" in out:
                vic_entries.append(("mert", out["mert_emb"], mert_rel_ok if mert_rel_ok is not None else all_true_v))
            vic_entries.append(
                ("stream_compact", compact_mix_pool, mix_ok_item if mix_pool_rel is not None else all_true_v)
            )
            if vic_entries:
                l_cross_cov, l_vicreg_var = self._cross_head_vicreg_loss(vic_entries)
                if self.cross_head_cov_weight > 0.0:
                    total = total + self.cross_head_cov_weight * l_cross_cov
                if self.vicreg_var_weight > 0.0:
                    total = total + self.vicreg_var_weight * l_vicreg_var

        # 7f. Optional `#626` intra-track 2-chunk consistency loss (`F4`)
        l_chunk_cons = zero
        chunk_cons_per_head: dict[str, torch.Tensor] = {}
        if self.chunk_consistency_weight > 0.0 and pair_valid is not None and B >= 2 and (B % 2) == 0:
            cc_num = zero
            cc_den = zero
            for h_name in self.chunk_consistency_heads:
                if h_name == "mulan" and mu_clean is not None and "mulan_emb" in out:
                    l_cc, act_cc = self._chunk_consistency_loss(out["mulan_emb"], mu_clean, mu_ok, pair_valid)
                    chunk_cons_per_head["mulan"] = l_cc
                    cc_num = cc_num + act_cc * l_cc
                    cc_den = cc_den + act_cc
                elif h_name == "clap2":
                    c2_cc_terms: list[torch.Tensor] = []
                    c2_cc_acts: list[torch.Tensor] = []
                    if c2s_clean is not None and c2s_ok is not None and "clap2_emb" in out:
                        l_cc_s, act_cc_s = self._chunk_consistency_loss(out["clap2_emb"], c2s_clean, c2s_ok, pair_valid)
                        c2_cc_terms.append(l_cc_s * act_cc_s)
                        c2_cc_acts.append(act_cc_s)
                    elif c2m_clean is not None and c2m_ok is not None and "clap2_emb" in out:
                        # Serving 512-d clap2_emb still receives dimension-agnostic excess spread penalty vs clap2_mid
                        l_cc_se, act_cc_se = self._chunk_consistency_loss(out["clap2_emb"], c2m_clean, c2m_ok, pair_valid)
                        c2_cc_terms.append(l_cc_se * act_cc_se)
                        c2_cc_acts.append(act_cc_se)
                    if c2m_clean is not None and c2m_ok is not None and "clap2_mid_teacher" in out:
                        l_cc_m, act_cc_m = self._chunk_consistency_loss(
                            out["clap2_mid_teacher"], c2m_clean, c2m_ok, pair_valid
                        )
                        c2_cc_terms.append(l_cc_m * act_cc_m)
                        c2_cc_acts.append(act_cc_m)
                    if c2_cc_terms:
                        c2_act_sum = sum(c2_cc_acts)
                        l_cc_c2 = torch.where(c2_act_sum > 0.0, sum(c2_cc_terms) / c2_act_sum.clamp(min=1.0), zero)
                        act_c2 = (c2_act_sum > 0.0).float()
                        chunk_cons_per_head["clap2"] = l_cc_c2
                        cc_num = cc_num + act_c2 * l_cc_c2
                        cc_den = cc_den + act_c2
                elif h_name == "clap2_l" and c2l_clean is not None and c2l_ok is not None and "clap2_l_emb" in out:
                    l_cc_c2l, act_cc_c2l = self._chunk_consistency_loss(
                        out["clap2_l_emb"], c2l_clean, c2l_ok, pair_valid
                    )
                    chunk_cons_per_head["clap2_l"] = l_cc_c2l
                    cc_num = cc_num + act_cc_c2l * l_cc_c2l
                    cc_den = cc_den + act_cc_c2l
                elif h_name == "mert":
                    m_cc_terms: list[torch.Tensor] = []
                    m_cc_acts: list[torch.Tensor] = []
                    if ms_clean is not None and ms_ok is not None and "mert_emb" in out:
                        l_cc_ms, act_cc_ms = self._chunk_consistency_loss(out["mert_emb"], ms_clean, ms_ok, pair_valid)
                        m_cc_terms.append(l_cc_ms * act_cc_ms)
                        m_cc_acts.append(act_cc_ms)
                    elif me_clean is not None and me_ok is not None and "mert_emb" in out:
                        l_cc_me0, act_cc_me0 = self._chunk_consistency_loss(out["mert_emb"], me_clean, me_ok, pair_valid)
                        m_cc_terms.append(l_cc_me0 * act_cc_me0)
                        m_cc_acts.append(act_cc_me0)
                    if me_clean is not None and me_ok is not None and "mert_teacher_ep_alf" in out:
                        l_cc_me, act_cc_me = self._chunk_consistency_loss(
                            out["mert_teacher_ep_alf"], me_clean, me_ok, pair_valid
                        )
                        m_cc_terms.append(l_cc_me * act_cc_me)
                        m_cc_acts.append(act_cc_me)
                    if m_cc_terms:
                        m_act_sum = sum(m_cc_acts)
                        l_cc_m = torch.where(m_act_sum > 0.0, sum(m_cc_terms) / m_act_sum.clamp(min=1.0), zero)
                        act_m = (m_act_sum > 0.0).float()
                        chunk_cons_per_head["mert"] = l_cc_m
                        cc_num = cc_num + act_m * l_cc_m
                        cc_den = cc_den + act_m
            l_chunk_cons = torch.where(cc_den > 0.0, cc_num / cc_den.clamp(min=1.0), zero)
            total = total + self.chunk_consistency_weight * l_chunk_cons

        # 8. Optional `v2.2` Acoustic MRL-64/128/256 coarse retrieval head supervision (zero leakage,
        # strictly branchless static-shape tensor ops for torch.compile / zero graph breaks!)
        l_ac_mrl = zero
        l_ac_mrl_disp = zero
        ac_mrl_per_dim: dict[int, torch.Tensor] = {}
        if "acoustic_mrl_emb" in out and self.acoustic_mrl_weight > 0.0 and B >= 4:
            ac_emb = out["acoustic_mrl_emb"].float()
            ac_mask = torch.ones(B, dtype=torch.bool, device=device)
            ac_parts: list[tuple[float, torch.Tensor, torch.Tensor]] = []
            if mu_clean is not None:
                ac_parts.append((0.75, mu_clean, mu_ok))
                ac_mask = ac_mask & mu_ok
            if c2_rel_vec is not None and c2_rel_ok is not None:
                ac_parts.append((0.70, c2_rel_vec, c2_rel_ok))
                ac_mask = ac_mask & c2_rel_ok
            if mert_rel_vec is not None and mert_rel_ok is not None:
                ac_parts.append((0.60, mert_rel_vec, mert_rel_ok))
                ac_mask = ac_mask & mert_rel_ok
            if mix_pool_rel is not None:
                ac_parts.append((0.55, mix_pool_rel, mix_ok_item))
                ac_mask = ac_mask & mix_ok_item

            has_teacher_enough = (ac_mask.float().sum() >= 4.0)
            if ac_parts:
                ac_w = ac_mask.float().unsqueeze(-1)  # (B, 1)
                ac_cnt = ac_w.sum(dim=0, keepdim=True).clamp(min=1.0)
                ac_fused_list: list[torch.Tensor] = []
                for w_ac, vec, _ok_v in ac_parts:
                    v = vec.float()
                    if self.center_relational_teachers:
                        v_mu = (v * ac_w).sum(dim=0, keepdim=True) / ac_cnt
                        v = (v - v_mu) * ac_w
                    else:
                        v = v * ac_w
                    ac_fused_list.append(w_ac * F.normalize(v, dim=-1) * ac_w)
                teacher_fused = F.normalize(torch.cat(ac_fused_list, dim=-1), dim=-1)
                teacher_sim = teacher_fused @ teacher_fused.T
                teacher_pair_mask = (ac_mask.unsqueeze(1) & ac_mask.unsqueeze(0)).float()
            else:
                teacher_sim = ac_emb.new_zeros((B, B))
                teacher_pair_mask = ac_emb.new_zeros((B, B))
                has_teacher_enough = torch.zeros((), dtype=torch.bool, device=device)

            # Static fallback Gram matrix from detached student acoustic embeddings (used only if <4 valid teachers)
            fallback_fused = F.normalize(
                torch.cat(
                    [
                        0.75 * F.normalize(out["mulan_emb"].detach().float(), dim=-1),
                        0.70 * F.normalize(out["clap2_emb"].detach().float(), dim=-1),
                        0.60 * F.normalize(out["mert_emb"].detach().float(), dim=-1),
                        0.55 * F.normalize(compact_mix_pool.detach().float(), dim=-1),
                    ],
                    dim=-1,
                ),
                dim=-1,
            )
            fallback_sim = fallback_fused @ fallback_fused.T
            ones_pair = torch.ones((B, B), dtype=torch.float32, device=device)

            target_sim = torch.where(has_teacher_enough, teacher_sim, fallback_sim)
            pair_mask = torch.where(has_teacher_enough, teacher_pair_mask, ones_pair)
            pair_denom = pair_mask.sum().clamp(min=1.0)

            ac_dim_full = int(ac_emb.shape[-1])
            mrl_rel_terms: list[torch.Tensor] = []
            mrl_disp_terms: list[torch.Tensor] = []
            mrl_w_used: list[float] = []
            for d_idx, d in enumerate(self.acoustic_mrl_dims):
                di = min(int(d), ac_dim_full)
                if di <= 0:
                    continue
                z_d = F.normalize(ac_emb[:, :di], dim=-1)
                s_sim = z_d @ z_d.T
                l_d = ((s_sim - target_sim).pow(2) * pair_mask).sum() / pair_denom
                w_d = (
                    self.acoustic_mrl_weights[d_idx]
                    if d_idx < len(self.acoustic_mrl_weights)
                    else (1.0 / len(self.acoustic_mrl_dims))
                )
                mrl_rel_terms.append(w_d * l_d)
                mrl_w_used.append(w_d)
                ac_mrl_per_dim[int(d)] = l_d
                if self.acoustic_mrl_dispersive_weight > 0.0:
                    mrl_disp_terms.append(w_d * dispersive_loss(z_d, temperature=temp))
            if mrl_rel_terms:
                w_norm = sum(mrl_w_used) or 1.0
                l_ac_mrl = sum(mrl_rel_terms) / w_norm
                total = total + self.acoustic_mrl_weight * l_ac_mrl
                if mrl_disp_terms:
                    l_ac_mrl_disp = sum(mrl_disp_terms) / w_norm
                    total = total + self.acoustic_mrl_dispersive_weight * l_ac_mrl_disp

        if not return_metrics:
            return total, {}
        metrics: dict[str, float] = {f"loss_{k}": float(v.detach().item()) for k, v in losses.items()}
        metrics["loss_dispersive"] = float(l_disp.detach().item())
        metrics["loss_dispersive_mulan"] = float(l_disp_mulan.detach().item())
        metrics["loss_dispersive_clap2"] = float(l_disp_clap2.detach().item())
        if self.rel_cos_weight > 0.0:
            metrics["loss_rel_cos"] = float(l_rel_cos.detach().item())
            metrics["loss_rel_cos_mulan"] = float(l_rel_cos_mulan.detach().item())
            metrics["loss_rel_cos_clap2"] = float(l_rel_cos_clap2.detach().item())
            if self.use_clap2_l or "clap2_l_emb" in out:
                metrics["loss_rel_cos_clap2_l"] = float(l_rel_cos_clap2_l.detach().item())
        if self.koleo_weight > 0.0:
            metrics["loss_koleo"] = float(l_koleo.detach().item())
            for h_k, h_v in koleo_per_head.items():
                metrics[f"loss_koleo_{h_k}"] = float(h_v.detach().item())
        if self.rel_kl_weight > 0.0:
            metrics["loss_rel_kl"] = float(l_rel_kl.detach().item())
            metrics["loss_rel_kl_mulan"] = float(l_rel_kl_mulan.detach().item())
            metrics["loss_rel_kl_clap2"] = float(l_rel_kl_clap2.detach().item())
            if self.use_clap2_l or "clap2_l_emb" in out:
                metrics["loss_rel_kl_clap2_l"] = float(l_rel_kl_clap2_l.detach().item())
        if self.cross_head_cov_weight > 0.0 or self.vicreg_var_weight > 0.0:
            metrics["loss_cross_head_cov"] = float(l_cross_cov.detach().item())
            metrics["loss_vicreg_var"] = float(l_vicreg_var.detach().item())
        if self.chunk_consistency_weight > 0.0:
            metrics["loss_chunk_consistency"] = float(l_chunk_cons.detach().item())
            for h_k, h_v in chunk_cons_per_head.items():
                metrics[f"loss_chunk_consistency_{h_k}"] = float(h_v.detach().item())
        if "acoustic_mrl_emb" in out:
            metrics["loss_acoustic_mrl"] = float(l_ac_mrl.detach().item())
            metrics["loss_dispersive_acoustic_mrl"] = float(l_ac_mrl_disp.detach().item())
            for d_k, d_v in ac_mrl_per_dim.items():
                metrics[f"loss_acoustic_mrl_d{d_k}"] = float(d_v.detach().item())
        w_sum = sum(weights.values()) or 1.0
        for k in self._active_teacher_keys:
            wk = weights.get(k, 0.0)
            metrics[f"weight_{k}"] = wk
            metrics[f"weight_share_{k}"] = wk / w_sum
            vf_t = valid_frac_tensors.get(k)
            metrics[f"valid_frac_{k}"] = float(vf_t.detach().item()) if vf_t is not None else 0.0
        metrics["loss_total"] = float(total.detach().item())
        return total, metrics


# ---------------------------------------------------------------------------
# 3. Non-Forgetting Stage-2 Loss & Step
# ---------------------------------------------------------------------------


class Stage1AcousticAnchorRef(nn.Module):
    """Frozen, permanently `.eval()` Stage-1 EMA reference for Stage-2 acoustic drift anchoring."""

    def __init__(self, ref_model: EncoderV2Base, *, ref_dtype: torch.dtype | None = None):
        super().__init__()
        self.ref_model = ref_model
        self.ref_dtype = ref_dtype
        self.ref_model.eval()
        self.ref_model.set_drop_ratio(0.0)
        self.ref_model.set_grad_checkpoint(False)
        for p in self.ref_model.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True) -> Stage1AcousticAnchorRef:
        """Keep Stage-1 anchor reference permanently in `.eval()` regardless of parent `.train()`."""
        super().train(False)
        self.ref_model.eval()
        return self

    def forward(self, feats: torch.Tensor, aux_stats: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            if self.ref_dtype is not None:
                f_in = feats.to(dtype=self.ref_dtype)
                a_in = aux_stats.to(dtype=self.ref_dtype)
                with torch.amp.autocast(device_type=_amp_dev_type(feats), enabled=False):
                    out = self.ref_model.forward_features(
                        f_in, a_in, return_teacher=False, include_cf=False
                    )
            else:
                out = self.ref_model.forward_features(
                    feats, aux_stats, return_teacher=False, include_cf=False
                )
            return {k: v.detach() for k, v in out.items()}


def build_stage1_anchor_reference(
    model: EncoderV2Base,
    *,
    dtype: torch.dtype | None = None,
) -> Stage1AcousticAnchorRef:
    """Create a lightweight frozen `.eval()` Stage-1 EMA reference snapshot for acoustic anchoring.

    Drops Stage-1 training-only teacher heads (`with_teacher_heads=False`) so a 230M `v2.3`
    reference occupies only ~460 MiB in `bfloat16`.
    """
    raw = getattr(model, "_orig_mod", model)
    from eigenrhythm.encoder_v2.model import EncoderV2BaseConfig

    cfg_dict = raw.cfg.to_dict()
    cfg_dict["with_teacher_heads"] = False
    cfg_dict["grad_checkpoint"] = False
    cfg_dict["drop_ratio"] = 0.0
    ref_cfg = EncoderV2BaseConfig.from_dict(cfg_dict)
    ref_model = EncoderV2Base(ref_cfg)

    drop_prefixes = (
        "teacher_proj.",
        "mert_ep_alf_proj.",
        "mert_teacher_groups_proj.",
        "clap2_mid_proj.",
        "cf_branch.svd_head.",
    )
    src_state = {
        k.removeprefix("_orig_mod."): v.detach().clone()
        for k, v in raw.state_dict().items()
        if not k.removeprefix("_orig_mod.").startswith(drop_prefixes)
    }
    ref_model.load_state_dict(src_state, strict=True)
    ref_dev = next((p.device for p in raw.parameters()), torch.device("cpu"))
    if dtype is not None:
        ref_model = ref_model.to(device=ref_dev, dtype=dtype)
    else:
        ref_model = ref_model.to(device=ref_dev)
    return Stage1AcousticAnchorRef(ref_model, ref_dtype=dtype)


def _unit_cosine_drift(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact `1 - cos(u, v) = 0.5 * ||u - v||^2` for unit vectors (`0.0` bit-exact when equal)."""
    u = F.normalize(pred.float(), dim=-1)
    v = F.normalize(target.detach().float(), dim=-1)
    return 0.5 * (u - v).pow(2).sum(dim=-1).mean()


def compute_v2_acoustic_anchor_loss(
    out: dict[str, torch.Tensor],
    anchor: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Penalize acoustic head drift vs frozen Stage-1 EMA reference across all serving heads.

    Covers `mulan_emb`, `clap2_emb`, `mert_emb`, `mix_omar` (`stream_compact[:, 0]`),
    `stem_omar` (`stream_compact[:, 1:]`), `acoustic_mrl_emb`, `dynamics_16`, and `stem_active`.
    Returns exact `0.0` at init when student and Stage-1 reference outputs match identically.
    """
    ref_t = out["mulan_emb"] if "mulan_emb" in out else next(iter(out.values()))
    with torch.amp.autocast(device_type=_amp_dev_type(ref_t), enabled=False):
        total = ref_t.new_zeros((), dtype=torch.float32)
        w_sum = 0.0

        for key, weight in (("mulan_emb", 1.0), ("clap2_emb", 1.0), ("clap2_l_emb", 1.0), ("mert_emb", 1.0)):
            if key in out and key in anchor:
                total = total + weight * _unit_cosine_drift(out[key], anchor[key])
                w_sum += weight

        if "stream_compact" in out and "stream_compact" in anchor:
            sc_p = out["stream_compact"]
            sc_t = anchor["stream_compact"]
            # Explicitly anchor mix OMAR ([:, 0]) and 4-stem OMAR ([:, 1:])
            total = total + 1.0 * _unit_cosine_drift(sc_p[:, 0], sc_t[:, 0])
            w_sum += 1.0
            if sc_p.shape[1] > 1:
                total = total + 1.0 * _unit_cosine_drift(sc_p[:, 1:], sc_t[:, 1:])
                w_sum += 1.0

        if "acoustic_mrl_emb" in out and "acoustic_mrl_emb" in anchor:
            total = total + 0.5 * _unit_cosine_drift(out["acoustic_mrl_emb"], anchor["acoustic_mrl_emb"])
            w_sum += 0.5

        if "dynamics_16" in out and "dynamics_16" in anchor:
            total = total + 0.25 * F.mse_loss(
                out["dynamics_16"].float(), anchor["dynamics_16"].detach().float()
            )
            w_sum += 0.25

        if "stem_active" in out and "stem_active" in anchor:
            total = total + 0.25 * F.mse_loss(
                out["stem_active"].float(), anchor["stem_active"].detach().float()
            )
            w_sum += 0.25

        if w_sum <= 0.0:
            return total
        return total / float(w_sum)


class EncoderV2Stage2Loss(nn.Module):
    """Stage-2 CF contrastive loss: MRL d64/128/256 SigLIP 2 + FALCON + optional hard-neg InfoNCE & Stage-1 anchor.

    When `anchor_weight == 0.0` (default) and `hard_neg_cf_emb is None` (default), behaves 100%
    identically to frozen-trunk Stage-2 (`0.0` acoustic drift, zero extra anchor compute).
    When unfrozen top trunk blocks are enabled, `anchor_weight > 0` penalizes drift on all Stage-1
    acoustic serving heads, and `[B, K]` mined teacher-hard negatives enter static-shape InfoNCE
    with zero Dynamo graph breaks and zero `.item()` device syncs when `return_metrics=False`.
    """

    def __init__(
        self,
        *,
        init_scale: float = 10.0,
        init_bias: float | None = -4.0,
        target_batch_size: int | None = None,
        min_logit_scale: float = 1.0,
        max_logit_scale: float = 40.0,
        siglip_weight: float = 1.0,
        sym_infonce_weight: float = 0.0,
        geo_anchor_weight: float = 0.0,
        hard_neg_weight: float = 2.5,
        hard_neg_temp: float = 0.07,
        hard_neg_infonce_weight: float | None = None,
        anchor_weight: float = 0.0,
        dispersive_weight: float = 0.03,
        falcon_thresh: float = 0.55,
        falcon_alpha: float = 0.80,
        falcon_z_thresh: float | None = 2.5,
        falcon_z_max: float = 6.0,
        svd_weight: float = 0.25,
        mrl_dims: tuple[int, ...] = (64, 128, 256),
        mrl_weights: tuple[float, ...] | None = None,
    ):
        super().__init__()
        if float(anchor_weight) < 0.0 or not math.isfinite(float(anchor_weight)):
            raise ValueError(f"anchor_weight must be finite and >= 0.0, got {anchor_weight}")
        if float(siglip_weight) < 0.0 or not math.isfinite(float(siglip_weight)):
            raise ValueError(f"siglip_weight must be finite and >= 0.0, got {siglip_weight}")
        if float(sym_infonce_weight) < 0.0 or not math.isfinite(float(sym_infonce_weight)):
            raise ValueError(f"sym_infonce_weight must be finite and >= 0.0, got {sym_infonce_weight}")
        if float(geo_anchor_weight) < 0.0 or not math.isfinite(float(geo_anchor_weight)):
            raise ValueError(f"geo_anchor_weight must be finite and >= 0.0, got {geo_anchor_weight}")
        if float(hard_neg_temp) <= 0.0 or not math.isfinite(float(hard_neg_temp)):
            raise ValueError(f"hard_neg_temp must be finite and > 0.0, got {hard_neg_temp}")
        if hard_neg_infonce_weight is not None and (
            float(hard_neg_infonce_weight) < 0.0 or not math.isfinite(float(hard_neg_infonce_weight))
        ):
            raise ValueError(
                f"hard_neg_infonce_weight must be finite and >= 0.0, got {hard_neg_infonce_weight}"
            )
        self.min_logit_scale = float(min_logit_scale)
        self.max_logit_scale = float(max_logit_scale)
        self.siglip_weight = float(siglip_weight)
        self.sym_infonce_weight = float(sym_infonce_weight)
        self.geo_anchor_weight = float(geo_anchor_weight)
        self.hard_neg_weight = float(hard_neg_weight)
        self.hard_neg_temp = float(hard_neg_temp)
        self.hard_neg_infonce_weight = (
            float(hard_neg_infonce_weight)
            if hard_neg_infonce_weight is not None
            else (0.5 if float(hard_neg_weight) > 0.0 else 0.0)
        )
        self.anchor_weight = float(anchor_weight)
        self.core = Stage2SigLIPTasteLoss(
            init_scale=init_scale,
            init_bias=init_bias,
            target_batch_size=target_batch_size,
            min_logit_scale=min_logit_scale,
            max_logit_scale=max_logit_scale,
            siglip_weight=siglip_weight,
            hard_neg_weight=hard_neg_weight,
            anchor_weight=0.0,
            gram_anchor_weight=0.0,
            dispersive_weight=dispersive_weight,
            falcon_thresh=falcon_thresh,
            falcon_alpha=falcon_alpha,
            falcon_z_thresh=falcon_z_thresh,
            falcon_z_max=falcon_z_max,
            svd_weight=svd_weight,
            mrl_dims=mrl_dims,
            mrl_weights=mrl_weights,
        )

    @staticmethod
    def _build_offdiag_ignore_mask(
        B: int,
        device: torch.device,
        *,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `(eye, ignore_off)` boolean masks excluding same-artist, same-node, dup, and off-diag positives."""
        eye = torch.eye(B, device=device, dtype=torch.bool)
        ignore_off = torch.zeros((B, B), device=device, dtype=torch.bool)
        if artist_a is not None and artist_b is not None:
            aa = artist_a.to(device)
            ab = artist_b.to(device)
            ignore_off = ignore_off | ((aa.unsqueeze(1) == ab.unsqueeze(0)) & (~eye))
        if idx_a is not None and idx_b is not None:
            ia = idx_a.to(device)
            ib = idx_b.to(device)
            same_node = (
                (ia.unsqueeze(1) == ia.unsqueeze(0))
                | (ib.unsqueeze(1) == ib.unsqueeze(0))
                | (ia.unsqueeze(1) == ib.unsqueeze(0))
            )
            ignore_off = ignore_off | (same_node & (~eye))
        if extra_ignore_mask is not None:
            ignore_off = ignore_off | (extra_ignore_mask.to(device=device, dtype=torch.bool) & (~eye))
        if y_matrix is not None:
            ignore_off = ignore_off | ((y_matrix.to(device=device, dtype=torch.float32) > 0.0) & (~eye))
        return eye, ignore_off

    def mrl_sym_infonce_loss(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        audio_sim_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Static-shape MRL Symmetric InfoNCE (`0.5*(a->b + b->a)`) with FALCON, hard-neg log weights & scale floor."""
        B = za.shape[0]
        device = za.device
        with torch.amp.autocast(device_type=_amp_dev_type(za), enabled=False):
            za_f = za.float()
            zb_f = zb.float()
            eye, ignore_off = self._build_offdiag_ignore_mask(
                B,
                device,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                extra_ignore_mask=extra_ignore_mask,
            )
            off_valid = (~eye) & (~ignore_off)

            neg_w = torch.ones((B, B), dtype=torch.float32, device=device)
            is_explicit_hn = torch.zeros((B, B), dtype=torch.bool, device=device)
            if neg_weight_matrix is not None and self.hard_neg_weight > 1.0:
                nw = neg_weight_matrix.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                is_explicit_hn = nw > 0.0
                neg_boost = 1.0 + (self.hard_neg_weight - 1.0) * nw
                neg_w = torch.where(off_valid, neg_w * neg_boost, neg_w)

            if audio_sim_matrix is not None and self.core.falcon_alpha > 0.0:
                asim = audio_sim_matrix.to(device=device, dtype=torch.float32)
                fn_keep = self.core.compute_falcon_keep_weights(asim, off_valid)
                apply_fn = off_valid & (~is_explicit_hn)
                neg_w = torch.where(apply_fn, neg_w * fn_keep, neg_w)

            log_neg_w = torch.where(~eye, torch.log(neg_w.clamp(min=1e-4)), torch.zeros_like(neg_w))
            neg_inf = torch.tensor(-1e4, device=device, dtype=torch.float32)

            if pair_weights is not None:
                pw = pair_weights.to(device=device, dtype=torch.float32).clamp(0.15, 1.0)
                row_w = pw / pw.mean().clamp(min=1e-4)
            else:
                row_w = torch.ones((B,), device=device, dtype=torch.float32)

            mrl_dims = tuple(int(d) for d in self.core.mrl_dims if int(d) <= int(za_f.shape[-1]))
            if not mrl_dims:
                mrl_dims = (int(za_f.shape[-1]),)
            raw_mrl_w = getattr(self.core, "mrl_weights", None)
            if raw_mrl_w is not None and len(raw_mrl_w) == len(self.core.mrl_dims):
                dim_to_w = {int(d): float(w) for d, w in zip(self.core.mrl_dims, raw_mrl_w)}
                weights_d = tuple(dim_to_w.get(d, 1.0) for d in mrl_dims)
            else:
                weights_d = tuple(1.0 for _ in mrl_dims)

            total = za_f.new_zeros((), dtype=torch.float32)
            w_acc = 0.0
            per_dim: dict[str, float] = {}
            for d, wd in zip(mrl_dims, weights_d):
                ua = F.normalize(za_f[:, :d], dim=-1)
                ub = F.normalize(zb_f[:, :d], dim=-1)
                scale_p, _ = self.core._get_scale_bias(d, dim_key=str(d))
                scale = scale_p.float().exp().clamp(self.min_logit_scale, self.max_logit_scale)
                logits_ab = scale * (ua @ ub.T)
                pos_diag = logits_ab.diagonal()
                eff_ab = torch.where(ignore_off, neg_inf, logits_ab + log_neg_w)
                eff_ba = torch.where(ignore_off.T, neg_inf, logits_ab.T + log_neg_w.T)
                loss_ab = torch.logsumexp(eff_ab, dim=-1) - pos_diag
                loss_ba = torch.logsumexp(eff_ba, dim=-1) - pos_diag
                ld = 0.5 * ((loss_ab * row_w).mean() + (loss_ba * row_w).mean())
                if return_metrics:
                    per_dim[f"loss_sym_infonce_d{d}"] = float(ld.detach().item())
                total = total + float(wd) * ld
                w_acc += float(wd)
            return total / max(w_acc, 1e-8), per_dim

    def neg_geo_anchor_loss(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        audio_sim: torch.Tensor,
        *,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Negative-pair acoustic geometry MSE anchor preventing CF rank collapse (static-shape, 0 graph breaks)."""
        B = za.shape[0]
        device = za.device
        with torch.amp.autocast(device_type=_amp_dev_type(za), enabled=False):
            za_n = F.normalize(za.float(), dim=-1)
            zb_n = F.normalize(zb.float(), dim=-1)
            cf_sim = za_n @ zb_n.T
            eye, ignore_off = self._build_offdiag_ignore_mask(
                B,
                device,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                extra_ignore_mask=extra_ignore_mask,
            )
            neg_f = ((~eye) & (~ignore_off)).float()
            n_neg = neg_f.sum()
            has_neg = n_neg > 0.0
            raw_mse = ((cf_sim - audio_sim.detach().float()).pow(2) * neg_f).sum() / n_neg.clamp(min=1.0)
            return torch.where(has_neg, raw_mse, za_n.new_zeros((), dtype=torch.float32))

    def hard_neg_infonce_loss(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        hard_neg_cf_emb: torch.Tensor,
        *,
        hard_neg_valid: torch.Tensor | None = None,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Static-shape TPU/Dynamo-safe MRL weighted InfoNCE against `[B, K]` teacher-hard negatives."""
        B = za.shape[0]
        tau = float(self.hard_neg_temp)
        log_w_hn = math.log(max(float(self.hard_neg_weight), 1e-6))

        with torch.amp.autocast(device_type=_amp_dev_type(za), enabled=False):
            za_f = za.float()
            zb_f = zb.float()
            zhn_f = hard_neg_cf_emb.float()

            eye = torch.eye(B, device=za_f.device, dtype=torch.bool)
            ignore_batch = eye
            if artist_a is not None and artist_b is not None:
                ignore_batch = ignore_batch | (artist_a.unsqueeze(1) == artist_b.unsqueeze(0))
            if idx_a is not None and idx_b is not None:
                ignore_batch = ignore_batch | (idx_a.unsqueeze(1) == idx_b.unsqueeze(0))
            if extra_ignore_mask is not None:
                ignore_batch = ignore_batch | extra_ignore_mask.to(device=za_f.device, dtype=torch.bool)

            neg_inf = torch.tensor(-1e4, device=za_f.device, dtype=torch.float32)

            if hard_neg_valid is not None:
                valid_b = hard_neg_valid.to(device=za_f.device) > 0
                valid_f = valid_b.float()
                row_has_valid = (valid_f.sum(dim=-1) > 0.0).float()
            else:
                valid_b = None
                row_has_valid = torch.ones((B,), device=za_f.device, dtype=torch.float32)

            if pair_weights is not None:
                pw = pair_weights.to(device=za_f.device, dtype=torch.float32).clamp(min=0.05)
                row_w = pw * row_has_valid
            else:
                row_w = row_has_valid
            row_w_denom = row_w.sum().clamp(min=1.0)

            mrl_dims = tuple(int(d) for d in self.core.mrl_dims if int(d) <= int(za_f.shape[-1]))
            if not mrl_dims:
                mrl_dims = (int(za_f.shape[-1]),)
            raw_mrl_w = getattr(self.core, "mrl_weights", None)
            if raw_mrl_w is not None and len(raw_mrl_w) == len(self.core.mrl_dims):
                dim_to_w = {int(d): float(w) for d, w in zip(self.core.mrl_dims, raw_mrl_w)}
                weights_d = tuple(dim_to_w.get(d, 1.0) for d in mrl_dims)
            else:
                weights_d = tuple(1.0 for _ in mrl_dims)

            total = za_f.new_zeros((), dtype=torch.float32)
            w_acc = 0.0
            for d, wd in zip(mrl_dims, weights_d):
                ua = F.normalize(za_f[:, :d], dim=-1)
                ub = F.normalize(zb_f[:, :d], dim=-1)
                uhn = F.normalize(zhn_f[:, :, :d], dim=-1)

                s_pos = (ua * ub).sum(dim=-1, keepdim=True) / tau  # (B, 1)
                s_batch = (ua @ ub.T) / tau  # (B, B)
                s_batch = torch.where(ignore_batch, neg_inf, s_batch)
                s_hn = torch.einsum("bd,bkd->bk", ua, uhn) / tau + log_w_hn  # (B, K)
                if valid_b is not None:
                    s_hn = torch.where(valid_b, s_hn, neg_inf)

                logits = torch.cat([s_pos, s_batch, s_hn], dim=-1)  # (B, 1 + B + K)
                row_loss = torch.logsumexp(logits, dim=-1) - s_pos.squeeze(-1)
                ld = (row_loss * row_w).sum() / row_w_denom
                total = total + float(wd) * ld
                w_acc += float(wd)
            return total / max(w_acc, 1e-8)

    def forward(
        self,
        out_a: dict[str, torch.Tensor],
        out_b: dict[str, torch.Tensor],
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        svd_target_a: torch.Tensor | None = None,
        svd_target_b: torch.Tensor | None = None,
        anchor_a: dict[str, torch.Tensor] | None = None,
        anchor_b: dict[str, torch.Tensor] | None = None,
        hard_neg_cf_emb: torch.Tensor | None = None,
        hard_neg_valid: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Compute FALCON false-negative similarity from frozen Stage-1 anchor when available,
        # else directly from detached Stage-1 acoustic embeddings (legacy frozen-trunk parity).
        # Audit3 P0-3: Center (subtract batch mean) and re-L2-normalize each acoustic head BEFORE
        # computing `audio_sim` (and include `clap2_l_emb` when present) so cone-collapsed heads
        # cannot break FALCON (`99.98%` downweight) or incentivize `cf_emb` cone collapse (349x)!
        src_a = anchor_a if (anchor_a is not None and anchor_b is not None) else out_a
        src_b = anchor_b if (anchor_a is not None and anchor_b is not None) else out_b
        with torch.amp.autocast(device_type=_amp_dev_type(out_a["cf_emb"]), enabled=False):
            sim_parts: list[torch.Tensor] = []
            for key in ("mulan_emb", "clap2_emb", "mert_emb", "clap2_l_emb"):
                if key in src_a and key in src_b:
                    za_u = F.normalize(src_a[key].detach().float(), dim=-1)
                    zb_u = F.normalize(src_b[key].detach().float(), dim=-1)
                    if int(za_u.shape[0]) >= 2:
                        mu_ab = 0.5 * (za_u.mean(dim=0, keepdim=True) + zb_u.mean(dim=0, keepdim=True))
                        za = F.normalize(za_u - mu_ab, dim=-1, eps=1e-6)
                        zb = F.normalize(zb_u - mu_ab, dim=-1, eps=1e-6)
                    else:
                        za, zb = za_u, zb_u
                    sim_parts.append((za @ zb.T).detach())
            audio_sim = (sum(sim_parts) / float(len(sim_parts))).detach() if sim_parts else None

        total, metrics = self.core(
            out_a,
            out_b,
            pair_weights=pair_weights,
            artist_a=artist_a,
            artist_b=artist_b,
            idx_a=idx_a,
            idx_b=idx_b,
            y_matrix=y_matrix,
            neg_weight_matrix=neg_weight_matrix,
            audio_sim_matrix=audio_sim,
            extra_ignore_mask=extra_ignore_mask,
            anchor_a=None,
            anchor_b=None,
            svd_target_a=svd_target_a,
            svd_target_b=svd_target_b,
            return_metrics=return_metrics,
        )

        # Optional MRL Symmetric InfoNCE (`v2.3.1` hybrid 0.70*SymInfoNCE + 0.30*SigLIP2)
        if self.sym_infonce_weight > 0.0:
            l_sym, sym_metrics = self.mrl_sym_infonce_loss(
                out_a["cf_emb"],
                out_b["cf_emb"],
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                audio_sim_matrix=audio_sim,
                extra_ignore_mask=extra_ignore_mask,
                return_metrics=return_metrics,
            )
            total = total + self.sym_infonce_weight * l_sym
            if return_metrics:
                metrics["loss_sym_infonce"] = float(l_sym.detach().item())
                metrics.update(sym_metrics)
        elif return_metrics:
            metrics["loss_sym_infonce"] = 0.0

        # Optional negative-pair acoustic geometry MSE anchor (prevents CF rank collapse)
        if self.geo_anchor_weight > 0.0 and audio_sim is not None:
            l_geo = self.neg_geo_anchor_loss(
                out_a["cf_emb"],
                out_b["cf_emb"],
                audio_sim,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                extra_ignore_mask=extra_ignore_mask,
            )
            total = total + self.geo_anchor_weight * l_geo
            if return_metrics:
                metrics["loss_geo_anchor"] = float(l_geo.detach().item())
        elif return_metrics:
            metrics["loss_geo_anchor"] = 0.0

        # Optional Stage-1 EMA acoustic drift anchor (unfrozen top-trunk Stage-2)
        if self.anchor_weight > 0.0 and (anchor_a is not None or anchor_b is not None):
            anchor_parts: list[torch.Tensor] = []
            if anchor_a is not None:
                anchor_parts.append(compute_v2_acoustic_anchor_loss(out_a, anchor_a))
            if anchor_b is not None:
                anchor_parts.append(compute_v2_acoustic_anchor_loss(out_b, anchor_b))
            l_anchor = sum(anchor_parts) / float(len(anchor_parts))
            total = total + self.anchor_weight * l_anchor
            if return_metrics:
                metrics["loss_anchor"] = float(l_anchor.detach().item())
        elif return_metrics:
            metrics.setdefault("loss_anchor", 0.0)

        # Optional mined teacher-hard negative InfoNCE over static [B, K] embeddings
        if hard_neg_cf_emb is not None and self.hard_neg_infonce_weight > 0.0 and self.hard_neg_weight > 0.0:
            l_hn = self.hard_neg_infonce_loss(
                out_a["cf_emb"],
                out_b["cf_emb"],
                hard_neg_cf_emb,
                hard_neg_valid=hard_neg_valid,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                extra_ignore_mask=extra_ignore_mask,
            )
            total = total + self.hard_neg_infonce_weight * l_hn
            if return_metrics:
                metrics["loss_hard_neg_infonce"] = float(l_hn.detach().item())
        elif return_metrics:
            metrics["loss_hard_neg_infonce"] = 0.0

        if return_metrics:
            metrics["loss_total"] = float(total.detach().item())
        return total, metrics


# ---------------------------------------------------------------------------
# 4. GPU SpecAugment + Commercial-Mastering Augs + Token-Drop Schedule
# ---------------------------------------------------------------------------


@dataclass
class SpecAugmentConfig:
    p_apply: float = 0.85
    n_freq_masks: int = 2
    max_freq_width: int = 16
    n_time_masks: int = 2
    max_time_width: int = 96
    # Mask spectral channels (0..227: Mid-Mel + Side-Mel + CQT), keep 12 energy descriptors intact
    n_spectral_channels: int = 228


class FeatureSpecAugment(nn.Module):
    """Fast GPU-vectorized SpecAugment on precomputed `(B, 240, T_frames)` frontend tensors."""

    def __init__(self, cfg: SpecAugmentConfig | None = None):
        super().__init__()
        self.cfg = cfg or SpecAugmentConfig()

    def forward(
        self,
        feats: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if not self.training or self.cfg.p_apply <= 0.0:
            return feats
        B, C, T = feats.shape
        device = feats.device
        spec_c = min(C, int(self.cfg.n_spectral_channels))

        apply_mask = (torch.rand(B, device=device, generator=generator) < float(self.cfg.p_apply)).view(B, 1, 1)

        c_idx = torch.arange(spec_c, device=device).view(1, spec_c, 1)
        t_idx = torch.arange(T, device=device).view(1, 1, T)
        keep = torch.ones((B, spec_c, T), dtype=torch.bool, device=device)

        max_fw = min(int(self.cfg.max_freq_width), max(1, spec_c // 4))
        for _ in range(int(self.cfg.n_freq_masks)):
            w = torch.randint(0, max_fw + 1, (B, 1, 1), device=device, generator=generator)
            f0 = torch.randint(0, max(1, spec_c - max_fw + 1), (B, 1, 1), device=device, generator=generator)
            m = (c_idx >= f0) & (c_idx < (f0 + w))
            keep = keep & (~(m & apply_mask))

        max_tw = min(int(self.cfg.max_time_width), max(1, T // 6))
        for _ in range(int(self.cfg.n_time_masks)):
            w = torch.randint(0, max_tw + 1, (B, 1, 1), device=device, generator=generator)
            t0 = torch.randint(0, max(1, T - max_tw + 1), (B, 1, 1), device=device, generator=generator)
            m = (t_idx >= t0) & (t_idx < (t0 + w))
            keep = keep & (~(m & apply_mask))

        spec_part = feats[:, :spec_c, :]
        masked_spec = torch.where(keep, spec_part, torch.zeros_like(spec_part))
        if spec_c < C:
            return torch.cat([masked_spec, feats[:, spec_c:, :]], dim=1)
        return masked_spec


@dataclass
class Stage1LoudnessEQAugConfig:
    """On-device Stage-1 loudness + mild spectral-tilt EQ jitter config (`v2.2`).

    Signal flow in `StereoMultiResFrontend` -> `EncoderV2Base`:
      - `feats[:, 0:96]`: mid log-Mel (per-frame normalized) -> feeds `stem` -> shared trunk
      - `feats[:, 96:144]`: side log-Mel (zero-gated on mono) -> feeds `stem` -> shared trunk
      - `feats[:, 144:228]`: CQT log-freq (84 semitones) -> feeds `stem` -> shared trunk
      - `feats[:, 228:240]`: 12 energy/crest/band/stereo channels (`228:231` log_rms, `231` crest,
        `232` rms_jump, `233:237` 4-band log energies, `237` flux, `238` stereo_width, `239` lr_bal)
      - `aux_stats[..., 0..3]`: `[raw_log_rms, crest_norm, flux, stereo_width]` (NEVER enters trunk;
        only enters `stem_gate_head` mean-centered, `trajectory` via diffs, and `dynamics_head`).

    To force mastering invariance in `upper_0..upper_11` without leaking unjittered loudness:
      1. Loudness gain jitter (`loudness_jitter_db`, default `[-6, +6] dB`) perturbs spectral
         channels (`0:96`, active `96:144`, `144:228`) AND loudness/crest/band energy channels
         (`228:231`, `231`, `233:237`) while applying the EXACT matching physical shift to
         `aux_stats[..., 0]` (`+ gain_db * ln(10) / 200`) and `aux_stats[..., 1]` (`crest_norm`)
         and masking `valid_dynamics = False` on loudness-jittered rows.
      2. Mild linear spectral-tilt EQ jitter (`eq_tilt_db`, default `[-2.5, +2.5] dB`) tilts
         spectral bins across frequency + matching 4-band slope on `feats[:, 233:237]`.
    """

    # Balanced defaults give P(valid_dynamics & valid_dynamics_spectral) = 0.45 * 0.55 * 0.80 = 19.8%
    # (preventing dynamics[:, 12:16] spectral supervision starvation while keeping strong loudness/EQ/noise augs).
    p_loudness: float = 0.55
    loudness_jitter_db: tuple[float, float] = (-6.0, 6.0)
    p_eq_tilt: float = 0.45
    eq_tilt_db: tuple[float, float] = (-2.5, 2.5)
    p_stereo_jitter: float = 0.40
    p_mono_fold: float = 0.35
    p_10s_tile: float = 0.20
    p_noise: float = 0.20
    noise_std: float = 0.025

    @classmethod
    def mono_only(cls, p_mono_fold: float = 0.35) -> Stage1LoudnessEQAugConfig:
        """Parity-safe mono downmix aug only (active in Stage-1 tail without loudness/EQ distortion)."""
        return cls(
            p_loudness=0.0,
            p_eq_tilt=0.0,
            p_stereo_jitter=0.0,
            p_mono_fold=float(p_mono_fold),
            p_10s_tile=0.0,
            p_noise=0.0,
        )


class Stage1LoudnessEQAugment(nn.Module):
    """On-device Stage-1 loudness + mild spectral-tilt EQ augmentor (`v2.2`)."""

    def __init__(self, cfg: Stage1LoudnessEQAugConfig | None = None):
        super().__init__()
        self.cfg = cfg or Stage1LoudnessEQAugConfig()
        # Non-persistent precomputed frequency-tilt ramps (zero per-step H2D allocs & 0 state_dict keys)
        self.register_buffer("_ramp_mid", torch.linspace(-1.0, 1.0, 96, dtype=torch.float32).view(1, 96, 1), persistent=False)
        self.register_buffer("_ramp_side", torch.linspace(-1.0, 1.0, 48, dtype=torch.float32).view(1, 48, 1), persistent=False)
        self.register_buffer("_ramp_cqt", torch.linspace(-1.0, 1.0, 84, dtype=torch.float32).view(1, 84, 1), persistent=False)
        self.register_buffer("_ramp_band", torch.tensor([-1.0, -0.33, 0.33, 1.0], dtype=torch.float32).view(1, 4, 1), persistent=False)

    def forward(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        targets: dict[str, torch.Tensor] | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None, torch.Tensor]:
        """Pure branchless functional Stage-1 loudness + EQ jitter (zero `.item()` / zero graph breaks)."""
        B, C, T_len = feats.shape
        device = feats.device
        if not self.training:
            return feats, aux_stats, targets, torch.zeros((B,), dtype=torch.bool, device=device)

        c = self.cfg
        gen_dev = generator.device if generator is not None else device

        def _rand_b() -> torch.Tensor:
            r = torch.rand((B,), generator=generator, device=gen_dev, dtype=torch.float32)
            return r.to(device=device) if r.device != device else r

        # Compute scalar per-sample perturbation parameters first (all O(B) tiny tensors)
        eq_active = float(c.p_eq_tilt) > 0.0
        if eq_active:
            eq_mask_b = _rand_b() < float(c.p_eq_tilt)
            eq_mask = eq_mask_b.float()
            lo_eq, hi_eq = c.eq_tilt_db
            tilt_scale = (((float(lo_eq) + (float(hi_eq) - float(lo_eq)) * _rand_b()) * eq_mask) * 0.06).view(B, 1, 1)
        else:
            eq_mask_b = torch.zeros((B,), dtype=torch.bool, device=device)
            tilt_scale = None

        stereo_active = float(c.p_mono_fold) > 0.0 or float(c.p_stereo_jitter) > 0.0
        if stereo_active:
            mono_mask = _rand_b() < float(c.p_mono_fold)
            jit_mask = (~mono_mask) & (_rand_b() < float(c.p_stereo_jitter))
            w_jit = 0.45 + 0.90 * _rand_b()
            ones_b = torch.ones((B,), device=device, dtype=torch.float32)
            zeros_b = torch.zeros((B,), device=device, dtype=torch.float32)
            stereo_w = torch.where(mono_mask, zeros_b, torch.where(jit_mask, w_jit, ones_b))
        else:
            mono_mask = torch.zeros((B,), dtype=torch.bool, device=device)
            stereo_w = None

        loud_active = float(c.p_loudness) > 0.0
        if loud_active:
            loud_mask = _rand_b() < float(c.p_loudness)
            lo_g, hi_g = c.loudness_jitter_db
            gain_db = (float(lo_g) + (float(hi_g) - float(lo_g)) * _rand_b()) * loud_mask.float()
            # Real waveform gain leaves post-LayerNorm mid_mel/cqt invariant (~2.86e-6 at +6 dB);
            # apply exact physical gain shift ONLY to un-normalized aux_stats[..., 0] + limiter crest compression.
            crest_scale = torch.where(
                loud_mask & (gain_db > 0.0),
                torch.clamp(1.0 - 0.03 * gain_db, 0.70, 1.0),
                torch.ones_like(gain_db),
            )
            crest_delta = torch.where(
                loud_mask & (gain_db > 0.0),
                -0.03 * gain_db,
                torch.zeros_like(gain_db),
            )
        else:
            loud_mask = torch.zeros((B,), dtype=torch.bool, device=device)
            gain_db = None
            crest_scale = None
            crest_delta = None

        noise_active = float(c.p_noise) > 0.0 and float(c.noise_std) > 0.0
        if noise_active:
            noise_mask = _rand_b() < float(c.p_noise)
            n_scale = (noise_mask.float() * float(c.noise_std)).view(B, 1, 1)
        else:
            noise_mask = torch.zeros((B,), dtype=torch.bool, device=device)
            n_scale = None

        spec_corrupt_mask = eq_mask_b | noise_mask

        # Functional aux_stats update (zero full clone / scatter writes)
        af = aux_stats.float()
        a0 = af[:, :, 0] + (gain_db * (2.302585093 / 200.0)).view(B, 1) if gain_db is not None else af[:, :, 0]
        a1 = af[:, :, 1] * crest_scale.view(B, 1) if crest_scale is not None else af[:, :, 1]
        a2 = af[:, :, 2]
        a3 = torch.clamp(af[:, :, 3] * stereo_w.view(B, 1), 0.0, 1.0) if stereo_w is not None else af[:, :, 3]
        a_out = torch.stack([a0, a1, a2, a3], dim=-1).to(dtype=aux_stats.dtype)

        # Standard 240-channel fast functional path (single cat, zero fp32 bloat when feats is bf16/fp16)
        if C == 240:
            f_dt = feats.dtype
            ff = feats
            f_mid = ff[:, 0:96, :]
            f_side = ff[:, 96:144, :]
            f_cqt = ff[:, 144:228, :]
            f_e0 = ff[:, 228:231, :]
            f_e1 = ff[:, 231:232, :]
            f_e2 = ff[:, 232:233, :]
            f_band = ff[:, 233:237, :]
            f_e7 = ff[:, 237:238, :]
            f_e89 = ff[:, 238:240, :]

            # Preserve exact mono zero-gate on side_mel (96:144)
            side_active = (f_side.abs().amax(dim=(1, 2)) > 1e-6).to(dtype=f_dt).view(B, 1, 1)

            if tilt_scale is not None:
                ts = tilt_scale.to(dtype=f_dt)
                f_mid = f_mid + ts * self._ramp_mid.to(device=device, dtype=f_dt)
                f_side = f_side + (ts * side_active) * self._ramp_side.to(device=device, dtype=f_dt)
                f_cqt = f_cqt + ts * self._ramp_cqt.to(device=device, dtype=f_dt)
                f_band = f_band + ts * self._ramp_band.to(device=device, dtype=f_dt)

            if stereo_w is not None:
                sw_v = stereo_w.to(dtype=f_dt).view(B, 1, 1)
                f_side = f_side * sw_v
                f_e89 = f_e89 * sw_v
                # Re-gate side_active AFTER mono fold-down so mono-folded tracks stay strictly zero on side_mel
                side_active = side_active * (stereo_w > 0.0).to(dtype=f_dt).view(B, 1, 1)

            if crest_delta is not None:
                f_e1 = f_e1 + crest_delta.to(dtype=f_dt).view(B, 1, 1)

            # Audit3 P1-2: Re-apply per-frame LayerNorm across energy channels (228:240) after mono-fold/stereo jitter
            # so mono-folded tracks preserve exact LayerNorm invariants (mean=0, std=1) matching real mono!
            if stereo_w is not None:
                f_eng_all = torch.cat([f_e0, f_e1, f_e2, f_band, f_e7, f_e89], dim=1)  # (B, 12, T)
                eng_active = (f_eng_all.abs().amax(dim=1, keepdim=True) > 1e-6).to(dtype=f_dt)
                f_eng_ln = F.layer_norm(f_eng_all.transpose(1, 2), (12,), eps=1e-5).transpose(1, 2) * eng_active
                f_eng_out = torch.where(stereo_w.view(B, 1, 1) != 1.0, f_eng_ln, f_eng_all)
                f_e0, f_e1, f_e2, f_band, f_e7, f_e89 = (
                    f_eng_out[:, 0:3, :],
                    f_eng_out[:, 3:4, :],
                    f_eng_out[:, 4:5, :],
                    f_eng_out[:, 5:9, :],
                    f_eng_out[:, 9:10, :],
                    f_eng_out[:, 10:12, :],
                )

            if n_scale is not None:
                ns = n_scale.to(dtype=f_dt)
                noise = torch.randn((B, 228, T_len), generator=generator, device=gen_dev, dtype=f_dt)
                if noise.device != device:
                    noise = noise.to(device=device)
                f_mid = f_mid + noise[:, 0:96, :] * ns
                f_side = f_side + noise[:, 96:144, :] * (ns * side_active)
                f_cqt = f_cqt + noise[:, 144:228, :] * ns

            f_out = torch.cat([f_mid, f_side, f_cqt, f_e0, f_e1, f_e2, f_band, f_e7, f_e89], dim=1)
            # Audit3 P1-2: Optional 10s-tiled-to-15s augmentation (matches ug1k 10s mono eval domain!)
            if float(getattr(c, "p_10s_tile", 0.0)) > 0.0 and T_len >= 6:
                t10 = max(1, (2 * T_len) // 3)
                tile_mask = (_rand_b() < float(c.p_10s_tile)).view(B, 1, 1)
                f_tiled = torch.cat([f_out[:, :, :t10], f_out[:, :, : T_len - t10]], dim=2)
                f_out = torch.where(tile_mask, f_tiled, f_out)
        else:
            f_out_f = feats.float().clone()
            side_active = (f_out_f[:, 96:144, :].abs().amax(dim=(1, 2)) > 1e-6).float().view(B, 1, 1) if C >= 144 else None
            if tilt_scale is not None:
                if C >= 96:
                    f_out_f[:, 0:96, :] = f_out_f[:, 0:96, :] + tilt_scale * self._ramp_mid.to(device=device)
                if C >= 144 and side_active is not None:
                    f_out_f[:, 96:144, :] = f_out_f[:, 96:144, :] + (tilt_scale * side_active) * self._ramp_side.to(device=device)
                if C >= 228:
                    f_out_f[:, 144:228, :] = f_out_f[:, 144:228, :] + tilt_scale * self._ramp_cqt.to(device=device)
                if C >= 237:
                    f_out_f[:, 233:237, :] = f_out_f[:, 233:237, :] + tilt_scale * self._ramp_band.to(device=device)
            if stereo_w is not None:
                if C >= 144:
                    f_out_f[:, 96:144, :] = f_out_f[:, 96:144, :] * stereo_w.view(B, 1, 1)
                    if side_active is not None:
                        side_active = side_active * (stereo_w > 0.0).float().view(B, 1, 1)
                if C >= 239:
                    f_out_f[:, 238, :] = f_out_f[:, 238, :] * stereo_w.view(B, 1)
                if C >= 240:
                    f_out_f[:, 239, :] = f_out_f[:, 239, :] * stereo_w.view(B, 1)
            if crest_delta is not None and C >= 232:
                f_out_f[:, 231, :] = f_out_f[:, 231, :] + crest_delta.view(B, 1)
            if n_scale is not None:
                spec_c = min(C, 228)
                noise = torch.randn((B, spec_c, T_len), generator=generator, device=gen_dev, dtype=torch.float32)
                if noise.device != device:
                    noise = noise.to(device=device)
                if C >= 144 and side_active is not None:
                    noise[:, 96:144, :] = noise[:, 96:144, :] * side_active
                f_out_f[:, :spec_c, :] = f_out_f[:, :spec_c, :] + noise * n_scale
            f_out = f_out_f.to(dtype=feats.dtype)

        tgt_out: dict[str, torch.Tensor] | None = None
        if targets is not None:
            tgt_out = dict(targets)
            if "valid_dynamics" in tgt_out:
                vd = tgt_out["valid_dynamics"]
                tgt_out["valid_dynamics"] = vd & (~loud_mask.to(device=vd.device, dtype=torch.bool))
            spec_ok_new = ~spec_corrupt_mask
            if "valid_dynamics_spectral" in tgt_out:
                prev_sp = tgt_out["valid_dynamics_spectral"]
                tgt_out["valid_dynamics_spectral"] = prev_sp & spec_ok_new.to(device=prev_sp.device, dtype=torch.bool)
            else:
                tgt_out["valid_dynamics_spectral"] = spec_ok_new

        return f_out, a_out, tgt_out, loud_mask


@dataclass
class CommercialMasteringAugConfig:
    """Commercial-mastering waveform augmentations: LUFS gain, limiter, EQ tilt, codec, stereo."""

    sample_rate: int = SAMPLE_RATE
    p_loudness_limiter: float = 0.65
    loudness_db_range: tuple[float, float] = (-6.0, 6.0)
    limiter_drive_db_range: tuple[float, float] = (0.0, 4.0)
    p_eq_tilt: float = 0.55
    eq_tilt_db_range: tuple[float, float] = (-4.5, 4.5)
    p_codec: float = 0.55
    bitrates_kbps: tuple[int, ...] = tuple(sorted(CODEC_PROFILES.keys()))
    p_stereo_jitter: float = 0.45
    p_mono_fold: float = 0.50


class CommercialMasteringAugmentor:
    """Batch-vectorized pure-PyTorch commercial-mastering augmentor (LUFS / EQ / limiter / codec).

    Runs fully vectorized on GPU or CPU tensor batches `(B, 2, T)` (single batched STFT/iSTFT for
    codec subset, single batched rFFT/irFFT for EQ subset, elementwise stereo & loudness/limiter).
    Use `apply_with_mask(audio)` in Stage-1 training to obtain the exact `(B,) bool` mask of
    samples whose loudness/dynamics were modified so `valid_dynamics` can be masked cleanly.
    """

    def __init__(self, cfg: CommercialMasteringAugConfig | None = None, seed: int = 7):
        self.cfg = cfg or CommercialMasteringAugConfig()
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed))

    def _rand_vec(self, n: int) -> torch.Tensor:
        return torch.rand((int(n),), generator=self.gen, device="cpu", dtype=torch.float32)

    def _uniform_vec(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return float(lo) + (float(hi) - float(lo)) * self._rand_vec(n)

    def _apply_batched_codec(
        self,
        x_sub: torch.Tensor,
        bitrates: list[int],
        *,
        n_fft: int = 1024,
        hop_length: int = 256,
    ) -> torch.Tensor:
        Bc, C, T = x_sub.shape
        device = x_sub.device
        dtype = x_sub.dtype
        nyq = float(self.cfg.sample_rate) / 2.0

        cutoffs = torch.tensor(
            [min(CODEC_PROFILES.get(int(br), CODEC_PROFILES[128])[0], nyq * 0.99) for br in bitrates],
            device=device,
            dtype=dtype,
        )
        q_steps = torch.tensor(
            [CODEC_PROFILES.get(int(br), CODEC_PROFILES[128])[1] for br in bitrates],
            device=device,
            dtype=dtype,
        )
        side_attens = torch.tensor(
            [CODEC_PROFILES.get(int(br), CODEC_PROFILES[128])[2] for br in bitrates],
            device=device,
            dtype=dtype,
        )

        win = torch.hann_window(n_fft, device=device, dtype=dtype)
        spec = torch.stft(
            x_sub.reshape(Bc * C, T), n_fft=n_fft, hop_length=hop_length, window=win, return_complex=True
        )
        n_freqs = spec.shape[1]
        n_frames = spec.shape[2]
        freqs = torch.linspace(0.0, nyq, n_freqs, device=device, dtype=dtype)

        slope = max(nyq * 0.025, 200.0)
        # (Bc, 1, F, 1)
        lp_mask = torch.sigmoid((cutoffs.view(Bc, 1, 1, 1) - freqs.view(1, 1, n_freqs, 1)) / slope)

        spec4 = spec.reshape(Bc, C, n_freqs, n_frames)
        mag = spec4.abs()
        phase = torch.angle(spec4)

        frame_scale = mag.amax(dim=2, keepdim=True).clamp(min=1e-5)
        freq_weight = (0.5 + 1.5 * (freqs / nyq)).view(1, 1, n_freqs, 1)
        step = q_steps.view(Bc, 1, 1, 1) * frame_scale * freq_weight
        mag_q = mag + (torch.round(mag / step) * step - mag).detach()
        mag_q = mag_q * lp_mask

        spec_q = torch.polar(mag_q, phase)
        mid_s = 0.5 * (spec_q[:, 0] + spec_q[:, 1])
        side_s = 0.5 * (spec_q[:, 0] - spec_q[:, 1])
        hf_side_scale = 1.0 - (1.0 - side_attens.view(Bc, 1, 1)) * (freqs / nyq).clamp(0.0, 1.0).view(1, n_freqs, 1)
        side_s = side_s * hf_side_scale
        spec_out = torch.stack([mid_s + side_s, mid_s - side_s], dim=1).reshape(Bc * C, n_freqs, n_frames)
        return torch.istft(spec_out, n_fft=n_fft, hop_length=hop_length, window=win, length=T).reshape(Bc, C, T)

    def _apply_batched_eq_tilt(self, x_sub: torch.Tensor, tilts_db: torch.Tensor) -> torch.Tensor:
        Bc, _C, T = x_sub.shape
        device = x_sub.device
        dtype = x_sub.dtype
        spec = torch.fft.rfft(x_sub, dim=-1)
        n_f = spec.shape[-1]
        nyq = float(self.cfg.sample_rate) / 2.0
        freqs = torch.linspace(0.0, nyq, n_f, device=device, dtype=dtype).clamp(min=20.0)
        log_pos = torch.log2(freqs / 1000.0) / math.log2(nyq / 1000.0)
        log_pos = torch.clamp(log_pos, -1.0, 1.0).view(1, 1, n_f)
        gain_db = log_pos * (tilts_db.to(device=device, dtype=dtype).view(Bc, 1, 1) * 0.5)
        gain_lin = torch.pow(10.0, gain_db / 20.0)
        return torch.fft.irfft(spec * gain_lin, n=T, dim=-1)

    def apply_with_masks(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply batch-vectorized mastering augs and return `(augmented_audio, loudness_mask, spectral_mask)`."""
        c = self.cfg
        x = audio.float()
        if x.ndim == 2:
            x = x.unsqueeze(0)
            unbatched = True
        else:
            unbatched = False
        B = int(x.shape[0])
        device = x.device
        y = x.clone()

        # 1. Batched lossy codec simulation on selected subset
        codec_mask = self._rand_vec(B) < float(c.p_codec)
        if bool(codec_mask.any().item()):
            c_idx = torch.nonzero(codec_mask, as_tuple=False).squeeze(-1)
            br_inds = torch.randint(0, len(c.bitrates_kbps), (int(c_idx.numel()),), generator=self.gen).tolist()
            bitrates = [int(c.bitrates_kbps[bi]) for bi in br_inds]
            c_idx_dev = c_idx.to(device=device)
            y.index_copy_(0, c_idx_dev, self._apply_batched_codec(y.index_select(0, c_idx_dev), bitrates))

        # 2. Batched EQ tilt on selected subset
        eq_mask = self._rand_vec(B) < float(c.p_eq_tilt)
        if bool(eq_mask.any().item()):
            e_idx = torch.nonzero(eq_mask, as_tuple=False).squeeze(-1)
            tilts = self._uniform_vec(int(e_idx.numel()), *c.eq_tilt_db_range)
            e_idx_dev = e_idx.to(device=device)
            y.index_copy_(0, e_idx_dev, self._apply_batched_eq_tilt(y.index_select(0, e_idx_dev), tilts))

        # 3. Vectorized Mid/Side stereo width & mono fold-down
        mono_mask = self._rand_vec(B) < float(c.p_mono_fold)
        jitter_mask = (~mono_mask) & (self._rand_vec(B) < float(c.p_stereo_jitter))
        if bool((mono_mask | jitter_mask).any().item()):
            widths = torch.ones((B,), dtype=torch.float32)
            if bool(jitter_mask.any().item()):
                widths[jitter_mask] = self._uniform_vec(int(jitter_mask.sum().item()), 0.45, 1.35)
            widths[mono_mask] = 0.0
            w_dev = widths.to(device=device, dtype=y.dtype).view(B, 1)
            mid = 0.5 * (y[:, 0] + y[:, 1])
            side = 0.5 * (y[:, 0] - y[:, 1]) * w_dev
            y = torch.stack([mid + side, mid - side], dim=1)

        # 4. Vectorized loudness gain + brickwall soft-limiter (tracks exact loudness_modified mask!)
        loud_mask_cpu = self._rand_vec(B) < float(c.p_loudness_limiter)
        loud_mask_dev = loud_mask_cpu.to(device=device)
        if bool(loud_mask_cpu.any().item()):
            gain_db = self._uniform_vec(B, *c.loudness_db_range).to(device=device, dtype=y.dtype)
            drive_db = self._uniform_vec(B, *c.limiter_drive_db_range).to(device=device, dtype=y.dtype)
            drive_scale = torch.pow(10.0, (gain_db + drive_db) / 20.0).view(B, 1, 1)
            trim_scale = torch.pow(10.0, -drive_db / 20.0).view(B, 1, 1)
            y_loud = (torch.tanh((y * drive_scale) * 0.98) / 0.98) * trim_scale
            y = torch.where(loud_mask_dev.view(B, 1, 1), y_loud, y)

        spec_mask_dev = (codec_mask | eq_mask).to(device=device)
        y = y.to(dtype=audio.dtype)
        if unbatched:
            return y.squeeze(0), loud_mask_dev.squeeze(0), spec_mask_dev.squeeze(0)
        return y, loud_mask_dev, spec_mask_dev

    def apply_with_mask(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply batch-vectorized mastering augs and return `(augmented_audio, loudness_modified_mask)`."""
        y, loud_mask_dev, _spec_mask_dev = self.apply_with_masks(audio)
        return y, loud_mask_dev

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply commercial-mastering augmentations to `(B, 2, T)` float tensor on CPU or GPU."""
        y, _loud_mask = self.apply_with_mask(audio)
        return y


def compute_active_drop_ratio(
    step: int,
    total_steps: int,
    base_drop_ratio: float,
    *,
    unmasked_tail_frac: float = 0.15,
    tail_drop_ratio: float = 0.0,
) -> float:
    """Return `base_drop_ratio` for `[0, 1 - tail_frac)` and `tail_drop_ratio` during the final tail."""
    tot = max(1, int(total_steps))
    tail_frac = min(0.5, max(0.0, float(unmasked_tail_frac)))
    tail_start = int(math.floor(tot * (1.0 - tail_frac)))
    if int(step) >= tail_start:
        return float(tail_drop_ratio)
    return float(base_drop_ratio)


def in_raw_audio_parity_tail(
    step: int,
    total_steps: int,
    *,
    tail_frac: float = 0.15,
) -> bool:
    """True during the final 15% unmasked / raw-audio parity tail."""
    tot = max(1, int(total_steps))
    tf = min(0.5, max(0.0, float(tail_frac)))
    return int(step) >= int(math.floor(tot * (1.0 - tf)))


# ---------------------------------------------------------------------------
# 5. Optimizer, Train Steps & Exact Checkpoint Save / Resume
# ---------------------------------------------------------------------------


class UnwrappedModelEMA(ModelEMA):
    """`ModelEMA` unwrapping `_orig_mod` + live vectorized `torch._foreach_lerp_` (1 kernel vs 800+).

    Reads live parameter/buffer tensors on every update so `model.to(device)` / `model.to(dtype)`
    or parameter replacement can never read stale detached tensor references. On PyTorch/XLA,
    uses a parameterized 0-d device tensor `lerp_` loop (zero `_foreach` fallback, zero HLO recompiles).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        use_foreach: bool | None = None,
        skip_prefixes: tuple[str, ...] = (),
    ):
        raw = getattr(model, "_orig_mod", model)
        super().__init__(raw, decay=decay)
        self.use_foreach = use_foreach
        self.skip_prefixes: tuple[str, ...] = tuple(str(p) for p in skip_prefixes)

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        raw = getattr(model, "_orig_mod", model)
        self.num_updates += 1
        d = self.current_decay()
        groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        nonfloat: list[tuple[torch.Tensor, torch.Tensor]] = []
        skip = self.skip_prefixes
        for k, v in (*raw.named_parameters(), *raw.named_buffers()):
            if skip and any(k.startswith(pref) for pref in skip):
                continue
            dst = self.shadow.get(k)
            if dst is None:
                # Skip non-persistent buffers (e.g. rope_cos/frontend filters) absent from state_dict()
                continue
            src = v.detach()
            if dst.device != src.device or dst.dtype != src.dtype:
                dst = dst.to(device=src.device, dtype=src.dtype)
                self.shadow[k] = dst
            if src.is_floating_point():
                gkey = (dst.device, dst.dtype)
                pair = groups.get(gkey)
                if pair is None:
                    groups[gkey] = ([dst], [src])
                else:
                    pair[0].append(dst)
                    pair[1].append(src)
            else:
                nonfloat.append((dst, src))
        w = 1.0 - float(d)
        for dsts, srcs in groups.values():
            _ema_lerp_update(dsts, srcs, w, use_foreach=self.use_foreach)
        for dst, src in nonfloat:
            dst.copy_(src)
        return float(d)

    @torch.no_grad()
    def to(self, device: torch.device | str) -> UnwrappedModelEMA:
        """Move all EMA shadow tensors onto `device` (preserving dtypes)."""
        target = torch.device(device)
        for k, v in list(self.shadow.items()):
            if isinstance(v, torch.Tensor) and v.device != target:
                self.shadow[k] = v.to(device=target)
        return self

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        super().copy_to(getattr(model, "_orig_mod", model))


class CFOnlyModelEMA:
    """EMA shadow strictly over trainable (`requires_grad=True` / `cf_branch`) parameters.

    Prevents floating-point 1-ULP rounding drift (`d * x + (1 - d) * x != x`) on frozen Stage-1
    acoustic weights during Stage-2 CF training, preserving exact `0.0` acoustic non-forgetting.
    Reads live parameters on every update and uses vectorized `torch._foreach_lerp_` on CUDA/CPU
    (or XLA-safe parameterized tensor `lerp_` on XLA).
    """

    def __init__(self, model: nn.Module, *, decay: float = 0.999, use_foreach: bool | None = None):
        raw = getattr(model, "_orig_mod", model)
        self.decay = float(decay)
        self.use_foreach = use_foreach
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in raw.named_parameters()
            if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        raw = getattr(model, "_orig_mod", model)
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for k, p in raw.named_parameters():
            sh = self.shadow.get(k)
            if sh is None or not p.requires_grad:
                continue
            src = p.detach()
            if sh.device != src.device or sh.dtype != src.dtype:
                sh = sh.to(device=src.device, dtype=src.dtype)
                self.shadow[k] = sh
            gkey = (sh.device, sh.dtype)
            pair = groups.get(gkey)
            if pair is None:
                groups[gkey] = ([sh], [src])
            else:
                pair[0].append(sh)
                pair[1].append(src)
        w = 1.0 - float(d)
        for dsts, srcs in groups.values():
            _ema_lerp_update(dsts, srcs, w, use_foreach=self.use_foreach)
        return float(d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> int:
        raw = getattr(model, "_orig_mod", model)
        params = dict(raw.named_parameters())
        copied = 0
        for k, sh in self.shadow.items():
            p = params.get(k)
            if p is not None:
                p.copy_(sh.to(device=p.device, dtype=p.dtype))
                copied += 1
        return copied

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "trainable_only": True,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        loaded_sh = state.get("shadow", {})
        for k in list(self.shadow.keys()):
            if k in loaded_sh:
                self.shadow[k].copy_(loaded_sh[k].to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def build_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    decay_frac: float = 0.20,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """XLA-safe WSD scheduler wrapper keeping `base_lrs` pure Python floats and XLA `lr` as `DeviceData`."""
    meta = _extract_xla_lr_groups(optimizer)
    try:
        sched = _build_v1_wsd_scheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        )
    finally:
        _rebind_xla_lr_groups(meta)
    return sched


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine LR decay schedule (used by `v2.2` Stage-2 15k-20k CF training)."""
    w = max(0, int(warmup_steps))
    tot = max(1, int(total_steps))
    min_r = min(1.0, max(0.0, float(min_lr_ratio)))

    def _lr_lambda(step: int) -> float:
        s = int(step)
        if w > 0 and s < w:
            return float(s + 1) / float(w)
        if tot <= w:
            return min_r
        prog = min(1.0, max(0.0, float(s - w) / float(max(1, tot - w))))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * cos_val

    meta = _extract_xla_lr_groups(optimizer)
    try:
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    finally:
        _rebind_xla_lr_groups(meta)
    return sched


def build_stage1_warmstart_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    freeze_trunk_steps: int = 0,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Fresh cosine LR schedule for Stage-1 warm-start/polish with static-graph trunk freeze warmup.

    For param groups tagged `is_new_head=True` (e.g. newly added `clap2_l` head):
      standard linear warmup (`warmup_steps`) + cosine decay over `total_steps` down to `min_lr_ratio`.
    For trunk / pretrained groups (`is_new_head=False`):
      scales LR to exact `0.0` for `step < freeze_trunk_steps` (keeping static compiled graph without
      mutating `requires_grad`!), then runs linear warmup + cosine decay over `[freeze_trunk_steps, total_steps]`.
    """
    w = max(0, int(warmup_steps))
    tot = max(1, int(total_steps))
    f_steps = max(0, int(freeze_trunk_steps))
    min_r = min(1.0, max(0.0, float(min_lr_ratio)))

    def _new_head_lambda(step: int) -> float:
        s = int(step)
        if w > 0 and s < w:
            return float(s + 1) / float(w)
        if tot <= w:
            return min_r
        prog = min(1.0, max(0.0, float(s - w) / float(max(1, tot - w))))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * cos_val

    def _trunk_lambda(step: int) -> float:
        s = int(step)
        if s < f_steps:
            return 0.0
        s_eff = s - f_steps
        tot_eff = max(1, tot - f_steps)
        w_eff = min(w, tot_eff)
        if w_eff > 0 and s_eff < w_eff:
            return float(s_eff + 1) / float(w_eff)
        if tot_eff <= w_eff:
            return min_r
        prog = min(1.0, max(0.0, float(s_eff - w_eff) / float(max(1, tot_eff - w_eff))))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_r + (1.0 - min_r) * cos_val

    lambdas = [
        _new_head_lambda if bool(g.get("is_new_head", False)) else _trunk_lambda
        for g in optimizer.param_groups
    ]
    meta = _extract_xla_lr_groups(optimizer)
    try:
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
    finally:
        _rebind_xla_lr_groups(meta)
    return sched


def build_stage1_warmstart_param_groups(
    model: EncoderV2Base,
    criterion: nn.Module | None,
    *,
    lr: float,
    weight_decay: float = 0.05,
    new_head_lr_mult: float = 1.0,
    new_head_prefixes: tuple[str, ...] = STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES,
    exclude_cf_in_stage1: bool = False,
) -> list[dict[str, Any]]:
    """Split Stage-1 trainable params into trunk vs newly-initialized head groups (`new_head_lr_mult`)."""
    eff_lr = float(lr)
    mult = float(new_head_lr_mult)
    if not math.isfinite(eff_lr) or eff_lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    if not math.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"new_head_lr_mult must be finite and > 0, got {new_head_lr_mult}")

    raw_m = getattr(model, "_orig_mod", model)
    prefixes = tuple(str(p) for p in new_head_prefixes if str(p))
    no_decay_tokens = (
        "bias",
        "norm",
        "ln_",
        "subln",
        "logits",
        "log_vars",
        "logit_scale",
        "logit_bias",
        "gamma_conv",
        "gamma_ffn",
        "tap_gates",
        "fusion_gamma",
        "acoustic_cf_res_gate",
        "emb",
        "queries",
        "prototypes",
    )

    trunk_decay: list[nn.Parameter] = []
    trunk_no_decay: list[nn.Parameter] = []
    new_decay: list[nn.Parameter] = []
    new_no_decay: list[nn.Parameter] = []

    for name, p in raw_m.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = name.removeprefix("_orig_mod.")
        if exclude_cf_in_stage1 and clean_name.startswith("cf_branch."):
            continue
        lname = clean_name.lower()
        is_no_decay = (p.ndim < 2) or any(tok in lname for tok in no_decay_tokens)
        is_new = bool(prefixes) and clean_name.startswith(prefixes)
        if is_new:
            (new_no_decay if is_no_decay else new_decay).append(p)
        else:
            (trunk_no_decay if is_no_decay else trunk_decay).append(p)

    if criterion is not None:
        for p in criterion.parameters():
            if p.requires_grad:
                trunk_no_decay.append(p)

    groups: list[dict[str, Any]] = []
    if trunk_decay:
        groups.append({
            "params": trunk_decay,
            "lr": eff_lr,
            "weight_decay": float(weight_decay),
            "group_name": "trunk_decay",
            "is_new_head": False,
        })
    if trunk_no_decay:
        groups.append({
            "params": trunk_no_decay,
            "lr": eff_lr,
            "weight_decay": 0.0,
            "group_name": "trunk_no_decay",
            "is_new_head": False,
        })
    if new_decay:
        groups.append({
            "params": new_decay,
            "lr": eff_lr * mult,
            "weight_decay": float(weight_decay),
            "group_name": "new_head_decay",
            "is_new_head": True,
        })
    if new_no_decay:
        groups.append({
            "params": new_no_decay,
            "lr": eff_lr * mult,
            "weight_decay": 0.0,
            "group_name": "new_head_no_decay",
            "is_new_head": True,
        })
    return groups


def apply_ema_state_to_model(
    model: nn.Module,
    ema_state: dict[str, Any] | None,
) -> dict[str, Any]:
    """Overlay `ema_state` shadow weights onto `model`, returning load stats and max diff vs prior."""
    if not ema_state or not isinstance(ema_state, dict):
        return {"loaded": False, "n_params_loaded": 0, "max_diff_vs_model_state": 0.0}
    raw_shadow = ema_state.get("shadow", ema_state)
    if not isinstance(raw_shadow, dict) or not raw_shadow:
        return {"loaded": False, "n_params_loaded": 0, "max_diff_vs_model_state": 0.0}

    raw_model = getattr(model, "_orig_mod", model)
    shadow = {
        (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k): v
        for k, v in raw_shadow.items()
        if isinstance(v, torch.Tensor)
    }
    if not shadow:
        return {"loaded": False, "n_params_loaded": 0, "max_diff_vs_model_state": 0.0}

    n_loaded = 0
    n_buffers_loaded = 0
    max_diff = 0.0
    with torch.no_grad():
        for name, param in raw_model.named_parameters():
            if name in shadow:
                src = shadow[name].to(device=param.device, dtype=param.dtype)
                diff = float((param.detach().float() - src.float()).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
                param.copy_(src)
                n_loaded += 1
        for name, buf in raw_model.named_buffers():
            if name in shadow and buf.is_floating_point():
                src = shadow[name].to(device=buf.device, dtype=buf.dtype)
                diff = float((buf.detach().float() - src.float()).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
                buf.copy_(src)
                n_buffers_loaded += 1
    return {
        "loaded": (n_loaded + n_buffers_loaded) > 0,
        "n_params_loaded": n_loaded,
        "n_buffers_loaded": n_buffers_loaded,
        "max_diff_vs_model_state": max_diff,
        "ema_decay": float(ema_state.get("decay", 0.0)) if "decay" in ema_state else None,
        "ema_num_updates": int(ema_state.get("num_updates", 0)) if "num_updates" in ema_state else None,
    }


def build_stage2_llrd_param_groups(
    model: EncoderV2Base,
    criterion: nn.Module | None,
    *,
    lr: float,
    trunk_lr: float | None = None,
    lr_decay: float = 0.85,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """Build Stage-2 AdamW param groups with exponential layer-wise LR decay on unfrozen trunk blocks.

    Formula:
      - Unfrozen transformer block `block_idx` in `model.layers`:
        `block_lr = trunk_lr * (lr_decay ** (top_block_idx - block_idx))`
      - `cf_branch` and `criterion` parameters: base Stage-2 `lr`.
      - Preserves the exact `decay` vs `no_decay` weight-decay split from `build_adamw_param_groups`.
    """
    eff_lr = float(lr)
    eff_trunk_lr = float(trunk_lr) if trunk_lr is not None else (0.1 * eff_lr)
    decay_rate = float(lr_decay)
    if not math.isfinite(eff_lr) or eff_lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    if not math.isfinite(eff_trunk_lr) or eff_trunk_lr <= 0.0:
        raise ValueError(f"trunk_lr must be finite and > 0, got {trunk_lr}")
    if not math.isfinite(decay_rate) or not (0.0 < decay_rate <= 1.0):
        raise ValueError(f"lr_decay must be finite and in (0.0, 1.0], got {lr_decay}")

    raw_m = getattr(model, "_orig_mod", model)
    n_layers = len(getattr(raw_m, "layers", ()))
    top_block_idx = max(0, n_layers - 1)
    no_decay_tokens = (
        "bias",
        "norm",
        "ln_",
        "subln",
        "logits",
        "log_vars",
        "logit_scale",
        "logit_bias",
        "gamma_conv",
        "gamma_ffn",
        "tap_gates",
        "fusion_gamma",
        "acoustic_cf_res_gate",
        "emb",
        "queries",
        "prototypes",
    )

    # Buckets keyed by (order_key, group_name, group_lr, wd)
    buckets: dict[tuple[int, str, float, float], list[nn.Parameter]] = {}

    for name, p in raw_m.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = name.removeprefix("_orig_mod.")
        lname = clean_name.lower()
        is_no_decay = (p.ndim < 2) or any(tok in lname for tok in no_decay_tokens)
        wd = 0.0 if is_no_decay else float(weight_decay)
        wd_tag = "no_decay" if is_no_decay else "decay"

        if clean_name.startswith("layers."):
            parts = clean_name.split(".")
            block_idx = int(parts[1])
            g_lr = eff_trunk_lr * (decay_rate ** max(0, top_block_idx - block_idx))
            bkey = (10 + block_idx * 2 + (1 if is_no_decay else 0), f"trunk_layer_{block_idx}_{wd_tag}", g_lr, wd)
        else:
            bkey = (0 + (1 if is_no_decay else 0), f"cf_head_{wd_tag}", eff_lr, wd)
        buckets.setdefault(bkey, []).append(p)

    if criterion is not None:
        crit_params = [p for p in criterion.parameters() if p.requires_grad]
        if crit_params:
            bkey = (1, "cf_head_no_decay", eff_lr, 0.0)
            buckets.setdefault(bkey, []).extend(crit_params)

    groups: list[dict[str, Any]] = []
    for (_, gname, g_lr, wd), params in sorted(buckets.items(), key=lambda kv: kv[0][0]):
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": float(g_lr),
                    "weight_decay": float(wd),
                    "group_name": gname,
                }
            )
    return groups


def convert_param_groups_to_cautious_wd(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert AdamW param groups to Cautious Weight Decay (`arXiv:2510.12402`).

    Moves each group's `weight_decay` into `cwd_weight_decay` and zeroes unconditional
    `weight_decay` so `apply_cautious_weight_decay_from_update` applies decoupled WD
    strictly where `update * param >= 0` (matching `p <- p - lr * update`).
    """
    for g in groups:
        wd = float(g.get("cwd_weight_decay", g.get("weight_decay", 0.0)))
        g["cwd_weight_decay"] = wd
        g["weight_decay"] = 0.0
    return groups


@torch.no_grad()
def snapshot_cautious_wd_params(optimizer: torch.optim.Optimizer) -> dict[int, torch.Tensor]:
    """Snapshot pre-step parameter values for groups with active Cautious Weight Decay."""
    if not any(float(g.get("cwd_weight_decay", 0.0)) > 0.0 for g in optimizer.param_groups):
        return {}
    snap: dict[int, torch.Tensor] = {}
    for group in optimizer.param_groups:
        wd = float(group.get("cwd_weight_decay", 0.0))
        lr_raw = group.get("lr", 0.0)
        lr = float(lr_raw.item()) if isinstance(lr_raw, torch.Tensor) else float(lr_raw)
        if wd <= 0.0 or lr <= 0.0:
            continue
        for p in group["params"]:
            if p.requires_grad and p.grad is not None:
                snap[id(p)] = p.detach().clone()
    return snap


@torch.no_grad()
def apply_cautious_weight_decay_from_update(
    optimizer: torch.optim.Optimizer,
    pre_step_params: Mapping[int, torch.Tensor],
) -> None:
    """Apply Cautious Weight Decay (`arXiv:2510.12402`) using the actual optimizer update direction.

    For `p_after = p_before - lr * update` (e.g. AdamW momentum + adaptive scaling),
    `update = (p_before - p_after) / lr`. Decoupled WD `-lr * wd * p_before` is applied
    strictly on coordinates where `update * p_before >= 0`.
    """
    for group in optimizer.param_groups:
        wd = float(group.get("cwd_weight_decay", 0.0))
        lr_raw = group.get("lr", 0.0)
        lr = float(lr_raw.item()) if isinstance(lr_raw, torch.Tensor) else float(lr_raw)
        if wd <= 0.0 or lr <= 0.0:
            continue
        for p in group["params"]:
            p_before = pre_step_params.get(id(p))
            if p_before is None:
                continue
            # With lr > 0, sign(update * p_before) == sign((p_before - p_after) * p_before).
            # Strict `> 0` ensures unexercised zero-grad parameters receive exact 0.0 decay.
            update = (p_before - p.data) / lr
            mask = (update * p_before) > 0
            p.data.addcmul_(p_before, mask.to(p.dtype), value=-lr * wd)


def build_v2_adamw(
    model: EncoderV2Base,
    criterion: nn.Module | None,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool | None = None,
    stage: str = "stage1",
    exclude_cf_in_stage1: bool = False,
    trunk_lr: float | None = None,
    lr_decay: float = 0.85,
    new_head_lr_mult: float = 1.0,
    new_head_prefixes: tuple[str, ...] | None = None,
    separate_new_head_groups: bool = False,
    cautious: bool = False,
) -> torch.optim.AdamW:
    """Construct `AdamW(fused=True)` on CUDA/TPU, `capturable=True, foreach=False` on XLA, or CPU fallback.

    When `stage == 'stage1'` and `exclude_cf_in_stage1=True`, excludes unused `cf_branch.*`
    parameters (74 tensors / 7.16M params in v2.2_base) from optimizer groups so `clip_grad_norm_`,
    AdamW state allocation, and compiled post-backward steps avoid pointless work on Stage-2 weights.
    When `stage == 'stage1'` and (`separate_new_head_groups=True` or `new_head_lr_mult != 1.0`), splits
    newly initialized head modules (`new_head_prefixes`, default `STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES`)
    into dedicated param groups with `lr * new_head_lr_mult` and `is_new_head=True` for static-graph
    warm-start polish.
    When `stage == 'stage2'` and `model.stage2_unfrozen_blocks > 0`, applies exponential layer-wise
    LR decay (`trunk_lr * lr_decay^(top_block_idx - block_idx)`) across unfrozen trunk blocks while
    keeping `cf_branch` and `criterion` at `lr`.
    """
    raw_m = getattr(model, "_orig_mod", model)
    if stage == "stage2" and not raw_m.stage2_mode_active:
        raw_m.enter_stage2_frozen_trunk()
    if stage == "stage2" and int(getattr(raw_m, "stage2_unfrozen_blocks", 0)) > 0:
        groups = build_stage2_llrd_param_groups(
            raw_m,
            criterion,
            lr=lr,
            trunk_lr=trunk_lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
        )
    elif stage == "stage1" and (bool(separate_new_head_groups) or abs(float(new_head_lr_mult) - 1.0) > 1e-12):
        groups = build_stage1_warmstart_param_groups(
            raw_m,
            criterion,
            lr=lr,
            weight_decay=weight_decay,
            new_head_lr_mult=float(new_head_lr_mult),
            new_head_prefixes=(
                STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES
                if new_head_prefixes is None
                else tuple(new_head_prefixes)
            ),
            exclude_cf_in_stage1=bool(exclude_cf_in_stage1),
        )
    else:
        groups = build_adamw_param_groups(model, criterion, lr=lr, weight_decay=weight_decay, cautious=bool(cautious))
        if stage == "stage1" and exclude_cf_in_stage1:
            cf_ids = {id(p) for n, p in raw_m.named_parameters() if n.startswith("cf_branch.")}
            if cf_ids:
                groups = [
                    {**g, "params": [p for p in g["params"] if id(p) not in cf_ids]}
                    for g in groups
                ]
                groups = [g for g in groups if g["params"]]
    if cautious:
        convert_param_groups_to_cautious_wd(groups)
    any_cuda = any(p.is_cuda for g in groups for p in g["params"])
    any_tpu = any(p.device.type == "tpu" for g in groups for p in g["params"])
    any_xla = any(p.device.type == "xla" for g in groups for p in g["params"])
    if any_xla:
        xla_dev = next(p.device for g in groups for p in g["params"] if p.device.type == "xla")
        for g in groups:
            g_lr = float(g.get("lr", lr))
            g["_xla_lr_float"] = g_lr
            g["lr"] = torch.tensor(g_lr, dtype=torch.float32).to(device=xla_dev)
        lr_arg = torch.tensor(float(lr), dtype=torch.float32).to(device=xla_dev)
        return torch.optim.AdamW(
            groups,
            lr=lr_arg,
            betas=betas,
            eps=eps,
            fused=False,
            foreach=False,
            capturable=True,
        )
    can_fuse = any_cuda or any_tpu
    use_fused = can_fuse if fused is None else (bool(fused) and can_fuse)
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=use_fused)


class CompiledPostBackwardStep:
    """0-graph-break compiled `grad_accum + clip_grad_norm_ + decoupled AdamW + EMA` step.

    Replaces ~1,600+ eager TPU/CUDA dispatches (`AccumulateGrad` `aten::add_` across microbatches,
    `clip_grad_norm_`, `AdamW.step()`, Python `UnwrappedModelEMA.update()`, and per-step `.fill_()`
    LR constant baking) with:
      1. One compiled `@torch.no_grad()` microbatch gradient+loss accumulation graph writing into
         persistent static buffers (`grad_bufs`, `loss_accum`) using branchless `torch.where(is_first, ...)`.
      2. One compiled `@torch.no_grad()` post-backward graph fusing last-microbatch accumulation +
         on-device fail-closed `NaN`/`Inf` gating (both `total_norm` and `eff_loss`) + grad clipping +
         decoupled AdamW + EMA update (zero `p.detach()` aliasing, single packed H2D `lr_vec` copy).

    All mutable state tensors (`params`, `exp_avg`, `exp_avg_sq`, `ema.shadow`, `grad_bufs`) are
    passed as explicit arguments rather than closed-over globals, so `reset()` after preflight or
    checkpoint restore rebinds live tensors while reusing cached compiled graphs with 0 recompiles.

    Shares the exact `exp_avg` and `exp_avg_sq` tensors stored in `optimizer.state[p]` so
    `optimizer.state_dict()` and checkpoint save/resume remain 100% compatible. Call
    `sync_optimizer_state_steps()` before checkpointing or switching to eager `optimizer.step()`.
    """

    def __init__(
        self,
        optimizer: torch.optim.AdamW,
        model: nn.Module,
        *,
        ema: ModelEMA | None = None,
        grad_clip: float = 1.0,
        skip_ema_prefixes: tuple[str, ...] = ("cf_branch.",),
        compile_backend: Any = None,
        compile_mode: str = "default",
    ):
        self.optimizer = optimizer
        self.model = getattr(model, "_orig_mod", model)
        self.ema = ema
        self.grad_clip = float(grad_clip)
        self.skip_ema_prefixes = tuple(str(p) for p in skip_ema_prefixes)
        self.compile_backend = compile_backend
        self.compile_mode = compile_mode

        self._initialized = False
        self._accum_active = False
        self._group_specs: list[dict[str, Any]] = []
        self._active_params: list[nn.Parameter] = []
        self._grad_bufs: list[torch.Tensor] = []
        self._loss_accum: torch.Tensor | None = None
        self._lr_cpu: torch.Tensor | None = None
        self._lr_dev: torch.Tensor | None = None
        self._true_t: torch.Tensor | None = None
        self._false_t: torch.Tensor | None = None
        self._inv_accum_cache: dict[tuple[float, torch.device, torch.dtype], torch.Tensor] = {}
        self._ema_names: list[str] = []
        self._ema_dsts: list[torch.Tensor] = []
        self._ema_srcs: list[torch.Tensor] = []
        self._ema_param_locs: tuple[tuple[int, int], ...] = ()
        self._ema_step_t: torch.Tensor | None = None
        self._ema_decay: float = float(ema.decay) if ema is not None else 0.0
        self._step_fn: Any = None
        self._raw_step_fn: Any = None
        self._step_explicit_fn: Any = None
        self._raw_step_explicit_fn: Any = None
        self._accum_fn: Any = None
        self._raw_accum_fn: Any = None
        self._step_accum_fn: Any = None
        self._raw_step_accum_fn: Any = None
        self._step_from_bufs_fn: Any = None
        self._raw_step_from_bufs_fn: Any = None
        self._compiled_fn_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._compiled_enabled: bool = False
        self._compile_reason: str = "uninitialized"

    def reset(self) -> None:
        """Clear cached optimizer/EMA tensor bindings so next step rebinds live state (reuses compiled graphs)."""
        self._initialized = False
        self._accum_active = False
        self._group_specs = []
        self._active_params = []
        self._grad_bufs = []
        self._loss_accum = None
        self._lr_cpu = None
        self._lr_dev = None
        self._true_t = None
        self._false_t = None
        self._inv_accum_cache = {}
        self._ema_names = []
        self._ema_dsts = []
        self._ema_srcs = []
        self._ema_param_locs = ()
        self._ema_step_t = None
        self._ema_decay = float(self.ema.decay) if self.ema is not None else 0.0
        self._step_fn = None
        self._raw_step_fn = None
        self._step_explicit_fn = None
        self._raw_step_explicit_fn = None
        self._accum_fn = None
        self._raw_accum_fn = None
        self._step_accum_fn = None
        self._raw_step_accum_fn = None
        self._step_from_bufs_fn = None
        self._raw_step_from_bufs_fn = None
        self._compiled_enabled = False
        self._compile_reason = "uninitialized"

    def _assert_live_bindings(self) -> None:
        """Fail closed if `optimizer.state` or `ema.shadow` tensors were replaced without `reset()`."""
        for sp in self._group_specs:
            for p, exp_avg, exp_avg_sq in zip(sp["params"], sp["exp_avgs"], sp["exp_avg_sqs"], strict=True):
                st = self.optimizer.state.get(p)
                if st is None or st.get("exp_avg") is not exp_avg or st.get("exp_avg_sq") is not exp_avg_sq:
                    raise RuntimeError(
                        "CompiledPostBackwardStep holds orphaned optimizer.state tensors "
                        "(e.g. after checkpoint/preflight restore); call reset() before stepping."
                    )
        if self.ema is not None:
            for name, dst in zip(self._ema_names, self._ema_dsts, strict=True):
                if self.ema.shadow.get(name) is not dst:
                    raise RuntimeError(
                        f"CompiledPostBackwardStep holds orphaned ema.shadow tensor for {name!r} "
                        "(e.g. after ema.load_state_dict); call reset() before stepping."
                    )

    @property
    def compiled_enabled(self) -> bool:
        return bool(self._compiled_enabled)

    @property
    def compile_reason(self) -> str:
        return str(self._compile_reason)

    @property
    def has_active_params(self) -> bool:
        return bool(self._initialized and self._active_params)

    @property
    def accum_active(self) -> bool:
        return bool(self._initialized and self._accum_active)

    @property
    def active_params(self) -> list[nn.Parameter]:
        return list(self._active_params)

    def _compile_callable(self, fn: Any) -> tuple[Any, bool, str]:
        """Compile a `@torch.no_grad()` kernel using `self.compile_backend` with safe fallback."""
        be = self.compile_backend
        if be == "tpu":
            try:
                return torch.compile(fn, backend="tpu", dynamic=False), True, "compiled_tpu"
            except Exception as exc:
                return fn, False, f"compile_failed:{type(exc).__name__}"
        if be == "inductor":
            try:
                return torch.compile(fn, mode=self.compile_mode, dynamic=False), True, f"compiled_{self.compile_mode}"
            except Exception as exc:
                return fn, False, f"compile_failed:{type(exc).__name__}"
        if be == "aot_eager" or callable(be):
            try:
                return torch.compile(fn, backend=be, dynamic=False), True, (
                    "compiled_aot_eager" if be == "aot_eager" else "compiled_custom"
                )
            except Exception as exc:
                return fn, False, f"compile_failed:{type(exc).__name__}"
        return fn, False, "eager"

    def _init_from_param_list(self, active_param_ids: set[int] | None) -> bool:
        """Bind static active parameter lists (preserving optimizer group order) and compiled kernels.

        When `active_param_ids` is None, binds all parameters with non-None `p.grad`.
        """
        specs: list[dict[str, Any]] = []
        active_params: list[nn.Parameter] = []
        grad_bufs: list[torch.Tensor] = []
        dev: torch.device | None = None
        param_loc_by_id: dict[int, tuple[int, int]] = {}

        for g_idx, g in enumerate(self.optimizer.param_groups):
            if active_param_ids is None:
                active_ps = [p for p in g["params"] if p.grad is not None]
            else:
                active_ps = [p for p in g["params"] if id(p) in active_param_ids]
            if not active_ps:
                continue
            if dev is None:
                dev = active_ps[0].device
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []
            init_step = 0.0
            sp_idx = len(specs)
            for p_idx, p in enumerate(active_ps):
                param_loc_by_id[id(p)] = (sp_idx, p_idx)
                st = self.optimizer.state[p]
                if "step" not in st:
                    st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p)
                if "exp_avg_sq" not in st:
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st_step = st["step"]
                init_step = max(init_step, float(st_step.item() if isinstance(st_step, torch.Tensor) else st_step))
                exp_avgs.append(st["exp_avg"])
                exp_avg_sqs.append(st["exp_avg_sq"])
                grad_bufs.append(torch.zeros_like(p))
            active_params.extend(active_ps)
            b1, b2 = g.get("betas", (0.9, 0.95))
            specs.append(
                {
                    "group_idx": g_idx,
                    "params": active_ps,
                    "exp_avgs": exp_avgs,
                    "exp_avg_sqs": exp_avg_sqs,
                    "beta1": float(b1),
                    "beta2": float(b2),
                    "eps": float(g.get("eps", 1e-8)),
                    "weight_decay": float(g.get("weight_decay", 0.0)),
                    "cwd_weight_decay": float(g.get("cwd_weight_decay", 0.0)),
                    "step_t": torch.tensor(init_step, dtype=torch.float32, device=dev),
                }
            )
        if not specs or dev is None:
            return False

        # Single packed H2D LR vector (eliminates per-step `.fill_(python_float)` XLA HLO constant baking)
        self._lr_cpu = torch.zeros((len(specs),), dtype=torch.float32)
        for idx, sp in enumerate(specs):
            lr_val = self.optimizer.param_groups[sp["group_idx"]]["lr"]
            self._lr_cpu[idx] = float(lr_val.item() if isinstance(lr_val, torch.Tensor) else lr_val)
        self._lr_dev = self._lr_cpu.to(device=dev)
        for idx, sp in enumerate(specs):
            # 0-d view into packed `_lr_dev` keeps legacy `_group_specs[i]["lr_t"]` consumers working
            sp["lr_t"] = self._lr_dev[idx]

        self._group_specs = specs
        self._active_params = active_params
        self._grad_bufs = grad_bufs
        self._loss_accum = torch.zeros((), dtype=torch.float32, device=dev)
        self._true_t = torch.tensor(True, dtype=torch.bool, device=dev)
        self._false_t = torch.tensor(False, dtype=torch.bool, device=dev)
        self._inv_accum_cache = {}

        # Bind EMA shadow/source pairs via static `(group_idx, param_idx)` indices (NO `p.detach()` aliasing!)
        self._ema_names = []
        self._ema_dsts = []
        self._ema_srcs = []
        ema_locs: list[tuple[int, int]] = []
        if self.ema is not None:
            for name, p in self.model.named_parameters():
                if self.skip_ema_prefixes and any(name.startswith(pref) for pref in self.skip_ema_prefixes):
                    continue
                loc = param_loc_by_id.get(id(p))
                if loc is None:
                    continue
                dst = self.ema.shadow.get(name)
                if dst is None or not p.is_floating_point():
                    continue
                if dst.device != p.device or dst.dtype != p.dtype:
                    dst = dst.to(device=p.device, dtype=p.dtype)
                    self.ema.shadow[name] = dst
                self._ema_names.append(name)
                self._ema_dsts.append(dst)
                self._ema_srcs.append(p)
                ema_locs.append(loc)
            self._ema_step_t = torch.tensor(float(self.ema.num_updates), dtype=torch.float32, device=dev)
            self._ema_decay = float(self.ema.decay)
        self._ema_param_locs = tuple(ema_locs)

        # Static structural signature for zero-recompile graph reuse across `reset()` / preflight restore
        group_hparams = tuple(
            (
                len(sp["params"]),
                tuple((tuple(p.shape), str(p.dtype), str(p.device)) for p in sp["params"]),
                float(sp["beta1"]),
                float(sp["beta2"]),
                float(sp["eps"]),
                float(sp["weight_decay"]),
            )
            for sp in specs
        )
        be_key = (
            self.compile_backend
            if isinstance(self.compile_backend, (str, type(None)))
            else id(self.compile_backend)
        )
        sig = (
            group_hparams,
            self._ema_param_locs,
            float(self.grad_clip),
            float(self._ema_decay),
            bool(self.ema is not None and len(self._ema_dsts) > 0),
            be_key,
            str(self.compile_mode),
        )

        cached = self._compiled_fn_cache.get(sig)
        if cached is not None:
            self._raw_step_explicit_fn = cached["raw_step_explicit_fn"]
            self._step_explicit_fn = cached["step_explicit_fn"]
            self._raw_accum_fn = cached["raw_accum_fn"]
            self._accum_fn = cached["accum_fn"]
            self._raw_step_accum_fn = cached["raw_step_accum_fn"]
            self._step_accum_fn = cached["step_accum_fn"]
            self._raw_step_from_bufs_fn = cached["raw_step_from_bufs_fn"]
            self._step_from_bufs_fn = cached["step_from_bufs_fn"]
            self._compiled_enabled = bool(cached["compiled_enabled"])
            self._compile_reason = str(cached["compile_reason"])
        else:
            group_meta = tuple(
                (
                    len(sp["params"]),
                    float(sp["beta1"]),
                    float(sp["beta2"]),
                    float(sp["eps"]),
                    float(sp["weight_decay"]),
                    float(sp.get("cwd_weight_decay", 0.0)),
                )
                for sp in specs
            )
            ema_locs_static = self._ema_param_locs
            ema_decay_val = float(self._ema_decay)
            grad_clip_val = float(self.grad_clip)

            def _apply_adamw_ema_core(
                grads_per_group: list[list[torch.Tensor]],
                params_per_group: list[list[torch.Tensor]],
                exp_avgs_per_group: list[list[torch.Tensor]],
                exp_avg_sqs_per_group: list[list[torch.Tensor]],
                ema_dsts_in: list[torch.Tensor],
                lr_vec: torch.Tensor,
                step_tensors: list[torch.Tensor],
                ema_step_t_in: torch.Tensor | None,
                loss_check_t: torch.Tensor | None,
            ) -> torch.Tensor:
                all_grads: list[torch.Tensor] = []
                for idx, gl in enumerate(grads_per_group):
                    is_lr_pos = lr_vec[idx] > 0.0
                    all_grads.extend([torch.where(is_lr_pos, g, torch.zeros_like(g)) for g in gl])
                norms = torch._foreach_norm(all_grads, 2.0)
                total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
                # On-device fail-closed NaN/Inf gate (0 host syncs, 0 Dynamo graph breaks):
                # Gates every param, exp_avg, exp_avg_sq, step_t, and EMA update to a bit-exact no-op
                # whenever total_norm OR loss_check_t is NaN/Inf (even when grad_clip == 0.0).
                is_finite = torch.isfinite(total_norm)
                if loss_check_t is not None:
                    is_finite = is_finite & torch.isfinite(loss_check_t)
                fin_f = is_finite.to(dtype=step_tensors[0].dtype)
                safe_norm = torch.where(is_finite, total_norm, torch.ones_like(total_norm))
                clip_coef = (grad_clip_val / (safe_norm + 1e-6)).clamp(max=1.0) if grad_clip_val > 0.0 else None

                for idx, (_n_p, b1, b2, eps, wd, cwd_wd) in enumerate(group_meta):
                    params = params_per_group[idx]
                    raw_grads = grads_per_group[idx]
                    exp_avgs = exp_avgs_per_group[idx]
                    exp_avg_sqs = exp_avg_sqs_per_group[idx]
                    lr_t = lr_vec[idx]
                    st_t = step_tensors[idx]

                    # Gate moment/step/param updates on `lr_t > 0.0` (0 host syncs, 0 Dynamo graph breaks)
                    # so frozen trunk groups (e.g. `--warmstart-freeze-trunk-steps`) do NOT accumulate
                    # `exp_avg`/`exp_avg_sq`/`step` from newly initialized heads while LR is 0.0.
                    is_group_active = is_finite & (lr_t > 0.0)
                    group_active_f = is_group_active.to(dtype=st_t.dtype)

                    safe_grads = [torch.where(is_group_active, g, torch.zeros_like(g)) for g in raw_grads]
                    if clip_coef is not None:
                        torch._foreach_mul_(safe_grads, clip_coef)

                    st_t.add_(group_active_f)
                    safe_st = st_t.clamp(min=1.0)
                    bc1 = 1.0 - (b1 ** safe_st)
                    bc2 = 1.0 - (b2 ** safe_st)
                    neg_step_size = torch.where(is_group_active, -(lr_t / bc1), torch.zeros_like(lr_t))
                    inv_bc2_sqrt = bc2.sqrt().reciprocal()

                    if wd != 0.0:
                        wd_scale = torch.where(is_group_active, 1.0 - lr_t * wd, torch.ones_like(lr_t))
                        torch._foreach_mul_(params, wd_scale)
                    one_minus_b1 = torch.where(
                        is_group_active, torch.full_like(lr_t, 1.0 - b1), torch.zeros_like(lr_t)
                    )
                    b2_eff = torch.where(is_group_active, torch.full_like(lr_t, b2), torch.ones_like(lr_t))
                    one_minus_b2 = torch.where(
                        is_group_active, torch.full_like(lr_t, 1.0 - b2), torch.zeros_like(lr_t)
                    )

                    # TorchTPU 2.14 compatible ops (no device-scalar `_foreach_addcmul_`/`_foreach_addcdiv_`)
                    torch._foreach_lerp_(exp_avgs, safe_grads, one_minus_b1)
                    torch._foreach_mul_(exp_avg_sqs, b2_eff)
                    g_sq = torch._foreach_mul(safe_grads, safe_grads)
                    torch._foreach_mul_(g_sq, one_minus_b2)
                    torch._foreach_add_(exp_avg_sqs, g_sq)
                    denom = torch._foreach_sqrt(exp_avg_sqs)
                    torch._foreach_mul_(denom, inv_bc2_sqrt)
                    torch._foreach_add_(denom, eps)
                    step_upd = torch._foreach_div(exp_avgs, denom)
                    torch._foreach_mul_(step_upd, neg_step_size)
                    if cwd_wd != 0.0:
                        # P1-2: Cautious Weight Decay inside CompiledPostBackwardStep.
                        # `step_upd = -lr * update`, so `(update * p) > 0` iff `(step_upd * p) < 0`.
                        cwd_scale = torch.where(is_group_active, -lr_t * cwd_wd, torch.zeros_like(lr_t))
                        for p, su in zip(params, step_upd, strict=True):
                            cwd_mask = ((su * p) < 0).to(p.dtype)
                            p.add_(su + p * cwd_mask * cwd_scale)
                    else:
                        torch._foreach_add_(params, step_upd)

                if ema_locs_static and ema_step_t_in is not None:
                    ema_step_t_in.add_(fin_f)
                    # Matches ModelEMA.current_decay(): min(decay, (1 + num_updates) / (10 + num_updates))
                    d_t = ((1.0 + ema_step_t_in) / (10.0 + ema_step_t_in)).clamp(max=ema_decay_val)
                    ema_w_eff = torch.where(is_finite, 1.0 - d_t, torch.zeros_like(d_t))
                    # Read directly from `params_per_group` (exact same objects -> ZERO AOTAutograd aliasing!)
                    ema_srcs_live = [params_per_group[gi][pi] for gi, pi in ema_locs_static]
                    torch._foreach_lerp_(ema_dsts_in, ema_srcs_live, ema_w_eff)
                return total_norm

            @torch.no_grad()
            def _fused_step_explicit(
                grads_per_group: list[list[torch.Tensor]],
                params_per_group: list[list[torch.Tensor]],
                exp_avgs_per_group: list[list[torch.Tensor]],
                exp_avg_sqs_per_group: list[list[torch.Tensor]],
                ema_dsts_in: list[torch.Tensor],
                lr_vec: torch.Tensor,
                step_tensors: list[torch.Tensor],
                ema_step_t_in: torch.Tensor | None,
            ) -> torch.Tensor:
                return _apply_adamw_ema_core(
                    grads_per_group,
                    params_per_group,
                    exp_avgs_per_group,
                    exp_avg_sqs_per_group,
                    ema_dsts_in,
                    lr_vec,
                    step_tensors,
                    ema_step_t_in,
                    None,
                )

            @torch.no_grad()
            def _accum_microbatch_explicit(
                grads: tuple[torch.Tensor, ...] | list[torch.Tensor],
                grad_bufs_in: list[torch.Tensor],
                loss_accum_in: torch.Tensor,
                raw_loss: torch.Tensor,
                is_first_t: torch.Tensor,
            ) -> None:
                # Single HLO graph for both mb==0 (overwrites stale NaN/Inf safely) and mb>0 (accumulates).
                for buf, g in zip(grad_bufs_in, grads, strict=True):
                    buf.copy_(torch.where(is_first_t, g, buf + g))
                raw_loss_f = raw_loss.to(dtype=loss_accum_in.dtype)
                loss_accum_in.copy_(torch.where(is_first_t, raw_loss_f, loss_accum_in + raw_loss_f))

            @torch.no_grad()
            def _fused_step_with_accum_explicit(
                last_grads: tuple[torch.Tensor, ...] | list[torch.Tensor],
                grad_bufs_in: list[torch.Tensor],
                loss_accum_in: torch.Tensor,
                raw_loss: torch.Tensor,
                is_first_t: torch.Tensor,
                inv_accum_t: torch.Tensor,
                params_per_group: list[list[torch.Tensor]],
                exp_avgs_per_group: list[list[torch.Tensor]],
                exp_avg_sqs_per_group: list[list[torch.Tensor]],
                ema_dsts_in: list[torch.Tensor],
                lr_vec: torch.Tensor,
                step_tensors: list[torch.Tensor],
                ema_step_t_in: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                raw_loss_f = raw_loss.to(dtype=loss_accum_in.dtype)
                inv_f = inv_accum_t.to(dtype=loss_accum_in.dtype)
                eff_loss = torch.where(is_first_t, raw_loss_f, loss_accum_in + raw_loss_f) * inv_f
                eff_grads: list[torch.Tensor] = []
                for buf, g in zip(grad_bufs_in, last_grads, strict=True):
                    eg = torch.where(is_first_t, g, buf + g)
                    buf.copy_(eg)
                    eff_grads.append(eg)
                grads_per_group: list[list[torch.Tensor]] = []
                offset = 0
                for n_p, _b1, _b2, _eps, _wd, _cwd_wd in group_meta:
                    grads_per_group.append(eff_grads[offset : offset + n_p])
                    offset += n_p
                total_norm = _apply_adamw_ema_core(
                    grads_per_group,
                    params_per_group,
                    exp_avgs_per_group,
                    exp_avg_sqs_per_group,
                    ema_dsts_in,
                    lr_vec,
                    step_tensors,
                    ema_step_t_in,
                    eff_loss,
                )
                return total_norm, eff_loss

            @torch.no_grad()
            def _fused_step_from_bufs_explicit(
                grad_bufs_in: list[torch.Tensor],
                loss_accum_in: torch.Tensor,
                inv_accum_t: torch.Tensor,
                params_per_group: list[list[torch.Tensor]],
                exp_avgs_per_group: list[list[torch.Tensor]],
                exp_avg_sqs_per_group: list[list[torch.Tensor]],
                ema_dsts_in: list[torch.Tensor],
                lr_vec: torch.Tensor,
                step_tensors: list[torch.Tensor],
                ema_step_t_in: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                eff_loss = loss_accum_in * inv_accum_t.to(dtype=loss_accum_in.dtype)
                grads_per_group: list[list[torch.Tensor]] = []
                offset = 0
                for n_p, _b1, _b2, _eps, _wd, _cwd_wd in group_meta:
                    grads_per_group.append(grad_bufs_in[offset : offset + n_p])
                    offset += n_p
                total_norm = _apply_adamw_ema_core(
                    grads_per_group,
                    params_per_group,
                    exp_avgs_per_group,
                    exp_avg_sqs_per_group,
                    ema_dsts_in,
                    lr_vec,
                    step_tensors,
                    ema_step_t_in,
                    eff_loss,
                )
                return total_norm, eff_loss

            self._raw_step_explicit_fn = _fused_step_explicit
            self._raw_accum_fn = _accum_microbatch_explicit
            self._raw_step_accum_fn = _fused_step_with_accum_explicit
            self._raw_step_from_bufs_fn = _fused_step_from_bufs_explicit

            step_exp_c, en1, rsn1 = self._compile_callable(_fused_step_explicit)
            accum_c, en2, rsn2 = self._compile_callable(_accum_microbatch_explicit)
            step_acc_c, en3, rsn3 = self._compile_callable(_fused_step_with_accum_explicit)
            step_bufs_c, en4, rsn4 = self._compile_callable(_fused_step_from_bufs_explicit)

            self._step_explicit_fn = step_exp_c
            self._accum_fn = accum_c
            self._step_accum_fn = step_acc_c
            self._step_from_bufs_fn = step_bufs_c
            self._compiled_enabled = bool(en1 and en2 and en3 and en4)
            self._compile_reason = rsn1 if en1 else (rsn2 if not en2 else (rsn3 if not en3 else rsn4))
            self._compiled_fn_cache[sig] = {
                "raw_step_explicit_fn": self._raw_step_explicit_fn,
                "step_explicit_fn": self._step_explicit_fn,
                "raw_accum_fn": self._raw_accum_fn,
                "accum_fn": self._accum_fn,
                "raw_step_accum_fn": self._raw_step_accum_fn,
                "step_accum_fn": self._step_accum_fn,
                "raw_step_from_bufs_fn": self._raw_step_from_bufs_fn,
                "step_from_bufs_fn": self._step_from_bufs_fn,
                "compiled_enabled": self._compiled_enabled,
                "compile_reason": self._compile_reason,
            }

        # Backward-compatible 4-arg `_raw_step_fn` wrapper for direct Dynamo explain tests
        raw_explicit = self._raw_step_explicit_fn
        params_pg_ref = [sp["params"] for sp in specs]
        exp_avgs_pg_ref = [sp["exp_avgs"] for sp in specs]
        exp_avg_sqs_pg_ref = [sp["exp_avg_sqs"] for sp in specs]
        ema_dsts_ref = self._ema_dsts

        @torch.no_grad()
        def _legacy_raw_step_fn(
            grads_per_group: list[list[torch.Tensor]],
            lr_tensors: list[torch.Tensor],
            step_tensors: list[torch.Tensor],
            ema_step_t: torch.Tensor | None,
        ) -> torch.Tensor:
            lr_vec_stacked = torch.stack(lr_tensors)
            return raw_explicit(
                grads_per_group,
                params_pg_ref,
                exp_avgs_pg_ref,
                exp_avg_sqs_pg_ref,
                ema_dsts_ref,
                lr_vec_stacked,
                step_tensors,
                ema_step_t,
            )

        self._raw_step_fn = _legacy_raw_step_fn
        self._step_fn = self._step_explicit_fn
        self._initialized = True
        return True

    def _init_from_active_grads(self) -> bool:
        """Lazily bind static active parameter lists (only params with non-None grads) on first step."""
        return self._init_from_param_list(None)

    def init_from_active_params(self, active_params: list[nn.Parameter]) -> bool:
        """Bind static active parameter lists explicitly (used by compiled `autograd.grad` microbatch path)."""
        if self._initialized:
            self._assert_live_bindings()
            return True
        return self._init_from_param_list({id(p) for p in active_params})

    def inv_accum_tensor(
        self,
        loss_scale: float,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return a cached static 0-d device tensor for `loss_scale` (zero per-step allocations)."""
        key = (float(loss_scale), device, dtype)
        t = self._inv_accum_cache.get(key)
        if t is None:
            t = torch.tensor(float(loss_scale), dtype=dtype, device=device)
            self._inv_accum_cache[key] = t
        return t

    @torch.no_grad()
    def _refresh_lr_device(self) -> torch.Tensor:
        """Copy all param-group LRs to device via one packed H2D DMA (zero `.fill_(float)` recompiles)."""
        assert self._lr_cpu is not None and self._lr_dev is not None
        for idx, sp in enumerate(self._group_specs):
            lr_val = self.optimizer.param_groups[sp["group_idx"]]["lr"]
            self._lr_cpu[idx] = float(lr_val.item() if isinstance(lr_val, torch.Tensor) else lr_val)
        self._lr_dev.copy_(self._lr_cpu, non_blocking=True)
        return self._lr_dev

    @torch.no_grad()
    def current_ema_decay(self) -> float:
        """Return current EMA decay matching `ModelEMA.current_decay()`."""
        if self.ema is None or self._ema_step_t is None:
            return 0.0
        n = float(self._ema_step_t.item())
        return float(min(self._ema_decay, (1.0 + n) / (10.0 + n)))

    @torch.no_grad()
    def sync_grads_to_params(self) -> None:
        """Bind accumulated grad buffers to `p.grad` (zero-copy pointer assignment for health checks)."""
        if not self._initialized:
            return
        for p, buf in zip(self._active_params, self._grad_bufs, strict=True):
            p.grad = buf

    @torch.no_grad()
    def clear_param_grads(self) -> None:
        """Clear `p.grad` references on bound active params without mutating persistent `grad_bufs`."""
        for p in self._active_params:
            p.grad = None

    @torch.no_grad()
    def accumulate_microbatch(
        self,
        grads: tuple[torch.Tensor, ...] | list[torch.Tensor],
        raw_loss: torch.Tensor,
        *,
        is_first: bool,
    ) -> None:
        """Accumulate one non-final microbatch into persistent static `grad_bufs` & `loss_accum` (1 compiled graph)."""
        if not self._initialized:
            raise RuntimeError("CompiledPostBackwardStep.accumulate_microbatch called before initialization")
        self._assert_live_bindings()
        assert self._loss_accum is not None and self._true_t is not None and self._false_t is not None
        is_first_t = self._true_t if is_first else self._false_t
        self._accum_fn(grads, self._grad_bufs, self._loss_accum, raw_loss, is_first_t)
        self._accum_active = True

    @torch.no_grad()
    def step_from_grads(
        self,
        last_grads: tuple[torch.Tensor, ...] | list[torch.Tensor],
        raw_loss: torch.Tensor,
        *,
        is_first: bool,
        loss_scale: float = 1.0,
        sync_grads_to_params: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse last-microbatch accumulation + clip + decoupled AdamW + EMA in 1 compiled graph (0 eager ops)."""
        if not self._initialized:
            raise RuntimeError("CompiledPostBackwardStep.step_from_grads called before initialization")
        self._assert_live_bindings()
        assert self._loss_accum is not None and self._true_t is not None and self._false_t is not None
        is_first_t = self._true_t if is_first else self._false_t
        inv_accum_t = self.inv_accum_tensor(
            float(loss_scale), device=self._loss_accum.device, dtype=self._loss_accum.dtype
        )
        lr_vec = self._refresh_lr_device()
        params_pg = [sp["params"] for sp in self._group_specs]
        exp_avgs_pg = [sp["exp_avgs"] for sp in self._group_specs]
        exp_avg_sqs_pg = [sp["exp_avg_sqs"] for sp in self._group_specs]
        step_ts = [sp["step_t"] for sp in self._group_specs]
        total_norm, eff_loss = self._step_accum_fn(
            last_grads,
            self._grad_bufs,
            self._loss_accum,
            raw_loss,
            is_first_t,
            inv_accum_t,
            params_pg,
            exp_avgs_pg,
            exp_avg_sqs_pg,
            self._ema_dsts,
            lr_vec,
            step_ts,
            self._ema_step_t,
        )
        if sync_grads_to_params:
            self.sync_grads_to_params()
        self._accum_active = False
        # Keep PyTorch LRScheduler step-order check happy (no spurious lr_scheduler-before-optimizer warning)
        self.optimizer._opt_called = True  # type: ignore[attr-defined]
        return total_norm, eff_loss

    @torch.no_grad()
    def step_from_bufs(
        self,
        *,
        loss_scale: float = 1.0,
        sync_grads_to_params: bool = False,
        pre_step_tpu_sync: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run clip + decoupled AdamW + EMA directly from already-accumulated `grad_bufs` & `loss_accum`.

        On native TorchTPU (`tpu`), an optional single `tpu_sync(wait=True)` immediately before
        dispatching `_step_from_bufs_fn` avoids the TorchTPU 2.14 async queue aliasing stall between
        the preceding single-graph microbatch kernel and the in-place parameter update kernel
        (empirically -168 ms/step on V5E1: 564 ms -> 396 ms).
        """
        if not self._initialized:
            raise RuntimeError("CompiledPostBackwardStep.step_from_bufs called before initialization")
        self._assert_live_bindings()
        assert self._loss_accum is not None
        if pre_step_tpu_sync and self._loss_accum.device.type == "tpu":
            tpu_sync(wait=True)
        inv_accum_t = self.inv_accum_tensor(
            float(loss_scale), device=self._loss_accum.device, dtype=self._loss_accum.dtype
        )
        lr_vec = self._refresh_lr_device()
        params_pg = [sp["params"] for sp in self._group_specs]
        exp_avgs_pg = [sp["exp_avgs"] for sp in self._group_specs]
        exp_avg_sqs_pg = [sp["exp_avg_sqs"] for sp in self._group_specs]
        step_ts = [sp["step_t"] for sp in self._group_specs]
        total_norm, eff_loss = self._step_from_bufs_fn(
            self._grad_bufs,
            self._loss_accum,
            inv_accum_t,
            params_pg,
            exp_avgs_pg,
            exp_avg_sqs_pg,
            self._ema_dsts,
            lr_vec,
            step_ts,
            self._ema_step_t,
        )
        if sync_grads_to_params:
            self.sync_grads_to_params()
        self._accum_active = False
        self.optimizer._opt_called = True  # type: ignore[attr-defined]
        return total_norm, eff_loss

    @torch.no_grad()
    def sync_optimizer_state_steps(self) -> None:
        """Copy shared per-group `step_t` and `ema_step_t` back into `optimizer.state` & `ema.num_updates`."""
        if not self._initialized:
            return
        self._assert_live_bindings()
        for sp in self._group_specs:
            st_t = sp["step_t"]
            for p in sp["params"]:
                st = self.optimizer.state.get(p)
                if st is not None and "step" in st:
                    cur = st["step"]
                    if isinstance(cur, torch.Tensor):
                        cur.copy_(st_t.to(device=cur.device, dtype=cur.dtype))
                    else:
                        st["step"] = float(st_t.item())
        if self.ema is not None and self._ema_step_t is not None:
            self.ema.num_updates = int(round(float(self._ema_step_t.item())))

    @torch.no_grad()
    def pull_steps_from_optimizer_state(self) -> None:
        """Refresh `step_t` and `ema_step_t` from `optimizer.state` & `ema.num_updates` after eager fallback."""
        if not self._initialized:
            return
        for sp in self._group_specs:
            max_s = 0.0
            for p in sp["params"]:
                st = self.optimizer.state.get(p)
                if st is not None and "step" in st:
                    cur = st["step"]
                    v = float(cur.item() if isinstance(cur, torch.Tensor) else cur)
                    if v > max_s:
                        max_s = v
            sp["step_t"].copy_(torch.tensor(max_s, dtype=sp["step_t"].dtype), non_blocking=True)
        if self.ema is not None and self._ema_step_t is not None:
            self._ema_step_t.copy_(
                torch.tensor(float(self.ema.num_updates), dtype=self._ema_step_t.dtype),
                non_blocking=True,
            )

    @torch.no_grad()
    def step(self) -> tuple[torch.Tensor, float | None] | None:
        """Execute fused `clip + AdamW + EMA` reading `p.grad` (on-device NaN/Inf fail-closed, 0 host syncs)."""
        if not self._initialized:
            if not self._init_from_active_grads():
                return None
        else:
            self._assert_live_bindings()

        grads_per_group: list[list[torch.Tensor]] = []
        params_pg: list[list[torch.Tensor]] = []
        exp_avgs_pg: list[list[torch.Tensor]] = []
        exp_avg_sqs_pg: list[list[torch.Tensor]] = []
        step_tensors: list[torch.Tensor] = []
        for sp in self._group_specs:
            g_list: list[torch.Tensor] = []
            for p in sp["params"]:
                if p.grad is None:
                    # Grad mask changed (e.g. different subgraph active); caller falls back safely to eager
                    return None
                g_list.append(p.grad)
            grads_per_group.append(g_list)
            params_pg.append(sp["params"])
            exp_avgs_pg.append(sp["exp_avgs"])
            exp_avg_sqs_pg.append(sp["exp_avg_sqs"])
            step_tensors.append(sp["step_t"])

        lr_vec = self._refresh_lr_device()
        total_norm = self._step_explicit_fn(
            grads_per_group,
            params_pg,
            exp_avgs_pg,
            exp_avg_sqs_pg,
            self._ema_dsts,
            lr_vec,
            step_tensors,
            self._ema_step_t,
        )
        # Keep PyTorch LRScheduler step-order check happy (no spurious lr_scheduler-before-optimizer warning)
        self.optimizer._opt_called = True  # type: ignore[attr-defined]
        return total_norm, None


class CompiledTeacherWhitener(nn.Module):
    """Static-buffer, 0-graph-break `nn.Module` wrapper over a fitted `TeacherZCAWhitener` or `TeacherWhitener`.

    Registers all per-key whitening matrices/vectors as `persistent=False` buffers so `.to(device)`
    moves them once with zero checkpoint `state_dict` keys, zero `.item()` host syncs, and full
    XLA / TorchInductor fusion inside `Stage1ForwardLossModule`.
    """

    def __init__(self, whitener: Any):
        super().__init__()
        self._specs: list[dict[str, Any]] = []
        if whitener is None or not getattr(whitener, "stats", None):
            return
        is_zca = isinstance(whitener, TeacherZCAWhitener)
        drop_pc1 = bool(getattr(whitener, "drop_pc1", False))
        mode = str(getattr(whitener, "mode", "pc1")) if is_zca else "pc1"

        for idx, (key, st) in enumerate(whitener.stats.items()):
            mean_np = np.asarray(st["mean"], dtype=np.float32)
            pc1_np = np.asarray(st["pc1"], dtype=np.float32)
            self.register_buffer(f"_mu_{idx}", torch.from_numpy(mean_np.copy()), persistent=False)

            has_pc1 = bool(drop_pc1 and float(np.max(np.linalg.norm(pc1_np, axis=-1))) > 1e-6)
            if has_pc1:
                self.register_buffer(f"_pc1_{idx}", torch.from_numpy(pc1_np.copy()), persistent=False)

            has_loud = False
            has_zca = False
            zca_per_slot = False
            if is_zca:
                lw_np = np.asarray(st["loud_w"], dtype=np.float32)
                lb_np = np.asarray(st["loud_b"], dtype=np.float32)
                has_loud = bool(
                    float(np.max(np.linalg.norm(lw_np, axis=-1))) > 1e-8
                    and float(np.max(np.linalg.norm(lb_np, axis=-1))) > 1e-8
                )
                if has_loud:
                    self.register_buffer(f"_lw_{idx}", torch.from_numpy(lw_np.copy()), persistent=False)
                    self.register_buffer(f"_lb_{idx}", torch.from_numpy(lb_np.copy()), persistent=False)
                zca_np = np.asarray(st["zca_mat"], dtype=np.float32)
                d_last = int(mean_np.shape[-1])
                has_zca = bool(
                    mode == "zca"
                    and zca_np.ndim >= 2
                    and zca_np.shape[-2] == d_last
                    and zca_np.shape[-1] == d_last
                )
                if has_zca:
                    zca_per_slot = bool(zca_np.ndim > 2)
                    self.register_buffer(f"_zca_{idx}", torch.from_numpy(zca_np.copy()), persistent=False)

            self._specs.append(
                {
                    "idx": idx,
                    "key": str(key),
                    "has_loud": has_loud,
                    "has_pc1": has_pc1,
                    "has_zca": has_zca,
                    "zca_per_slot": zca_per_slot,
                }
            )

    def forward(
        self,
        targets: dict[str, torch.Tensor],
        loudness_norm_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self._specs:
            return targets
        out = dict(targets)
        nm = loudness_norm_mask if loudness_norm_mask is not None else out.get("loudness_norm_mask")
        for sp in self._specs:
            k = sp["key"]
            t_in = out.get(k)
            if t_in is None:
                continue
            idx = sp["idx"]
            x = t_in.float()
            fin_elem = torch.isfinite(x)
            fin = fin_elem.all(dim=-1, keepdim=True)
            safe = torch.where(fin_elem, x, torch.zeros_like(x))
            orig_nz = torch.linalg.vector_norm(safe, dim=-1, keepdim=True) > 1e-6
            y = safe - getattr(self, f"_mu_{idx}")
            if sp["has_loud"]:
                lw = getattr(self, f"_lw_{idx}")
                lb = getattr(self, f"_lb_{idx}")
                loud_sub = torch.sum(y * lw, dim=-1, keepdim=True) * lb
                if nm is not None:
                    nm_b = nm.to(device=y.device) != 0
                    if nm_b.ndim == 1 and y.ndim > 2:
                        nm_b = nm_b.reshape((y.shape[0],) + (1,) * (y.ndim - 2))
                    apply_loud = (~nm_b).unsqueeze(-1)
                    y = torch.where(apply_loud, y - loud_sub, y)
                else:
                    y = y - loud_sub
            if sp["has_pc1"]:
                pc1 = getattr(self, f"_pc1_{idx}")
                y = y - torch.sum(y * pc1, dim=-1, keepdim=True) * pc1
            if sp["has_zca"]:
                zca = getattr(self, f"_zca_{idx}")
                if sp["zca_per_slot"]:
                    y = torch.matmul(y.unsqueeze(-2), zca).squeeze(-2)
                else:
                    y = y @ zca
            norms = torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp(min=1e-6)
            y = y / norms
            out[k] = torch.where(fin & orig_nz, y, torch.zeros_like(y)).to(dtype=t_in.dtype)
        return out


class Stage1ForwardLossModule(nn.Module):
    """Single-graph compilable wrapper combining Stage-1 dequant + whitener + aug + SpecAugment + model + loss (0 graph breaks)."""

    def __init__(
        self,
        model: EncoderV2Base,
        criterion: EncoderV2Stage1Loss,
        *,
        input_aug: Stage1LoudnessEQAugment | None = None,
        spec_aug: FeatureSpecAugment | None = None,
        tail_input_aug: Stage1LoudnessEQAugment | None = None,
        tail_spec_aug: FeatureSpecAugment | None = None,
        teacher_whitener: CompiledTeacherWhitener | None = None,
        input_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.input_aug = input_aug
        self.spec_aug = spec_aug
        self.tail_input_aug = tail_input_aug
        self.tail_spec_aug = tail_spec_aug
        self.teacher_whitener = teacher_whitener
        self.input_dtype = input_dtype

    def forward(
        self,
        feats: torch.Tensor | None,
        aux_stats: torch.Tensor,
        targets: dict[str, torch.Tensor],
        *,
        feats_u8: torch.Tensor | None = None,
        feats_lo_sc: torch.Tensor | None = None,
        apply_input_aug: bool = False,
        apply_spec_aug: bool = False,
        in_tail: bool = False,
    ) -> torch.Tensor:
        if feats is None:
            assert feats_u8 is not None and feats_lo_sc is not None, (
                "Stage1ForwardLossModule requires either feats or (feats_u8, feats_lo_sc)"
            )
            lo_sc = feats_lo_sc.float()
            f_in = feats_u8.float() * lo_sc[..., 1:2] + lo_sc[..., 0:1]
        else:
            f_in = feats
        if self.input_dtype is not None and f_in.dtype != self.input_dtype:
            f_in = f_in.to(dtype=self.input_dtype)
        a_in = aux_stats
        tgt_in = self.teacher_whitener(targets) if self.teacher_whitener is not None else targets
        active_input_aug = self.tail_input_aug if in_tail else self.input_aug
        active_spec_aug = self.tail_spec_aug if in_tail else self.spec_aug
        if apply_input_aug and active_input_aug is not None:
            f_in, a_in, tgt_aug, _loud = active_input_aug(f_in, a_in, tgt_in)
            if tgt_aug is not None:
                tgt_in = tgt_aug
        if apply_spec_aug and active_spec_aug is not None:
            f_in = active_spec_aug(f_in)
        out = self.model(feats=f_in, aux_stats=a_in, return_teacher=True, include_cf=False)
        loss, _ = self.criterion(out, tgt_in, return_metrics=False)
        return loss


class CompiledSingleGraphStage1Step:
    """Single-graph `torch.func.grad_and_value` + `functional_call` + fused `grad_accum` Stage-1 runner.

    Eliminates the AOTAutograd forward/backward split boundary AND the separate microbatch
    accumulation executable on TorchTPU (`tpu`), lowering `dequant + whitener + aug + SpecAugment +
    model + loss + backward + grad_accum` into ONE monolithic XLA executable.

    Live V5E1 telemetry (`v2.3-w4-wide`, `B=32x6`, `T=128`, `gc=0`):
      - Split AOTAutograd (`gc=1`): `947.9 ms/step` (`18.03%` model MFU)
      - Single-graph (`gc=0` + pre-opt `tpu_sync`): `396.2 ms/step` compute / `420.0 ms/step` w/ overlapped
        uint8 H2D (`40.7-43.1%` model MFU, `3.61 GiB` scratch HBM -> `~11.0 GiB` free HBM).

    Requires `model.grad_checkpoint == False` (`torch.func.grad_and_value` does not support
    saved-tensor activation-checkpoint hooks) and reuses `post_bwd_step`'s static `grad_bufs`
    and `loss_accum` with zero recompilation across `post_bwd_step.reset()` / checkpoint restore.
    """

    def __init__(
        self,
        fwd_loss_mod: Stage1ForwardLossModule,
        post_bwd_step: CompiledPostBackwardStep,
        *,
        amp_dtype: torch.dtype | None = None,
        compile_backend: str | Callable[..., Any] | None = "tpu",
        compile_mode: str = "default",
    ):
        self.fwd_loss_mod = fwd_loss_mod
        self.post_bwd_step = post_bwd_step
        self.amp_dtype = amp_dtype
        self.compile_backend = compile_backend
        self.compile_mode = str(compile_mode)

        opt_param_ids = {id(p) for g in post_bwd_step.optimizer.param_groups for p in g["params"]}
        self._p_train_names: list[str] = []
        self._p_train_objs: list[nn.Parameter] = []
        self._p_frozen_names: list[str] = []
        self._p_frozen_objs: list[nn.Parameter] = []
        for name, p in fwd_loss_mod.named_parameters():
            if id(p) in opt_param_ids and p.requires_grad:
                self._p_train_names.append(name)
                self._p_train_objs.append(p)
            else:
                self._p_frozen_names.append(name)
                self._p_frozen_objs.append(p)
        self._buf_names: list[str] = [k for k, _ in fwd_loss_mod.named_buffers()]
        self._p_train_list: list[torch.Tensor] = []
        self._p_frozen_dict: dict[str, torch.Tensor] = {}
        self._bufs_dict: dict[str, torch.Tensor] = {}
        self._compiled_mb_cache: dict[tuple[Any, ...], Any] = {}
        self._raw_mb_cache: dict[tuple[Any, ...], Any] = {}
        self.rebind()

    def rebind(self) -> None:
        """Refresh detached parameter/buffer views (zero-copy) after checkpoint restore or `.to(device)`."""
        self._p_train_list = [p.detach() for p in self._p_train_objs]
        self._p_frozen_dict = {
            nm: p.detach() for nm, p in zip(self._p_frozen_names, self._p_frozen_objs, strict=True)
        }
        named_bufs = dict(self.fwd_loss_mod.named_buffers())
        self._bufs_dict = {nm: named_bufs[nm].detach() for nm in self._buf_names if nm in named_bufs}

    def _ensure_post_bwd_initialized(self) -> list[torch.Tensor]:
        pb = self.post_bwd_step
        if not pb.has_active_params:
            if not pb.init_from_active_params(self._p_train_objs):
                raise RuntimeError("CompiledSingleGraphStage1Step failed to initialize CompiledPostBackwardStep")
        else:
            pb._assert_live_bindings()
        id_to_buf = {id(p): buf for p, buf in zip(pb._active_params, pb._grad_bufs, strict=True)}
        missing = [nm for nm, p in zip(self._p_train_names, self._p_train_objs, strict=True) if id(p) not in id_to_buf]
        if missing:
            raise RuntimeError(
                f"CompiledSingleGraphStage1Step parameter mismatch with CompiledPostBackwardStep: "
                f"missing {len(missing)} params (e.g. {missing[:3]})"
            )
        return [id_to_buf[id(p)] for p in self._p_train_objs]

    def _compile_mb_fn(self, fn: Any) -> Any:
        be = self.compile_backend
        if be == "tpu":
            return torch.compile(fn, backend="tpu", dynamic=False)
        if be == "inductor":
            return torch.compile(fn, mode=self.compile_mode, dynamic=False)
        if be == "aot_eager" or callable(be):
            return torch.compile(fn, backend=be, dynamic=False)
        return fn

    def _get_or_build_mb_fn(
        self,
        *,
        use_u8: bool,
        apply_input_aug: bool,
        apply_spec_aug: bool,
        in_tail: bool,
        drop_ratio: float,
        micro_batch_size: int,
        dev_type: str,
        use_amp: bool,
    ) -> Any:
        key = (
            bool(use_u8),
            bool(apply_input_aug),
            bool(apply_spec_aug),
            bool(in_tail),
            round(float(drop_ratio), 6),
            int(micro_batch_size),
            str(dev_type),
            bool(use_amp),
        )
        cached = self._compiled_mb_cache.get(key)
        if cached is not None:
            return cached

        mod = self.fwd_loss_mod
        p_train_names = tuple(self._p_train_names)
        amp_dt = self.amp_dtype or torch.bfloat16

        if use_u8:
            def _loss_fn_u8(
                p_vals: list[torch.Tensor],
                p_froz: dict[str, torch.Tensor],
                bufs: dict[str, torch.Tensor],
                f_u8: torch.Tensor,
                f_sc: torch.Tensor,
                aux_s: torch.Tensor,
                tgts: dict[str, torch.Tensor],
            ) -> torch.Tensor:
                state = dict(bufs)
                state.update(p_froz)
                for nm, pv in zip(p_train_names, p_vals, strict=True):
                    state[nm] = pv
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
                    return torch.func.functional_call(
                        mod,
                        state,
                        (None, aux_s, tgts),
                        kwargs={
                            "feats_u8": f_u8,
                            "feats_lo_sc": f_sc,
                            "apply_input_aug": bool(apply_input_aug),
                            "apply_spec_aug": bool(apply_spec_aug),
                            "in_tail": bool(in_tail),
                        },
                    )

            gv_u8 = torch.func.grad_and_value(_loss_fn_u8)

            @torch.no_grad()
            def _mb_step_u8(
                p_vals: list[torch.Tensor],
                p_froz: dict[str, torch.Tensor],
                bufs: dict[str, torch.Tensor],
                gbufs: list[torch.Tensor],
                lacc: torch.Tensor,
                f_u8: torch.Tensor,
                f_sc: torch.Tensor,
                aux_s: torch.Tensor,
                tgts: dict[str, torch.Tensor],
                is_first_t: torch.Tensor,
                scale_t: torch.Tensor,
            ) -> torch.Tensor:
                with torch.enable_grad():
                    grads, loss = gv_u8(p_vals, p_froz, bufs, f_u8, f_sc, aux_s, tgts)
                for buf, g in zip(gbufs, grads, strict=True):
                    gs = g * scale_t
                    buf.copy_(torch.where(is_first_t, gs, buf + gs))
                lf = loss.detach().to(dtype=lacc.dtype)
                lacc.copy_(torch.where(is_first_t, lf, lacc + lf))
                return lacc

            raw_fn: Any = _mb_step_u8
        else:
            def _loss_fn_dense(
                p_vals: list[torch.Tensor],
                p_froz: dict[str, torch.Tensor],
                bufs: dict[str, torch.Tensor],
                f_in: torch.Tensor,
                aux_s: torch.Tensor,
                tgts: dict[str, torch.Tensor],
            ) -> torch.Tensor:
                state = dict(bufs)
                state.update(p_froz)
                for nm, pv in zip(p_train_names, p_vals, strict=True):
                    state[nm] = pv
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
                    return torch.func.functional_call(
                        mod,
                        state,
                        (f_in, aux_s, tgts),
                        kwargs={
                            "apply_input_aug": bool(apply_input_aug),
                            "apply_spec_aug": bool(apply_spec_aug),
                            "in_tail": bool(in_tail),
                        },
                    )

            gv_dense = torch.func.grad_and_value(_loss_fn_dense)

            @torch.no_grad()
            def _mb_step_dense(
                p_vals: list[torch.Tensor],
                p_froz: dict[str, torch.Tensor],
                bufs: dict[str, torch.Tensor],
                gbufs: list[torch.Tensor],
                lacc: torch.Tensor,
                f_in: torch.Tensor,
                aux_s: torch.Tensor,
                tgts: dict[str, torch.Tensor],
                is_first_t: torch.Tensor,
                scale_t: torch.Tensor,
            ) -> torch.Tensor:
                with torch.enable_grad():
                    grads, loss = gv_dense(p_vals, p_froz, bufs, f_in, aux_s, tgts)
                for buf, g in zip(gbufs, grads, strict=True):
                    gs = g * scale_t
                    buf.copy_(torch.where(is_first_t, gs, buf + gs))
                lf = loss.detach().to(dtype=lacc.dtype)
                lacc.copy_(torch.where(is_first_t, lf, lacc + lf))
                return lacc

            raw_fn = _mb_step_dense

        compiled_fn = self._compile_mb_fn(raw_fn)
        self._raw_mb_cache[key] = raw_fn
        self._compiled_mb_cache[key] = compiled_fn
        return compiled_fn

    def run_microbatch(
        self,
        *,
        feats: torch.Tensor | None = None,
        feats_u8: torch.Tensor | None = None,
        feats_lo_sc: torch.Tensor | None = None,
        aux_stats: torch.Tensor,
        targets: dict[str, torch.Tensor],
        is_first: bool,
        loss_scale: float,
        apply_input_aug: bool = False,
        apply_spec_aug: bool = False,
        in_tail: bool = False,
    ) -> torch.Tensor:
        """Run one fused single-graph `fwd + bwd + grad_accum` microbatch (0 host syncs)."""
        raw_model = getattr(self.fwd_loss_mod.model, "_orig_mod", self.fwd_loss_mod.model)
        if bool(getattr(raw_model, "grad_checkpoint", False)):
            raise RuntimeError(
                "CompiledSingleGraphStage1Step requires model.grad_checkpoint=False "
                "(torch.func.grad_and_value does not support saved-tensor checkpoint hooks)"
            )
        self.fwd_loss_mod.model.train()
        use_u8 = feats is None
        if use_u8:
            assert feats_u8 is not None and feats_lo_sc is not None, (
                "CompiledSingleGraphStage1Step requires either feats or (feats_u8, feats_lo_sc)"
            )
            dev_t = feats_u8
            micro_b = int(feats_u8.shape[0])
        else:
            assert feats is not None
            dev_t = feats
            micro_b = int(feats.shape[0])

        gbufs = self._ensure_post_bwd_initialized()
        pb = self.post_bwd_step
        assert pb._loss_accum is not None and pb._true_t is not None and pb._false_t is not None
        is_first_t = pb._true_t if is_first else pb._false_t
        scale_t = pb.inv_accum_tensor(float(loss_scale), device=pb._loss_accum.device, dtype=torch.float32)

        dev_type = _amp_dev_type(dev_t)
        use_amp = self.amp_dtype is not None and dev_type in ("cuda", "tpu", "xla")
        fn = self._get_or_build_mb_fn(
            use_u8=use_u8,
            apply_input_aug=apply_input_aug,
            apply_spec_aug=apply_spec_aug,
            in_tail=in_tail,
            drop_ratio=float(getattr(raw_model, "drop_ratio", 0.0)),
            micro_batch_size=micro_b,
            dev_type=dev_type,
            use_amp=use_amp,
        )
        if use_u8:
            assert feats_u8 is not None and feats_lo_sc is not None
            out_lacc = fn(
                self._p_train_list,
                self._p_frozen_dict,
                self._bufs_dict,
                gbufs,
                pb._loss_accum,
                feats_u8,
                feats_lo_sc,
                aux_stats,
                targets,
                is_first_t,
                scale_t,
            )
        else:
            assert feats is not None
            out_lacc = fn(
                self._p_train_list,
                self._p_frozen_dict,
                self._bufs_dict,
                gbufs,
                pb._loss_accum,
                feats,
                aux_stats,
                targets,
                is_first_t,
                scale_t,
            )
        pb._accum_active = True
        return out_lacc

    def step_optimizer(
        self,
        *,
        loss_scale: float,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        ema: ModelEMA | None = None,
        return_metrics: bool = False,
        error_if_nonfinite: bool = False,
        pre_step_tpu_sync: bool = True,
    ) -> dict[str, Any]:
        """Finalize accumulated step via `CompiledPostBackwardStep.step_from_bufs` (fail-closed NaN/Inf)."""
        pb = self.post_bwd_step
        need_host_check = bool(return_metrics or error_if_nonfinite)
        total_norm, eff_loss_t = pb.step_from_bufs(
            loss_scale=float(loss_scale),
            sync_grads_to_params=need_host_check,
            pre_step_tpu_sync=pre_step_tpu_sync,
        )
        is_xla = eff_loss_t.device.type == "xla"
        metrics: dict[str, Any] = {}
        if need_host_check:
            loss_val = float(eff_loss_t.item())
            gn_val = float(total_norm.item())
            if return_metrics:
                metrics["loss_total"] = loss_val
                metrics["grad_norm"] = gn_val
            if not (math.isfinite(loss_val) and math.isfinite(gn_val)):
                metrics["skipped_nonfinite_step"] = True
                if error_if_nonfinite:
                    raise RuntimeError(
                        f"Non-finite Stage-1 step aborted before optimizer.step(): loss={loss_val}, grad_norm={gn_val}"
                    )
                if not return_metrics:
                    metrics["_loss_tensor"] = eff_loss_t
                return metrics
            if scheduler is not None:
                _step_scheduler_device_safe(scheduler, pb.optimizer, is_xla=is_xla)
            if return_metrics and ema is not None:
                metrics["ema_decay"] = float(pb.current_ema_decay())
            if is_xla:
                xla_sync()
            if not return_metrics:
                metrics["_loss_tensor"] = eff_loss_t
            return metrics

        if scheduler is not None:
            _step_scheduler_device_safe(scheduler, pb.optimizer, is_xla=is_xla)
        if is_xla:
            xla_sync()
        metrics["_loss_tensor"] = eff_loss_t
        return metrics


class Stage2CachedForwardLossModule(nn.Module):
    """Single-graph compilable Stage-2 frozen-trunk CF side-adapter + SigLIP2 MRL loss.

    Batches `[frozen_a, frozen_b]` into one `2*B` pass through `cf_branch` (2x larger GEMM M-dim
    and half the kernel launches), splits `(out_a, out_b)`, and runs `EncoderV2Stage2Loss` with
    `return_metrics=False` for zero graph breaks and zero per-step GPU->CPU syncs.
    """

    def __init__(self, model: EncoderV2Base, criterion: EncoderV2Stage2Loss):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(
        self,
        frozen_a: dict[str, torch.Tensor],
        frozen_b: dict[str, torch.Tensor],
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        svd_target_a: torch.Tensor | None = None,
        svd_target_b: torch.Tensor | None = None,
        need_svd: bool = False,
    ) -> torch.Tensor:
        raw_model = getattr(self.model, "_orig_mod", self.model)
        frozen_ab = {k: torch.cat([frozen_a[k], frozen_b[k]], dim=0) for k in frozen_a.keys()}
        out_ab = raw_model.forward_cf_from_frozen_features(frozen_ab, return_svd=need_svd)
        out_a: dict[str, torch.Tensor] = {}
        out_b: dict[str, torch.Tensor] = {}
        for k, v in out_ab.items():
            va, vb = v.chunk(2, dim=0)
            out_a[k] = va
            out_b[k] = vb
        loss, _ = self.criterion(
            out_a,
            out_b,
            pair_weights=pair_weights,
            artist_a=artist_a,
            artist_b=artist_b,
            idx_a=idx_a,
            idx_b=idx_b,
            y_matrix=y_matrix,
            neg_weight_matrix=neg_weight_matrix,
            extra_ignore_mask=extra_ignore_mask,
            svd_target_a=svd_target_a,
            svd_target_b=svd_target_b,
            return_metrics=False,
        )
        return loss


class Stage2UnfrozenForwardLossModule(nn.Module):
    """Single-graph compilable Stage-2 live-trunk forward + Stage-1 anchor + hard-neg InfoNCE loss.

    Concatenates `[feats_a, feats_b]` (plus flattened `[B, K]` hard-negative slices when present)
    into ONE static-shape `model.forward_features(...)` pass, runs the frozen `.eval()` Stage-1
    anchor reference over `[feats_a, feats_b]` under `torch.no_grad()`, and invokes
    `EncoderV2Stage2Loss(..., return_metrics=False)` with zero Dynamo graph breaks and zero
    per-step `.item()` device syncs.
    """

    def __init__(
        self,
        model: EncoderV2Base,
        criterion: EncoderV2Stage2Loss,
        *,
        anchor_ref: Stage1AcousticAnchorRef | None = None,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.anchor_ref = anchor_ref

    def forward(
        self,
        feats_a: torch.Tensor,
        aux_a: torch.Tensor,
        feats_b: torch.Tensor,
        aux_b: torch.Tensor,
        *,
        feats_hard_neg: torch.Tensor | None = None,
        aux_hard_neg: torch.Tensor | None = None,
        hard_neg_valid: torch.Tensor | None = None,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        svd_target_a: torch.Tensor | None = None,
        svd_target_b: torch.Tensor | None = None,
        need_svd: bool = False,
    ) -> torch.Tensor:
        B = feats_a.shape[0]
        feats_ab = torch.cat([feats_a, feats_b], dim=0)
        aux_ab = torch.cat([aux_a, aux_b], dim=0)

        hard_neg_cf_emb: torch.Tensor | None = None
        if feats_hard_neg is not None and aux_hard_neg is not None:
            K = feats_hard_neg.shape[1]
            feats_hn_flat = feats_hard_neg.reshape(B * K, *feats_hard_neg.shape[2:])
            aux_hn_flat = aux_hard_neg.reshape(B * K, *aux_hard_neg.shape[2:])
            feats_all = torch.cat([feats_ab, feats_hn_flat], dim=0)
            aux_all = torch.cat([aux_ab, aux_hn_flat], dim=0)
            out_all = self.model.forward_features(
                feats_all, aux_all, return_teacher=need_svd, include_cf=True
            )
            out_a = {k: v[:B] for k, v in out_all.items()}
            out_b = {k: v[B : 2 * B] for k, v in out_all.items()}
            hard_neg_cf_emb = out_all["cf_emb"][2 * B :].reshape(B, K, -1)
        else:
            out_ab = self.model.forward_features(
                feats_ab, aux_ab, return_teacher=need_svd, include_cf=True
            )
            out_a = {k: v[:B] for k, v in out_ab.items()}
            out_b = {k: v[B:] for k, v in out_ab.items()}

        anchor_a: dict[str, torch.Tensor] | None = None
        anchor_b: dict[str, torch.Tensor] | None = None
        if self.anchor_ref is not None:
            anchor_ab = self.anchor_ref(feats_ab, aux_ab)
            anchor_a = {k: v[:B] for k, v in anchor_ab.items()}
            anchor_b = {k: v[B:] for k, v in anchor_ab.items()}

        loss, _ = self.criterion(
            out_a,
            out_b,
            pair_weights=pair_weights,
            artist_a=artist_a,
            artist_b=artist_b,
            idx_a=idx_a,
            idx_b=idx_b,
            y_matrix=y_matrix,
            neg_weight_matrix=neg_weight_matrix,
            extra_ignore_mask=extra_ignore_mask,
            svd_target_a=svd_target_a,
            svd_target_b=svd_target_b,
            anchor_a=anchor_a,
            anchor_b=anchor_b,
            hard_neg_cf_emb=hard_neg_cf_emb,
            hard_neg_valid=hard_neg_valid,
            return_metrics=False,
        )
        return loss


def stage1_v2_train_step(
    model: EncoderV2Base,
    criterion: EncoderV2Stage1Loss,
    optimizer: torch.optim.Optimizer,
    *,
    targets: dict[str, torch.Tensor],
    audio: torch.Tensor | None = None,
    feats: torch.Tensor | None = None,
    feats_u8: torch.Tensor | None = None,
    feats_lo_sc: torch.Tensor | None = None,
    aux_stats: torch.Tensor | None = None,
    input_aug: Stage1LoudnessEQAugment | None = None,
    spec_aug: FeatureSpecAugment | None = None,
    compiled_step_module: nn.Module | None = None,
    apply_input_aug: bool = False,
    apply_spec_aug: bool = False,
    in_tail: bool = False,
    trainable_params: list[nn.Parameter] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: ModelEMA | None = None,
    grad_clip: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    return_metrics: bool = True,
    error_if_nonfinite: bool = False,
    zero_grad: bool = True,
    step_optimizer: bool = True,
    loss_scale: float = 1.0,
    prior_loss_tensor: torch.Tensor | None = None,
    post_bwd_step: CompiledPostBackwardStep | None = None,
) -> dict[str, Any]:
    """Run one Stage-1 distillation step from either raw audio OR precomputed `(feats, aux_stats)`.

    When `return_metrics=False`, eliminates every per-step GPU/TPU->CPU `.item()` sync (returning
    `{"_loss_tensor": loss.detach()}` so training loops can accumulate on-device and sync only on
    logging / periodic finiteness checks). When `compiled_step_module` (`Stage1ForwardLossModule`)
    is provided and `return_metrics=False`, runs aug + SpecAugment + model + loss in one fused graph.
    Supports micro-batch gradient accumulation via `zero_grad`, `step_optimizer`, and `loss_scale`.
    """
    model.train()
    dev_t = audio if audio is not None else (feats if feats is not None else feats_u8)
    assert dev_t is not None, "Either audio or (feats/feats_u8, aux_stats) must be supplied"
    dev_type = _amp_dev_type(dev_t)
    is_xla = dev_type == "xla"
    use_amp = amp_dtype is not None and dev_type in ("cuda", "tpu", "xla")

    has_compiled_fwd = (
        compiled_step_module is not None
        and aux_stats is not None
        and (feats is not None or (feats_u8 is not None and feats_lo_sc is not None))
    )
    use_compiled_accum = (
        post_bwd_step is not None
        and has_compiled_fwd
        and (zero_grad or post_bwd_step.accum_active)
    )
    if zero_grad and not use_compiled_accum:
        optimizer.zero_grad(set_to_none=True)

    metrics: dict[str, Any] = {}
    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
        if has_compiled_fwd:
            assert compiled_step_module is not None and aux_stats is not None
            if feats is not None:
                loss = compiled_step_module(
                    feats,
                    aux_stats,
                    targets,
                    apply_input_aug=apply_input_aug,
                    apply_spec_aug=apply_spec_aug,
                    in_tail=in_tail,
                )
            else:
                loss = compiled_step_module(
                    None,
                    aux_stats,
                    targets,
                    feats_u8=feats_u8,
                    feats_lo_sc=feats_lo_sc,
                    apply_input_aug=apply_input_aug,
                    apply_spec_aug=apply_spec_aug,
                    in_tail=in_tail,
                )
        elif aux_stats is not None and (feats is not None or (feats_u8 is not None and feats_lo_sc is not None)):
            if feats is not None:
                f_in = feats
            else:
                assert feats_u8 is not None and feats_lo_sc is not None
                lo_sc = feats_lo_sc.float()
                f_in = feats_u8.float() * lo_sc[..., 1:2] + lo_sc[..., 0:1]
            a_in = aux_stats
            tgt_in = targets
            if input_aug is not None:
                f_in, a_in, tgt_aug, _loud = input_aug(f_in, a_in, tgt_in)
                if tgt_aug is not None:
                    tgt_in = tgt_aug
            if spec_aug is not None:
                f_in = spec_aug(f_in)
            # Call through `model(...)` (NOT `model.forward_features(...)`) so `torch.compile`
            # `OptimizedModule.__call__` actually executes compiled graphs; skip unused CF branch in Stage-1.
            out = model(feats=f_in, aux_stats=a_in, return_teacher=True, include_cf=False)
            loss, metrics = criterion(out, tgt_in, return_metrics=return_metrics)
        else:
            assert audio is not None
            out = model(audio, return_teacher=True, include_cf=False)
            loss, metrics = criterion(out, targets, return_metrics=return_metrics)

    # Compiled full-step / microbatch-accumulation fast path:
    # Replaces eager `zero_grad` + `loss * scale` + `AccumulateGrad` (`aten::add_` x N_params x ga)
    # + eager warmup/log fallback with compiled `autograd.grad` + compiled `grad_accum` + compiled `post_bwd`.
    if use_compiled_accum and post_bwd_step is not None and loss.requires_grad:
        inv_accum_t = post_bwd_step.inv_accum_tensor(
            float(loss_scale), device=loss.device, dtype=loss.dtype
        )
        if not post_bwd_step.has_active_params:
            all_opt_params = [p for g in optimizer.param_groups for p in g["params"]]
            raw_grads = torch.autograd.grad(
                loss, all_opt_params, grad_outputs=inv_accum_t, allow_unused=True
            )
            active_ps: list[nn.Parameter] = []
            active_gs: list[torch.Tensor] = []
            for p, g in zip(all_opt_params, raw_grads, strict=True):
                if g is not None:
                    active_ps.append(p)
                    active_gs.append(g)
            if active_ps and post_bwd_step.init_from_active_params(active_ps):
                # Always pass a `tuple` (matching `torch.autograd.grad` return type) so Dynamo never recompiles
                # between `mb=0` (probe) and `mb=1` (steady-state)!
                grads_tuple: tuple[torch.Tensor, ...] = tuple(active_gs)
            else:
                grads_tuple = ()
        else:
            grads_tuple = torch.autograd.grad(
                loss,
                post_bwd_step.active_params,
                grad_outputs=inv_accum_t,
                allow_unused=False,
            )

        if post_bwd_step.has_active_params and grads_tuple:
            step_loss_t = loss.detach()
            if not step_optimizer:
                post_bwd_step.accumulate_microbatch(grads_tuple, step_loss_t, is_first=zero_grad)
                if is_xla:
                    xla_sync()
                if not return_metrics:
                    metrics["_loss_tensor"] = step_loss_t
                return metrics

            need_host_check = bool(return_metrics or error_if_nonfinite)
            total_norm, eff_loss_t = post_bwd_step.step_from_grads(
                grads_tuple,
                step_loss_t,
                is_first=zero_grad,
                loss_scale=float(loss_scale),
                sync_grads_to_params=need_host_check,
            )
            if need_host_check:
                loss_val = float(eff_loss_t.item())
                gn_val = float(total_norm.item())
                if return_metrics:
                    metrics["loss_total"] = loss_val
                    metrics["grad_norm"] = gn_val
                if not (math.isfinite(loss_val) and math.isfinite(gn_val)):
                    # Compiled graph already gated all params, moments, step_t, and EMA to a bit-exact no-op!
                    metrics["skipped_nonfinite_step"] = True
                    if error_if_nonfinite:
                        raise RuntimeError(
                            f"Non-finite Stage-1 step aborted before optimizer.step(): loss={loss_val}, grad_norm={gn_val}"
                        )
                    if not return_metrics:
                        metrics["_loss_tensor"] = eff_loss_t
                    return metrics
                if scheduler is not None:
                    _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
                if return_metrics and ema is not None:
                    metrics["ema_decay"] = float(post_bwd_step.current_ema_decay())
                if is_xla:
                    xla_sync()
                if not return_metrics:
                    metrics["_loss_tensor"] = eff_loss_t
                return metrics

            if scheduler is not None:
                _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
            if is_xla:
                xla_sync()
            metrics["_loss_tensor"] = eff_loss_t
            return metrics

    if zero_grad and use_compiled_accum:
        optimizer.zero_grad(set_to_none=True)

    bwd_loss = loss * float(loss_scale) if float(loss_scale) != 1.0 else loss
    bwd_loss.backward()

    step_loss_t = loss.detach()
    eff_loss_t = (
        (prior_loss_tensor + step_loss_t) * float(loss_scale)
        if prior_loss_tensor is not None
        else step_loss_t
    )

    if not step_optimizer:
        if is_xla:
            xla_sync()
        if not return_metrics:
            metrics["_loss_tensor"] = step_loss_t
        return metrics

    # Fast compiled post-backward path (1 fused graph for clip_grad_norm_ + AdamW + EMA, 0 host syncs)
    # on steady-state steps; checked log/finiteness steps fall through to eager fail-closed path below.
    if post_bwd_step is not None and not (return_metrics or error_if_nonfinite):
        pb_out = post_bwd_step.step()
        if pb_out is not None:
            if scheduler is not None:
                _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
            if is_xla:
                xla_sync()
            metrics["_loss_tensor"] = eff_loss_t
            return metrics

    if post_bwd_step is not None:
        post_bwd_step.sync_optimizer_state_steps()

    params: list[nn.Parameter] = (
        trainable_params
        if trainable_params is not None
        else (
            [p for p in model.parameters() if p.requires_grad]
            + [p for p in criterion.parameters() if p.requires_grad]
        )
    )
    # P1-1: Exclude frozen-LR param groups (e.g. --warmstart-freeze-trunk-steps) from clip_grad_norm_
    zero_lr_ids = {
        id(p)
        for g in optimizer.param_groups
        if float(g.get("lr", 0.0)) <= 0.0
        for p in g.get("params", ())
    }
    active_params = [p for p in params if id(p) not in zero_lr_ids] if zero_lr_ids else params

    gn_t: torch.Tensor | None = None
    if grad_clip > 0.0 and active_params:
        gn_t = torch.nn.utils.clip_grad_norm_(active_params, grad_clip, foreach=(not is_xla))

    # P0-1: Unconditional fail-closed finiteness guard on eager path (prevents silent NaN weight/EMA poisoning)
    if prior_loss_tensor is not None:
        loss_val = float(eff_loss_t.item())
    else:
        loss_val = float(metrics["loss_total"]) if "loss_total" in metrics else float(step_loss_t.item())
    if return_metrics:
        metrics["loss_total"] = loss_val
    if gn_t is not None:
        gn_val = float(gn_t.item())
        grads_ok = math.isfinite(gn_val)
        if return_metrics:
            metrics["grad_norm"] = gn_val
    else:
        grads_ok = _all_grads_finite(active_params)
        gn_val = 0.0 if grads_ok else float("nan")
        if return_metrics:
            metrics["grad_norm"] = gn_val
    if not (math.isfinite(loss_val) and grads_ok):
        optimizer.zero_grad(set_to_none=True)
        metrics["skipped_nonfinite_step"] = True
        if error_if_nonfinite:
            raise RuntimeError(
                f"Non-finite Stage-1 step aborted before optimizer.step(): loss={loss_val}, grad_norm={gn_val}"
            )
        if not return_metrics:
            metrics["_loss_tensor"] = eff_loss_t
        return metrics

    _step_optimizer_skip_zero_lr_groups(optimizer)
    if scheduler is not None:
        _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
    if ema is not None:
        ema_d = float(ema.update(getattr(model, "_orig_mod", model)))
        if return_metrics:
            metrics["ema_decay"] = ema_d
    if post_bwd_step is not None:
        post_bwd_step.pull_steps_from_optimizer_state()
    if is_xla:
        xla_sync()
    if not return_metrics:
        metrics["_loss_tensor"] = eff_loss_t
    return metrics


def stage2_v2_train_step(
    model: EncoderV2Base,
    criterion: EncoderV2Stage2Loss,
    optimizer: torch.optim.Optimizer,
    *,
    audio_a: torch.Tensor | None = None,
    audio_b: torch.Tensor | None = None,
    feats_a: torch.Tensor | None = None,
    aux_a: torch.Tensor | None = None,
    feats_b: torch.Tensor | None = None,
    aux_b: torch.Tensor | None = None,
    feats_hard_neg: torch.Tensor | None = None,
    aux_hard_neg: torch.Tensor | None = None,
    hard_neg_valid: torch.Tensor | None = None,
    anchor_ref: Stage1AcousticAnchorRef | None = None,
    compiled_step_module: nn.Module | None = None,
    pair_weights: torch.Tensor | None = None,
    artist_a: torch.Tensor | None = None,
    artist_b: torch.Tensor | None = None,
    idx_a: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
    y_matrix: torch.Tensor | None = None,
    neg_weight_matrix: torch.Tensor | None = None,
    extra_ignore_mask: torch.Tensor | None = None,
    svd_target_a: torch.Tensor | None = None,
    svd_target_b: torch.Tensor | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: ModelEMA | CFOnlyModelEMA | None = None,
    grad_clip: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    return_metrics: bool = True,
) -> dict[str, Any]:
    """Run one Stage-2 CF step (frozen trunk by default, or top-N unfrozen trunk + anchor + hard negs)."""
    raw_model = getattr(model, "_orig_mod", model)
    if not raw_model.stage2_mode_active:
        raw_model.enter_stage2_frozen_trunk()
    raw_model.train()  # keeps frozen Stage-1 modules in .eval() and trains cf_branch (+ unfrozen blocks)
    if anchor_ref is not None:
        anchor_ref.eval()
    optimizer.zero_grad(set_to_none=True)
    need_svd = svd_target_a is not None and svd_target_b is not None

    dev_t = audio_a if audio_a is not None else feats_a
    assert dev_t is not None, "Either (audio_a, audio_b) or (feats_a, aux_a, feats_b, aux_b) required"
    dev_type = _amp_dev_type(dev_t)
    is_xla = dev_type == "xla"
    use_amp = amp_dtype is not None and dev_type in ("cuda", "tpu", "xla")

    metrics: dict[str, Any] = {}
    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
        if compiled_step_module is not None and feats_a is not None and aux_a is not None and feats_b is not None and aux_b is not None:
            loss = compiled_step_module(
                feats_a,
                aux_a,
                feats_b,
                aux_b,
                feats_hard_neg=feats_hard_neg,
                aux_hard_neg=aux_hard_neg,
                hard_neg_valid=hard_neg_valid,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                extra_ignore_mask=extra_ignore_mask,
                svd_target_a=svd_target_a,
                svd_target_b=svd_target_b,
                need_svd=need_svd,
            )
            if return_metrics:
                metrics["loss_total"] = float(loss.detach().item())
        else:
            hard_neg_cf_emb: torch.Tensor | None = None
            anchor_a: dict[str, torch.Tensor] | None = None
            anchor_b: dict[str, torch.Tensor] | None = None

            if feats_a is not None and aux_a is not None and feats_b is not None and aux_b is not None:
                # Call through `model(...)` so `torch.compile` `OptimizedModule.__call__` executes compiled graphs.
                if feats_hard_neg is not None and aux_hard_neg is not None:
                    B = feats_a.shape[0]
                    K = feats_hard_neg.shape[1]
                    feats_ab = torch.cat([feats_a, feats_b], dim=0)
                    aux_ab = torch.cat([aux_a, aux_b], dim=0)
                    feats_hn_flat = feats_hard_neg.reshape(B * K, *feats_hard_neg.shape[2:])
                    aux_hn_flat = aux_hard_neg.reshape(B * K, *aux_hard_neg.shape[2:])
                    out_all = model(
                        feats=torch.cat([feats_ab, feats_hn_flat], dim=0),
                        aux_stats=torch.cat([aux_ab, aux_hn_flat], dim=0),
                        return_teacher=need_svd,
                        include_cf=True,
                    )
                    out_a = {k: v[:B] for k, v in out_all.items()}
                    out_b = {k: v[B : 2 * B] for k, v in out_all.items()}
                    hard_neg_cf_emb = out_all["cf_emb"][2 * B :].reshape(B, K, -1)
                    if anchor_ref is not None:
                        anchor_ab = anchor_ref(feats_ab, aux_ab)
                        anchor_a = {k: v[:B] for k, v in anchor_ab.items()}
                        anchor_b = {k: v[B:] for k, v in anchor_ab.items()}
                else:
                    out_a = model(feats=feats_a, aux_stats=aux_a, return_teacher=need_svd, include_cf=True)
                    out_b = model(feats=feats_b, aux_stats=aux_b, return_teacher=need_svd, include_cf=True)
                    if anchor_ref is not None:
                        B = feats_a.shape[0]
                        anchor_ab = anchor_ref(
                            torch.cat([feats_a, feats_b], dim=0),
                            torch.cat([aux_a, aux_b], dim=0),
                        )
                        anchor_a = {k: v[:B] for k, v in anchor_ab.items()}
                        anchor_b = {k: v[B:] for k, v in anchor_ab.items()}
            else:
                assert audio_a is not None and audio_b is not None
                if anchor_ref is not None:
                    with torch.no_grad():
                        fa_r, aa_r = raw_model.frontend(audio_a)
                        fb_r, ab_r = raw_model.frontend(audio_b)
                    B = fa_r.shape[0]
                    anchor_ab = anchor_ref(
                        torch.cat([fa_r, fb_r], dim=0),
                        torch.cat([aa_r, ab_r], dim=0),
                    )
                    anchor_a = {k: v[:B] for k, v in anchor_ab.items()}
                    anchor_b = {k: v[B:] for k, v in anchor_ab.items()}
                out_a = model(audio_a, return_teacher=need_svd, include_cf=True)
                out_b = model(audio_b, return_teacher=need_svd, include_cf=True)

            loss, metrics = criterion(
                out_a,
                out_b,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                extra_ignore_mask=extra_ignore_mask,
                svd_target_a=svd_target_a,
                svd_target_b=svd_target_b,
                anchor_a=anchor_a,
                anchor_b=anchor_b,
                hard_neg_cf_emb=hard_neg_cf_emb,
                hard_neg_valid=hard_neg_valid,
                return_metrics=return_metrics,
            )

    loss.backward()
    params = raw_model.stage2_trainable_parameters() + [
        p for p in criterion.parameters() if p.requires_grad
    ]
    gnorm_t: torch.Tensor | None = None
    if grad_clip > 0.0 and params:
        gnorm_t = torch.nn.utils.clip_grad_norm_(params, grad_clip, foreach=(not is_xla))
        if return_metrics:
            metrics["grad_norm"] = float(gnorm_t.item())
    # P0-1: Unconditional fail-closed finiteness guard before optimizer.step() and ema.update()
    loss_val = float(loss.detach().item())
    grads_ok = bool(torch.isfinite(gnorm_t).item()) if gnorm_t is not None else _all_grads_finite(params)
    if not (math.isfinite(loss_val) and grads_ok):
        optimizer.zero_grad(set_to_none=True)
        metrics["skipped_nonfinite_step"] = True
        if is_xla:
            xla_sync()
        if not return_metrics:
            metrics["_loss_tensor"] = loss.detach()
        return metrics
    pre_cwd = snapshot_cautious_wd_params(optimizer)
    optimizer.step()
    if pre_cwd:
        apply_cautious_weight_decay_from_update(optimizer, pre_cwd)
    if scheduler is not None:
        _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
    if ema is not None:
        d_ema = float(ema.update(raw_model))
        if return_metrics:
            metrics["ema_decay"] = d_ema
    if is_xla:
        xla_sync()
    if not return_metrics:
        metrics["_loss_tensor"] = loss.detach()
    return metrics


def stage2_v2_cached_train_step(
    model: EncoderV2Base,
    criterion: EncoderV2Stage2Loss,
    optimizer: torch.optim.Optimizer,
    *,
    frozen_a: dict[str, torch.Tensor],
    frozen_b: dict[str, torch.Tensor],
    pair_weights: torch.Tensor | None = None,
    artist_a: torch.Tensor | None = None,
    artist_b: torch.Tensor | None = None,
    idx_a: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
    y_matrix: torch.Tensor | None = None,
    neg_weight_matrix: torch.Tensor | None = None,
    extra_ignore_mask: torch.Tensor | None = None,
    svd_target_a: torch.Tensor | None = None,
    svd_target_b: torch.Tensor | None = None,
    compiled_step_module: nn.Module | None = None,
    trainable_params: list[nn.Parameter] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: ModelEMA | CFOnlyModelEMA | None = None,
    grad_clip: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    return_metrics: bool = True,
    error_if_nonfinite: bool = False,
    zero_grad: bool = True,
    step_optimizer: bool = True,
    loss_scale: float = 1.0,
    prior_loss_tensor: torch.Tensor | None = None,
    post_bwd_step: CompiledPostBackwardStep | None = None,
) -> dict[str, Any]:
    """Run one frozen-trunk Stage-2 CF step strictly through `cf_branch` (ZERO trunk forward!).

    When `return_metrics=False`, eliminates all per-step GPU/TPU->CPU `.item()` syncs and (when
    `compiled_step_module` is provided) executes batched `[frozen_a, frozen_b]` CF side-adapter
    + SigLIP2 MRL loss in one compiled graph.
    """
    raw_model = getattr(model, "_orig_mod", model)
    if not raw_model.stage2_frozen_trunk:
        raw_model.enter_stage2_frozen_trunk()
    raw_model.train()  # keeps Stage-1 modules in .eval() and trains ONLY cf_branch
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)
    need_svd = svd_target_a is not None and svd_target_b is not None

    dev_t = frozen_a["mulan_emb"]
    dev_type = _amp_dev_type(dev_t)
    is_xla = dev_type == "xla"
    use_amp = amp_dtype is not None and dev_type in ("cuda", "tpu", "xla")

    metrics: dict[str, Any] = {}
    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
        if compiled_step_module is not None and not return_metrics:
            loss = compiled_step_module(
                frozen_a,
                frozen_b,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                extra_ignore_mask=extra_ignore_mask,
                svd_target_a=svd_target_a,
                svd_target_b=svd_target_b,
                need_svd=need_svd,
            )
        else:
            frozen_ab = {k: torch.cat([frozen_a[k], frozen_b[k]], dim=0) for k in frozen_a.keys()}
            out_ab = raw_model.forward_cf_from_frozen_features(frozen_ab, return_svd=need_svd)
            out_a: dict[str, torch.Tensor] = {}
            out_b: dict[str, torch.Tensor] = {}
            for k, v in out_ab.items():
                va, vb = v.chunk(2, dim=0)
                out_a[k] = va
                out_b[k] = vb
            loss, metrics = criterion(
                out_a,
                out_b,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                extra_ignore_mask=extra_ignore_mask,
                svd_target_a=svd_target_a,
                svd_target_b=svd_target_b,
                return_metrics=return_metrics,
            )

    bwd_loss = loss * float(loss_scale) if float(loss_scale) != 1.0 else loss
    bwd_loss.backward()

    step_loss_t = loss.detach()
    eff_loss_t = (
        (prior_loss_tensor + step_loss_t) * float(loss_scale)
        if prior_loss_tensor is not None
        else step_loss_t
    )

    if not step_optimizer:
        if is_xla:
            xla_sync()
        if not return_metrics:
            metrics["_loss_tensor"] = step_loss_t
        return metrics

    # Fast compiled post-backward path (1 fused graph for clip_grad_norm_ + AdamW + EMA, 0 host syncs)
    # on steady-state steps; checked log/finiteness steps fall through to eager fail-closed path below.
    if post_bwd_step is not None and not (return_metrics or error_if_nonfinite):
        pb_out = post_bwd_step.step()
        if pb_out is not None:
            if scheduler is not None:
                _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
            if is_xla:
                xla_sync()
            metrics["_loss_tensor"] = eff_loss_t
            return metrics

    if post_bwd_step is not None:
        post_bwd_step.sync_optimizer_state_steps()

    params: list[nn.Parameter] = (
        trainable_params
        if trainable_params is not None
        else (
            raw_model.stage2_trainable_parameters()
            + [p for p in criterion.parameters() if p.requires_grad]
        )
    )

    gn_t: torch.Tensor | None = None
    if grad_clip > 0.0 and params:
        gn_t = torch.nn.utils.clip_grad_norm_(params, grad_clip, foreach=(not is_xla))

    # P0-1: Unconditional fail-closed finiteness guard on eager cached Stage-2 path
    if prior_loss_tensor is not None:
        loss_val = float(eff_loss_t.item())
        if return_metrics:
            metrics["loss_total"] = loss_val
    else:
        loss_val = float(metrics["loss_total"]) if "loss_total" in metrics else float(step_loss_t.item())
    if gn_t is not None:
        gn_val = float(gn_t.item())
        grads_ok = math.isfinite(gn_val)
        if return_metrics:
            metrics["grad_norm"] = gn_val
    else:
        grads_ok = _all_grads_finite(params)
        gn_val = 0.0 if grads_ok else float("nan")
        if return_metrics:
            metrics["grad_norm"] = gn_val
    if not (math.isfinite(loss_val) and grads_ok):
        optimizer.zero_grad(set_to_none=True)
        metrics["skipped_nonfinite_step"] = True
        if error_if_nonfinite:
            raise RuntimeError(
                f"Non-finite Stage-2 step aborted before optimizer.step(): loss={loss_val}, grad_norm={gn_val}"
            )
        if not return_metrics:
            metrics["_loss_tensor"] = eff_loss_t
        return metrics

    pre_cwd = snapshot_cautious_wd_params(optimizer)
    optimizer.step()
    if pre_cwd:
        apply_cautious_weight_decay_from_update(optimizer, pre_cwd)
    if scheduler is not None:
        _step_scheduler_device_safe(scheduler, optimizer, is_xla=is_xla)
    if ema is not None:
        ema_d = float(ema.update(raw_model))
        if return_metrics:
            metrics["ema_decay"] = ema_d
    # P1-3: Sync compiled post-backward step counters AFTER ema.update() so pb_ema_step_t matches ema.num_updates
    if post_bwd_step is not None:
        post_bwd_step.pull_steps_from_optimizer_state()
    if is_xla:
        xla_sync()
    if not return_metrics:
        metrics["_loss_tensor"] = eff_loss_t
    return metrics


def _capture_rng_state(*, include_xla: bool = False) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if tpu_available():
        # `torch_tpu` marks `torch.tpu.get_rng_state()` as framework-internal and directs callers
        # to `torch.accelerator.random.get_rng_state()` (while `torch.tpu.set_rng_state()` is public).
        accel_rand = getattr(getattr(torch, "accelerator", None), "random", None)
        if accel_rand is not None and hasattr(accel_rand, "get_rng_state"):
            try:
                state["torch_tpu"] = accel_rand.get_rng_state().detach().cpu()
            except Exception:  # noqa: BLE001
                pass
        if "torch_tpu" not in state:
            tpu_mod = getattr(torch, "tpu", None)
            if tpu_mod is not None and hasattr(tpu_mod, "get_rng_state"):
                try:
                    state["torch_tpu"] = tpu_mod.get_rng_state().detach().cpu()
                except Exception:  # noqa: BLE001
                    pass
    if include_xla:
        _tx, xm = _import_torch_xla()
        if xm is not None and hasattr(xm, "get_rng_state"):
            try:
                state["torch_xla"] = int(xm.get_rng_state())
            except Exception:  # noqa: BLE001
                pass
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        t = state["torch_cpu"]
        if isinstance(t, torch.Tensor):
            torch.set_rng_state(t.cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["torch_cuda"]])
    if "torch_tpu" in state and tpu_available():
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "set_rng_state"):
            try:
                t_s = state["torch_tpu"]
                if isinstance(t_s, torch.Tensor):
                    tpu_mod.set_rng_state(t_s.cpu().to(torch.uint8))
            except Exception:  # noqa: BLE001
                pass
    if "torch_xla" in state:
        _tx, xm = _import_torch_xla()
        if xm is not None and hasattr(xm, "set_rng_state"):
            try:
                xm.set_rng_state(int(state["torch_xla"]))
            except Exception:  # noqa: BLE001
                pass


def save_v2_checkpoint(
    path: str | Path,
    *,
    model: EncoderV2Base,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    criterion: nn.Module | None = None,
    ema: ModelEMA | CFOnlyModelEMA | None = None,
    step: int = 0,
    stage: str = "stage1",
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a full resumable `encoder_v2` checkpoint (weights, opt, sched, EMA, RNG).

    Fail-closed: verifies all floating-point model and EMA tensors are finite before writing.
    Moves XLA optimizer/criterion tensors cleanly to CPU so checkpoints are device-agnostic.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Unwrap torch.compile `_orig_mod` transparently if compiled
    raw_model = getattr(model, "_orig_mod", model)
    is_xla_model = any(param.device.type == "xla" for param in raw_model.parameters())
    is_tpu_model = any(param.device.type == "tpu" for param in raw_model.parameters())
    if is_xla_model:
        xla_sync(wait=True)
    elif is_tpu_model:
        tpu_sync(wait=True)
    model_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    for k, v in model_state.items():
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise RuntimeError(f"Refusing to save checkpoint {p.name}: non-finite values in model_state[{k!r}]")
    ema_state = ema.state_dict() if ema is not None else None
    if isinstance(ema_state, dict):
        ema_sh = ema_state.get("shadow", {})
        if isinstance(ema_sh, dict):
            for k, v in ema_sh.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                    raise RuntimeError(f"Refusing to save checkpoint {p.name}: non-finite values in ema_state[{k!r}]")
    opt_state = _to_cpu_recursive(optimizer.state_dict()) if optimizer is not None else None
    if isinstance(opt_state, dict):
        for g in opt_state.get("param_groups", []):
            if isinstance(g, dict):
                lr_obj = g.get("lr")
                if isinstance(lr_obj, torch.Tensor):
                    g["lr"] = float(lr_obj.detach().cpu().item())
                elif lr_obj is not None:
                    g["lr"] = float(lr_obj)
                g.pop("_xla_lr_float", None)
    sched_state = _to_cpu_recursive(scheduler.state_dict()) if scheduler is not None else None
    crit_state = _to_cpu_recursive(criterion.state_dict()) if criterion is not None else None
    payload: dict[str, Any] = {
        "schema_version": "encoder_v2_ckpt_v1",
        "arch_version": str(getattr(raw_model.cfg, "arch_version", "unknown")),
        "step": int(step),
        "stage": str(stage),
        "stage2_frozen_trunk": bool(raw_model.stage2_frozen_trunk),
        "stage2_unfrozen_blocks": int(getattr(raw_model, "stage2_unfrozen_blocks", 0)),
        "drop_ratio": float(raw_model.drop_ratio),
        "cfg": raw_model.cfg.to_dict(),
        "model_state": model_state,
        "optimizer_state": opt_state,
        "scheduler_state": sched_state,
        "criterion_state": crit_state,
        "ema_state": ema_state,
        "rng_state": _capture_rng_state(include_xla=is_xla_model),
        "extra": dict(extra or {}),
    }
    tmp = p.with_name(f".tmp_{os.getpid()}_{p.name}")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return p


def _try_remap_stage1_cf_opt_state(
    opt_state: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    criterion: nn.Module | None,
    ckpt_stage: str,
) -> dict[str, Any] | None:
    """Remap a Stage-1 optimizer state_dict across `exclude_cf_in_stage1=False <-> True` cleanly.

    Allows resuming legacy `cba81ea`-style Stage-1 checkpoints (whose AdamW param groups included
    unused `cf_branch.*` parameters) under default `exclude_cf_in_stage1=True` without crashing
    and while preserving 100% of active Stage-1 `exp_avg`/`exp_avg_sq`/`step` tensors. Also supports
    the reverse (`exclude_cf_in_stage1=True` ckpt -> `--no-exclude-cf-in-stage1`). Fails closed
    (returns `None`) on any group-count, param-count, or tensor-shape mismatch.
    """
    if ckpt_stage != "stage1" or not isinstance(opt_state, dict):
        return None
    saved_groups = opt_state.get("param_groups")
    saved_state = opt_state.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_state, dict):
        return None

    full_groups = build_adamw_param_groups(model, criterion, lr=1.0, weight_decay=0.05, cautious=False)
    cur_groups = optimizer.param_groups
    if len(saved_groups) != len(full_groups) or len(cur_groups) != len(full_groups):
        return None

    cf_ids = {id(p) for n, p in model.named_parameters() if n.startswith("cf_branch.")}
    if not cf_ids:
        return None

    non_cf_pos_per_group: list[list[int]] = [
        [j for j, p in enumerate(fg["params"]) if id(p) not in cf_ids]
        for fg in full_groups
    ]

    # Case A: legacy full ckpt (with cf_branch) -> active-only optimizer (exclude_cf_in_stage1=True)
    is_legacy_to_excl = all(
        len(sg.get("params", ())) == len(fg["params"])
        and len(cg["params"]) == len(ncf_pos)
        for sg, fg, cg, ncf_pos in zip(saved_groups, full_groups, cur_groups, non_cf_pos_per_group, strict=True)
    )
    # Case B: active-only ckpt -> full optimizer (--no-exclude-cf-in-stage1)
    is_excl_to_legacy = all(
        len(sg.get("params", ())) == len(ncf_pos)
        and len(cg["params"]) == len(fg["params"])
        for sg, fg, cg, ncf_pos in zip(saved_groups, full_groups, cur_groups, non_cf_pos_per_group, strict=True)
    )
    if not (is_legacy_to_excl or is_excl_to_legacy):
        return None

    def _state_entry_shape_ok(st_entry: Any, target_p: torch.Tensor) -> bool:
        if not isinstance(st_entry, dict):
            return True
        for k in ("exp_avg", "exp_avg_sq"):
            v = st_entry.get(k)
            if isinstance(v, torch.Tensor) and tuple(v.shape) != tuple(target_p.shape):
                return False
        return True

    new_groups: list[dict[str, Any]] = []
    new_state: dict[int, Any] = {}
    next_id = 0

    if is_legacy_to_excl:
        for sg, cg, ncf_pos in zip(saved_groups, cur_groups, non_cf_pos_per_group, strict=True):
            old_pids = list(sg["params"])
            new_pids: list[int] = []
            for local_new_idx, old_pos in enumerate(ncf_pos):
                old_pid = old_pids[old_pos]
                target_p = cg["params"][local_new_idx]
                st_entry = saved_state.get(old_pid)
                if not _state_entry_shape_ok(st_entry, target_p):
                    return None
                if st_entry is not None:
                    new_state[next_id] = st_entry
                new_pids.append(next_id)
                next_id += 1
            new_g = {k: v for k, v in sg.items() if k != "params"}
            new_g["params"] = new_pids
            new_groups.append(new_g)
    else:
        for sg, cg, ncf_pos in zip(saved_groups, cur_groups, non_cf_pos_per_group, strict=True):
            old_pids = list(sg["params"])
            pos_to_old_pid = {full_pos: old_pids[i] for i, full_pos in enumerate(ncf_pos)}
            new_pids = []
            for full_pos, target_p in enumerate(cg["params"]):
                old_pid = pos_to_old_pid.get(full_pos)
                if old_pid is not None:
                    st_entry = saved_state.get(old_pid)
                    if not _state_entry_shape_ok(st_entry, target_p):
                        return None
                    if st_entry is not None:
                        new_state[next_id] = st_entry
                new_pids.append(next_id)
                next_id += 1
            new_g = {k: v for k, v in sg.items() if k != "params"}
            new_g["params"] = new_pids
            new_groups.append(new_g)

    return {"state": new_state, "param_groups": new_groups}


def load_v2_checkpoint(
    path: str | Path,
    *,
    model: EncoderV2Base | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    criterion: nn.Module | None = None,
    ema: ModelEMA | CFOnlyModelEMA | None = None,
    use_ema: bool = False,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
    with_teacher_heads: bool | None = None,
    allow_cf_branch_reinit: bool = False,
) -> dict[str, Any]:
    """Load an `encoder_v2` checkpoint and restore exact model/opt/sched/EMA/RNG states.

    When `model is None`, auto-reconstructs `EncoderV2Base` from `ckpt["cfg"]` (including
    `v2.1`, `v2.2`, and `v2.3-w4-wide` presets with `stem_type="mxu_patch"`) and returns it
    under `"model"` in the returned metadata dictionary.

    When `use_ema=True` and `ema_state` is present in the checkpoint, overlays the EMA shadow
    weights onto `model` after loading `model_state` (preserving all non-parameter buffers).
    """
    load_loc: str | torch.device = (
        "cpu"
        if (getattr(map_location, "type", None) in ("xla", "tpu"))
        or (isinstance(map_location, str) and map_location.strip().lower().startswith(("xla", "tpu")))
        else map_location
    )
    ckpt = torch.load(Path(path), map_location=load_loc, weights_only=False)
    state = ckpt["model_state"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    drop_prefixes = (
        "teacher_proj.",
        "mert_ep_alf_proj.",
        "mert_teacher_groups_proj.",
        "clap2_mid_proj.",
        "cf_branch.svd_head.",
    )
    cf_mismatch = False
    if model is None:
        raw_cfg = ckpt.get("cfg")
        if not isinstance(raw_cfg, dict) or not raw_cfg:
            raise ValueError(
                f"Cannot auto-reconstruct EncoderV2Base from {path}: checkpoint is missing a valid 'cfg' dict"
            )
        cfg_dict = dict(raw_cfg)
        if with_teacher_heads is not None:
            cfg_dict["with_teacher_heads"] = bool(with_teacher_heads)
        from eigenrhythm.encoder_v2.model import EncoderV2BaseConfig

        reconstructed_cfg = EncoderV2BaseConfig.from_dict(cfg_dict)
        raw_model = EncoderV2Base(reconstructed_cfg)
        if not reconstructed_cfg.with_teacher_heads:
            state = {k: v for k, v in state.items() if not k.startswith(drop_prefixes)}
        else:
            # Audit2+Audit3 P0-2: Backwards-compatible load of legacy ckpts that had bias=True on teacher projs
            target_sd_rec = raw_model.state_dict()
            state = {
                k: v
                for k, v in state.items()
                if not (
                    k not in target_sd_rec
                    and (
                        k in ("mert_ep_alf_proj.1.bias", "clap2_mid_proj.1.bias")
                        or (k.startswith("teacher_proj.stream_projs.") and k.endswith(".1.bias"))
                    )
                )
            }
        raw_model.load_state_dict(state, strict=True)
        if isinstance(map_location, torch.device) or (
            isinstance(map_location, str) and map_location.strip().lower() != "cpu"
        ):
            raw_model = raw_model.to(map_location)
    else:
        raw_model = getattr(model, "_orig_mod", model)
        model_has_teachers = bool(getattr(getattr(raw_model, "cfg", None), "with_teacher_heads", True))
        if with_teacher_heads is True and not model_has_teachers:
            raise ValueError(
                f"Cannot load teacher heads (with_teacher_heads=True) into serving-only model from {path}"
            )
        if (not model_has_teachers) or (with_teacher_heads is False):
            state = {k: v for k, v in state.items() if not k.startswith(drop_prefixes)}
        else:
            # Audit2+Audit3 P0-2: Backwards-compatible load of legacy ckpts that had bias=True on teacher projs
            target_sd_ex = raw_model.state_dict()
            state = {
                k: v
                for k, v in state.items()
                if not (
                    k not in target_sd_ex
                    and (
                        k in ("mert_ep_alf_proj.1.bias", "clap2_mid_proj.1.bias")
                        or (k.startswith("teacher_proj.stream_projs.") and k.endswith(".1.bias"))
                    )
                )
            }
        if allow_cf_branch_reinit:
            # Check if any `cf_branch.*` key/shape differs from target model; if so, reinit ONLY `cf_branch.*`
            # while enforcing strict 100% match on every Stage-1 acoustic trunk/head key!
            target_sd = raw_model.state_dict()
            cf_mismatch = any(
                (k not in target_sd) or (tuple(v.shape) != tuple(target_sd[k].shape))
                for k, v in state.items()
                if k.startswith("cf_branch.")
            ) or any(
                k not in state for k in target_sd.keys() if k.startswith("cf_branch.")
            )
            if cf_mismatch:
                non_cf_state = {k: v for k, v in state.items() if not k.startswith("cf_branch.")}
                incompat = raw_model.load_state_dict(non_cf_state, strict=False)
                bad_missing = [k for k in incompat.missing_keys if not k.startswith("cf_branch.")]
                bad_unexpected = [k for k in incompat.unexpected_keys if not k.startswith("cf_branch.")]
                if bad_missing or bad_unexpected:
                    raise RuntimeError(
                        f"Strict Stage-1 weight match failed during allow_cf_branch_reinit load from {path}: "
                        f"missing={bad_missing}, unexpected={bad_unexpected}"
                    )
            else:
                raw_model.load_state_dict(state, strict=True)
        else:
            raw_model.load_state_dict(state, strict=True)
    ema_load_info = {"loaded": False, "n_params_loaded": 0, "max_diff_vs_model_state": 0.0}
    if use_ema:
        ema_state_eff = ckpt.get("ema_state")
        if allow_cf_branch_reinit and isinstance(ema_state_eff, dict):
            # When cf_branch is reinitialized (cf_mismatch), drop ALL `cf_branch.*` entries from the EMA
            # shadow overlay (including shape-matching layers like tap_projs/side_blocks/fusion_*) so the
            # entire upgraded cf_branch stays cleanly freshly initialized while all acoustic/trunk weights
            # receive exact EMA shadow weights.
            raw_sh = ema_state_eff.get("shadow")
            sh_dict = raw_sh if isinstance(raw_sh, dict) else ema_state_eff
            target_sd = raw_model.state_dict()
            ema_cf_mismatch = cf_mismatch or any(
                isinstance(v, torch.Tensor)
                and (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k).startswith("cf_branch.")
                and (
                    (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k) not in target_sd
                    or tuple(v.shape)
                    != tuple(
                        target_sd[k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k].shape
                    )
                )
                for k, v in sh_dict.items()
            )
            if ema_cf_mismatch:
                filtered_sh = {
                    k: v
                    for k, v in sh_dict.items()
                    if not (
                        isinstance(v, torch.Tensor)
                        and (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k).startswith(
                            "cf_branch."
                        )
                    )
                }
                if isinstance(raw_sh, dict):
                    ema_state_eff = {**ema_state_eff, "shadow": filtered_sh}
                else:
                    ema_state_eff = filtered_sh
        ema_load_info = apply_ema_state_to_model(raw_model, ema_state_eff)
    if ckpt.get("stage2_frozen_trunk", False):
        raw_model.enter_stage2_frozen_trunk()
    elif int(ckpt.get("stage2_unfrozen_blocks", 0)) > 0:
        raw_model.enter_stage2_unfrozen_trunk(int(ckpt["stage2_unfrozen_blocks"]))
    else:
        raw_model.exit_stage2_frozen_trunk()
        if "drop_ratio" in ckpt:
            raw_model.set_drop_ratio(float(ckpt["drop_ratio"]))
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        backend_flag_keys = ("fused", "foreach", "capturable")
        saved_backend_flags = [
            {k: g[k] for k in backend_flag_keys if k in g}
            for g in optimizer.param_groups
        ]
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        except ValueError as opt_exc:
            remapped = _try_remap_stage1_cf_opt_state(
                ckpt["optimizer_state"],
                optimizer=optimizer,
                model=raw_model,
                criterion=criterion,
                ckpt_stage=str(ckpt.get("stage", "")),
            )
            if remapped is None:
                raise opt_exc
            optimizer.load_state_dict(remapped)
        model_dev = next((p.device for p in raw_model.parameters()), torch.device("cpu"))
        param_to_flags: dict[torch.Tensor, tuple[bool, bool]] = {}
        for g, flags in zip(optimizer.param_groups, saved_backend_flags, strict=False):
            for fk, fv in flags.items():
                g[fk] = fv
            lr_obj = g.get("lr")
            lr_val = (
                float(lr_obj.detach().cpu().item())
                if isinstance(lr_obj, torch.Tensor)
                else float(lr_obj)
            )
            if model_dev.type == "xla":
                g["_xla_lr_float"] = lr_val
                g["lr"] = torch.tensor(lr_val, dtype=torch.float32).to(device=model_dev)
            else:
                g["lr"] = lr_val
                g.pop("_xla_lr_float", None)
            p_flags = (bool(g.get("fused", False)), bool(g.get("capturable", False)))
            for p in g.get("params", ()):
                if isinstance(p, torch.Tensor):
                    param_to_flags[p] = p_flags
        for p, st in optimizer.state.items():
            if isinstance(st, dict):
                p_dev = p.device if isinstance(p, torch.Tensor) else model_dev
                is_fused, is_capturable = param_to_flags.get(p, (False, False))
                step_dev = p_dev if (is_fused or is_capturable) else torch.device("cpu")
                for sk, sv in list(st.items()):
                    if not isinstance(sv, torch.Tensor):
                        continue
                    target_dev = step_dev if sk == "step" else p_dev
                    if sv.device != target_dev:
                        st[sk] = sv.to(device=target_dev)
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if criterion is not None and ckpt.get("criterion_state") is not None:
        criterion.load_state_dict(ckpt["criterion_state"])
    if ema is not None and ckpt.get("ema_state") is not None:
        ema.load_state_dict(ckpt["ema_state"])
        if hasattr(ema, "to"):
            ema.to(next((p.device for p in raw_model.parameters()), torch.device("cpu")))
    if restore_rng:
        _restore_rng_state(ckpt.get("rng_state"))
    if any(p.device.type == "xla" for p in raw_model.parameters()):
        xla_sync(wait=True)
    elif any(p.device.type == "tpu" for p in raw_model.parameters()):
        tpu_sync(wait=True)
    return {
        "model": raw_model,
        "arch_version": str(ckpt.get("arch_version") or getattr(raw_model.cfg, "arch_version", "unknown")),
        "step": int(ckpt.get("step", 0)),
        "stage": str(ckpt.get("stage", "stage1")),
        "drop_ratio": float(getattr(raw_model, "drop_ratio", 0.0)),
        "cfg": ckpt.get("cfg", {}),
        "extra": ckpt.get("extra", {}),
        "loaded_from_ema": bool(ema_load_info["loaded"]),
        "ema_load_info": ema_load_info,
    }


def init_stage1_from_checkpoint(
    model: EncoderV2Base,
    ckpt_path: str | Path,
    *,
    use_ema: bool = True,
    allowed_new_prefixes: tuple[str, ...] = STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES,
    allow_cf_branch_mismatch: bool = False,
) -> dict[str, Any]:
    """Strict-whitelist Stage-1 warm-start / polish weight loader (`#626`).

    Loads weights from an existing `v2.3`/`v2.3.1` Stage-1 checkpoint onto CPU (preferring EMA shadow
    weights when `use_ema=True`), allowing `strict=False` ONLY for explicitly whitelisted newly-added
    modules (default: `pool_clap2_l.*`, `clap2_l_head.*`, `head_norms.clap2_l.*`, `layer_weights.clap2_l.*`,
    plus opt-in adapter prefixes passed via `allowed_new_prefixes`).

    FAILS CLOSED with `ValueError` on ANY:
      - non-dict / empty checkpoint payload
      - unexpected key not present in `model.state_dict()`
      - shape mismatch on any loaded key
      - missing key outside `allowed_new_prefixes`
      - non-finite (NaN/Inf) floating-point tensor
    """
    raw_model = getattr(model, "_orig_mod", model)
    ckpt_p = Path(ckpt_path)
    blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f"Stage-1 warm-start checkpoint {ckpt_p} must be a dict payload, got {type(blob).__name__}")

    def _clean(obj: Any) -> dict[str, torch.Tensor]:
        if not isinstance(obj, dict):
            return {}
        return {
            (k.removeprefix("_orig_mod.") if k.startswith("_orig_mod.") else k): v
            for k, v in obj.items()
            if isinstance(v, torch.Tensor)
        }

    model_state = _clean(blob.get("model_state"))
    ema_shadow: dict[str, torch.Tensor] = {}
    if use_ema:
        raw_ema = blob.get("ema_state")
        if isinstance(raw_ema, dict):
            ema_shadow = _clean(raw_ema.get("shadow", raw_ema))

    merged: dict[str, torch.Tensor] = {}
    merged.update(model_state)
    if use_ema and ema_shadow:
        merged.update(ema_shadow)
    if not merged:
        raise ValueError(
            f"Stage-1 warm-start checkpoint {ckpt_p} has no tensor weights in model_state"
            + (" or ema_state" if use_ema else "")
        )

    target_sd = raw_model.state_dict()
    eff_allowed = tuple(str(p) for p in allowed_new_prefixes if str(p))
    if allow_cf_branch_mismatch:
        eff_allowed = eff_allowed + ("cf_branch.",)

    filtered: dict[str, torch.Tensor] = {}
    unexpected_keys: list[str] = []
    shape_mismatches: list[str] = []
    reinitialized_cf_keys: list[str] = []

    for k, v in merged.items():
        if k not in target_sd:
            if allow_cf_branch_mismatch and k.startswith("cf_branch."):
                reinitialized_cf_keys.append(k)
                continue
            unexpected_keys.append(k)
            continue
        dst = target_sd[k]
        if tuple(v.shape) != tuple(dst.shape):
            if allow_cf_branch_mismatch and k.startswith("cf_branch."):
                reinitialized_cf_keys.append(k)
                continue
            shape_mismatches.append(f"{k}: ckpt={tuple(v.shape)} vs model={tuple(dst.shape)}")
            continue
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Stage-1 warm-start checkpoint {ckpt_p} contains non-finite tensor for key {k!r}")
        filtered[k] = v

    if unexpected_keys:
        raise ValueError(
            f"Stage-1 warm-start fail-closed: {len(unexpected_keys)} unexpected key(s) in {ckpt_p}: "
            f"{unexpected_keys[:8]}"
        )
    if shape_mismatches:
        raise ValueError(
            f"Stage-1 warm-start fail-closed: {len(shape_mismatches)} shape mismatch(es) in {ckpt_p}: "
            f"{shape_mismatches[:8]}"
        )

    missing_keys = [k for k in target_sd.keys() if k not in filtered]
    disallowed_missing = [k for k in missing_keys if not (eff_allowed and k.startswith(eff_allowed))]
    if disallowed_missing:
        raise ValueError(
            f"Stage-1 warm-start fail-closed: {len(disallowed_missing)} non-whitelisted missing key(s) "
            f"relative to {ckpt_p}: {disallowed_missing[:8]} (allowed prefixes={eff_allowed})"
        )

    raw_model.load_state_dict(filtered, strict=False)
    if not raw_model.cfg.use_trajectory_delta:
        raw_model.disable_trajectory_delta()

    new_module_keys = [k for k in missing_keys if not k.startswith("cf_branch.")]
    return {
        "ckpt_path": str(ckpt_p),
        "n_loaded": int(len(filtered)),
        "n_expected": int(len(target_sd)),
        "used_ema": bool(use_ema and bool(ema_shadow)),
        "n_ema_shadow_keys": int(len(ema_shadow)),
        "n_model_state_keys": int(len(model_state)),
        "new_module_keys": new_module_keys,
        "reinitialized_cf_keys": sorted(set(reinitialized_cf_keys + [k for k in missing_keys if k.startswith("cf_branch.")])),
        "source_step": int(blob.get("step", 0)),
        "source_arch_version": str(blob.get("arch_version") or "unknown"),
    }


__all__ = [
    "ALL4_WHITENED_TEACHER_KEYS",
    "STAGE1_WARMSTART_ALLOWED_NEW_PREFIXES",
    "CFOnlyModelEMA",
    "CommercialMasteringAugConfig",
    "CommercialMasteringAugmentor",
    "CompiledPostBackwardStep",
    "CompiledSingleGraphStage1Step",
    "CompiledTeacherWhitener",
    "EncoderV2Stage1Loss",
    "EncoderV2Stage2Loss",
    "FeatureSpecAugment",
    "ModelEMA",
    "SpecAugmentConfig",
    "Stage1AcousticAnchorRef",
    "Stage1ForwardLossModule",
    "Stage1LoudnessEQAugConfig",
    "Stage1LoudnessEQAugment",
    "Stage2CachedForwardLossModule",
    "Stage2UnfrozenForwardLossModule",
    "TeacherZCAWhitener",
    "UnwrappedModelEMA",
    "apply_ema_state_to_model",
    "build_cosine_scheduler",
    "build_stage1_anchor_reference",
    "build_stage1_warmstart_cosine_scheduler",
    "build_stage1_warmstart_param_groups",
    "build_stage2_llrd_param_groups",
    "build_v2_adamw",
    "build_wsd_lr_lambda",
    "build_wsd_scheduler",
    "compute_active_drop_ratio",
    "compute_v2_acoustic_anchor_loss",
    "in_raw_audio_parity_tail",
    "init_stage1_from_checkpoint",
    "load_v2_checkpoint",
    "sanitize_scalar_target",
    "sanitize_teacher_target",
    "save_v2_checkpoint",
    "stage1_v2_train_step",
    "stage2_v2_cached_train_step",
    "stage2_v2_train_step",
]
