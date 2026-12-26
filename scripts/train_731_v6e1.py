#!/usr/bin/env python3
"""`#731` Static-Shape `V6E1` TPU / `G4`/`A100` Training Entrypoint for `EncoderV3-Chunk/AggNet` + `AudioHSTU-ColBERT`.

Primary path (zero mandatory offline teachers, lean max-MFU default):
  1. Warm-start `EncoderV3-Chunk/AggNet` Level-1 trunk & heads cleanly from `#622b`
     (`encoder_cotrain_best.pt`) with near-zero residual gates on `M_a=8` aspect adapters and
     Level-2 `SongStructureAggNet`, plus WSP `pool_cf T=3.0` and Audit #6 stability defaults ON.
  2. End-to-end 3-pass static-shape `GradCache` co-training (`k_causal=24` shared candidate pool +
     `MoCoAspectQueue` ring buffer) of `EncoderV3` + `AudioHSTU-ColBERT` directly on raw multi-window
     audio (`W=4..6` full-length or `W=2` 30s previews, padded to static `S_max=6`) and the
     `564,333`-user / `154.3M`-event mega-taste graph (`outputs/wave0_multi_source_mega`).
  3. Default preview-to-full parity via **random variable-`W` crop dropout** (`preview_crop_prob=0.50`,
     zero extra EMA forward pass, full `V6E1` HBM & MFU). Opt-in DINO-A EMA self-distillation is
     gated behind `--enable-self-distill` (OFF by default).
  4. First-class optional static-shape **encoder-only ASR vocal distillation** (`Whisper-large-v3` /
     `Qwen3-ASR-1.7B`) via `vocal_teacher_emb` + `vocal_teacher_mask` (`0` when absent -> static XLA!).
  5. Built-in Audit #3 `P0-1` whitening (`eps_ratio=0.02`, single source of truth via
     `eigenrhythm.bench.v2_inductive_eval.fit_whiten_allow_only`), foldable `W_item_a` export helper,
     foreground kernel-keepalive heartbeat (`<= 60s`), and periodic native Google Drive API v3
     resumable checkpoint upload (ZERO `rclone`, ZERO secrets on CLI args or logs).

Fail-closed invariants:
  - Zero dynamic shapes / `.item()` / `.nonzero()` / `torch.unique()` inside compiled step graphs.
  - Strictly `split == 0` train users only; never touches `final_test`.
  - Raises `NonFiniteStepError` BEFORE `optimizer.step()` if any loss or gradient is non-finite.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import mmap
import os
import queue
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from extract_731_v3_stores_v6e1 import (  # noqa: E402
    OnTheFlyTarWindowStore,
    ShardedCompactWindowStore,
    compute_window_store_content_hash,
    fetch_vocal_teacher_tensors,
    load_vocal_teacher_arrays,
    resolve_slots_for_fetch,
    validate_item_to_slot,
)

from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_PAD,
    ENGAGEMENT_TIER_SKIP,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    compute_catalog_bg_gram,
    compute_emb_norm_vs_playcount_corr,
    fuse_item_projection_into_encoder,
    scheduled_maxsim_temp,
    shuffled_positives_null_control,
)
from eigenrhythm.bench.id_validation import validate_integer_ids  # noqa: E402
from eigenrhythm.bench.v2_inductive_eval import fit_whiten_allow_only  # noqa: E402
from eigenrhythm.device import (  # noqa: E402
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    resolve_torch_device,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.encoder_v2.distill import (  # noqa: E402
    _ema_lerp_update,
    _extract_xla_lr_groups,
    _rebind_xla_lr_groups,
    _step_scheduler_device_safe,
)
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    apply_aspect_p01_zca,
    apply_variable_w_crop_dropout,
    compute_aspect_uniformity_loss,
    compute_cross_aspect_decorrelation_loss,
    compute_encoder_v3_aux_losses,
    compute_preview_parity_dino_loss,
    fit_aspect_p01_zca,
    normalize_zca_fingerprint,
    zca_transform_fingerprint,
)

log = logging.getLogger("train_731_v6e1")


class NonFiniteStepError(RuntimeError):
    """Fail-closed exception raised before `optimizer.step()` if loss or gradients become non-finite."""


# ---------------------------------------------------------------------------
# 1. Static-Shape MoCo Queue & V6E1 HBM Budget Estimator
# ---------------------------------------------------------------------------


class MoCoAspectQueue(nn.Module):
    """Static-shape XLA-safe ring buffer of detached `TrackV3Features` negatives (`Q = 512`)."""

    def __init__(self, queue_size: int, n_aspects: int = 8, d_aspect: int = 256, n_arc: int = 4, dyn_dim: int = 16):
        super().__init__()
        self.queue_size = max(1, int(queue_size))
        self.register_buffer("aspects", torch.zeros(self.queue_size, n_aspects, d_aspect, dtype=torch.float32))
        self.register_buffer("arc_tokens", torch.zeros(self.queue_size, n_arc, d_aspect, dtype=torch.float32))
        self.register_buffer("dynamics_16", torch.zeros(self.queue_size, dyn_dim, dtype=torch.float32))
        self.register_buffer("valid", torch.zeros(self.queue_size, dtype=torch.bool))
        self.register_buffer("log_q", torch.zeros(self.queue_size, dtype=torch.float32))
        self.register_buffer("log_p_prior", torch.zeros(self.queue_size, dtype=torch.float32))
        self.register_buffer("item_ids", torch.full((self.queue_size,), -1, dtype=torch.long))
        self.register_buffer("artist_ids", torch.full((self.queue_size,), -1, dtype=torch.long))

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
        k = prefix + "artist_ids"
        if k not in state_dict:
            state_dict[k] = torch.full((self.queue_size,), -1, device=self.artist_ids.device, dtype=torch.long)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def get_features(self, *, dtype: torch.dtype) -> tuple[TrackV3Features, torch.Tensor]:
        return (
            TrackV3Features(
                aspects=self.aspects.to(dtype=dtype),
                arc_tokens=self.arc_tokens.to(dtype=dtype),
                dynamics_16=self.dynamics_16.to(dtype=dtype),
            ),
            self.valid,
        )

    @torch.no_grad()
    def enqueue(
        self,
        track_feats: TrackV3Features,
        valid_mask: torch.Tensor,
        *,
        log_q: torch.Tensor | None = None,
        log_p_prior: torch.Tensor | None = None,
        item_ids: torch.Tensor | None = None,
        artist_ids: torch.Tensor | None = None,
        select_idx: torch.Tensor | None = None,
    ) -> None:
        """Roll queue by static `N` slots and insert detached batch items (zero dynamic shapes).

        When `n >= queue_size` (e.g. `U_static=1536` into `Q=512`), NEVER copies the right-padded tail
        `[-queue_size:]` (which was 93% empty padding!). Instead takes `select_idx` (or the valid-first
        prefix `[:k]` with `k = max(1, queue_size // 4)`) so the ring buffer stays 100% valid and retains
        multi-step negative diversity.
        """
        asp = track_feats.aspects.detach().to(device=self.aspects.device, dtype=self.aspects.dtype)
        arc = track_feats.arc_tokens.detach().to(device=self.arc_tokens.device, dtype=self.arc_tokens.dtype)
        dyn = track_feats.dynamics_16.detach().to(device=self.dynamics_16.device, dtype=self.dynamics_16.dtype)
        vm = valid_mask.detach().to(device=self.valid.device, dtype=torch.bool)
        lq = (
            log_q.detach().to(device=self.log_q.device, dtype=self.log_q.dtype)
            if log_q is not None
            else torch.zeros((int(asp.shape[0]),), device=self.log_q.device, dtype=self.log_q.dtype)
        )
        lp = (
            log_p_prior.detach().to(device=self.log_p_prior.device, dtype=self.log_p_prior.dtype)
            if log_p_prior is not None
            else torch.zeros((int(asp.shape[0]),), device=self.log_p_prior.device, dtype=self.log_p_prior.dtype)
        )
        iids = (
            item_ids.detach().to(device=self.item_ids.device, dtype=torch.long)
            if item_ids is not None
            else torch.full((int(asp.shape[0]),), -1, device=self.item_ids.device, dtype=torch.long)
        )
        aids = (
            artist_ids.detach().to(device=self.artist_ids.device, dtype=torch.long)
            if artist_ids is not None
            else torch.full((int(asp.shape[0]),), -1, device=self.artist_ids.device, dtype=torch.long)
        )

        if select_idx is not None:
            sidx = select_idx.to(device=self.aspects.device, dtype=torch.long)
            asp = torch.index_select(asp, 0, sidx)
            arc = torch.index_select(arc, 0, sidx)
            dyn = torch.index_select(dyn, 0, sidx)
            vm = torch.index_select(vm, 0, sidx)
            lq = torch.index_select(lq, 0, sidx)
            lp = torch.index_select(lp, 0, sidx)
            iids = torch.index_select(iids, 0, sidx)
            aids = torch.index_select(aids, 0, sidx)

        n = int(asp.shape[0])
        if n <= 0:
            return
        if n >= self.queue_size:
            k = max(1, self.queue_size // 4)
            asp = asp[:k]
            arc = arc[:k]
            dyn = dyn[:k]
            vm = vm[:k]
            lq = lq[:k]
            lp = lp[:k]
            iids = iids[:k]
            aids = aids[:k]
            n = k

        self.aspects.copy_(torch.cat([self.aspects[n:], asp], dim=0))
        self.arc_tokens.copy_(torch.cat([self.arc_tokens[n:], arc], dim=0))
        self.dynamics_16.copy_(torch.cat([self.dynamics_16[n:], dyn], dim=0))
        self.valid.copy_(torch.cat([self.valid[n:], vm], dim=0))
        self.log_q.copy_(torch.cat([self.log_q[n:], lq], dim=0))
        self.log_p_prior.copy_(torch.cat([self.log_p_prior[n:], lp], dim=0))
        self.item_ids.copy_(torch.cat([self.item_ids[n:], iids], dim=0))
        self.artist_ids.copy_(torch.cat([self.artist_ids[n:], aids], dim=0))


def _build_moco_exclude_mask(
    *,
    moco_queue: MoCoAspectQueue,
    q_valid: torch.Tensor,
    B: int,
    device: torch.device,
    cand_item_ids_live: torch.Tensor | None = None,
    cand_valid_live: torch.Tensor | None = None,
    unique_item_ids: torch.Tensor | None = None,
    u_vm: torch.Tensor | None = None,
    hist_local_idx: torch.Tensor | None = None,
    hist_mask: torch.Tensor | None = None,
    slow_local_idx: torch.Tensor | None = None,
    slow_mask: torch.Tensor | None = None,
    hist_item_ids_raw: torch.Tensor | None = None,
    slow_item_ids_raw: torch.Tensor | None = None,
    pos_item_ids_raw: torch.Tensor | None = None,
) -> torch.Tensor:
    """P0-3: Static-shape XLA-safe `(B, Q_sz)` mask excluding history, positives, and live duplicates from MoCo."""
    Q_sz = int(q_valid.shape[0])
    q_ids = moco_queue.item_ids.to(device=device, dtype=torch.long)  # (Q_sz,)
    q_has_id = q_valid.to(device=device, dtype=torch.bool) & (q_ids >= 0)  # (Q_sz,)
    q_excl = torch.zeros((B, Q_sz), device=device, dtype=torch.bool)

    # 1. Exclude live-candidate duplicates (covers all kept live positives, oad, skip, and live items)
    if cand_item_ids_live is not None:
        c_ids = cand_item_ids_live.to(device=device, dtype=torch.long)
        if cand_valid_live is not None:
            c_ids = torch.where(cand_valid_live.to(device=device, dtype=torch.bool), c_ids, torch.full_like(c_ids, -1))
        q_in_live = ((q_ids[:, None] == c_ids[None, :]) & (c_ids[None, :] >= 0)).any(dim=1) & q_has_id
        q_excl = q_excl | q_in_live.unsqueeze(0).expand(B, Q_sz)

    # 2. Exclude each user's own history, slow memory, and true positives (including any U_static-overflowed IDs!)
    def _mask_2d(ids_2d: torch.Tensor) -> torch.Tensor:
        ids_d = ids_2d.to(device=device, dtype=torch.long)
        return ((ids_d.unsqueeze(2) == q_ids.view(1, 1, Q_sz)) & (ids_d.unsqueeze(2) >= 0)).any(dim=1) & q_has_id.unsqueeze(0)

    if hist_item_ids_raw is not None:
        q_excl = q_excl | _mask_2d(hist_item_ids_raw)
    elif unique_item_ids is not None and hist_local_idx is not None and hist_mask is not None:
        u_ids = unique_item_ids.to(device=device, dtype=torch.long)
        if u_vm is not None:
            u_ids = torch.where(u_vm, u_ids, torch.full_like(u_ids, -1))
        h_ids = torch.where(hist_mask.to(device=device, dtype=torch.bool), u_ids[hist_local_idx], torch.full_like(hist_local_idx, -1))
        q_excl = q_excl | _mask_2d(h_ids)

    if slow_item_ids_raw is not None:
        q_excl = q_excl | _mask_2d(slow_item_ids_raw)
    elif unique_item_ids is not None and slow_local_idx is not None and slow_mask is not None:
        u_ids = unique_item_ids.to(device=device, dtype=torch.long)
        if u_vm is not None:
            u_ids = torch.where(u_vm, u_ids, torch.full_like(u_ids, -1))
        s_ids = torch.where(slow_mask.to(device=device, dtype=torch.bool), u_ids[slow_local_idx], torch.full_like(slow_local_idx, -1))
        q_excl = q_excl | _mask_2d(s_ids)

    if pos_item_ids_raw is not None:
        q_excl = q_excl | _mask_2d(pos_item_ids_raw)

    return q_excl


@torch.no_grad()
def _compute_live_aspect_geometry(
    aspects: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    pure_audio_only: bool = False,
    taste_direct_index: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """P0-2: Static-shape XLA-safe live `EncoderV3` aspect collapse telemetry `(cos_max, pr_min)`.

    Computes exact masked off-diagonal cosine mean and covariance participation ratio
    `PR = (Tr(Cov))^2 / Tr(Cov^2)` per active aspect with zero `.nonzero()` or `eigvalsh` calls.
    """
    asp = aspects.detach().float()  # (U, M, Da)
    vm_f = valid_mask.detach().to(device=asp.device, dtype=torch.float32)  # (U,)
    n_v = vm_f.sum().clamp_min(2.0)
    denom_pairs = (n_v * (n_v - 1.0)).clamp_min(1.0)
    M = int(asp.shape[1])
    cos_list: list[torch.Tensor] = []
    pr_list: list[torch.Tensor] = []
    for a in range(M):
        if pure_audio_only and a == int(taste_direct_index):
            continue
        va = asp[:, a, :] * vm_f[:, None]  # (U, Da)
        va_norm = va / va.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        va_norm = va_norm * vm_f[:, None]
        gm = va_norm @ va_norm.T  # (U, U)
        off_sum = gm.sum() - (va_norm * va_norm).sum()
        cos_list.append(off_sum / denom_pairs)

        mu_a = va_norm.sum(dim=0, keepdim=True) / n_v
        xc = (va_norm - mu_a) * vm_f[:, None]
        cov = (xc.T @ xc) / n_v  # (Da, Da)
        tr_c = cov.diagonal().sum().clamp_min(1e-8)
        tr2_c = (cov * cov).sum().clamp_min(1e-12)
        pr_centered = (tr_c * tr_c) / tr2_c

        m2 = (va_norm.T @ va_norm) / n_v  # uncentered 2nd moment catches cone collapse (v0 + eps)
        tr_u = m2.diagonal().sum().clamp_min(1e-8)
        tr2_u = (m2 * m2).sum().clamp_min(1e-12)
        pr_uncentered = (tr_u * tr_u) / tr2_u
        pr_list.append(torch.minimum(pr_centered, pr_uncentered))

    if not cos_list:
        zero = asp.new_zeros((), dtype=torch.float32)
        return zero, asp.new_full((), float(asp.shape[2]), dtype=torch.float32)
    cos_max = torch.stack(cos_list).max()
    pr_min = torch.stack(pr_list).min()
    return cos_max, pr_min


def estimate_v6e1_hbm_gib(
    encoder_cfg: EncoderV3Config,
    hstu_cfg: AudioHSTUConfig,
    *,
    mode: str = "joint_cotrain",
    batch_size: int = 32,
    u_static: int = 1024,
    micro_bs: int = 16,
    packed_windows_per_mb: int = 0,
    queue_size: int = 512,
    unfreeze_top_blocks: int = 4,
    enable_self_distill: bool = False,
    anchor_622b_active: bool = True,
    t_frames: int = 1440,
) -> dict[str, float]:
    """Analytic HBM breakdown (GiB) for `V6E1` (`32.0 GiB` total HBM) calibrated to `docs/V6E1_MFU_PLAYBOOK.md`.

    Uses real `T_seq = round(t_frames / 6)` (`T=240` at `t_frames=1440` with `drop_ratio=0.0`),
    distinct `hstu_only` / `stage1_encoder` / `joint_cotrain` footprints, static packed-window
    caps (`packed_windows_per_mb`), and fixed `torch_xla.utils.checkpoint` Pass-3 activations.
    """
    eff_mode = str(mode).strip() or "joint_cotrain"
    if eff_mode not in ("joint_cotrain", "stage1_encoder", "hstu_only"):
        raise ValueError(f"Unsupported mode={eff_mode!r} for estimate_v6e1_hbm_gib")
    has_enc = eff_mode in ("stage1_encoder", "joint_cotrain")
    has_hstu = eff_mode in ("hstu_only", "joint_cotrain")

    # Exact instantiated parameter counts at production scale (`docs/V6E1_MFU_PLAYBOOK.md` Section 1.2)
    d = encoder_cfg.d_model
    l_enc = encoder_cfg.n_layers
    p_trunk_per_layer = (
        d * (2 * d + 2 * (d * encoder_cfg.n_kv_heads // encoder_cfg.n_heads) + (d * encoder_cfg.n_kv_heads // encoder_cfg.n_heads) + d)
        + 3 * d * encoder_cfg.ffn_dim
    )
    p_enc_total = l_enc * p_trunk_per_layer + 73_790_000.0 * (d / 1024.0) ** 2
    p_enc_train = min(p_enc_total, unfreeze_top_blocks * p_trunk_per_layer + 60_500_000.0 * (d / 1024.0) ** 2)
    p_hstu_total = 49_505_020.0 * (hstu_cfg.d_model / 768.0) ** 2
    p_hstu_train = 48_980_732.0 * (hstu_cfg.d_model / 768.0) ** 2
    p_total = (p_enc_total if has_enc else 0.0) + (p_hstu_total if has_hstu else 0.0)
    p_train = (p_enc_train if has_enc else 0.0) + (p_hstu_train if has_hstu else 0.0)

    gib = float(1024**3)
    weights_gib = (p_total * 2.0 + p_train * 4.0) / gib
    grads_gib = (p_train * 4.0) / gib
    opt_gib = (p_train * 8.0) / gib
    ema_gib = (p_enc_total * 2.0) / gib if (has_enc and enable_self_distill) else 0.0
    ref_622b_gib = (p_enc_total * 2.0) / gib if (has_enc and anchor_622b_active) else 0.0

    # Real MXU-stem sequence length (1440 frames / stride 6 = 240 tokens under from_622b_warmstart drop_ratio=0)
    t_seq = max(1, int(round(int(t_frames) / 6.0)))
    raw_b_win = max(1, int(micro_bs)) * max(1, int(encoder_cfg.max_windows))
    pack_cap = int(packed_windows_per_mb)
    b_win = min(raw_b_win, pack_cap) if pack_cap > 0 else raw_b_win

    # Only the `[s0:s1]` bf16 micro-batch window slice is resident on HBM (host streams full U=1024)
    mb_win_gib = (micro_bs * encoder_cfg.max_windows * 240 * int(t_frames) * 2.0) / gib if has_enc else 0.0
    # Pass-3 encoder activations at T=240 with torch_xla.utils.checkpoint (stacked_l + 4L ckpt + 5x FP32 pools + 8x aspects)
    enc_act_gib = (b_win * t_seq * d * 2.0 * 155.0) / gib if has_enc else 0.0
    # AudioHSTU 8L activations + FP32 (B, H, L, L) rel-bias attention + slow bank + candidate scoring
    hstu_act_gib = (
        (
            batch_size * hstu_cfg.max_fast_len * hstu_cfg.d_model * 2.0 * 140.0
            + batch_size * hstu_cfg.n_heads * (hstu_cfg.max_fast_len ** 2) * 4.0 * 12.0
            + batch_size * (u_static + queue_size) * 128.0
        )
        / gib
        if has_hstu
        else 0.0
    )
    # Differentiable per-aspect Ridge SPD Gram matrix + implicit adjoint workspace (FP32)
    ridge_pcg_gib = (
        (batch_size * encoder_cfg.n_aspects * (encoder_cfg.d_aspect ** 2) * 4.0 * 2.0) / gib
        if has_hstu
        else 0.0
    )
    cache_gib = ((u_static + queue_size) * (encoder_cfg.n_aspects + encoder_cfg.n_arc_tokens) * encoder_cfg.d_aspect * 8.0) / gib
    xla_ws_gib = 6.0 if eff_mode == "joint_cotrain" else (4.5 if eff_mode == "stage1_encoder" else 2.5)
    peak_gib = (
        weights_gib
        + grads_gib
        + opt_gib
        + ema_gib
        + ref_622b_gib
        + mb_win_gib
        + enc_act_gib
        + hstu_act_gib
        + ridge_pcg_gib
        + cache_gib
        + xla_ws_gib
    )
    return {
        "t_seq": float(t_seq),
        "b_win_per_mb": float(b_win if has_enc else 0),
        "packed_windows_per_mb": float(pack_cap),
        "weights_gib": round(weights_gib, 3),
        "grads_gib": round(grads_gib, 3),
        "optimizer_gib": round(opt_gib, 3),
        "ema_self_distill_gib": round(ema_gib, 3),
        "ref_622b_bf16_gib": round(ref_622b_gib, 3),
        "mb_window_feats_gib": round(mb_win_gib, 3),
        "encoder_act_gib": round(enc_act_gib, 3),
        "hstu_act_gib": round(hstu_act_gib, 3),
        "ridge_pcg_gib": round(ridge_pcg_gib, 3),
        "gradcache_moco_gib": round(cache_gib, 3),
        "xla_workspace_gib": round(xla_ws_gib, 3),
        "estimated_peak_gib": round(peak_gib, 3),
        "v6e1_hbm_limit_gib": 32.0,
        "headroom_gib": round(32.0 - peak_gib, 3),
    }


# ---------------------------------------------------------------------------
# 2. Built-in Audit #3 P0-1 Whitening (eps_ratio=0.02, Single Source of Truth)
# ---------------------------------------------------------------------------


def whiten_v3_aspect_bank_p01(
    aspects_np: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    eps_ratio: float = 0.02,
    power: float = 0.50,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Audit #3 `P0-1` eigen-scaled whitening (`eps_ratio=0.02`) independently per aspect `(N, 8, Da)`.

    Delegates directly to `fit_whiten_allow_only` (`src/eigenrhythm/bench/v2_inductive_eval.py`)
    so whitening math stays strictly single-source-of-truth and zero-leakage (`allow_mask` fit only).
    """
    arr = np.asarray(aspects_np, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 8:
        raise ValueError(f"Expected aspects array of shape (N, 8, Da), got {arr.shape}")
    N, M, Da = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)
    whiteners: dict[str, Any] = {}
    for a_idx in range(M):
        w_emb, w_obj = fit_whiten_allow_only(
            arr[:, a_idx, :],
            allow_mask=allow_mask,
            k=Da,
            eps_ratio=float(eps_ratio),
            power=float(power),
            drop_pc1=False,
            seed=int(seed) + a_idx,
        )
        # Pad back to Da if n_fit - 2 < Da on tiny synthetic runs
        k_got = w_emb.shape[1]
        out[:, a_idx, :k_got] = w_emb
        whiteners[ASPECT_NAMES_8[a_idx]] = w_obj
    return out, whiteners


# ---------------------------------------------------------------------------
# 3. Foreground Heartbeat + Native Google Drive API v3 Checkpoint Uploader (NO rclone!)
# ---------------------------------------------------------------------------


class ForegroundHeartbeat:
    """Keeps Colab TPU/GPU Jupyter kernels BUSY via a decoupled background daemon thread (<=60s).

    Killer #8 fix: emitting on a background thread prevents slow eval/checkpoint steps from
    starving the kernel keepalive stream and triggering Colab idle-reap.
    """

    def __init__(self, interval_sec: float = 45.0, prefix: str = "[train_731_v6e1]", *, min_interval_sec: float = 5.0):
        self.interval_sec = max(float(min_interval_sec), min(60.0, float(interval_sec)))
        self.prefix = str(prefix)
        self._last_emit = time.monotonic()
        self._start = self._last_emit
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_step: int = 0
        self._latest_metrics: dict[str, Any] = {}
        self.emit_count: int = 0

    def update(self, step: int, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._latest_step = int(step)
            self._latest_metrics = dict(metrics)

    def _emit_line(self, step: int, metrics: dict[str, Any]) -> None:
        now = time.monotonic()
        self._last_emit = now
        elapsed = now - self._start
        kv = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        print(f"{self.prefix} heartbeat step={step} elapsed_s={elapsed:.1f} {kv}", flush=True)
        self.emit_count += 1

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            while not self._stop_evt.wait(self.interval_sec):
                with self._lock:
                    now = time.monotonic()
                    if (now - self._last_emit) >= self.interval_sec * 0.95:
                        self._emit_line(self._latest_step, self._latest_metrics)

        self._thread = threading.Thread(target=_loop, name="eigenrhythm-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def maybe_emit(self, step: int, metrics: dict[str, Any], *, force: bool = False) -> bool:
        with self._lock:
            self._latest_step = int(step)
            self._latest_metrics = dict(metrics)
            now = time.monotonic()
            if not force and (now - self._last_emit) < self.interval_sec:
                return False
            self._emit_line(step, metrics)
            return True


class NativeDriveV3Uploader:
    """Periodic resumable checkpoint uploader using Google Drive REST API v3 directly (ZERO `rclone`).

    Reads OAuth2 access token from a secret file (`token_file` or `GDRIVE_ACCESS_TOKEN_FILE`),
    never via CLI value arguments and never logging token strings.
    Killer #8 fix: bounded exponential backoff on 401/429/5xx/network errors + final remote size/MD5 verification.
    """

    UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files"
    FILES_ENDPOINT = "https://www.googleapis.com/drive/v3/files"
    RETRYABLE_HTTP_CODES = (401, 408, 429, 500, 502, 503, 504)
    DEFAULT_DAILY_QUOTA_BYTES = 750_000_000_000  # Google Drive 750 GB / 24h hard upload cap

    def __init__(
        self,
        *,
        folder_id: str | None = None,
        token_file: str | Path | None = None,
        timeout_sec: float = 120.0,
        chunk_bytes: int = 8 * 1024 * 1024,
        urlopen_fn: Any | None = None,
        max_retries: int = 4,
        base_backoff_sec: float = 1.0,
        sleep_fn: Any | None = None,
        daily_quota_bytes: int = DEFAULT_DAILY_QUOTA_BYTES,
        quota_window_sec: float = 86400.0,
        clock_fn: Any | None = None,
    ):
        self.folder_id = (folder_id or os.environ.get("GDRIVE_FOLDER_ID") or "").strip()
        tf = token_file or os.environ.get("GDRIVE_ACCESS_TOKEN_FILE") or ""
        self.token_file = Path(str(tf)) if str(tf).strip() else None
        self.timeout_sec = float(timeout_sec)
        self.chunk_bytes = max(256 * 1024, int(chunk_bytes))
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._sleep = sleep_fn or time.sleep
        self.daily_quota_bytes = max(0, int(daily_quota_bytes))
        self.quota_window_sec = max(1.0, float(quota_window_sec))
        self._clock = clock_fn or time.monotonic
        self._upload_history: list[tuple[float, int]] = []
        self._cached_access_token: str | None = None
        self._oauth_refresh_cfg: dict[str, str] | None = None

    def _prune_upload_history(self, now: float) -> None:
        cutoff = float(now) - self.quota_window_sec
        self._upload_history = [(ts, nb) for (ts, nb) in self._upload_history if ts > cutoff]

    def uploaded_bytes_last_24h(self) -> int:
        now = float(self._clock())
        self._prune_upload_history(now)
        return int(sum(nb for _, nb in self._upload_history))

    def remaining_quota_bytes(self) -> int:
        if self.daily_quota_bytes <= 0:
            return 0
        return max(0, int(self.daily_quota_bytes) - self.uploaded_bytes_last_24h())

    @property
    def enabled(self) -> bool:
        return bool(self.folder_id and self.token_file is not None and self.token_file.is_file())

    def _refresh_oauth_token(self) -> str:
        cfg = self._oauth_refresh_cfg
        if not cfg:
            raise RuntimeError("No OAuth refresh configuration available")
        data = urllib.parse.urlencode(
            {
                "client_id": cfg["client_id"],
                "client_secret": cfg["client_secret"],
                "refresh_token": cfg["refresh_token"],
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://oauth2.googleapis.com/token",
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with self._urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        tok = str(body.get("access_token") or "").strip()
        if not tok:
            raise RuntimeError("OAuth token refresh response missing access_token")
        self._cached_access_token = tok
        return tok

    def _read_access_token(self, *, force_refresh: bool = False) -> str:
        if self.token_file is None or not self.token_file.is_file():
            raise RuntimeError("Drive API v3 token_file is not configured or missing")
        if force_refresh and self._oauth_refresh_cfg:
            return self._refresh_oauth_token()
        if not force_refresh and self._cached_access_token and self._oauth_refresh_cfg:
            return self._cached_access_token
        raw = self.token_file.read_text(encoding="utf-8").strip()
        if "[gdrive]" in raw or ("refresh_token" in raw and "client_id" in raw and not raw.startswith("{")):
            import configparser

            cp = configparser.ConfigParser()
            cp.read_string(raw)
            sec_name = "gdrive" if "gdrive" in cp else cp.sections()[0]
            sec = cp[sec_name]
            tok_raw = sec.get("token", "").strip()
            tok_json = json.loads(tok_raw) if tok_raw else {}
            cid = sec.get("client_id", "").strip()
            csec = sec.get("client_secret", "").strip()
            rtok = str(tok_json.get("refresh_token") or "").strip()
            if cid and rtok:
                self._oauth_refresh_cfg = {"client_id": cid, "client_secret": csec, "refresh_token": rtok}
                return self._refresh_oauth_token()
            tok = str(tok_json.get("access_token") or "").strip()
        elif raw.startswith("{"):
            parsed = json.loads(raw)
            tok = str(parsed.get("access_token") or parsed.get("token") or "").strip()
        else:
            tok = raw
        if not tok:
            raise RuntimeError("Drive API v3 token_file contained an empty access token")
        self._cached_access_token = tok
        return tok

    def _find_existing_file_id(self, remote_name: str, token: str) -> str | None:
        safe_name = remote_name.replace("'", "\\'")
        q = f"name='{safe_name}' and '{self.folder_id}' in parents and trashed=false"
        url = f"{self.FILES_ENDPOINT}?{urllib.parse.urlencode({'q': q, 'fields': 'files(id,name)', 'pageSize': 1})}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
        with self._urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        files = data.get("files") or []
        return str(files[0]["id"]) if files else None

    @staticmethod
    def _local_md5(path: Path) -> str:
        h = hashlib.md5()
        with path.open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    def _verify_remote_metadata(
        self,
        file_id: str,
        token: str,
        *,
        expected_size: int,
        expected_md5: str,
        file_meta: dict[str, Any],
    ) -> dict[str, Any]:
        meta = dict(file_meta)
        has_size = "size" in meta and meta["size"] is not None
        has_md5 = "md5Checksum" in meta and bool(meta["md5Checksum"])
        if file_id and (not has_size or not has_md5):
            url = f"{self.FILES_ENDPOINT}/{file_id}?fields=id,name,size,md5Checksum"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
            with self._urlopen(req, timeout=self.timeout_sec) as resp:
                fetched = json.loads(resp.read().decode("utf-8"))
            if isinstance(fetched, dict):
                meta.update(fetched)
        if "size" in meta and meta["size"] is not None:
            rem_size = int(meta["size"])
            if rem_size != int(expected_size):
                raise RuntimeError(
                    f"Drive upload size mismatch: remote={rem_size} != local={expected_size}"
                )
        if "md5Checksum" in meta and meta["md5Checksum"]:
            rem_md5 = str(meta["md5Checksum"]).strip().lower()
            if rem_md5 != expected_md5.lower():
                raise RuntimeError(
                    f"Drive upload MD5 mismatch: remote={rem_md5} != local={expected_md5}"
                )
        return meta

    def _upload_once(self, path: Path, *, name: str, size: int, local_md5: str, force_refresh: bool) -> dict[str, Any]:
        token = self._read_access_token(force_refresh=force_refresh)
        existing_id = self._find_existing_file_id(name, token)
        if existing_id:
            init_url = f"{self.UPLOAD_ENDPOINT}/{existing_id}?uploadType=resumable&fields=id,name,size,md5Checksum"
            method = "PATCH"
            meta = {"name": name}
        else:
            init_url = f"{self.UPLOAD_ENDPOINT}?uploadType=resumable&fields=id,name,size,md5Checksum"
            method = "POST"
            meta = {"name": name, "parents": [self.folder_id]}

        meta_bytes = json.dumps(meta).encode("utf-8")
        init_req = urllib.request.Request(
            init_url,
            data=meta_bytes,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(size),
            },
            method=method,
        )
        with self._urlopen(init_req, timeout=self.timeout_sec) as init_resp:
            session_uri = init_resp.headers.get("Location")
        if not session_uri:
            raise RuntimeError("Drive API v3 resumable init response missing Location header")

        file_meta: dict[str, Any] = {}
        with path.open("rb") as fh:
            offset = 0
            zero_progress_streak = 0
            while offset < size or size == 0:
                fh.seek(offset)
                chunk = fh.read(self.chunk_bytes)
                if size > 0 and not chunk:
                    raise RuntimeError(f"Unexpected EOF reading {path} at offset {offset}/{size}")
                end = offset + len(chunk) - 1
                content_range = f"bytes {offset}-{end}/{size}" if size > 0 else "bytes */0"
                put_req = urllib.request.Request(
                    session_uri,
                    data=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": content_range,
                    },
                    method="PUT",
                )
                next_offset = offset + len(chunk)
                try:
                    with self._urlopen(put_req, timeout=self.timeout_sec) as put_resp:
                        body = put_resp.read().decode("utf-8").strip()
                        if body:
                            file_meta = json.loads(body)
                        zero_progress_streak = 0
                except urllib.error.HTTPError as exc:
                    if exc.code != 308:  # 308 Resume Incomplete is expected on intermediate chunks
                        raise
                    hdrs = getattr(exc, "headers", None)
                    rng_hdr = hdrs.get("Range") if hdrs is not None else None
                    if rng_hdr:
                        m_rng = re.search(r"bytes\s*=\s*0-(\d+)", str(rng_hdr))
                        if not m_rng:
                            raise RuntimeError(
                                f"Drive API v3 HTTP 308 returned unparseable Range header: {rng_hdr!r}"
                            ) from exc
                        acked_end = int(m_rng.group(1))
                        next_offset = acked_end + 1
                        if next_offset < offset or next_offset > offset + len(chunk):
                            raise RuntimeError(
                                f"Drive API v3 HTTP 308 Range {rng_hdr!r} out of bounds for chunk "
                                f"[{offset}, {offset + len(chunk)})"
                            ) from exc
                        if next_offset == offset:
                            zero_progress_streak += 1
                            if zero_progress_streak >= 3:
                                raise RuntimeError(
                                    "Drive API v3 HTTP 308 made zero upload progress across 3 consecutive attempts"
                                ) from exc
                        else:
                            zero_progress_streak = 0
                    else:
                        zero_progress_streak = 0
                offset = next_offset
                if size == 0:
                    break

        file_id = str(file_meta.get("id") or existing_id or "")
        verified_meta = self._verify_remote_metadata(
            file_id,
            token,
            expected_size=size,
            expected_md5=local_md5,
            file_meta=file_meta,
        )
        return {
            "uploaded": True,
            "file_id": str(verified_meta.get("id") or file_id),
            "name": name,
            "size_bytes": int(size),
            "md5": local_md5,
            "remote_verified": bool("size" in verified_meta or "md5Checksum" in verified_meta),
        }

    def upload_file(self, local_path: str | Path, *, remote_name: str | None = None) -> dict[str, Any]:
        """Upload or update `local_path` via native Drive API v3 resumable upload with bounded backoff + MD5 verify."""
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        if not self.enabled:
            return {"uploaded": False, "reason": "drive_uploader_disabled"}

        name = remote_name or path.name
        size = path.stat().st_size
        now_q = float(self._clock())
        self._prune_upload_history(now_q)
        used_24h = int(sum(nb for _, nb in self._upload_history))
        if self.daily_quota_bytes > 0 and (used_24h + int(size)) > self.daily_quota_bytes:
            return {
                "uploaded": False,
                "reason": "drive_daily_quota_cap_reached",
                "name": name,
                "file_size_bytes": int(size),
                "uploaded_24h_bytes": int(used_24h),
                "daily_quota_bytes": int(self.daily_quota_bytes),
            }
        local_md5 = self._local_md5(path)
        last_exc: Exception | None = None
        force_refresh = False
        for attempt in range(self.max_retries):
            try:
                res = self._upload_once(path, name=name, size=size, local_md5=local_md5, force_refresh=force_refresh)
                res["attempts"] = attempt + 1
                self._upload_history.append((float(self._clock()), int(size)))
                res["uploaded_24h_bytes"] = self.uploaded_bytes_last_24h()
                return res
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 401 and self._oauth_refresh_cfg:
                    force_refresh = True
                if exc.code not in self.RETRYABLE_HTTP_CODES or attempt + 1 >= self.max_retries:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise
            if self.base_backoff_sec > 0.0:
                self._sleep(self.base_backoff_sec * (2.0 ** attempt))
        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# 4. Mega-Taste Graph Sampler (`564k` users, strict `split == 0`, `k_causal=24`)
# ---------------------------------------------------------------------------


def _extract_train_only_unique_items(
    item_idx: np.ndarray,
    user_ptr: np.ndarray,
    user_split: np.ndarray,
    *,
    chunk_events: int = 4_000_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Collect sorted unique `item_idx` strictly from `user_split == 0` train users (ZERO val-user leak!).

    `user_split == 1` validation users are interleaved inside `[0, n_users)`, so slicing a single
    span `[ptr[first_train] : ptr[last_train + 1]]` leaks validation items. Instead we scan ONLY
    contiguous runs where `user_split == 0` in bounded-RAM chunks.
    """
    is_train = np.asarray(user_split) == 0
    n_u = int(is_train.shape[0])
    if n_u == 0 or not bool(np.any(is_train)):
        return np.zeros((0,), dtype=np.int64), None

    # Identify exact contiguous [u_start, u_end) runs of train users (user_split == 0)
    padded = np.empty(n_u + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = is_train
    padded[-1] = False
    diff = padded[1:].astype(np.int8) - padded[:-1].astype(np.int8)
    run_starts = np.nonzero(diff == 1)[0]
    run_ends = np.nonzero(diff == -1)[0]

    # Fast bounded-RAM boolean bitset when non-negative item IDs fit comfortably in memory
    # (154M events over ~142k catalog tracks uses < 1 MB for `seen`!)
    max_item_probe = 0
    min_item_probe = 0
    for u0, u1 in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
        ev0 = int(user_ptr[u0])
        ev1 = int(user_ptr[u1])
        if ev1 <= ev0:
            continue
        for pos in range(ev0, ev1, chunk_events):
            sl = item_idx[pos : min(pos + chunk_events, ev1)]
            if sl.size == 0:
                continue
            s_min = int(sl.min())
            s_max = int(sl.max())
            if s_min < min_item_probe:
                min_item_probe = s_min
            if s_max > max_item_probe:
                max_item_probe = s_max

    if min_item_probe >= 0 and max_item_probe < 20_000_000:
        counts = np.zeros(max_item_probe + 1, dtype=np.int64)
        for u0, u1 in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
            ev0 = int(user_ptr[u0])
            ev1 = int(user_ptr[u1])
            if ev1 <= ev0:
                continue
            for pos in range(ev0, ev1, chunk_events):
                sl = item_idx[pos : min(pos + chunk_events, ev1)]
                if sl.size > 0:
                    counts += np.bincount(sl, minlength=max_item_probe + 1)
        items = np.nonzero(counts > 0)[0].astype(np.int64)
        return items, counts

    # General fallback for arbitrary/sparse item IDs
    uniq_parts: list[np.ndarray] = []
    for u0, u1 in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
        ev0 = int(user_ptr[u0])
        ev1 = int(user_ptr[u1])
        if ev1 <= ev0:
            continue
        for pos in range(ev0, ev1, chunk_events):
            sl = item_idx[pos : min(pos + chunk_events, ev1)]
            if sl.size > 0:
                uniq_parts.append(np.unique(sl).astype(np.int64))
    if not uniq_parts:
        return np.zeros((0,), dtype=np.int64), None
    return np.unique(np.concatenate(uniq_parts)).astype(np.int64), None


class MegaTasteGraphSampler:
    """Static-shape read-only sampler over `outputs/wave0_multi_source_mega/shards/` (`split == 0` train only)."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        batch_size: int = 32,
        l_fast: int = 256,
        l_slow: int = 256,
        k_causal: int = 24,
        k_neg_targets: int = 8,
        n_shared_negs: int = 128,
        seed: int = 42,
        max_cut_retries: int = 4,
        max_user_retries: int = 16,
        split: int = 0,
    ):
        self.shard_dir = Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Mega-taste manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Runtime contract assertion (Killer #10): enforce top-level zero_overlap_verified == True AND final_test_touched != True
        checks = self.manifest.get("checks") or {}
        if checks.get("final_test_touched") is True:
            raise RuntimeError("FAIL-CLOSED: manifest reports final_test_touched=True!")
        if self.manifest.get("zero_overlap_verified") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED (Killer #10): manifest {manifest_path} missing top-level "
                f"zero_overlap_verified=True (got {self.manifest.get('zero_overlap_verified')!r})!"
            )
        if "causal_signals_verified" in self.manifest and self.manifest.get("causal_signals_verified") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED (B2/B5): manifest {manifest_path} has causal_signals_verified="
                f"{self.manifest.get('causal_signals_verified')!r} (expected True)!"
            )
        if "causal_signals_verified" in checks and checks.get("causal_signals_verified") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED (B2/B5): manifest {manifest_path} checks.causal_signals_verified="
                f"{checks.get('causal_signals_verified')!r} (expected True)!"
            )
        self.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

        # Primary schema uses `user_ptr.npy` (fallback to `user_offsets.npy` only for legacy fixtures).
        # Wrap every read-only memmap in a zero-copy `.view(np.ndarray)` so slice hot paths skip
        # `memmap.__array_finalize__` overhead with zero additional RAM.
        ptr_path = self.shard_dir / "user_ptr.npy"
        if not ptr_path.is_file():
            legacy_ptr = self.shard_dir / "user_offsets.npy"
            if legacy_ptr.is_file():
                ptr_path = legacy_ptr
            else:
                raise FileNotFoundError(f"Neither user_ptr.npy nor user_offsets.npy found in {self.shard_dir}")
        self.user_ptr = np.load(ptr_path, mmap_mode="r").view(np.ndarray)
        self.user_offsets = self.user_ptr  # alias for backwards compatibility

        self.user_split = np.load(self.shard_dir / "user_split.npy", mmap_mode="r").view(np.ndarray)
        self.item_idx = np.load(self.shard_dir / "item_idx.npy", mmap_mode="r").view(np.ndarray)
        self.artist_id = np.load(self.shard_dir / "artist_id.npy", mmap_mode="r").view(np.ndarray)
        self.delta_prev_sec = np.load(self.shard_dir / "delta_prev_sec.npy", mmap_mode="r").view(np.ndarray)
        self.session_boundary = np.load(self.shard_dir / "session_boundary.npy", mmap_mode="r").view(np.ndarray)

        def _opt_mmap(fname: str) -> np.ndarray | None:
            fp = self.shard_dir / fname
            return np.load(fp, mmap_mode="r").view(np.ndarray) if fp.is_file() else None

        self.causal_completion_v2 = _opt_mmap("causal_completion_v2.npy")
        self.completion = _opt_mmap("completion.npy") if self.causal_completion_v2 is None else None
        self.explicit_feedback = _opt_mmap("explicit_feedback.npy")
        self.causal_engagement_tier = _opt_mmap("causal_engagement_tier.npy")
        self.engagement_tier = _opt_mmap("engagement_tier.npy")
        self.one_and_done_flag = _opt_mmap("one_and_done_flag.npy")
        self.rapid_advance_skip_flag = _opt_mmap("rapid_advance_skip_flag.npy")
        self.is_skip_proxy = _opt_mmap("is_skip_proxy.npy")
        self.plays_so_far_track = _opt_mmap("plays_so_far_track.npy")
        self.sticky_flag = _opt_mmap("sticky_flag.npy")

        # Strictly split == 0 (train) or split == 1 (val only, never final_test!)
        if int(split) not in (0, 1):
            raise ValueError(f"FAIL-CLOSED: MegaTasteGraphSampler only allows split in (0, 1), got {split}")
        self.split = int(split)
        lengths = np.diff(self.user_ptr)
        self.train_users = np.nonzero((self.user_split == self.split) & (lengths >= 4))[0].astype(np.int64)
        if self.train_users.size < batch_size:
            raise ValueError(f"Only {self.train_users.size} split={self.split} users available (< batch_size={batch_size})")

        self.batch_size = int(batch_size)
        self.l_fast = int(l_fast)
        self.l_slow = int(l_slow)
        self.k_causal = int(k_causal)
        self.k_neg_targets = max(1, int(k_neg_targets))
        self.n_shared_negs = int(n_shared_negs)
        self.max_cut_retries = max(1, int(max_cut_retries))
        self.max_user_retries = max(0, int(max_user_retries))
        self.rng = np.random.default_rng(int(seed))
        self.last_batch_fallback_drops = 0

        # Strictly train-user-only item universe + train-only empirical log-Q frequencies + item->artist map (ZERO val leak!)
        self._train_items, counts = _extract_train_only_unique_items(
            self.item_idx,
            self.user_ptr,
            self.user_split,
        )
        if self._train_items.size == 0:
            raise RuntimeError("No train items found for user_split == 0")
        self._item_artist_id: np.ndarray | None = None
        if counts is not None and int(counts.shape[0]) > 0:
            # Build strictly train-split-only item -> artist lookup (<2 MB for 142k catalog) for same-artist FN masking
            item_art = np.full((int(counts.shape[0]),), -1, dtype=np.int64)
            is_tr = np.asarray(self.user_split) == 0
            padded_tr = np.empty(int(is_tr.shape[0]) + 2, dtype=np.bool_)
            padded_tr[0] = False
            padded_tr[1:-1] = is_tr
            padded_tr[-1] = False
            diff_tr = padded_tr[1:].astype(np.int8) - padded_tr[:-1].astype(np.int8)
            for u0, u1 in zip(np.nonzero(diff_tr == 1)[0].tolist(), np.nonzero(diff_tr == -1)[0].tolist(), strict=True):
                ev0 = int(self.user_ptr[u0])
                ev1 = int(self.user_ptr[u1])
                for pos in range(ev0, ev1, 4_000_000):
                    sl_i = self.item_idx[pos : min(pos + 4_000_000, ev1)]
                    sl_a = self.artist_id[pos : min(pos + 4_000_000, ev1)]
                    if sl_i.size > 0:
                        item_art[sl_i] = sl_a
            self._item_artist_id = item_art
        if counts is not None and int(counts.sum()) > 0:
            total_c = float(counts.sum())
            self._item_counts: np.ndarray | None = counts.astype(np.int64, copy=False)
            p_ev = np.maximum(counts.astype(np.float64), 1.0) / total_c
            self._item_log_q_table: np.ndarray | None = np.log(p_ev).astype(np.float32)
            # Exact deduplicated mixture inclusion proposal Q_mix(i) for U_static + uniform extra_negs:
            # p_batch(i) = 1 - exp(-M_draws * p_ev(i)), p_unif = n_shared_negs / N_train,
            # p_inc(i) = 1 - (1 - p_batch(i)) * (1 - p_unif), normalized over train items so sum(Q_mix) == 1.
            m_draws = float(max(1, self.batch_size * 35))
            n_tr_items = float(max(1, int(self._train_items.size)))
            p_unif = min(0.5, float(max(1, self.n_shared_negs)) / n_tr_items)
            p_batch = -np.expm1(-m_draws * p_ev)
            self._p_batch: np.ndarray | None = p_batch.astype(np.float64, copy=False)
            self._sum_p_batch: float = float(np.sum(p_batch[self._train_items]))
            self._min_p_batch: float = float(-np.expm1(-m_draws / total_c))
            p_inc = 1.0 - (1.0 - p_batch) * (1.0 - p_unif)
            z_inc = float(np.sum(p_inc[self._train_items]))
            q_mix = np.maximum(p_inc / max(z_inc, 1e-12), 1e-12)
            self._item_log_q_mix_table: np.ndarray | None = np.log(q_mix).astype(np.float32)
            self._min_log_q_unigram: float = float(np.log(1.0 / total_c))
            self._min_log_q_mix: float = float(np.log(max(p_unif / max(z_inc, 1e-12), 1e-12)))
        else:
            self._item_counts = None
            self._item_log_q_table = None
            self._p_batch = None
            self._sum_p_batch = 1.0
            self._min_p_batch = 1e-12
            self._item_log_q_mix_table = None
            self._min_log_q_unigram = -15.0
            self._min_log_q_mix = -11.0

    def lookup_play_counts(self, item_ids: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        """Return train-only item play counts (for `emb_norm_vs_playcount_corr` diagnostic)."""
        ids = np.asarray(item_ids, dtype=np.int64)
        out = np.zeros(ids.shape, dtype=np.float32)
        if self._item_counts is None:
            return out
        n_tab = int(self._item_counts.shape[0])
        in_rng = (ids >= 0) & (ids < n_tab)
        if valid_mask is not None:
            in_rng = in_rng & np.asarray(valid_mask, dtype=bool)
        if np.any(in_rng):
            out[in_rng] = self._item_counts[ids[in_rng]].astype(np.float32)
        return out

    def lookup_log_q(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray | None = None,
        *,
        use_mixture: bool = False,
        n_uniform_kept: int | None = None,
    ) -> np.ndarray:
        """Return train-only `log Q(item)` for sampled-softmax popularity debiasing.

        Args:
          use_mixture: when True, returns the exact normalized deduplicated mixture proposal
            `log Q_mix(item)` accounting for both in-batch deduplication and uniform `extra_negs`
            (prevents 300,000x tail negative over-repulsion under `arXiv:2507.09331`).
          n_uniform_kept: P1-3 actual count of uniform `extra_negs` kept after `U_static` packing
            (avoids over-estimating `p_unif` at Phase-2 `U_static=1024` where history fills most slots).
        """
        ids = np.asarray(item_ids, dtype=np.int64)
        out = np.zeros(ids.shape, dtype=np.float32)
        table = self._item_log_q_mix_table if use_mixture else self._item_log_q_table
        if table is None:
            return out
        n_tab = int(table.shape[0])
        vm = np.ones(ids.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        in_rng = vm & (ids >= 0) & (ids < n_tab)
        oob_valid = vm & (~in_rng)

        if use_mixture and n_uniform_kept is not None and self._p_batch is not None:
            n_tr_items = float(max(1, int(self._train_items.size)))
            p_unif = min(0.5, float(max(0, int(n_uniform_kept))) / n_tr_items)
            # Exact O(1) partition function: sum(p_batch + p_unif * (1 - p_batch))
            z_inc = self._sum_p_batch + p_unif * (n_tr_items - self._sum_p_batch)
            z_safe = max(z_inc, 1e-12)
            if np.any(in_rng):
                pb = self._p_batch[ids[in_rng]]
                p_inc = pb + p_unif * (1.0 - pb)
                out[in_rng] = np.log(np.maximum(p_inc / z_safe, 1e-12)).astype(np.float32)
            if np.any(oob_valid):
                p_oob = p_unif if p_unif > 0.0 else self._min_p_batch
                out[oob_valid] = float(np.log(max(p_oob / z_safe, 1e-12)))
            return out

        min_lq = self._min_log_q_mix if use_mixture else self._min_log_q_unigram
        if np.any(in_rng):
            out[in_rng] = table[ids[in_rng]]
        if np.any(oob_valid):
            out[oob_valid] = min_lq
        return out

    def sample_batch(self, *, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        B = self.batch_size
        Lf = self.l_fast
        Ls = self.l_slow
        Kc = self.k_causal
        Kn = self.k_neg_targets

        g = self.rng if rng is None else rng
        users = g.choice(self.train_users, size=B, replace=False)
        h_idx = np.zeros((B, Lf), dtype=np.int64)
        h_mask = np.zeros((B, Lf), dtype=bool)
        h_tier = np.full((B, Lf), ENGAGEMENT_TIER_PAD, dtype=np.int64)
        h_dt = np.zeros((B, Lf), dtype=np.float32)
        h_sess = np.zeros((B, Lf), dtype=np.int64)
        h_plays = np.zeros((B, Lf), dtype=np.float32)
        h_comp = np.zeros((B, Lf), dtype=np.float32)
        h_skip_proxy = np.zeros((B, Lf), dtype=np.float32)

        s_idx = np.zeros((B, Ls), dtype=np.int64)
        s_mask = np.zeros((B, Ls), dtype=bool)
        s_plays = np.zeros((B, Ls), dtype=np.float32)
        s_sticky = np.zeros((B, Ls), dtype=np.float32)
        s_rec = np.zeros((B, Ls), dtype=np.float32)
        excl_art_cap = 64
        excl_arts = np.full((B, excl_art_cap), -1, dtype=np.int64)

        pos_items = np.zeros((B, Kc), dtype=np.int64)
        pos_valid = np.zeros((B, Kc), dtype=bool)
        pos_weights = np.ones((B, Kc), dtype=np.float32)

        oad_neg_items = np.zeros((B, Kn), dtype=np.int64)
        oad_neg_valid = np.zeros((B, Kn), dtype=bool)
        skip_neg_items = np.zeros((B, Kn), dtype=np.int64)
        skip_neg_valid = np.zeros((B, Kn), dtype=bool)

        cp_src = self.causal_completion_v2 if self.causal_completion_v2 is not None else self.completion
        assert cp_src is not None
        user_ptr = self.user_ptr
        item_idx_arr = self.item_idx
        artist_id_arr = self.artist_id
        dt_arr = self.delta_prev_sec
        sb_arr = self.session_boundary
        fb_arr = self.explicit_feedback
        plays_arr = self.plays_so_far_track
        cet_arr = self.causal_engagement_tier
        et_arr = self.engagement_tier
        ras_arr = self.rapid_advance_skip_flag
        stk_arr = self.sticky_flag
        oad_arr = self.one_and_done_flag
        skp_arr = self.is_skip_proxy
        has_fb = fb_arr is not None
        has_plays = plays_arr is not None
        has_cet = cet_arr is not None
        has_et = et_arr is not None
        has_ras = ras_arr is not None
        has_stk = stk_arr is not None
        has_oad = oad_arr is not None
        has_skp = skp_arr is not None
        max_cut_retries = self.max_cut_retries
        max_user_retries = self.max_user_retries
        used_users: set[int] | None = None
        fallback_drops = 0

        # Draw per-user primary t_cut_0 strictly from g; use a derived retry_rng ONLY on retries
        # so retry loops never shift primary RNG draws for subsequent users in the batch.
        retry_rng = np.random.default_rng(int(g.integers(0, 2**32 - 1)))

        def _find_genuine_split(
            u_cand: int,
            *,
            first_cut_override: int | None = None,
        ) -> tuple[tuple[int, int, int, int, int, list[int], list[float], set[int], np.ndarray, np.ndarray, np.ndarray] | None, int]:
            st_c = int(user_ptr[u_cand])
            en_c = int(user_ptr[u_cand + 1])
            seq_len_c = en_c - st_c
            hi_cut = max(3, seq_len_c - 1)
            n_possible = max(1, hi_cut - 2)
            max_tries = min(max_cut_retries, n_possible)
            tried: set[int] | None = None
            t_cut_first = first_cut_override if first_cut_override is not None else int(retry_rng.integers(2, hi_cut))
            for attempt in range(max_tries):
                if attempt == 0:
                    t_cut_c = t_cut_first
                else:
                    # On retry, search earlier half first (leaves more future room for unseen artists)
                    if attempt == 1 and hi_cut > 4:
                        t_cut_c = int(retry_rng.integers(2, max(3, seq_len_c // 2 + 1)))
                    else:
                        t_cut_c = int(retry_rng.integers(2, hi_cut))
                    if tried is not None and t_cut_c in tried:
                        # Linear probe within valid [2, hi_cut) so retries never waste work on duplicates
                        for offset in range(1, n_possible):
                            alt = 2 + ((t_cut_c - 2 + offset) % n_possible)
                            if alt not in tried:
                                t_cut_c = alt
                                break
                if max_tries > 1:
                    if tried is None:
                        tried = {t_cut_c}
                    else:
                        tried.add(t_cut_c)

                fast_st_c = max(st_c, st_c + t_cut_c - Lf)
                fast_en_c = st_c + t_cut_c
                fut_items_c = item_idx_arr[fast_en_c:en_c]
                n_fut_c = int(fut_items_c.size)
                if n_fut_c == 0:
                    continue
                if has_et:
                    is_f_skip_c = et_arr[fast_en_c:en_c] <= -2
                else:
                    is_f_skip_c = np.zeros(n_fut_c, dtype=bool)
                if has_skp:
                    is_f_skip_c |= skp_arr[fast_en_c:en_c] > 0
                if has_oad:
                    is_f_oad_c = (oad_arr[fast_en_c:en_c] > 0) & (~is_f_skip_c)
                else:
                    is_f_oad_c = np.zeros(n_fut_c, dtype=bool)
                is_f_pos_cand_c = (~is_f_skip_c) & (~is_f_oad_c)
                if not is_f_pos_cand_c.any():
                    continue

                fut_arts_c = artist_id_arr[fast_en_c:en_c]
                hist_artists_c = set(artist_id_arr[st_c:fast_en_c].tolist())
                cand_pos_c: list[int] = []
                cand_pos_w_c: list[float] = []
                pos_seen_c: set[int] = set()
                pos_arts_l = fut_arts_c[is_f_pos_cand_c].tolist()
                pos_items_l = fut_items_c[is_f_pos_cand_c].tolist()
                if has_cet:
                    pos_cet_l = cet_arr[fast_en_c:en_c][is_f_pos_cand_c].tolist()
                    for fa, fi, fc in zip(pos_arts_l, pos_items_l, pos_cet_l):
                        if fa in hist_artists_c or fi in pos_seen_c:
                            continue
                        pos_seen_c.add(fi)
                        cand_pos_c.append(fi)
                        cand_pos_w_c.append(1.5 if fc >= 2 else 1.0)
                        if len(cand_pos_c) >= Kc:
                            break
                else:
                    for fa, fi in zip(pos_arts_l, pos_items_l):
                        if fa in hist_artists_c or fi in pos_seen_c:
                            continue
                        pos_seen_c.add(fi)
                        cand_pos_c.append(fi)
                        cand_pos_w_c.append(1.0)
                        if len(cand_pos_c) >= Kc:
                            break
                if cand_pos_c:
                    return (
                        (
                            st_c,
                            en_c,
                            fast_st_c,
                            fast_en_c,
                            t_cut_c,
                            cand_pos_c,
                            cand_pos_w_c,
                            pos_seen_c,
                            fut_items_c,
                            is_f_oad_c,
                            is_f_skip_c,
                        ),
                        t_cut_first,
                    )
            return None, t_cut_first

        n_train_u = int(self.train_users.size)
        for bi in range(B):
            u_orig = int(users[bi])
            u = u_orig
            st_0 = int(user_ptr[u_orig])
            en_0 = int(user_ptr[u_orig + 1])
            t_cut_0 = int(g.integers(2, max(3, en_0 - st_0 - 1)))
            found, _ = _find_genuine_split(u, first_cut_override=t_cut_0)
            if found is None and max_user_retries > 0:
                if used_users is None:
                    used_users = {int(x) for x in users.tolist()}
                for _ in range(max_user_retries):
                    if len(used_users) >= n_train_u:
                        break
                    start_idx = int(retry_rng.integers(0, n_train_u))
                    u_alt = int(self.train_users[start_idx])
                    if u_alt in used_users:
                        found_alt = False
                        for off in range(1, n_train_u):
                            cand_u = int(self.train_users[(start_idx + off) % n_train_u])
                            if cand_u not in used_users:
                                u_alt = cand_u
                                found_alt = True
                                break
                        if not found_alt:
                            break
                    used_users.add(u_alt)
                    found, _ = _find_genuine_split(u_alt)
                    if found is not None:
                        u = u_alt
                        break
            has_genuine_pos = found is not None
            if found is None:
                # Fail-closed guard: NEVER poison positives with a seen-artist / skip / OAD fallback!
                # Reuse (u_orig, t_cut_0) with pos_valid left all-False so causal history and future
                # OAD/skip negative metadata remain strictly deterministic & leak-free.
                fallback_drops += 1
                st = st_0
                en = en_0
                t_cut = t_cut_0
                fast_st = max(st, st + t_cut - Lf)
                fast_en = st + t_cut
                fut_items = item_idx_arr[fast_en:en]
                n_fut = int(fut_items.size)
                if has_et:
                    is_f_skip = et_arr[fast_en:en] <= -2
                else:
                    is_f_skip = np.zeros(n_fut, dtype=bool)
                if has_skp:
                    is_f_skip |= skp_arr[fast_en:en] > 0
                if has_oad:
                    is_f_oad = (oad_arr[fast_en:en] > 0) & (~is_f_skip)
                else:
                    is_f_oad = np.zeros(n_fut, dtype=bool)
                cand_pos = []
                cand_pos_w = []
                pos_seen = set()
            else:
                st, en, fast_st, fast_en, _t_cut, cand_pos, cand_pos_w, pos_seen, fut_items, is_f_oad, is_f_skip = found
            n_fast = fast_en - fast_st

            it_f = item_idx_arr[fast_st:fast_en]
            dt_f = dt_arr[fast_st:fast_en]
            sb_f = sb_arr[fast_st:fast_en]
            cp_f = cp_src[fast_st:fast_en]
            fb_f = fb_arr[fast_st:fast_en] if has_fb else None

            h_idx[bi, :n_fast] = it_f
            h_mask[bi, :n_fast] = True
            if np.isfinite(dt_f).all():
                np.maximum(dt_f, 0.0, out=h_dt[bi, :n_fast])
            else:
                h_dt[bi, :n_fast] = np.maximum(np.nan_to_num(dt_f.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            np.cumsum(sb_f > 0, out=h_sess[bi, :n_fast])
            if np.isfinite(cp_f).all():
                np.clip(cp_f, 0.0, 1.0, out=h_comp[bi, :n_fast])
            else:
                h_comp[bi, :n_fast] = np.clip(np.nan_to_num(cp_f.astype(np.float32, copy=False), nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)

            # Real graded engagement signals strictly causal wrt fast_en
            if has_plays:
                plays_f = np.maximum(plays_arr[fast_st:fast_en], 1)
            else:
                # W1 audit_11 F1: compute global causal play counts from user start `st` (not truncated `fast_st`)
                plays_f = np.empty(n_fast, dtype=np.int64)
                seen_cnt: dict[int, int] = {}
                if fast_st > st:
                    for tid_pre in item_idx_arr[st:fast_st].tolist():
                        seen_cnt[tid_pre] = seen_cnt.get(tid_pre, 0) + 1
                for ti, tid in enumerate(it_f.tolist()):
                    c_tid = seen_cnt.get(tid, 0) + 1
                    seen_cnt[tid] = c_tid
                    plays_f[ti] = c_tid
            h_plays[bi, :n_fast] = plays_f

            cet_f = cet_arr[fast_st:fast_en] if has_cet else None
            ras_f = ras_arr[fast_st:fast_en] if has_ras else None
            stk_f = stk_arr[fast_st:fast_en] if has_stk else None

            # Strictly causal 4-tier assignment (ZERO future lookahead; NEVER reads one_and_done_flag!):
            #   -2 (SKIP): explicit hate (fb < 0) / causal_engagement_tier <= -2 /
            #              interior rapid_advance_skip_flag[t+1] (strictly < n_fast - 1; masked at last pos!)
            #   -1 (ONE_AND_DONE): causal_engagement_tier == -1 or strictly causal low-completion single play
            #   +2 (STICKY): causal_engagement_tier >= 2 or causal sticky_flag == 1 or plays_so_far_track >= 3 or fb > 0
            #   +1 (EXPLORATORY): remaining valid plays
            # Note: retrospective 90-day `one_and_done_flag` is kept STRICTLY on future targets (`fut_oad`).
            tier_f = h_tier[bi, :n_fast]
            tier_f.fill(ENGAGEMENT_TIER_EXPLORATORY)
            is_sticky = plays_f >= 3
            if fb_f is not None:
                is_sticky |= fb_f > 0
            if cet_f is not None:
                is_sticky |= cet_f >= 2
            if stk_f is not None:
                is_sticky |= stk_f > 0
            tier_f[is_sticky] = ENGAGEMENT_TIER_STICKY

            is_causal_oad = (cp_f < 0.50) & (plays_f == 1)
            if cet_f is not None:
                is_causal_oad |= cet_f == -1
            tier_f[is_causal_oad & (~is_sticky)] = ENGAGEMENT_TIER_ONE_AND_DONE

            is_skip = (fb_f < 0) if fb_f is not None else np.zeros(n_fast, dtype=bool)
            if cet_f is not None:
                is_skip |= cet_f <= -2
            # Interior positions [0 .. n_fast - 2] may safely read next-timestamp rapid_advance_skip_flag[t+1]
            # (= prev_is_skip_proxy[t+1] == is_skip_proxy[t]) because ts[t+1] is strictly inside [fast_st, fast_en)!
            # The final history token `n_fast - 1` is strictly masked and NEVER peeks at ts[fast_en].
            if n_fast >= 2:
                if ras_f is not None:
                    interior_skip = ras_f[1:] > 0
                else:
                    interior_skip = cp_f[:-1] < 0.30
                is_skip[:-1] |= interior_skip
                h_skip_proxy[bi, : n_fast - 1] = interior_skip
            tier_f[is_skip] = ENGAGEMENT_TIER_SKIP

            # Slow memory bank: top-Ls unique tracks across user's ENTIRE causal history [st:fast_en)
            # (strictly causal <= fast_en, exact train-vs-eval parity with ug1k & bench_p6!)
            if fast_en > st:
                slow_items = item_idx_arr[st:fast_en]
                n_hist_tot = int(slow_items.size)
                # Compute last-seen causal position per unique item via reversed return_index
                uniq, inv_s, cnts = np.unique(slow_items, return_inverse=True, return_counts=True)
                last_pos = np.zeros(uniq.size, dtype=np.int64)
                last_pos[inv_s] = np.arange(n_hist_tot, dtype=np.int64)
                if cnts.size > Ls:
                    order = np.argsort(-cnts)[:Ls]
                else:
                    order = np.argsort(-cnts)
                u_sel = uniq[order]
                c_sel = cnts[order]
                r_sel = (last_pos[order].astype(np.float32) + 1.0) / float(max(n_hist_tot, 1))
                n_s = int(u_sel.size)
                s_idx[bi, :n_s] = u_sel
                s_mask[bi, :n_s] = True
                s_plays[bi, :n_s] = c_sel
                s_sticky[bi, :n_s] = (c_sel >= 3).astype(np.float32)
                s_rec[bi, :n_s] = r_sel

                # Collect user's seen history artists (strictly causal) + positive target artists for FN masking
                u_seen_arts = np.unique(artist_id_arr[st:fast_en])
                u_seen_arts = u_seen_arts[u_seen_arts >= 0]
                if u_seen_arts.size > 0:
                    k_e = min(int(u_seen_arts.size), excl_art_cap)
                    excl_arts[bi, :k_e] = u_seen_arts[:k_e]

            if has_genuine_pos:
                n_p = len(cand_pos)
                pos_items[bi, :n_p] = cand_pos
                pos_valid[bi, :n_p] = True
                pos_weights[bi, :n_p] = cand_pos_w

            if is_f_oad.any():
                cand_oad: list[int] = []
                oad_seen: set[int] = set()
                for fi in fut_items[is_f_oad].tolist():
                    if fi not in oad_seen and fi not in pos_seen:
                        oad_seen.add(fi)
                        cand_oad.append(fi)
                        if len(cand_oad) >= Kn:
                            break
                if cand_oad:
                    oad_neg_items[bi, : len(cand_oad)] = cand_oad
                    oad_neg_valid[bi, : len(cand_oad)] = True

            if is_f_skip.any():
                cand_skip: list[int] = []
                skip_seen: set[int] = set()
                for fi in fut_items[is_f_skip].tolist():
                    if fi not in skip_seen and fi not in pos_seen:
                        skip_seen.add(fi)
                        cand_skip.append(fi)
                        if len(cand_skip) >= Kn:
                            break
                if cand_skip:
                    skip_neg_items[bi, : len(cand_skip)] = cand_skip
                    skip_neg_valid[bi, : len(cand_skip)] = True

        self.last_batch_fallback_drops = fallback_drops

        # Shared candidate pool: all batch positives/hard-negs + n_shared_negs train-only random negatives
        extra_negs = g.choice(self._train_items, size=self.n_shared_negs, replace=True)
        return {
            "h_idx": h_idx,
            "h_mask": h_mask,
            "h_tier": h_tier,
            "h_dt": h_dt,
            "h_sess": h_sess,
            "h_plays": h_plays,
            "h_comp": h_comp,
            "h_is_skip_proxy": h_skip_proxy,
            "s_idx": s_idx,
            "s_mask": s_mask,
            "s_plays": s_plays,
            "s_sticky": s_sticky,
            "s_rec": s_rec,
            "exclude_artist_ids": excl_arts,
            "pos_items": pos_items,
            "pos_valid": pos_valid,
            "pos_weights": pos_weights,
            "oad_neg_items": oad_neg_items,
            "oad_neg_valid": oad_neg_valid,
            "skip_neg_items": skip_neg_items,
            "skip_neg_valid": skip_neg_valid,
            "extra_negs": extra_negs.astype(np.int64),
        }


# ---------------------------------------------------------------------------
# 4b. Real Audio / Pre-Extracted Embedding Stores + Static-U Batch Packer
# ---------------------------------------------------------------------------


class PreExtractedV3EmbeddingStore:
    """Read-only store of pre-extracted `EncoderV3` (or `#622b`) track embeddings for Phase-1 HSTU warmup.

    Supports either a directory containing read-only `.npy` memmaps (`aspects.npy` `(N, 8, Da)`,
    optional `arc_tokens.npy` `(N, K_s, Da)`, `dynamics_16.npy` `(N, 16)`) OR a `.npz` / `.pt` file.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        n_aspects: int = 8,
        d_aspect: int = 256,
        n_arc_tokens: int = 4,
        dynamics_dim: int = 16,
        apply_p01_zca: bool = False,
        whiten_eps_ratio: float = 0.02,
        fit_item_ids: np.ndarray | None = None,
        aspect_zca_state: dict[str, Any] | None = None,
        expected_v3_init_sha256: str | None = None,
    ):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Pre-extracted embedding store not found: {self.path}")
        self.n_aspects = int(n_aspects)
        self.d_aspect = int(d_aspect)
        self.n_arc_tokens = int(n_arc_tokens)
        self.dynamics_dim = int(dynamics_dim)

        self.aspects: np.ndarray | None = None
        self.arc_tokens: np.ndarray | None = None
        self.dynamics_16: np.ndarray | None = None
        self.aspect_zca_state: dict[str, Any] | None = None
        self.store_meta: dict[str, Any] | None = None
        self.v3_init_sha256: str | None = None
        store_zca_baked = False
        store_sidecar_zca: dict[str, Any] | None = None

        if self.path.is_dir():
            meta_p = self.path / "store_meta.json"
            if meta_p.is_file():
                meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                if not isinstance(meta_obj, dict):
                    raise ValueError(f"FAIL-CLOSED: {meta_p} must contain a JSON object")
                self.store_meta = meta_obj
                raw_sha = meta_obj.get("v3_init_sha256")
                if isinstance(raw_sha, str) and raw_sha.strip():
                    self.v3_init_sha256 = _normalize_sha256(
                        raw_sha,
                        label=f"{meta_p} v3_init_sha256",
                    )
            asp_p = self.path / "aspects.npy"
            if not asp_p.is_file():
                raise FileNotFoundError(f"Missing aspects.npy in {self.path}")
            self.aspects = np.load(asp_p, mmap_mode="r")
            arc_p = self.path / "arc_tokens.npy"
            dyn_p = self.path / "dynamics_16.npy"
            if arc_p.is_file():
                self.arc_tokens = np.load(arc_p, mmap_mode="r")
            if dyn_p.is_file():
                self.dynamics_16 = np.load(dyn_p, mmap_mode="r")
            baked_p = self.path / "aspect_zca_enabled.npy"
            if baked_p.is_file():
                store_zca_baked = bool(np.asarray(np.load(baked_p)).item())
            mu_p = self.path / "zca_mu.npy"
            mat_p = self.path / "zca_mat.npy"
            if mu_p.is_file() and mat_p.is_file():
                store_sidecar_zca = {
                    "mu": torch.from_numpy(np.asarray(np.load(mu_p), dtype=np.float32)),
                    "mat": torch.from_numpy(np.asarray(np.load(mat_p), dtype=np.float32)),
                    "enabled": True,
                }
        elif self.path.suffix == ".npz":
            z = np.load(self.path)
            if "aspects" in z:
                self.aspects = np.asarray(z["aspects"], dtype=np.float32)
            elif "embeddings" in z:
                self.aspects = self._expand_flat_embeddings(np.asarray(z["embeddings"], dtype=np.float32))
            else:
                raise KeyError(f"NPZ {self.path} must contain 'aspects' or 'embeddings'")
            if "arc_tokens" in z:
                self.arc_tokens = np.asarray(z["arc_tokens"], dtype=np.float32)
            if "dynamics_16" in z:
                self.dynamics_16 = np.asarray(z["dynamics_16"], dtype=np.float32)
            if "aspect_zca_enabled" in z.files:
                store_zca_baked = bool(np.asarray(z["aspect_zca_enabled"]).item())
            if "zca_mu" in z and "zca_mat" in z:
                store_sidecar_zca = {
                    "mu": torch.from_numpy(np.asarray(z["zca_mu"], dtype=np.float32)),
                    "mat": torch.from_numpy(np.asarray(z["zca_mat"], dtype=np.float32)),
                    "enabled": True,
                }
            if "v3_init_sha256" in z.files:
                raw_sha = str(np.asarray(z["v3_init_sha256"]).item()).strip()
                if raw_sha:
                    self.v3_init_sha256 = _normalize_sha256(raw_sha, label=f"{self.path} v3_init_sha256")
        else:
            def _to_f32_numpy(val: Any) -> np.ndarray:
                if isinstance(val, torch.Tensor):
                    return val.detach().float().cpu().numpy()
                return np.asarray(val, dtype=np.float32)

            payload = torch.load(self.path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                if "aspects" in payload:
                    self.aspects = _to_f32_numpy(payload["aspects"])
                elif "embeddings" in payload:
                    self.aspects = self._expand_flat_embeddings(_to_f32_numpy(payload["embeddings"]))
                else:
                    raise KeyError(f"Checkpoint {self.path} must contain 'aspects' or 'embeddings'")
                if "arc_tokens" in payload:
                    self.arc_tokens = _to_f32_numpy(payload["arc_tokens"])
                if "dynamics_16" in payload:
                    self.dynamics_16 = _to_f32_numpy(payload["dynamics_16"])
                if "aspect_zca_enabled" in payload:
                    store_zca_baked = bool(payload["aspect_zca_enabled"])
                if "zca_mu" in payload and "zca_mat" in payload:
                    store_sidecar_zca = {
                        "mu": torch.from_numpy(_to_f32_numpy(payload["zca_mu"])),
                        "mat": torch.from_numpy(_to_f32_numpy(payload["zca_mat"])),
                        "enabled": True,
                    }
                if isinstance(payload.get("v3_init_sha256"), str) and payload["v3_init_sha256"].strip():
                    self.v3_init_sha256 = _normalize_sha256(
                        payload["v3_init_sha256"],
                        label=f"{self.path} v3_init_sha256",
                    )
            else:
                raise TypeError(f"Unsupported pre-extracted embedding format at {self.path}")

        if expected_v3_init_sha256 is not None and str(expected_v3_init_sha256).strip():
            exp_sha = _normalize_sha256(expected_v3_init_sha256, label="expected_v3_init_sha256")
            if self.v3_init_sha256 is None:
                raise ValueError(
                    f"FAIL-CLOSED: PreExtractedV3EmbeddingStore at {self.path} is missing v3_init_sha256 "
                    f"(expected {exp_sha} in store_meta.json); refusing to train Phase-1 on unverified aspect basis."
                )
            if self.v3_init_sha256 != exp_sha:
                raise ValueError(
                    f"FAIL-CLOSED: PreExtractedV3EmbeddingStore v3_init_sha256 mismatch at {self.path} "
                    f"({self.v3_init_sha256} != {exp_sha}); refusing to train Phase-1 on mismatched aspect basis."
                )

        assert self.aspects is not None
        if self.aspects.ndim != 3 or int(self.aspects.shape[1]) != self.n_aspects or int(self.aspects.shape[2]) != self.d_aspect:
            raise ValueError(
                f"Expected aspects shape (N, {self.n_aspects}, {self.d_aspect}), got {tuple(self.aspects.shape)}"
            )
        self.n_items = int(self.aspects.shape[0])
        self.aspect_zca_baked = bool(store_zca_baked)
        # w2_audit_er_02 fix:
        # - If store aspects are already ZCA-baked (`aspect_zca_enabled=True`), NEVER double-whiten.
        # - Otherwise, prefer explicit checkpoint `aspect_zca_state` on resume, else sidecar `zca_mu`/`zca_mat`,
        #   and ALWAYS apply it to `self.aspects` so training & online ug1k gate share identical geometry!
        if store_zca_baked:
            if store_sidecar_zca is not None:
                self.aspect_zca_state = store_sidecar_zca
        else:
            chosen_zca: dict[str, Any] | None = None
            if (
                isinstance(aspect_zca_state, dict)
                and aspect_zca_state.get("enabled", True)
                and "mu" in aspect_zca_state
                and "mat" in aspect_zca_state
            ):
                chosen_zca = aspect_zca_state
            elif store_sidecar_zca is not None:
                chosen_zca = store_sidecar_zca
            if chosen_zca is not None:
                mu_z = torch.as_tensor(chosen_zca["mu"], dtype=torch.float32).detach().cpu().numpy()
                mat_z = torch.as_tensor(chosen_zca["mat"], dtype=torch.float32).detach().cpu().numpy()
                self.aspects = apply_aspect_p01_zca(self.aspects, mu_z, mat_z)
                self.aspect_zca_state = {
                    "mu": torch.from_numpy(mu_z.copy()),
                    "mat": torch.from_numpy(mat_z.copy()),
                    "eps_ratio": float(chosen_zca.get("eps_ratio", whiten_eps_ratio)),
                    "enabled": True,
                }
            elif apply_p01_zca:
                fit_idx = None
                if fit_item_ids is not None:
                    fi = np.asarray(fit_item_ids, dtype=np.int64)
                    fit_idx = fi[(fi >= 0) & (fi < self.n_items)]
                mu_z, mat_z = fit_aspect_p01_zca(self.aspects, eps_ratio=float(whiten_eps_ratio), fit_indices=fit_idx)
                self.aspects = apply_aspect_p01_zca(self.aspects, mu_z, mat_z)
                self.aspect_zca_state = {
                    "mu": torch.from_numpy(mu_z),
                    "mat": torch.from_numpy(mat_z),
                    "eps_ratio": float(whiten_eps_ratio),
                    "enabled": True,
                }

    def _expand_flat_embeddings(self, emb: np.ndarray) -> np.ndarray:
        N, D = emb.shape
        out = np.zeros((N, self.n_aspects, self.d_aspect), dtype=np.float32)
        d_use = min(D, self.d_aspect)
        norms = np.linalg.norm(emb[:, :d_use], axis=-1, keepdims=True)
        normed = np.where(norms > 1e-6, emb[:, :d_use] / np.maximum(norms, 1e-6), 0.0)
        for a in range(self.n_aspects):
            out[:, a, :d_use] = normed
        return out

    def fetch_features(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
    ) -> TrackV3Features:
        assert self.aspects is not None
        ids = np.asarray(item_ids, dtype=np.int64)
        vm = np.asarray(valid_mask, dtype=bool)
        if np.any(vm):
            v_ids = ids[vm]
            if int(v_ids.min()) < 0 or int(v_ids.max()) >= self.n_items:
                raise IndexError(f"item_idx out of bounds [0, {self.n_items}): min={v_ids.min()} max={v_ids.max()}")
        safe_ids = np.where(vm, ids, 0)
        asp = np.array(self.aspects[safe_ids], dtype=np.float32, copy=True)
        asp[~vm] = 0.0
        if self.arc_tokens is not None:
            arc = np.array(self.arc_tokens[safe_ids], dtype=np.float32, copy=True)
            arc[~vm] = 0.0
        else:
            arc = np.repeat(asp.mean(axis=1, keepdims=True), self.n_arc_tokens, axis=1)
        if self.dynamics_16 is not None:
            dyn = np.array(self.dynamics_16[safe_ids], dtype=np.float32, copy=True)
            dyn[~vm] = 0.0
        else:
            dyn = np.zeros((len(ids), self.dynamics_dim), dtype=np.float32)
        return TrackV3Features(
            aspects=torch.from_numpy(asp).to(device=device),
            arc_tokens=torch.from_numpy(arc).to(device=device),
            dynamics_16=torch.from_numpy(dyn).to(device=device),
        )


class RawAudioWindowStore:
    """Unified read-only multi-window audio store supporting `memmap_fp16`, `on_the_fly`, and `sharded_u8`.

    Transparently dispatches on `window_store_meta.json` (`storage_mode` / `window_storage_mode`) or
    legacy flat `window_feats.npy`, exposing identical `.n_slots`, `.n_items`, `.item_to_slot`,
    `.has_vocal_teachers`, `.content_hash`, and `.fetch_windows(..., by_slot=...)` across all modes.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        vocal_dim: int = 2048,
        vocal_teacher_dir: str | Path | None = None,
        local_tar_root: str | Path | None = None,
        max_decode_s: float | None = None,
    ):
        self.shard_dir = Path(shard_dir)
        if not self.shard_dir.is_dir():
            raise FileNotFoundError(f"Raw audio shard directory not found: {self.shard_dir}")
        self.vocal_teacher_dir = Path(vocal_teacher_dir) if vocal_teacher_dir else self.shard_dir

        meta_p = self.shard_dir / "window_store_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        raw_mode = str(self.meta.get("storage_mode") or self.meta.get("window_storage_mode") or "").strip()
        if not raw_mode:
            if (self.shard_dir / "window_feats.npy").is_file():
                raw_mode = "memmap_fp16"
            elif (self.shard_dir / "window_index.json").is_file():
                raw_mode = "on_the_fly"
            elif (self.shard_dir / "shards").is_dir():
                raw_mode = "sharded_u8"
            else:
                raw_mode = "memmap_fp16"
        if raw_mode not in ("memmap_fp16", "on_the_fly", "sharded_u8"):
            raise ValueError(f"Unsupported RawAudioWindowStore storage_mode={raw_mode!r} in {self.shard_dir}")

        self.storage_mode = raw_mode
        self.vocal_dim = int(vocal_dim)
        self._backend: OnTheFlyTarWindowStore | ShardedCompactWindowStore | None = None

        if raw_mode == "on_the_fly":
            backend = OnTheFlyTarWindowStore(
                self.shard_dir,
                vocal_dim=self.vocal_dim,
                vocal_teacher_dir=self.vocal_teacher_dir,
                local_tar_root=local_tar_root,
                max_decode_s=max_decode_s,
            )
            self._backend = backend
            self.window_feats = None
            self.window_aux = None
            self.window_mask = None
            self.n_slots = backend.n_slots
            self.n_items = backend.n_items
            self.max_windows = backend.max_windows
            self.t_frames = backend.t_frames
            self.item_to_slot = backend.item_to_slot
            self.max_item_id = backend.max_item_id
            self.vocal_teacher_emb = backend.vocal_teacher_emb
            self.vocal_teacher_mask = backend.vocal_teacher_mask
            self.vocal_teacher_weight = backend.vocal_teacher_weight
            self.has_vocal_teachers = backend.has_vocal_teachers
            self.content_hash = backend.content_hash
            return

        if raw_mode == "sharded_u8":
            backend_u8 = ShardedCompactWindowStore(
                self.shard_dir,
                vocal_dim=self.vocal_dim,
                vocal_teacher_dir=self.vocal_teacher_dir,
            )
            self._backend = backend_u8
            self.window_feats = None
            self.window_aux = None
            self.window_mask = None
            self.n_slots = backend_u8.n_slots
            self.n_items = backend_u8.n_items
            self.max_windows = backend_u8.max_windows
            self.t_frames = backend_u8.t_frames
            self.item_to_slot = backend_u8.item_to_slot
            self.max_item_id = backend_u8.max_item_id
            self.vocal_teacher_emb = backend_u8.vocal_teacher_emb
            self.vocal_teacher_mask = backend_u8.vocal_teacher_mask
            self.vocal_teacher_weight = backend_u8.vocal_teacher_weight
            self.has_vocal_teachers = backend_u8.has_vocal_teachers
            self.content_hash = backend_u8.content_hash
            return

        for req in ("window_feats.npy", "window_aux.npy", "window_mask.npy"):
            if not (self.shard_dir / req).is_file():
                raise FileNotFoundError(f"Missing required audio shard file: {self.shard_dir / req}")
        self.window_feats = np.load(self.shard_dir / "window_feats.npy", mmap_mode="r")
        self.window_aux = np.load(self.shard_dir / "window_aux.npy", mmap_mode="r")
        self.window_mask = np.load(self.shard_dir / "window_mask.npy", mmap_mode="r")
        self.n_slots = int(self.window_feats.shape[0])
        self.n_items = self.n_slots
        self.max_windows = int(self.window_feats.shape[1])
        self.t_frames = int(self.window_feats.shape[3])

        slot_p = self.shard_dir / "item_to_slot.npy"
        raw_slot = np.load(slot_p, mmap_mode="r") if slot_p.is_file() else None
        self.item_to_slot = validate_item_to_slot(raw_slot, n_slots=self.n_slots)
        self.max_item_id = int(self.item_to_slot.shape[0]) if self.item_to_slot is not None else self.n_slots
        (
            self.vocal_teacher_emb,
            self.vocal_teacher_mask,
            self.vocal_teacher_weight,
            self.has_vocal_teachers,
        ) = load_vocal_teacher_arrays(
            self.vocal_teacher_dir, n_slots=self.n_slots, expected_dim=self.vocal_dim
        )
        self.content_hash = compute_window_store_content_hash(
            self.shard_dir,
            storage_mode="memmap_fp16",
            n_slots=self.n_slots,
            max_windows=self.max_windows,
            item_to_slot=self.item_to_slot,
            window_feats_shape=tuple(self.window_feats.shape),
            window_feats_dtype=self.window_feats.dtype,
            window_aux_shape=tuple(self.window_aux.shape),
            window_aux_dtype=self.window_aux.dtype,
        )
        expected_hash = str(self.meta.get("content_hash") or "").strip()
        if expected_hash and self.content_hash != expected_hash:
            raise ValueError(
                f"FAIL-CLOSED: memmap_fp16 window_store_meta.json content_hash mismatch: "
                f"meta={expected_hash[:12]} != computed={self.content_hash[:12]}"
            )

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()

    def fetch_windows(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
        keep_windows_on_host: bool = False,
        window_dtype: torch.dtype | None = None,
        by_slot: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        if self._backend is not None:
            return self._backend.fetch_windows(
                item_ids,
                valid_mask,
                device=device,
                keep_windows_on_host=keep_windows_on_host,
                window_dtype=window_dtype,
                by_slot=by_slot,
            )

        safe_slots, vm = resolve_slots_for_fetch(
            item_ids,
            valid_mask,
            n_slots=self.n_slots,
            max_item_id=self.max_item_id,
            item_to_slot=self.item_to_slot,
            by_slot=by_slot,
        )
        assert self.window_feats is not None and self.window_aux is not None and self.window_mask is not None
        # MFU fix: when source memmap is fp16 and target is bf16/fp16/None, keep the host gather
        # in np.float16 (kills the 4.25 GB transient fp32 host copy at U=1024!) and cast directly
        # fp16 -> bf16 in PyTorch; never downcast float32 source -> np.float16 when targeting bf16.
        src_is_fp16 = (self.window_feats.dtype == np.float16) and (self.window_aux.dtype == np.float16)
        use_fp16_np = (window_dtype == torch.float16) or (
            src_is_fp16 and window_dtype in (None, torch.bfloat16)
        )
        np_dt = np.float16 if use_fp16_np else np.float32
        wf = np.array(self.window_feats[safe_slots], dtype=np_dt, copy=True)
        wa = np.array(self.window_aux[safe_slots], dtype=np_dt, copy=True)
        wm = np.array(self.window_mask[safe_slots], dtype=bool, copy=True)
        wf[~vm] = 0.0
        wa[~vm] = 0.0
        wm[~vm] = False
        win_dev = torch.device("cpu") if keep_windows_on_host else device
        t_wf = torch.from_numpy(wf)
        t_wa = torch.from_numpy(wa)
        if window_dtype is not None:
            t_wf = t_wf.to(dtype=window_dtype)
            t_wa = t_wa.to(dtype=window_dtype)

        t_ve, t_vm, t_vw = fetch_vocal_teacher_tensors(
            safe_slots,
            vm,
            has_vocal_teachers=self.has_vocal_teachers,
            vocal_teacher_emb=self.vocal_teacher_emb,
            vocal_teacher_mask=self.vocal_teacher_mask,
            vocal_teacher_weight=self.vocal_teacher_weight,
            device=win_dev,
        )

        return {
            "window_feats": t_wf.to(device=win_dev),
            "window_aux": t_wa.to(device=win_dev),
            "window_mask": torch.from_numpy(wm).to(device=win_dev),
            "vocal_teacher_emb": t_ve,
            "vocal_teacher_mask": t_vm,
            "vocal_teacher_weight": t_vw,
        }


def open_raw_audio_window_store(
    store_dir: str | Path,
    *,
    vocal_dim: int = 2048,
    vocal_teacher_dir: str | Path | None = None,
    local_tar_root: str | Path | None = None,
    max_decode_s: float | None = None,
) -> RawAudioWindowStore:
    """Unified factory opening `memmap_fp16`, `on_the_fly`, or `sharded_u8` window stores cleanly."""
    return RawAudioWindowStore(
        store_dir,
        vocal_dim=vocal_dim,
        vocal_teacher_dir=vocal_teacher_dir,
        local_tar_root=local_tar_root,
        max_decode_s=max_decode_s,
    )


class DeterministicHashAudioStore:
    """Deterministic item-ID-seeded audio/embedding store used ONLY when no on-disk audio shard is provided.

    Lets real `--mega-shard-dir` pipelines run end-to-end CPU smoke verification directly against
    `outputs/wave0_multi_source_mega/shards/` before multi-window audio shards are staged on TPU.
    """

    def __init__(
        self,
        *,
        n_aspects: int = 8,
        d_aspect: int = 256,
        n_arc_tokens: int = 4,
        dynamics_dim: int = 16,
        max_windows: int = 6,
        t_frames: int = 36,
        vocal_dim: int = 2048,
        seed: int = 1337,
    ):
        self.n_aspects = int(n_aspects)
        self.d_aspect = int(d_aspect)
        self.n_arc_tokens = int(n_arc_tokens)
        self.dynamics_dim = int(dynamics_dim)
        self.max_windows = int(max_windows)
        self.t_frames = int(t_frames)
        self.vocal_dim = int(vocal_dim)
        self.seed = int(seed)

    def fetch_features(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
    ) -> TrackV3Features:
        U = int(len(item_ids))
        asp = np.zeros((U, self.n_aspects, self.d_aspect), dtype=np.float32)
        arc = np.zeros((U, self.n_arc_tokens, self.d_aspect), dtype=np.float32)
        dyn = np.zeros((U, self.dynamics_dim), dtype=np.float32)
        for i, (tid, ok) in enumerate(zip(item_ids.tolist(), valid_mask.tolist(), strict=True)):
            if not ok:
                continue
            g = np.random.default_rng((int(tid) * 2654435761 + self.seed) & 0xFFFFFFFF)
            a = g.standard_normal((self.n_aspects, self.d_aspect), dtype=np.float32)
            a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)
            r = g.standard_normal((self.n_arc_tokens, self.d_aspect), dtype=np.float32)
            r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
            asp[i] = a
            arc[i] = r
            dyn[i] = g.standard_normal((self.dynamics_dim,), dtype=np.float32) * 0.5
        return TrackV3Features(
            aspects=torch.from_numpy(asp).to(device=device),
            arc_tokens=torch.from_numpy(arc).to(device=device),
            dynamics_16=torch.from_numpy(dyn).to(device=device),
        )

    def fetch_windows(
        self,
        item_ids: np.ndarray,
        valid_mask: np.ndarray,
        *,
        device: torch.device,
        keep_windows_on_host: bool = False,
        window_dtype: torch.dtype | None = None,
        by_slot: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        _ = by_slot
        U = int(len(item_ids))
        use_fp16_np = window_dtype == torch.float16
        np_dt = np.float16 if use_fp16_np else np.float32
        wf = np.zeros((U, self.max_windows, 240, self.t_frames), dtype=np_dt)
        wa = np.zeros((U, self.max_windows, self.t_frames, 4), dtype=np_dt)
        wm = np.zeros((U, self.max_windows), dtype=bool)
        for i, (tid, ok) in enumerate(zip(item_ids.tolist(), valid_mask.tolist(), strict=True)):
            if not ok:
                continue
            g = np.random.default_rng((int(tid) * 2654435761 + self.seed) & 0xFFFFFFFF)
            n_w = self.max_windows if (int(tid) % 2 == 0) else min(2, self.max_windows)
            wf[i, :n_w] = (g.standard_normal((n_w, 240, self.t_frames), dtype=np.float32) * 0.25).astype(np_dt)
            wa[i, :n_w] = (g.standard_normal((n_w, self.t_frames, 4), dtype=np.float32) * 0.25).astype(np_dt)
            wm[i, :n_w] = True
        win_dev = torch.device("cpu") if keep_windows_on_host else device
        t_wf = torch.from_numpy(wf)
        t_wa = torch.from_numpy(wa)
        if window_dtype is not None:
            t_wf = t_wf.to(dtype=window_dtype)
            t_wa = t_wa.to(dtype=window_dtype)
        return {
            "window_feats": t_wf.to(device=win_dev),
            "window_aux": t_wa.to(device=win_dev),
            "window_mask": torch.from_numpy(wm).to(device=win_dev),
            "vocal_teacher_emb": None,
            "vocal_teacher_mask": None,
            "vocal_teacher_weight": None,
        }


def pack_mega_batch_to_static_u(
    batch: dict[str, np.ndarray],
    *,
    u_static: int,
    c_live: int | None = None,
    device: torch.device | str = "cpu",
    item_artist_table: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pack variable-cardinality `MegaTasteGraphSampler` batch into 100% static-shape `[U_static]` tensors.

    Prioritizes positive targets -> hard negatives -> history -> slow memory -> shared negatives
    when capping at `u_static`, masking any overflow positions cleanly to `False` so every tensor
    shape fed to XLA is strictly invariant across steps.
    """
    U = int(u_static)
    h_idx = batch["h_idx"]
    h_mask = batch["h_mask"].copy()
    s_idx = batch["s_idx"]
    s_mask = batch["s_mask"].copy()
    pos_items = batch["pos_items"]
    pos_valid = batch["pos_valid"]
    pos_weights = batch["pos_weights"]
    oad_items = batch.get("oad_neg_items")
    oad_valid = batch.get("oad_neg_valid")
    skip_items = batch.get("skip_neg_items")
    skip_valid = batch.get("skip_neg_valid")
    extra_negs = batch["extra_negs"]

    B, Lf = h_idx.shape
    Ls = s_idx.shape[1]
    C = int(c_live) if c_live is not None else U
    C = max(1, min(C, U))

    # Build deterministic priority-ordered unique table up to U (vectorized C-speed NumPy).
    # Priority: positives -> hard negatives -> history -> slow memory -> shared negatives
    # (extra_negs only fill remaining slots up to U_static so real user history is never evicted!)
    parts: list[np.ndarray] = [np.asarray(pos_items[pos_valid], dtype=np.int64)]
    if oad_items is not None and oad_valid is not None:
        parts.append(np.asarray(oad_items[oad_valid], dtype=np.int64))
    if skip_items is not None and skip_valid is not None:
        parts.append(np.asarray(skip_items[skip_valid], dtype=np.int64))
    parts.append(np.asarray(h_idx[h_mask], dtype=np.int64))
    parts.append(np.asarray(s_idx[s_mask], dtype=np.int64))
    n_non_extra_raw = sum(int(p.size) for p in parts)
    parts.append(np.asarray(extra_negs, dtype=np.int64).reshape(-1))
    all_ids = np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)

    unique_ids = np.zeros((U,), dtype=np.int64)
    unique_valid = np.zeros((U,), dtype=bool)
    n_extra_negs_kept = 0
    if all_ids.size > 0:
        _, first_idx = np.unique(all_ids, return_index=True)
        first_idx.sort()
        kept_idx = first_idx[:U]
        kept = all_ids[kept_idx]
        n_kept = int(kept.size)
        # P1-3: exact count of uniform extra_negs that survived into the C live candidate slots
        n_extra_negs_kept = int(np.sum(kept_idx[: min(C, n_kept)] >= n_non_extra_raw))
        unique_ids[:n_kept] = kept
        unique_valid[:n_kept] = True
        sort_ord = np.argsort(kept)
        sorted_kept = kept[sort_ord]
    else:
        n_kept = 0
        sort_ord = np.empty((0,), dtype=np.int64)
        sorted_kept = np.empty((0,), dtype=np.int64)

    def _lookup_local(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if n_kept == 0 or ids.size == 0:
            return np.zeros(ids.shape, dtype=np.int64), np.zeros(ids.shape, dtype=bool)
        pos = np.searchsorted(sorted_kept, ids)
        safe_pos = np.minimum(pos, n_kept - 1)
        hit = sorted_kept[safe_pos] == ids
        loc = np.where(hit, sort_ord[safe_pos], 0)
        return loc, hit

    # Remap history and slow memory into [0, U) (overflow masked False cleanly)
    h_local = np.zeros((B, Lf), dtype=np.int64)
    if np.any(h_mask):
        loc_h, hit_h = _lookup_local(h_idx[h_mask])
        h_local[h_mask] = loc_h
        h_mask[h_mask] = hit_h

    s_local = np.zeros((B, Ls), dtype=np.int64)
    if np.any(s_mask):
        loc_s, hit_s = _lookup_local(s_idx[s_mask])
        s_local[s_mask] = loc_s
        s_mask[s_mask] = hit_s

    # Shared live candidate pool: first C local slots (positives + hard negs + extra negs were registered first!)
    cand_local = np.arange(C, dtype=np.int64)
    pos_mask_live = np.zeros((B, C), dtype=bool)
    pos_weights_live = np.zeros((B, C), dtype=np.float32)
    oad_neg_mask_live = np.zeros((B, C), dtype=bool)
    skip_neg_mask_live = np.zeros((B, C), dtype=bool)

    if np.any(pos_valid):
        pr, pk = np.nonzero(pos_valid)
        p_loc, p_hit = _lookup_local(pos_items[pr, pk])
        keep_p = p_hit & (p_loc < C)
        if np.any(keep_p):
            pos_mask_live[pr[keep_p], p_loc[keep_p]] = True
            pos_weights_live[pr[keep_p], p_loc[keep_p]] = pos_weights[pr[keep_p], pk[keep_p]]
    if oad_items is not None and oad_valid is not None and np.any(oad_valid):
        or_, ok = np.nonzero(oad_valid)
        o_loc, o_hit = _lookup_local(oad_items[or_, ok])
        keep_o = o_hit & (o_loc < C)
        if np.any(keep_o):
            or_k, ol_k = or_[keep_o], o_loc[keep_o]
            not_pos = ~pos_mask_live[or_k, ol_k]
            oad_neg_mask_live[or_k[not_pos], ol_k[not_pos]] = True
    if skip_items is not None and skip_valid is not None and np.any(skip_valid):
        sr, sk = np.nonzero(skip_valid)
        sk_loc, sk_hit = _lookup_local(skip_items[sr, sk])
        keep_sk = sk_hit & (sk_loc < C)
        if np.any(keep_sk):
            sr_k, sl_k = sr[keep_sk], sk_loc[keep_sk]
            not_pos = ~pos_mask_live[sr_k, sl_k]
            skip_neg_mask_live[sr_k[not_pos], sl_k[not_pos]] = True

    # P0 collapse fix: mask each user's own history & slow-memory items out of their InfoNCE negative pool!
    # Without this, every user's ~24 own favorite history tracks act as hard negatives, actively repelling
    # q_pos[u] away from user u's listening history and into a user-independent global popularity attractor!
    self_exclude_mask_live = np.zeros((B, C), dtype=bool)
    if np.any(h_mask):
        hr, hk = np.nonzero(h_mask)
        hl = h_local[hr, hk]
        keep_h = hl < C
        if np.any(keep_h):
            self_exclude_mask_live[hr[keep_h], hl[keep_h]] = True
    if np.any(s_mask):
        sr_m, sk_m = np.nonzero(s_mask)
        sl = s_local[sr_m, sk_m]
        keep_s = sl < C
        if np.any(keep_s):
            self_exclude_mask_live[sr_m[keep_s], sl[keep_s]] = True
    # Never mask explicitly labeled targets or graded negatives (pos / oad / skip)
    self_exclude_mask_live &= ~(pos_mask_live | oad_neg_mask_live | skip_neg_mask_live)

    dev = torch.device(device)
    eng = GradedEngagement(
        tier=torch.from_numpy(batch["h_tier"]).to(device=dev, dtype=torch.long),
        delta_prev_sec=torch.from_numpy(batch["h_dt"]).to(device=dev, dtype=torch.float32),
        session_id=torch.from_numpy(batch["h_sess"]).to(device=dev, dtype=torch.long),
        play_count=torch.from_numpy(batch["h_plays"]).to(device=dev, dtype=torch.float32),
        completion_ratio=torch.from_numpy(batch["h_comp"]).to(device=dev, dtype=torch.float32),
        is_skip_proxy=(
            torch.from_numpy(batch["h_is_skip_proxy"]).to(device=dev, dtype=torch.float32)
            if "h_is_skip_proxy" in batch
            else None
        ),
    )

    unique_ids_masked = np.where(unique_valid, unique_ids, -1)
    hist_ids_raw = np.where(batch["h_mask"], batch["h_idx"], -1).astype(np.int64, copy=False)
    slow_ids_raw = np.where(batch["s_mask"], batch["s_idx"], -1).astype(np.int64, copy=False)
    pos_ids_raw = np.where(batch["pos_valid"], batch["pos_items"], -1).astype(np.int64, copy=False)

    unique_artist_ids_np = np.full((U,), -1, dtype=np.int64)
    if item_artist_table is not None:
        n_art_tab = int(item_artist_table.shape[0])
        ok_a = unique_valid & (unique_ids >= 0) & (unique_ids < n_art_tab)
        if np.any(ok_a):
            unique_artist_ids_np[ok_a] = item_artist_table[unique_ids[ok_a]]
    cand_artist_ids_live_t = (
        torch.from_numpy(unique_artist_ids_np[cand_local]).to(device=dev, dtype=torch.long)
        if item_artist_table is not None
        else None
    )
    excl_art_t = (
        torch.from_numpy(np.asarray(batch["exclude_artist_ids"], dtype=np.int64)).to(device=dev, dtype=torch.long)
        if "exclude_artist_ids" in batch
        else None
    )
    slow_rec_t = (
        torch.from_numpy(np.asarray(batch["s_rec"], dtype=np.float32)).to(device=dev, dtype=torch.float32)
        if "s_rec" in batch
        else None
    )

    return {
        "unique_item_ids": unique_ids,
        "unique_item_ids_t": torch.from_numpy(unique_ids_masked).to(device=dev, dtype=torch.long),
        "unique_artist_ids_t": torch.from_numpy(unique_artist_ids_np).to(device=dev, dtype=torch.long),
        "cand_artist_ids_live": cand_artist_ids_live_t,
        "exclude_artist_ids": excl_art_t,
        "hist_item_ids_raw": torch.from_numpy(hist_ids_raw).to(device=dev, dtype=torch.long),
        "slow_item_ids_raw": torch.from_numpy(slow_ids_raw).to(device=dev, dtype=torch.long),
        "pos_item_ids_raw": torch.from_numpy(pos_ids_raw).to(device=dev, dtype=torch.long),
        "n_extra_negs_kept": int(n_extra_negs_kept),
        "unique_valid_mask_np": unique_valid,
        "unique_valid_mask": torch.from_numpy(unique_valid).to(device=dev, dtype=torch.bool),
        "hist_local_idx": torch.from_numpy(h_local).to(device=dev, dtype=torch.long),
        "hist_mask": torch.from_numpy(h_mask).to(device=dev, dtype=torch.bool),
        "eng": eng,
        "slow_local_idx": torch.from_numpy(s_local).to(device=dev, dtype=torch.long),
        "slow_plays": torch.from_numpy(batch["s_plays"]).to(device=dev, dtype=torch.float32),
        "slow_sticky": torch.from_numpy(batch["s_sticky"]).to(device=dev, dtype=torch.float32),
        "slow_recency": slow_rec_t,
        "slow_mask": torch.from_numpy(s_mask).to(device=dev, dtype=torch.bool),
        "cand_local_idx_np": cand_local,
        "cand_local_idx": torch.from_numpy(cand_local).to(device=dev, dtype=torch.long),
        "pos_mask_live": torch.from_numpy(pos_mask_live).to(device=dev, dtype=torch.bool),
        "pos_weights_live": torch.from_numpy(pos_weights_live).to(device=dev, dtype=torch.float32),
        "oad_neg_mask_live": torch.from_numpy(oad_neg_mask_live).to(device=dev, dtype=torch.bool),
        "skip_neg_mask_live": torch.from_numpy(skip_neg_mask_live).to(device=dev, dtype=torch.bool),
        "self_exclude_mask_live": torch.from_numpy(self_exclude_mask_live).to(device=dev, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# 5. Static-Shape 3-Pass GradCache Co-Training Step (`EncoderV3` + `AudioHSTU-ColBERT`)
# ---------------------------------------------------------------------------


@dataclass
class Train731Config:
    mode: str = "joint_cotrain"  # "joint_cotrain" | "stage1_encoder" | "hstu_only"
    preset: str = "base"  # "base" | "tiny"
    warmstart_622b: str = ""
    unfreeze_top_blocks: int = 4
    batch_size: int = 32
    l_fast: int = 256
    l_slow: int = 256
    k_causal: int = 24
    u_static: int = 1024
    micro_bs: int = 16
    queue_size: int = 512
    steps: int = 2000
    lr_encoder: float = 3e-5
    lr_new_heads: float = 2e-4
    lr_hstu: float = 3e-4
    weight_decay: float = 0.02
    grad_clip: float = 1.0
    preview_crop_prob: float = 0.50
    preview_crop_windows: int = 2
    enable_self_distill: bool = False  # OFF by default (lean max-MFU V6E1 path!)
    dino_preview_weight: float = 0.25
    ema_decay: float = 0.996
    anchor_622b_weight: float = 0.05
    anchor_v3_aspect_weight: float = 0.0   # #731 v3 anti-drift: CLI defaults to 0.25 in joint_cotrain
    uniformity_cov_weight: float = 0.05    # #731 v3 anti-drift: CLI defaults to 2.0 in joint_cotrain
    uniformity_var_weight: float = 0.05    # #731 v3 anti-drift: CLI defaults to 0.30 in joint_cotrain
    mean_norm_weight: float = 1.0          # #731 v3 anti-drift: CLI defaults to 5.0 in joint_cotrain
    cross_aspect_decorr_weight: float = 0.05  # P0-4: off-diagonal CKA/HSIC cross-aspect decorrelation
    vocal_teacher_weight: float = 0.25
    packed_windows_per_mb: int = 0            # P0-8: >0 enables static W_total active-window packing
    whiten_eps_ratio: float = 0.02
    pool_cf_temperature: float = 3.0
    pure_audio_only: bool = False
    corrected_logq: bool = False  # arXiv:2507.09331 opt-in corrected log-Q (default False)
    pop_prior_alpha: float = 0.0  # Causal popularity prior (Menon et al. / PDA): 1.0 => Bayes-optimal PMI(u,i)
    logq_proposal: str = "mixture"  # "mixture" (exact deduplicated U_static+uniform) | "unigram"
    n_uniform_negs: int = 256
    lr_schedule: str = "cosine"  # "cosine" | "constant"
    # #1026 P0-3/P0-4: item-blind auxiliaries default to 0.0 (see parse_args comment)
    proto_balance_weight: float = 0.0
    xuser_unif_weight: float = 0.0
    q_vicreg_weight: float = 0.0
    hard_neg_weight: float = 0.25
    gate_entropy_weight: float = 0.0
    w_item_norm_reg_weight: float = 0.10
    w_item_id_reg_weight: float = 0.0
    freeze_w_item: bool = False
    init_logit_scale: float = 12.0
    scoring_mode: str = "hybrid_coupled"
    hybrid_centroid_weight_init: float = 0.85
    aspect_gate_floor: float = 0.0  # #1026 P0-4 (was 0.55)
    aspect_gate_temp: float = 1.5
    top4_aspect_prior_logit: float = 0.0
    batch_hubness_alpha: float = 0.0
    batch_hubness_beta: float = 1.0
    online_ug1k_min_ndcg: float = 0.0
    history_anchor_enabled: bool = True
    in_context_ridge_enabled: bool = True
    # #1026 P0 knobs (None => AudioHSTUConfig default applies at hstu_cfg construction)
    history_anchor_res_gate_max: float | None = None   # P0-1 (config default 1.0)
    history_anchor_res_gate_init: float | None = None  # P0-1 (config default 0.5)
    dropout: float | None = None                        # AudioHSTU dropout (config default 0.0)
    in_context_ridge_chunk_l: int | None = None         # P0-2 chunked Gram block (config default 512)
    allow_pop_prior_zero: bool = False                 # P0-6 recorded locked-profile exception
    mask_same_artist_negatives: bool = True            # P0-7 train-loss negative spectrum
    maxsim_temp_start: float = 0.15
    maxsim_temp_end: float = 0.08
    audio_catalog_mix_prob: float = 0.0  # Stage-2 coverage: >0 samples full audio catalog (~700k tracks)
    async_prefetch: bool = False         # Async host-prefetch queue overlapping gather/pack with compute
    halt_on_collapse: bool = True        # Killer #5: halt training cleanly when online collapse gate fails
    v6e1_locked_profile: bool = False    # Killer #10: enforce all mandatory locked-plan flags fail-closed
    drive_backup_interval_sec: float = 2100.0  # Wall-clock 35 min Drive backup cadence (30-45 min window)
    heartbeat_sec: float = 45.0
    log_every: int = 10
    save_every: int = 250
    seed: int = 42


def validate_v6e1_locked_profile(
    cfg: Train731Config,
    *,
    allow_synthetic_smoke: bool = False,
    online_ug1k_npz: str | Path | None = None,
    allow_pop_prior_zero: bool = False,
) -> None:
    """Fail-closed validation for `--v6e1-locked-profile` (Killer #10 / Locked Profile + B4)."""
    violations: list[str] = []
    if allow_synthetic_smoke:
        violations.append("--allow-synthetic-smoke is forbidden under --v6e1-locked-profile")
    if not bool(cfg.corrected_logq):
        violations.append("--corrected-logq must be enabled")
    if abs(float(cfg.pop_prior_alpha) - 0.50) > 1e-6:
        if bool(allow_pop_prior_zero) and abs(float(cfg.pop_prior_alpha)) <= 1e-6:
            # #1026 P0-6 recorded exception (explicit opt-in, never silent): training on s + 0.5 log P
            # while inferring on s is a systematic train/inference spectrum mismatch, so the
            # generational run trains on s and infers on s with the prior fully removed.
            print(
                "[train_731_v6e1] RECORDED EXCEPTION (#1026 P0-6): --allow-pop-prior-zero permits "
                "--pop-prior-alpha 0.0 under --v6e1-locked-profile (pop prior removed at both train "
                "and inference; logged here and in the run config for auditability).",
                flush=True,
            )
        else:
            violations.append(f"--pop-prior-alpha must be 0.50 (got {cfg.pop_prior_alpha})")
    if int(cfg.save_every) <= 0:
        # Run-plan 4.4.4: --save-every <= 0 silently disables best-checkpoint writes AND wall-clock
        # Drive backups; forbidden outside smoke tests, so fail closed under the locked profile.
        violations.append(
            f"--save-every must be > 0 under --v6e1-locked-profile (got {cfg.save_every}; "
            "<= 0 silently disables best-checkpoint writes and wall-clock Drive backups)"
        )
    if float(cfg.top4_aspect_prior_logit) <= 0.0:
        violations.append(f"--top4-aspect-prior must be > 0 (got {cfg.top4_aspect_prior_logit})")
    if float(cfg.batch_hubness_alpha) <= 0.0:
        violations.append(f"--batch-hubness-alpha must be > 0 (got {cfg.batch_hubness_alpha})")
    if float(cfg.online_ug1k_min_ndcg) <= 0.0:
        violations.append(f"--online-ug1k-min-ndcg must be > 0 calibrated gate (got {cfg.online_ug1k_min_ndcg})")
    if not bool(cfg.halt_on_collapse):
        violations.append("--no-halt-on-collapse is forbidden under --v6e1-locked-profile")
    if cfg.mode in ("hstu_only", "joint_cotrain"):
        if not online_ug1k_npz:
            violations.append("--online-ug1k-npz is required for hstu_only/joint_cotrain under --v6e1-locked-profile")
        else:
            bp = Path(online_ug1k_npz)
            if bp.is_dir() and not (bp / "manifest.json").is_file():
                violations.append(f"--online-ug1k-npz directory {bp} is missing manifest.json")
            elif bp.is_file() and bp.suffix == ".npz" and bp.stat().st_size > 2 * (1024 ** 3):
                violations.append(
                    f"--online-ug1k-npz monolithic .npz ({bp.stat().st_size / (1024 ** 3):.2f} GiB > 2 GiB) "
                    "is forbidden under --v6e1-locked-profile; use mmap directory bundle"
                )
    if violations:
        raise ValueError(
            "FAIL-CLOSED (--v6e1-locked-profile): mandatory locked-plan invariants violated: "
            + "; ".join(violations)
        )


def _derive_step_rng(base_seed: int, step: int, stream_id: int = 0) -> np.random.Generator:
    """Derive a deterministic step-keyed NumPy RNG independent of prefetch queue depth."""
    ss = np.random.SeedSequence([int(base_seed) & 0xFFFFFFFF, int(step), int(stream_id)])
    return np.random.default_rng(ss)


def _move_step_inputs_to_device(
    step_in: dict[str, Any],
    *,
    device: torch.device,
    keep_windows_on_host: bool,
) -> dict[str, Any]:
    """Transfer CPU-prefetched step tensors onto `device` strictly on the main thread (XLA/CUDA safe)."""
    if device.type == "cpu":
        return step_in
    out = dict(step_in)
    if out.get("catalog_only"):
        uvm = out.get("unique_valid_mask")
        if isinstance(uvm, torch.Tensor) and uvm.device != device:
            out["unique_valid_mask"] = uvm.to(device=device)
    else:
        pk = out.get("packed")
        if isinstance(pk, dict):
            pk_dev = dict(pk)
            for k, v in pk.items():
                if isinstance(v, torch.Tensor) and v.device != device:
                    pk_dev[k] = v.to(device=device)
                elif isinstance(v, GradedEngagement):
                    pk_dev[k] = v.to(device=device)
            out["packed"] = pk_dev
    wb = out.get("win_batch")
    if isinstance(wb, dict) and not keep_windows_on_host:
        wb_dev: dict[str, Any] = {}
        for k, v in wb.items():
            wb_dev[k] = v.to(device=device) if (isinstance(v, torch.Tensor) and v.device != device) else v
        out["win_batch"] = wb_dev
    return out


class AudioCatalogSampler:
    """Uniform sampler over ALL `N_audio` tracks in `RawAudioWindowStore` (~700k coverage for Stage 2)."""

    def __init__(
        self,
        n_items: int,
        *,
        item_to_slot: np.ndarray | None = None,
        use_slot_ids: bool = False,
        seed: int = 42,
    ):
        self.use_slot_ids = bool(use_slot_ids)
        if (not self.use_slot_ids) and item_to_slot is not None:
            valid_ids = np.flatnonzero(np.asarray(item_to_slot, dtype=np.int64) >= 0).astype(np.int64)
            if valid_ids.size == 0:
                raise ValueError("AudioCatalogSampler: item_to_slot has zero valid items")
            self.valid_item_ids = valid_ids
        else:
            if int(n_items) <= 0:
                raise ValueError(f"AudioCatalogSampler: n_items must be > 0, got {n_items}")
            self.valid_item_ids = np.arange(int(n_items), dtype=np.int64)
        self.rng = np.random.default_rng(int(seed))

    def sample_unique_items(
        self,
        u_static: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        u = int(u_static)
        n_avail = int(self.valid_item_ids.size)
        replace = n_avail < u
        g = self.rng if rng is None else rng
        chosen = g.choice(self.valid_item_ids, size=u, replace=replace).astype(np.int64)
        valid_mask = np.ones((u,), dtype=bool)
        return chosen, valid_mask


class AsyncBatchPrefetcher:
    """Bounded background CPU-only host-prefetch queue overlapping batch sampling & window gather with compute.

    B6 guarantees:
      - Worker thread produces CPU-only tensors/arrays (NEVER calls `.to(device)` on CUDA/XLA!).
      - When constructed with `(start_step, end_step)`, produces deterministic step-keyed batches
        `produce_fn(step)` for exact `0.00e+00` preemption resume parity vs synchronous execution.
    """

    def __init__(
        self,
        produce_fn: Any,
        *,
        maxsize: int = 2,
        start_step: int | None = None,
        end_step: int | None = None,
    ):
        self._produce_fn = produce_fn
        self._step_mode = start_step is not None
        self._start_step = int(start_step) if start_step is not None else 0
        self._end_step = int(end_step) if end_step is not None else None
        self._q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="eigenrhythm-prefetch", daemon=True)
        self._thread.start()

    def _put(self, entry: tuple[bool, Any]) -> bool:
        while not self._stop_evt.is_set():
            try:
                self._q.put(entry, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        if self._step_mode:
            cur = self._start_step
            while not self._stop_evt.is_set():
                if self._end_step is not None and cur > self._end_step:
                    return
                try:
                    item = self._produce_fn(cur)
                except Exception as exc:
                    self._put((False, exc))
                    return
                if not self._put((True, (cur, item))):
                    return
                cur += 1
            return

        while not self._stop_evt.is_set():
            try:
                item = self._produce_fn()
            except Exception as exc:
                self._put((False, exc))
                return
            if not self._put((True, item)):
                return

    def next_item(self, *, expected_step: int | None = None) -> Any:
        ok, payload = self._q.get()
        if not ok:
            raise payload
        if self._step_mode:
            got_step, item = payload
            if expected_step is not None and int(got_step) != int(expected_step):
                raise RuntimeError(
                    f"FAIL-CLOSED: AsyncBatchPrefetcher step mismatch: got step={got_step}, expected={expected_step}"
                )
            return item
        return payload

    def close(self) -> None:
        self._stop_evt.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture host-side RNG state (CPU/CUDA/XLA) with zero device synchronization."""
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif is_xla_device(device):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

            state["xla"] = int(xm.get_rng_state(device))
        except Exception:
            pass
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    """Restore exact host-side RNG state so GradCache Pass 3 replays Pass 1's DropPath/Dropout masks."""
    if "cpu" in state:
        torch.set_rng_state(state["cpu"])
    if "cuda" in state and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"], device)
    elif "xla" in state and is_xla_device(device):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

            xm.set_rng_state(int(state["xla"]), device)
        except Exception:
            pass


def _stage_mb_tensor(
    t: torch.Tensor,
    s0: int,
    s1: int,
    *,
    device: torch.device,
    cast_compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Slice `[s0:s1]` on host/source device and transfer ONLY the micro-batch to `device`."""
    sl = t[s0:s1]
    if sl.device != device:
        sl = sl.to(device=device, non_blocking=(device.type == "cuda"))
    if cast_compute_dtype is not None and sl.is_floating_point() and sl.dtype != cast_compute_dtype:
        sl = sl.to(dtype=cast_compute_dtype)
    return sl


def _extract_tensor_lr_groups(
    optimizer: torch.optim.Optimizer,
) -> list[tuple[dict[str, Any], torch.device, torch.dtype]]:
    """Extract XLA/tensor `group['lr']` as pure Python floats (zero `.item()` sync) via `encoder_v2.distill`."""
    meta = _extract_xla_lr_groups(optimizer)
    for g in optimizer.param_groups:
        lr_obj = g.get("lr")
        if isinstance(lr_obj, torch.Tensor):
            meta.append((g, lr_obj.device, lr_obj.dtype))
            if "_xla_lr_float" in g:
                g["lr"] = float(g["_xla_lr_float"])
            else:
                g["lr"] = float(lr_obj.detach().cpu().item())
    return meta


def build_xla_safe_lambda_lr(
    optimizer: torch.optim.Optimizer,
    lr_lambda: Any,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Construct `LambdaLR` with pure Python float `base_lrs` and rebound tensor LRs (matches `encoder_v2/distill.py:3590`)."""
    meta = _extract_tensor_lr_groups(optimizer)
    try:
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    finally:
        _rebind_xla_lr_groups(meta)
    return sched


def _step_scheduler_xla_safe(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    optimizer: torch.optim.Optimizer,
    *,
    is_xla: bool,
) -> None:
    """Step LR scheduler with zero `.item()` sync and zero HLO scalar `.fill_` baking."""
    if not is_xla:
        _step_scheduler_device_safe(scheduler, optimizer, is_xla=False)
        return
    meta = _extract_tensor_lr_groups(optimizer)
    try:
        scheduler.step()
    finally:
        _rebind_xla_lr_groups(meta)


def _export_optimizer_state_portable(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Serialize `optimizer.state_dict()` with pure Python float LRs (never device-bound XLA tensors)."""
    meta = _extract_tensor_lr_groups(optimizer)
    try:
        sd = copy.deepcopy(optimizer.state_dict())
    finally:
        _rebind_xla_lr_groups(meta)
    return sd


def _load_optimizer_state_portable(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    *,
    is_xla: bool,
    device: torch.device,
) -> None:
    """Restore `optimizer.state_dict()` onto `device` and rebind XLA tensor LRs cleanly."""
    meta = _extract_tensor_lr_groups(optimizer)
    optimizer.load_state_dict(state_dict)
    for st in optimizer.state.values():
        if isinstance(st, dict):
            for k, v in list(st.items()):
                if isinstance(v, torch.Tensor) and v.device != device:
                    st[k] = v.to(device=device)
    if is_xla or meta:
        rebind_meta: list[tuple[dict[str, Any], torch.device, torch.dtype]] = []
        for g in optimizer.param_groups:
            lr_val = g.get("lr")
            if isinstance(lr_val, torch.Tensor):
                f_lr = float(g.get("_xla_lr_float", float(lr_val.detach().cpu().item())))
            else:
                f_lr = float(lr_val)
            g["lr"] = f_lr
            rebind_meta.append((g, device, torch.float32))
        _rebind_xla_lr_groups(rebind_meta)


_SHARED_PREFIX_CACHE: dict[tuple[int, int], tuple[tuple[int, ...], int]] = {}


def _find_shared_frozen_prefix_layers(
    encoder: EncoderV3ChunkAggNet,
    ref_encoder: EncoderV3ChunkAggNet | None,
) -> int:
    """Return count `cut` of contiguous frozen trunk layers (`stem + layers[:cut]`) provably identical to `ref_encoder`.

    Uses `Tensor._version` caching (zero host sync on steady-state steps; auto-invalidates immediately if
    any stem/prefix weight is mutated). Returns `0` whenever dropout/drop_path/token_drop/attnres/looping
    is active or weights differ, so callers fall back cleanly to full `ref_encoder.forward_windows(...)`.
    """
    if ref_encoder is None or encoder is ref_encoder:
        return 0
    ce = encoder.chunk_encoder
    re_ce = ref_encoder.chunk_encoder
    c = ce.cfg
    rc = re_ce.cfg
    if (
        float(c.drop_ratio) > 0.0
        or float(rc.drop_ratio) > 0.0
        or float(c.dropout) > 0.0
        or float(rc.dropout) > 0.0
        or float(c.drop_path_rate) > 0.0
        or float(rc.drop_path_rate) > 0.0
        or len(ce.early_layers) > 0
        or len(re_ce.early_layers) > 0
        or int(c.loop_upper_repeats) > 1
        or int(rc.loop_upper_repeats) > 1
        or bool(ce.use_block_attnres)
        or bool(re_ce.use_block_attnres)
        or bool(c.use_esc) != bool(rc.use_esc)
        or len(ce.layers) != len(re_ce.layers)
        or len(ce.layers) == 0
    ):
        return 0
    if any(p.requires_grad for p in ce.stem.parameters()):
        return 0
    cut = 0
    for blk in ce.layers:
        if any(p.requires_grad for p in blk.parameters()):
            break
        cut += 1
    if cut <= 0:
        return 0

    enc_params = list(ce.stem.parameters())
    ref_params = list(re_ce.stem.parameters())
    for li in range(cut):
        enc_params.extend(ce.layers[li].parameters())
        ref_params.extend(re_ce.layers[li].parameters())
    if len(enc_params) != len(ref_params):
        return 0

    ver_sig = tuple(int(p._version) for p in enc_params) + tuple(int(p._version) for p in ref_params)
    cache_key = (id(encoder), id(ref_encoder))
    cached = _SHARED_PREFIX_CACHE.get(cache_key)
    if cached is not None and cached[0] == ver_sig:
        return cached[1]

    with torch.no_grad():
        for pe, pr in zip(enc_params, ref_params, strict=True):
            if tuple(pe.shape) != tuple(pr.shape):
                _SHARED_PREFIX_CACHE[cache_key] = (ver_sig, 0)
                return 0
            pe_cmp = pe.detach().to(device=pr.device, dtype=pr.dtype)
            if not bool(torch.equal(pe_cmp, pr.detach())):
                _SHARED_PREFIX_CACHE[cache_key] = (ver_sig, 0)
                return 0

    _SHARED_PREFIX_CACHE[cache_key] = (ver_sig, cut)
    return cut


_REF_ANCHOR_KEYS: tuple[str, ...] = ("aspects", "mulan_emb", "clap2_emb", "mert_emb", "clap2_l_emb")


def _maybe_init_xla_persistent_cache(*, is_xla: bool) -> str | None:
    """Activate PyTorch/XLA persistent compile cache when `XLA_PERSISTENT_CACHE_PATH` is set (zero-op on CPU/CUDA)."""
    if not is_xla:
        return None
    cache_path = os.environ.get("XLA_PERSISTENT_CACHE_PATH", "").strip()
    if not cache_path:
        return None
    readonly = os.environ.get("XLA_PERSISTENT_CACHE_READ_ONLY", "0").strip().lower() in ("1", "true", "yes")
    try:
        Path(cache_path).mkdir(parents=True, exist_ok=True)
        import torch_xla.runtime as xr  # type: ignore[import-not-found]

        if hasattr(xr, "initialize_cache"):
            xr.initialize_cache(cache_path, readonly=readonly)
            return cache_path
    except Exception:  # noqa: BLE001
        return None
    return None


def run_v3_gradcache_step(
    *,
    encoder: EncoderV3ChunkAggNet,
    hstu: AudioHSTUColBERT,
    hstu_loss_fn: AudioHSTULoss,
    moco_queue: MoCoAspectQueue,
    unique_window_feats: torch.Tensor,  # (U_static, S_max, 240, T_frames)
    unique_window_aux: torch.Tensor,  # (U_static, S_max, T_frames, 4)
    unique_window_mask: torch.Tensor,  # (U_static, S_max) bool
    unique_valid_mask: torch.Tensor,  # (U_static,) bool
    hist_local_idx: torch.Tensor,  # (B, L_fast) in [0, U_static)
    hist_mask: torch.Tensor,  # (B, L_fast) bool
    eng: GradedEngagement,
    slow_local_idx: torch.Tensor | None,  # (B, L_slow) in [0, U_static)
    slow_plays: torch.Tensor | None,
    slow_sticky: torch.Tensor | None,
    slow_mask: torch.Tensor | None,
    cand_local_idx: torch.Tensor,  # (C_live,) in [0, U_static)
    pos_mask_live: torch.Tensor,  # (B, C_live) bool
    pos_weights_live: torch.Tensor | None = None,
    oad_neg_mask_live: torch.Tensor | None = None,
    skip_neg_mask_live: torch.Tensor | None = None,
    self_exclude_mask_live: torch.Tensor | None = None,
    slow_recency: torch.Tensor | None = None,
    cand_artist_ids_live: torch.Tensor | None = None,
    exclude_artist_ids: torch.Tensor | None = None,
    unique_item_ids: torch.Tensor | None = None,
    hist_item_ids_raw: torch.Tensor | None = None,
    slow_item_ids_raw: torch.Tensor | None = None,
    pos_item_ids_raw: torch.Tensor | None = None,
    log_q_live: torch.Tensor | None = None,
    log_p_prior_live: torch.Tensor | None = None,
    moco_select_idx: torch.Tensor | None = None,
    micro_bs: int = 16,
    cfg: Train731Config | None = None,
    ref_622b_outputs: dict[str, torch.Tensor] | None = None,
    ref_622b_encoder: EncoderV3ChunkAggNet | None = None,
    ema_encoder: EncoderV3ChunkAggNet | None = None,
    vocal_teacher_emb: torch.Tensor | None = None,  # (U_static, teacher_vocal_lyric_dim) optional
    vocal_teacher_mask: torch.Tensor | None = None,  # (U_static,) bool/float optional
    vocal_teacher_weight: torch.Tensor | None = None,  # (U_static,) float32 continuous p_vocal optional
    diag_out: dict[str, torch.Tensor] | None = None,
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Mathematically exact 3-pass static-shape `GradCache` step for `EncoderV3` + `AudioHSTU-ColBERT`.

    Zero `.item()`, zero `.nonzero()`, zero dynamic branches inside the step graph.
    """
    c = cfg or Train731Config()
    U_static = int(unique_window_feats.shape[0])
    if U_static % int(micro_bs) != 0:
        raise ValueError(f"U_static={U_static} must be an exact multiple of micro_bs={micro_bs} for static XLA shapes")

    device = next(encoder.parameters()).device
    is_xla = is_xla_device(device)
    amp_dev = amp_device_type(next(encoder.parameters()))
    amp_ctx = (
        torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16)
        if use_bf16 and amp_dev in ("cuda", "cpu", "xla", "tpu")
        else nullcontext()
    )
    mb_compute_dtype = torch.bfloat16 if (use_bf16 and device.type != "cpu") else torch.float32

    # Apply default lean variable-W crop dropout ONCE per step so Pass 1 & Pass 3 see identical masks
    eff_window_mask = apply_variable_w_crop_dropout(
        unique_window_mask,
        crop_windows=c.preview_crop_windows,
        crop_prob=c.preview_crop_prob,
        training=encoder.training,
    )
    packed_cap = int(c.packed_windows_per_mb) if int(c.packed_windows_per_mb) > 0 else None
    if packed_cap is not None and packed_cap < int(micro_bs):
        raise ValueError(
            f"packed_windows_per_mb={packed_cap} must be >= micro_bs={micro_bs} so every valid track keeps >= 1 window"
        )

    # ---- PASS 1: no_grad micro-batched EncoderV3 forward -> detached leaf bank Z_leaf ----
    # Snapshot exact RNG state per micro-batch so Pass 3 replays identical DropPath/Dropout masks!
    # Stream ONLY the `[s0:s1]` slice to `device` and emit `xla_sync()` per micro-batch so XLA
    # compiles ONE static micro-batch graph instead of unrolling `n_chunks` copies.
    n_chunks = U_static // int(micro_bs)
    asp_parts: list[torch.Tensor] = []
    arc_parts: list[torch.Tensor] = []
    dyn_parts: list[torch.Tensor] = []
    pre_norm_parts: list[torch.Tensor] = []
    want_dino = bool(c.enable_self_distill) and (ema_encoder is not None) and float(c.dino_preview_weight) > 0.0
    want_ref_enc = (ref_622b_outputs is None) and (ref_622b_encoder is not None) and (
        float(c.anchor_622b_weight) > 0.0 or float(c.anchor_v3_aspect_weight) > 0.0
    )
    need_cf_ref = (float(c.anchor_v3_aspect_weight) > 0.0) and (not c.pure_audio_only)
    ref_dtype = next(ref_622b_encoder.parameters()).dtype if ref_622b_encoder is not None else mb_compute_dtype
    shared_ref_cut = (
        _find_shared_frozen_prefix_layers(encoder, ref_622b_encoder)
        if want_ref_enc and ref_622b_encoder is not None
        else 0
    )
    ema_full_parts: list[torch.Tensor] = []
    ref_parts: dict[str, list[torch.Tensor]] = {k: [] for k in _REF_ANCHOR_KEYS} if want_ref_enc else {}
    mb_rng_states: list[dict[str, Any]] = []

    with torch.no_grad():
        for ci in range(n_chunks):
            s0 = ci * int(micro_bs)
            s1 = s0 + int(micro_bs)
            mb_wf = _stage_mb_tensor(unique_window_feats, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
            mb_wa = _stage_mb_tensor(unique_window_aux, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
            mb_wm = _stage_mb_tensor(eff_window_mask, s0, s1, device=device)
            mb_rng_states.append(_capture_rng_state(device))
            with amp_ctx:
                fw_kwargs: dict[str, Any] = dict(
                    include_cf=(not c.pure_audio_only),
                    zero_taste_direct=c.pure_audio_only,
                    return_teacher_preds=False,
                    packed_window_cap=packed_cap,
                )
                if shared_ref_cut > 0:
                    fw_kwargs["return_prefix_end"] = shared_ref_cut
                mb_out = encoder.forward_windows(mb_wf, mb_wa, mb_wm, **fw_kwargs)
            asp_parts.append(mb_out["aspects"].detach().float())
            arc_parts.append(mb_out["arc_tokens"].detach().float())
            dyn_parts.append(mb_out["dynamics_16"].detach().float())
            pre_norm_parts.append(mb_out["pre_l2_aspect_norms"].detach().float())
            # Compute frozen ref_622b anchor targets in Pass 1 (removes ref_622b completely from Pass-3 HBM peak,
            # and reuses encoder's identical frozen stem+layers[:cut] prefix to eliminate ~68% of ref_622b FLOPs!)
            if want_ref_enc and ref_622b_encoder is not None:
                with amp_ctx:
                    if shared_ref_cut > 0 and "_frozen_prefix" in mb_out:
                        ref_mb = ref_622b_encoder.forward_windows_from_prefix(
                            mb_out["_frozen_prefix"].to(dtype=ref_dtype),
                            mb_wa.to(dtype=ref_dtype),
                            mb_wm,
                            start_idx=shared_ref_cut,
                            include_cf=need_cf_ref,
                            zero_taste_direct=(not need_cf_ref),
                            return_teacher_preds=False,
                            packed_sel_idx=mb_out.get("_packed_sel_idx"),
                            packed_sel_valid=mb_out.get("_packed_sel_valid"),
                            packed_wm_eff=mb_out.get("_packed_wm_eff"),
                        )
                    else:
                        ref_mb = ref_622b_encoder.forward_windows(
                            mb_wf.to(dtype=ref_dtype),
                            mb_wa.to(dtype=ref_dtype),
                            mb_wm,
                            include_cf=need_cf_ref,
                            zero_taste_direct=(not need_cf_ref),
                            return_teacher_preds=False,
                            packed_window_cap=packed_cap,
                        )
                for rk in _REF_ANCHOR_KEYS:
                    if rk in ref_mb:
                        ref_parts[rk].append(ref_mb[rk].detach().to(dtype=mb_compute_dtype))
            if want_dino and ema_encoder is not None:
                mb_wm_full = _stage_mb_tensor(unique_window_mask, s0, s1, device=device)
                with amp_ctx:
                    ema_out = ema_encoder.forward_windows(
                        mb_wf,
                        mb_wa,
                        mb_wm_full,
                        include_cf=(not c.pure_audio_only),
                        zero_taste_direct=c.pure_audio_only,
                        return_teacher_preds=False,
                        packed_window_cap=packed_cap,
                    )
                ema_full_parts.append(ema_out["aspects"].detach().float())
            if is_xla:
                xla_sync()
    post_pass1_rng = _capture_rng_state(device)

    cached_ref_outputs: dict[str, torch.Tensor] | None = (
        ref_622b_outputs
        if ref_622b_outputs is not None
        else ({rk: torch.cat(vs, dim=0).detach() for rk, vs in ref_parts.items() if vs} if want_ref_enc else None)
    )

    z_asp_leaf = torch.cat(asp_parts, dim=0).detach().requires_grad_(True)
    z_arc_leaf = torch.cat(arc_parts, dim=0).detach().requires_grad_(True)
    z_dyn_leaf = torch.cat(dyn_parts, dim=0).detach().requires_grad_(True)
    pre_l2_norms_all = torch.cat(pre_norm_parts, dim=0).detach()
    ema_full_all = torch.cat(ema_full_parts, dim=0).detach() if ema_full_parts else None
    if diag_out is not None:
        diag_out["pre_l2_aspect_norms"] = pre_l2_norms_all

    bank_leaf = TrackV3Features(aspects=z_asp_leaf, arc_tokens=z_arc_leaf, dynamics_16=z_dyn_leaf)

    # ---- PASS 2: AudioHSTU-ColBERT forward + backward on shared live pool + MoCo queue ----
    hist_audio = bank_leaf.gather_leading(hist_local_idx)
    live_cand_audio = bank_leaf.gather_leading(cand_local_idx)  # (C_live, ...)

    q_feats, q_valid = moco_queue.get_features(dtype=z_asp_leaf.dtype)
    cand_audio = TrackV3Features(
        aspects=torch.cat([live_cand_audio.aspects, q_feats.aspects], dim=0),
        arc_tokens=torch.cat([live_cand_audio.arc_tokens, q_feats.arc_tokens], dim=0),
        dynamics_16=torch.cat([live_cand_audio.dynamics_16, q_feats.dynamics_16], dim=0),
    )

    B = int(hist_local_idx.shape[0])
    C_live = int(cand_local_idx.shape[0])
    Q_sz = int(q_valid.shape[0])

    slow_input: SlowMemoryInput | None = None
    if slow_local_idx is not None and slow_plays is not None and slow_sticky is not None and slow_mask is not None:
        slow_audio = bank_leaf.gather_leading(slow_local_idx)
        slow_input = SlowMemoryInput(
            aspects=slow_audio.aspects,
            play_count=slow_plays,
            sticky_flag=slow_sticky,
            valid_mask=slow_mask,
            recency=slow_recency,
        )

    u_vm = unique_valid_mask.to(device=device, dtype=torch.bool)
    cand_valid_live = u_vm[cand_local_idx]  # (C_live,)
    cand_item_ids_live: torch.Tensor | None = None
    if unique_item_ids is not None:
        u_ids_d = unique_item_ids.to(device=device, dtype=torch.long)
        u_ids_d = torch.where(u_vm, u_ids_d, torch.full_like(u_ids_d, -1))
        cand_item_ids_live = u_ids_d[cand_local_idx]
    cand_mask_pool = torch.cat([cand_valid_live, q_valid.to(device=device, dtype=torch.bool)], dim=0)  # (C_live + Q_sz,)
    cand_mask_all = cand_mask_pool.unsqueeze(0).expand(B, C_live + Q_sz)
    q_excl = _build_moco_exclude_mask(
        moco_queue=moco_queue,
        q_valid=q_valid,
        B=B,
        device=device,
        cand_item_ids_live=cand_item_ids_live,
        cand_valid_live=cand_valid_live,
        unique_item_ids=unique_item_ids,
        u_vm=u_vm,
        hist_local_idx=hist_local_idx,
        hist_mask=hist_mask,
        slow_local_idx=slow_local_idx,
        slow_mask=slow_mask,
        hist_item_ids_raw=hist_item_ids_raw,
        slow_item_ids_raw=slow_item_ids_raw,
        pos_item_ids_raw=pos_item_ids_raw,
    )
    live_excl = (
        self_exclude_mask_live.to(device=device, dtype=torch.bool)
        if self_exclude_mask_live is not None
        else torch.zeros((B, C_live), device=device, dtype=torch.bool)
    )
    self_excl_all = torch.cat([live_excl, q_excl], dim=1)
    cand_mask_all = cand_mask_all & (~self_excl_all)
    pos_mask_all = torch.cat(
        [pos_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)],
        dim=1,
    )
    pos_w_all = (
        torch.cat([pos_weights_live.float(), torch.zeros((B, Q_sz), device=device, dtype=torch.float32)], dim=1)
        if pos_weights_live is not None
        else None
    )
    oad_all = (
        torch.cat([oad_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if oad_neg_mask_live is not None
        else None
    )
    skip_all = (
        torch.cat([skip_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if skip_neg_mask_live is not None
        else None
    )
    log_q_all = (
        torch.cat([log_q_live.to(device=device, dtype=torch.float32), moco_queue.log_q.to(device=device, dtype=torch.float32)], dim=0)
        if log_q_live is not None
        else None
    )
    log_p_all = (
        torch.cat([log_p_prior_live.to(device=device, dtype=torch.float32), moco_queue.log_p_prior.to(device=device, dtype=torch.float32)], dim=0)
        if log_p_prior_live is not None
        else None
    )

    cand_artist_all = (
        torch.cat(
            [cand_artist_ids_live.to(device=device, dtype=torch.long), moco_queue.artist_ids.to(device=device, dtype=torch.long)],
            dim=0,
        )
        if cand_artist_ids_live is not None
        else None
    )

    with amp_ctx:
        hstu_out = hstu(
            hist_audio,
            eng,
            hist_mask,
            cand_audio,
            slow_memory=slow_input,
            cand_mask=cand_mask_pool,
            pure_audio_only=c.pure_audio_only,
        )
        loss_hstu = hstu_loss_fn(
            hstu_out["logits"],
            pos_mask_all,
            cand_mask=cand_mask_all,
            pos_weights=pos_w_all,
            oad_neg_mask=oad_all,
            skip_neg_mask=skip_all,
            log_q_cand=log_q_all,
            log_p_prior=log_p_all,
            q_pos=hstu_out["q_pos"],
            sim_pm=hstu_out["sim_pm"],
            g_u=hstu_out["g_u"],
            cand_artist_ids=cand_artist_all,
            exclude_artist_ids=exclude_artist_ids,
        )

    # Full-batch Audit #6 P0-2 aspect uniformity (with post-agg_net mean_norm_weight) + P0-4 cross-aspect decorr + full-batch DINO-A
    want_unif = (float(c.uniformity_cov_weight) > 0.0) or (float(c.uniformity_var_weight) > 0.0)
    if want_unif:
        cov_loss, var_loss = compute_aspect_uniformity_loss(
            z_asp_leaf,
            valid_mask=u_vm,
            mean_norm_weight=float(c.mean_norm_weight),
            include_taste_direct=(not c.pure_audio_only),
        )
        unif_loss = float(c.uniformity_cov_weight) * cov_loss + float(c.uniformity_var_weight) * var_loss
    else:
        cov_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        var_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        unif_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)

    if float(c.cross_aspect_decorr_weight) > 0.0:
        decorr_loss = compute_cross_aspect_decorrelation_loss(
            z_asp_leaf,
            valid_mask=u_vm,
            include_taste_direct=(not c.pure_audio_only),
        )
        decorr_term = float(c.cross_aspect_decorr_weight) * decorr_loss
    else:
        decorr_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        decorr_term = z_asp_leaf.new_zeros((), dtype=torch.float32)

    # w2_audit_er_05 fix: compute DINO-A relational KL full-batch over all U items in Pass 2
    if want_dino and ema_full_all is not None:
        dino_loss = compute_preview_parity_dino_loss(z_asp_leaf, ema_full_all, valid_mask=u_vm)
        dino_term = float(c.dino_preview_weight) * dino_loss
    else:
        dino_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        dino_term = z_asp_leaf.new_zeros((), dtype=torch.float32)

    (loss_hstu.total + unif_loss + decorr_term + dino_term).backward()

    # Mask upstream leaf gradients strictly to valid unique slots (exact 0.0 on padding)
    g_asp = (z_asp_leaf.grad.detach() if z_asp_leaf.grad is not None else torch.zeros_like(z_asp_leaf)) * u_vm[:, None, None].float()
    g_arc = (z_arc_leaf.grad.detach() if z_arc_leaf.grad is not None else torch.zeros_like(z_arc_leaf)) * u_vm[:, None, None].float()
    g_dyn = (z_dyn_leaf.grad.detach() if z_dyn_leaf.grad is not None else torch.zeros_like(z_dyn_leaf)) * u_vm[:, None].float()
    if is_xla:
        xla_sync()

    # ---- PASS 3: micro-batched EncoderV3 forward + exact VJP surrogate + per-sample aux losses ----
    aux_total_acc = (unif_loss + decorr_term + dino_term).detach()
    cov_acc = cov_loss.detach()
    decorr_acc = decorr_loss.detach()
    anc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    anc_v3_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    dino_acc = dino_loss.detach()
    voc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    norm_reg_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)

    want_vocal = (vocal_teacher_emb is not None) and (float(c.vocal_teacher_weight) > 0.0)
    total_valid_f = u_vm.float().sum().clamp_min(1.0)
    if want_vocal:
        full_voc_ok = (
            (u_vm & vocal_teacher_mask.to(device=device, dtype=torch.bool))
            if vocal_teacher_mask is not None
            else u_vm
        )
        if vocal_teacher_weight is not None:
            vw_full = vocal_teacher_weight.to(device=device, dtype=torch.float32)
            vw_full_clean = torch.where(
                full_voc_ok & torch.isfinite(vw_full),
                torch.nan_to_num(vw_full, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0, max=1.0),
                torch.zeros_like(vw_full),
            )
            total_voc_f = vw_full_clean.sum().clamp_min(1.0)
        else:
            vw_full_clean = None
            total_voc_f = full_voc_ok.float().sum().clamp_min(1.0)
    else:
        vw_full_clean = None
        total_voc_f = total_valid_f

    for ci in range(n_chunks):
        s0 = ci * int(micro_bs)
        s1 = s0 + int(micro_bs)
        mb_vm = u_vm[s0:s1]
        mb_wf = _stage_mb_tensor(unique_window_feats, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
        mb_wa = _stage_mb_tensor(unique_window_aux, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
        mb_wm = _stage_mb_tensor(eff_window_mask, s0, s1, device=device)

        # Restore exact micro-batch RNG state so DropPath/Dropout draw the identical subnetwork as Pass 1
        _restore_rng_state(mb_rng_states[ci], device)
        with amp_ctx:
            mb_out = encoder.forward_windows(
                mb_wf,
                mb_wa,
                mb_wm,
                include_cf=(not c.pure_audio_only),
                zero_taste_direct=c.pure_audio_only,
                return_teacher_preds=want_vocal,
                packed_window_cap=packed_cap,
            )

        # Exact vector-Jacobian product surrogate
        vjp = (
            (mb_out["aspects"].float() * g_asp[s0:s1]).sum()
            + (mb_out["arc_tokens"].float() * g_arc[s0:s1]).sum()
            + (mb_out["dynamics_16"].float() * g_dyn[s0:s1]).sum()
        )

        if cached_ref_outputs is not None:
            ref_slice: dict[str, torch.Tensor] | None = {
                k: _stage_mb_tensor(v, s0, s1, device=device) for k, v in cached_ref_outputs.items()
            }
        else:
            ref_slice = None
        voc_e_mb = _stage_mb_tensor(vocal_teacher_emb, s0, s1, device=device) if vocal_teacher_emb is not None else None
        voc_m_mb = _stage_mb_tensor(vocal_teacher_mask, s0, s1, device=device) if vocal_teacher_mask is not None else None
        voc_w_mb = (
            _stage_mb_tensor(vocal_teacher_weight, s0, s1, device=device)
            if vocal_teacher_weight is not None
            else None
        )

        aux = compute_encoder_v3_aux_losses(
            mb_out,
            valid_mask=mb_vm,
            ref_622b_outputs=ref_slice,
            ema_full_aspects=None,      # already computed full-batch in Pass 2!
            vocal_teacher_emb=voc_e_mb,
            vocal_teacher_mask=voc_m_mb,
            vocal_teacher_weight=voc_w_mb,
            uniformity_cov_weight=0.0,  # already computed full-batch in Pass 2!
            uniformity_var_weight=0.0,
            cross_aspect_decorr_weight=0.0,  # already computed full-batch in Pass 2!
            anchor_622b_weight=c.anchor_622b_weight,
            anchor_v3_aspect_weight=c.anchor_v3_aspect_weight,
            dino_preview_weight=0.0,    # already computed full-batch in Pass 2!
            optional_teacher_weight=c.vocal_teacher_weight if want_vocal else 0.0,
            include_taste_direct=(not c.pure_audio_only),
            require_ref_if_anchor_enabled=(ref_622b_encoder is not None or ref_622b_outputs is not None),
        )
        chunk_w = mb_vm.float().sum() / total_valid_f
        if want_vocal and vw_full_clean is not None:
            voc_w = vw_full_clean[s0:s1].sum() / total_voc_f
        elif want_vocal and voc_m_mb is not None:
            voc_w = (mb_vm & voc_m_mb.to(device=device, dtype=torch.bool)).float().sum() / total_voc_f
        else:
            voc_w = chunk_w

        # P1-1: Pre-L2 aspect norm regularization (arXiv:2611.03456) wired into Phase-2 GradCache Pass 3
        if float(c.w_item_norm_reg_weight) > 0.0:
            mb_pn = mb_out["pre_l2_aspect_norms"].float()  # (mb, M)
            n_m = float(mb_pn.shape[1])
            mb_norm_reg = ((mb_pn - 1.0).pow(2) * mb_vm[:, None].float()).sum() / (total_valid_f * n_m)
        else:
            mb_norm_reg = z_asp_leaf.new_zeros((), dtype=torch.float32)

        l_anc_v3 = aux.anchor_v3_aspect if aux.anchor_v3_aspect is not None else z_asp_leaf.new_zeros((), dtype=torch.float32)
        aux_chunk_weighted = (
            float(c.anchor_622b_weight) * chunk_w * aux.anchor_622b
            + float(c.anchor_v3_aspect_weight) * chunk_w * l_anc_v3
            + (float(c.vocal_teacher_weight) if want_vocal else 0.0) * voc_w * aux.optional_teachers
            + float(c.w_item_norm_reg_weight) * mb_norm_reg
        )
        surrogate = vjp + aux_chunk_weighted
        surrogate.backward()

        aux_total_acc = aux_total_acc + aux_chunk_weighted.detach()
        anc_acc = anc_acc + (chunk_w * aux.anchor_622b.detach())
        anc_v3_acc = anc_v3_acc + (chunk_w * l_anc_v3.detach())
        voc_acc = voc_acc + (voc_w * aux.optional_teachers.detach())
        norm_reg_acc = norm_reg_acc + mb_norm_reg.detach()
        if is_xla:
            xla_sync()

    # Restore post-Pass-1 RNG state so subsequent steps advance RNG cleanly
    _restore_rng_state(post_pass1_rng, device)

    # Detach lightweight batch geometry + live EncoderV3 collapse telemetry (zero extra graph/sync!)
    with torch.no_grad():
        geom = compute_hstu_geometry_diagnostics(hstu_out["q_pos"].detach(), hstu_out["g_u"].detach())
        live_asp_cos_max, live_asp_pr_min = _compute_live_aspect_geometry(
            z_asp_leaf.detach(),
            u_vm,
            pure_audio_only=c.pure_audio_only,
            taste_direct_index=int(hstu.cfg.taste_direct_index),
        )
        pre_l2_norm_mean = (
            (pre_l2_norms_all * u_vm[:, None].float()).sum()
            / (total_valid_f * float(pre_l2_norms_all.shape[1]))
        )

    # Enqueue freshly encoded live candidate pool into MoCo ring buffer (detached, with real item_ids!)
    moco_queue.enqueue(
        TrackV3Features(
            aspects=z_asp_leaf.detach()[cand_local_idx],
            arc_tokens=z_arc_leaf.detach()[cand_local_idx],
            dynamics_16=z_dyn_leaf.detach()[cand_local_idx],
        ),
        cand_valid_live,
        log_q=log_q_live,
        log_p_prior=log_p_prior_live,
        item_ids=cand_item_ids_live,
        artist_ids=cand_artist_ids_live,
        select_idx=moco_select_idx,
    )

    return {
        "loss_total": loss_hstu.total.detach() + aux_total_acc,
        "loss_hstu": loss_hstu.total.detach(),
        "loss_infonce": loss_hstu.infonce.detach(),
        "loss_proto_balance": loss_hstu.proto_balance.detach(),
        "loss_xuser_unif": (loss_hstu.xuser_unif.detach() if loss_hstu.xuser_unif is not None else loss_hstu.total.new_zeros(())),
        "loss_gate_entropy": (loss_hstu.gate_entropy.detach() if loss_hstu.gate_entropy is not None else loss_hstu.total.new_zeros(())),
        "loss_listnet": loss_hstu.listnet.detach(),
        "loss_aux": aux_total_acc,
        "loss_cov": cov_acc,
        "loss_decorr": decorr_acc,
        "loss_anchor_622b": anc_acc,
        "loss_anchor_v3_aspect": anc_v3_acc,
        "loss_dino": dino_acc,
        "loss_vocal_teacher": voc_acc,
        "loss_item_norm_reg": norm_reg_acc,
        "pre_l2_aspect_norm_mean": pre_l2_norm_mean.detach(),
        "live_aspect_cos_max": live_asp_cos_max.detach(),
        "live_aspect_pr_min": live_asp_pr_min.detach(),
        "batch_xuser_qmean_cos": geom["cross_user_qmean_cos"],
        "batch_within_proto_cos": geom["within_user_proto_cos"],
        "batch_g_u_eff": geom["g_u_eff"],
        "batch_g_u_min": geom["g_u_min"],
    }


def clip_and_check_finite_on_device(
    params: list[nn.Parameter],
    loss_total: torch.Tensor,
    *,
    max_norm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """XLA-clean single-scalar gradient clip + finite check (ZERO `.item()` calls!).

    Computes global `total_norm = clip_grad_norm_(params, max_norm)` on-device and derives a single
    scalar boolean `all_finite = isfinite(loss_total) & isfinite(total_norm)`. If non-finite, zeros
    out all parameter grads in-place on-device via `torch.where` so `opt.step()` cannot corrupt
    weights between `log_every` host-sync boundaries.
    """
    loss_ok = torch.isfinite(loss_total).all()
    active_params = [p for p in params if p.requires_grad and p.grad is not None]
    if not active_params:
        zero = loss_total.new_zeros((), dtype=torch.float32)
        return zero, loss_ok.detach()

    total_norm = nn.utils.clip_grad_norm_(active_params, max_norm=float(max_norm))
    if not isinstance(total_norm, torch.Tensor):
        total_norm = torch.tensor(float(total_norm), device=loss_total.device, dtype=torch.float32)
    all_finite = loss_ok & torch.isfinite(total_norm).all()
    # On-device guard: zero out non-finite grads without any host sync
    with torch.no_grad():
        for p in active_params:
            assert p.grad is not None
            p.grad.copy_(torch.where(all_finite, p.grad, torch.zeros_like(p.grad)))
    return total_norm.detach(), all_finite.detach()


def run_phase1_hstu_step(
    *,
    hstu: AudioHSTUColBERT,
    hstu_loss_fn: AudioHSTULoss,
    moco_queue: MoCoAspectQueue,
    bank_feats: TrackV3Features,  # (U_static, ...) frozen/pre-extracted track features
    unique_valid_mask: torch.Tensor,  # (U_static,) bool
    hist_local_idx: torch.Tensor,
    hist_mask: torch.Tensor,
    eng: GradedEngagement,
    slow_local_idx: torch.Tensor | None,
    slow_plays: torch.Tensor | None,
    slow_sticky: torch.Tensor | None,
    slow_mask: torch.Tensor | None,
    cand_local_idx: torch.Tensor,
    pos_mask_live: torch.Tensor,
    pos_weights_live: torch.Tensor | None = None,
    oad_neg_mask_live: torch.Tensor | None = None,
    skip_neg_mask_live: torch.Tensor | None = None,
    self_exclude_mask_live: torch.Tensor | None = None,
    slow_recency: torch.Tensor | None = None,
    cand_artist_ids_live: torch.Tensor | None = None,
    exclude_artist_ids: torch.Tensor | None = None,
    unique_item_ids: torch.Tensor | None = None,
    hist_item_ids_raw: torch.Tensor | None = None,
    slow_item_ids_raw: torch.Tensor | None = None,
    pos_item_ids_raw: torch.Tensor | None = None,
    log_q_live: torch.Tensor | None = None,
    log_p_prior_live: torch.Tensor | None = None,
    uniformity_weight: float = 0.05,
    uniformity_var_weight: float = 0.05,  # 4.4.5: was ignored in hstu_only (folded into uniformity_weight)
    mean_norm_weight: float = 1.0,       # 4.4.5: was dropped entirely in hstu_only
    cross_aspect_decorr_weight: float = 0.05,
    w_item_norm_reg_weight: float = 0.0,
    w_item_id_reg_weight: float = 0.0,
    moco_select_idx: torch.Tensor | None = None,
    pure_audio_only: bool = False,
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Static-shape Phase-1 frozen-audio `AudioHSTU-ColBERT` warmup step (zero EncoderV3 forward/backward)."""
    device = bank_feats.aspects.device
    amp_dev = amp_device_type(bank_feats.aspects)
    amp_ctx = (
        torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16)
        if use_bf16 and amp_dev in ("cuda", "cpu", "xla", "tpu")
        else nullcontext()
    )

    hist_audio = bank_feats.gather_leading(hist_local_idx)
    live_cand_audio = bank_feats.gather_leading(cand_local_idx)
    q_feats, q_valid = moco_queue.get_features(dtype=bank_feats.aspects.dtype)
    cand_audio = TrackV3Features(
        aspects=torch.cat([live_cand_audio.aspects, q_feats.aspects], dim=0),
        arc_tokens=torch.cat([live_cand_audio.arc_tokens, q_feats.arc_tokens], dim=0),
        dynamics_16=torch.cat([live_cand_audio.dynamics_16, q_feats.dynamics_16], dim=0),
    )

    B = int(hist_local_idx.shape[0])
    C_live = int(cand_local_idx.shape[0])
    Q_sz = int(q_valid.shape[0])

    slow_input: SlowMemoryInput | None = None
    if slow_local_idx is not None and slow_plays is not None and slow_sticky is not None and slow_mask is not None:
        slow_audio = bank_feats.gather_leading(slow_local_idx)
        slow_input = SlowMemoryInput(
            aspects=slow_audio.aspects,
            play_count=slow_plays,
            sticky_flag=slow_sticky,
            valid_mask=slow_mask,
            recency=slow_recency,
        )

    u_vm = unique_valid_mask.to(device=device, dtype=torch.bool)
    cand_valid_live = u_vm[cand_local_idx]
    cand_item_ids_live: torch.Tensor | None = None
    if unique_item_ids is not None:
        u_ids_d = unique_item_ids.to(device=device, dtype=torch.long)
        u_ids_d = torch.where(u_vm, u_ids_d, torch.full_like(u_ids_d, -1))
        cand_item_ids_live = u_ids_d[cand_local_idx]
    cand_mask_pool = torch.cat([cand_valid_live, q_valid.to(device=device, dtype=torch.bool)], dim=0)
    cand_mask_all = cand_mask_pool.unsqueeze(0).expand(B, C_live + Q_sz)
    q_excl = _build_moco_exclude_mask(
        moco_queue=moco_queue,
        q_valid=q_valid,
        B=B,
        device=device,
        cand_item_ids_live=cand_item_ids_live,
        cand_valid_live=cand_valid_live,
        unique_item_ids=unique_item_ids,
        u_vm=u_vm,
        hist_local_idx=hist_local_idx,
        hist_mask=hist_mask,
        slow_local_idx=slow_local_idx,
        slow_mask=slow_mask,
        hist_item_ids_raw=hist_item_ids_raw,
        slow_item_ids_raw=slow_item_ids_raw,
        pos_item_ids_raw=pos_item_ids_raw,
    )
    live_excl = (
        self_exclude_mask_live.to(device=device, dtype=torch.bool)
        if self_exclude_mask_live is not None
        else torch.zeros((B, C_live), device=device, dtype=torch.bool)
    )
    self_excl_all = torch.cat([live_excl, q_excl], dim=1)
    cand_mask_all = cand_mask_all & (~self_excl_all)
    pos_mask_all = torch.cat(
        [pos_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)],
        dim=1,
    )
    pos_w_all = (
        torch.cat([pos_weights_live.float(), torch.zeros((B, Q_sz), device=device, dtype=torch.float32)], dim=1)
        if pos_weights_live is not None
        else None
    )
    oad_all = (
        torch.cat([oad_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if oad_neg_mask_live is not None
        else None
    )
    skip_all = (
        torch.cat([skip_neg_mask_live.to(device=device, dtype=torch.bool), torch.zeros((B, Q_sz), device=device, dtype=torch.bool)], dim=1)
        if skip_neg_mask_live is not None
        else None
    )
    log_q_all = (
        torch.cat([log_q_live.to(device=device, dtype=torch.float32), moco_queue.log_q.to(device=device, dtype=torch.float32)], dim=0)
        if log_q_live is not None
        else None
    )
    log_p_all = (
        torch.cat([log_p_prior_live.to(device=device, dtype=torch.float32), moco_queue.log_p_prior.to(device=device, dtype=torch.float32)], dim=0)
        if log_p_prior_live is not None
        else None
    )

    cand_artist_all = (
        torch.cat(
            [cand_artist_ids_live.to(device=device, dtype=torch.long), moco_queue.artist_ids.to(device=device, dtype=torch.long)],
            dim=0,
        )
        if cand_artist_ids_live is not None
        else None
    )

    with amp_ctx:
        hstu_out = hstu(
            hist_audio,
            eng,
            hist_mask,
            cand_audio,
            slow_memory=slow_input,
            cand_mask=cand_mask_pool,
            pure_audio_only=pure_audio_only,
        )
        loss_hstu = hstu_loss_fn(
            hstu_out["logits"],
            pos_mask_all,
            cand_mask=cand_mask_all,
            pos_weights=pos_w_all,
            oad_neg_mask=oad_all,
            skip_neg_mask=skip_all,
            log_q_cand=log_q_all,
            log_p_prior=log_p_all,
            q_pos=hstu_out["q_pos"],
            sim_pm=hstu_out["sim_pm"],
            g_u=hstu_out["g_u"],
            cand_artist_ids=cand_artist_all,
            exclude_artist_ids=exclude_artist_ids,
        )

    # P0-5: Regularize W_item_a with uniformity + cross-aspect decorrelation + pre-L2 norm control ONLY in hstu_only!
    reg_loss = loss_hstu.total.new_zeros((), dtype=torch.float32)
    if hstu.item_aspect_proj.requires_grad and (
        float(uniformity_weight) > 0.0
        or float(uniformity_var_weight) > 0.0
        or float(cross_aspect_decorr_weight) > 0.0
        or float(w_item_norm_reg_weight) > 0.0
        or float(w_item_id_reg_weight) > 0.0
    ):
        proj_bank = hstu.project_item_aspects(bank_feats.aspects, pure_audio_only=pure_audio_only)
        if float(uniformity_weight) > 0.0 or float(uniformity_var_weight) > 0.0:
            # Run-plan 4.4.5 fix: honor the configured cov/var split and mean_norm_weight instead of
            # folding both terms into uniformity_weight and silently dropping mean_norm_weight.
            c_l, v_l = compute_aspect_uniformity_loss(
                proj_bank,
                valid_mask=u_vm,
                mean_norm_weight=float(mean_norm_weight),
                include_taste_direct=(not pure_audio_only),
            )
            reg_loss = reg_loss + float(uniformity_weight) * c_l + float(uniformity_var_weight) * v_l
        if float(cross_aspect_decorr_weight) > 0.0:
            d_l = compute_cross_aspect_decorrelation_loss(proj_bank, valid_mask=u_vm, include_taste_direct=(not pure_audio_only))
            reg_loss = reg_loss + float(cross_aspect_decorr_weight) * d_l
        if float(w_item_norm_reg_weight) > 0.0:
            pre_l2 = torch.einsum("aij,naj->nai", hstu.item_aspect_proj.float(), bank_feats.aspects.float())
            pre_norms = pre_l2.norm(dim=-1)  # (U, 8)
            n_m = float(pre_norms.shape[1])
            norm_reg = ((pre_norms - 1.0).pow(2) * u_vm[:, None].float()).sum() / (u_vm.float().sum().clamp_min(1.0) * n_m)
            reg_loss = reg_loss + float(w_item_norm_reg_weight) * norm_reg
        if float(w_item_id_reg_weight) > 0.0:
            w_f = hstu.item_aspect_proj.float()
            eye_w = torch.eye(w_f.shape[1], device=device, dtype=torch.float32).unsqueeze(0).expand_as(w_f)
            id_reg = (w_f - eye_w).pow(2).mean() * float(w_f.shape[1])
            reg_loss = reg_loss + float(w_item_id_reg_weight) * id_reg

    total_loss = loss_hstu.total + reg_loss
    total_loss.backward()

    # Detach lightweight batch geometry telemetry (zero extra graph/sync!)
    with torch.no_grad():
        geom = compute_hstu_geometry_diagnostics(hstu_out["q_pos"].detach(), hstu_out["g_u"].detach())

    moco_queue.enqueue(
        live_cand_audio,
        cand_valid_live,
        log_q=log_q_live,
        log_p_prior=log_p_prior_live,
        item_ids=cand_item_ids_live,
        artist_ids=cand_artist_ids_live,
        select_idx=moco_select_idx,
    )
    return {
        "loss_total": total_loss.detach(),
        "loss_hstu": loss_hstu.total.detach(),
        "loss_infonce": loss_hstu.infonce.detach(),
        "loss_proto_balance": loss_hstu.proto_balance.detach(),
        "loss_xuser_unif": (loss_hstu.xuser_unif.detach() if loss_hstu.xuser_unif is not None else total_loss.new_zeros(())),
        "loss_gate_entropy": (loss_hstu.gate_entropy.detach() if loss_hstu.gate_entropy is not None else total_loss.new_zeros(())),
        "loss_item_proj_reg": reg_loss.detach(),
        "batch_xuser_qmean_cos": geom["cross_user_qmean_cos"],
        "batch_within_proto_cos": geom["within_user_proto_cos"],
        "batch_g_u_eff": geom["g_u_eff"],
        "batch_g_u_min": geom["g_u_min"],
    }


def run_stage1_encoder_step(
    *,
    encoder: EncoderV3ChunkAggNet,
    unique_window_feats: torch.Tensor,
    unique_window_aux: torch.Tensor,
    unique_window_mask: torch.Tensor,
    unique_valid_mask: torch.Tensor,
    micro_bs: int = 16,
    cfg: Train731Config | None = None,
    ref_622b_outputs: dict[str, torch.Tensor] | None = None,
    ref_622b_encoder: EncoderV3ChunkAggNet | None = None,
    ema_encoder: EncoderV3ChunkAggNet | None = None,
    vocal_teacher_emb: torch.Tensor | None = None,
    vocal_teacher_mask: torch.Tensor | None = None,
    vocal_teacher_weight: torch.Tensor | None = None,
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Static-shape Stage-1 `EncoderV3`-only warmup step (zero `AudioHSTU` params/updates).

    Trains `EncoderV3` (new aspect adapters + `AggNet` + any unfrozen top blocks) with full-batch
    uniformity + cross-aspect CKA decorrelation (via 2-pass GradCache leaf), frozen `#622b`
    acoustic anchor, optional encoder-only ASR vocal distillation, and optional DINO-A preview parity.
    """
    c = cfg or Train731Config()
    U_static = int(unique_window_feats.shape[0])
    if U_static % int(micro_bs) != 0:
        raise ValueError(f"U_static={U_static} must be an exact multiple of micro_bs={micro_bs} for static XLA shapes")
    packed_cap = int(c.packed_windows_per_mb) if int(c.packed_windows_per_mb) > 0 else None
    if packed_cap is not None and packed_cap < int(micro_bs):
        raise ValueError(
            f"packed_windows_per_mb={packed_cap} must be >= micro_bs={micro_bs} so every valid track keeps >= 1 window"
        )

    device = next(encoder.parameters()).device
    is_xla = is_xla_device(device)
    amp_dev = amp_device_type(next(encoder.parameters()))
    amp_ctx = (
        torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16)
        if use_bf16 and amp_dev in ("cuda", "cpu", "xla", "tpu")
        else nullcontext()
    )
    mb_compute_dtype = torch.bfloat16 if (use_bf16 and device.type != "cpu") else torch.float32
    eff_window_mask = apply_variable_w_crop_dropout(
        unique_window_mask,
        crop_windows=c.preview_crop_windows,
        crop_prob=c.preview_crop_prob,
        training=encoder.training,
    )
    u_vm = unique_valid_mask.to(device=device, dtype=torch.bool)
    n_chunks = U_static // int(micro_bs)

    # Pass 1: detached full-batch aspects for full-rank uniformity + cross-aspect CKA decorrelation + full-batch DINO-A
    want_dino = bool(c.enable_self_distill) and (ema_encoder is not None) and float(c.dino_preview_weight) > 0.0
    want_ref_enc = (ref_622b_outputs is None) and (ref_622b_encoder is not None) and (
        float(c.anchor_622b_weight) > 0.0 or float(c.anchor_v3_aspect_weight) > 0.0
    )
    need_cf_ref = (float(c.anchor_v3_aspect_weight) > 0.0) and (not c.pure_audio_only)
    ref_dtype = next(ref_622b_encoder.parameters()).dtype if ref_622b_encoder is not None else mb_compute_dtype
    shared_ref_cut = (
        _find_shared_frozen_prefix_layers(encoder, ref_622b_encoder)
        if want_ref_enc and ref_622b_encoder is not None
        else 0
    )
    asp_parts: list[torch.Tensor] = []
    ema_full_parts: list[torch.Tensor] = []
    ref_parts: dict[str, list[torch.Tensor]] = {k: [] for k in _REF_ANCHOR_KEYS} if want_ref_enc else {}
    mb_rng_states: list[dict[str, Any]] = []
    with torch.no_grad():
        for ci in range(n_chunks):
            s0 = ci * int(micro_bs)
            s1 = s0 + int(micro_bs)
            mb_wf = _stage_mb_tensor(unique_window_feats, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
            mb_wa = _stage_mb_tensor(unique_window_aux, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
            mb_wm = _stage_mb_tensor(eff_window_mask, s0, s1, device=device)
            mb_rng_states.append(_capture_rng_state(device))
            with amp_ctx:
                fw_kwargs: dict[str, Any] = dict(
                    include_cf=(not c.pure_audio_only),
                    zero_taste_direct=c.pure_audio_only,
                    return_teacher_preds=False,
                    packed_window_cap=packed_cap,
                )
                if shared_ref_cut > 0:
                    fw_kwargs["return_prefix_end"] = shared_ref_cut
                mb_out = encoder.forward_windows(mb_wf, mb_wa, mb_wm, **fw_kwargs)
            asp_parts.append(mb_out["aspects"].detach().float())
            if want_ref_enc and ref_622b_encoder is not None:
                with amp_ctx:
                    if shared_ref_cut > 0 and "_frozen_prefix" in mb_out:
                        ref_mb = ref_622b_encoder.forward_windows_from_prefix(
                            mb_out["_frozen_prefix"].to(dtype=ref_dtype),
                            mb_wa.to(dtype=ref_dtype),
                            mb_wm,
                            start_idx=shared_ref_cut,
                            include_cf=need_cf_ref,
                            zero_taste_direct=(not need_cf_ref),
                            return_teacher_preds=False,
                            packed_sel_idx=mb_out.get("_packed_sel_idx"),
                            packed_sel_valid=mb_out.get("_packed_sel_valid"),
                            packed_wm_eff=mb_out.get("_packed_wm_eff"),
                        )
                    else:
                        ref_mb = ref_622b_encoder.forward_windows(
                            mb_wf.to(dtype=ref_dtype),
                            mb_wa.to(dtype=ref_dtype),
                            mb_wm,
                            include_cf=need_cf_ref,
                            zero_taste_direct=(not need_cf_ref),
                            return_teacher_preds=False,
                            packed_window_cap=packed_cap,
                        )
                for rk in _REF_ANCHOR_KEYS:
                    if rk in ref_mb:
                        ref_parts[rk].append(ref_mb[rk].detach().to(dtype=mb_compute_dtype))
            if want_dino and ema_encoder is not None:
                mb_wm_full = _stage_mb_tensor(unique_window_mask, s0, s1, device=device)
                with amp_ctx:
                    ema_out = ema_encoder.forward_windows(
                        mb_wf,
                        mb_wa,
                        mb_wm_full,
                        include_cf=(not c.pure_audio_only),
                        zero_taste_direct=c.pure_audio_only,
                        return_teacher_preds=False,
                        packed_window_cap=packed_cap,
                    )
                ema_full_parts.append(ema_out["aspects"].detach().float())
            if is_xla:
                xla_sync()
    post_pass1_rng = _capture_rng_state(device)

    cached_ref_outputs_s1: dict[str, torch.Tensor] | None = (
        ref_622b_outputs
        if ref_622b_outputs is not None
        else ({rk: torch.cat(vs, dim=0).detach() for rk, vs in ref_parts.items() if vs} if want_ref_enc else None)
    )

    z_asp_leaf = torch.cat(asp_parts, dim=0).detach().requires_grad_(True)
    ema_full_all = torch.cat(ema_full_parts, dim=0).detach() if ema_full_parts else None
    want_unif = (float(c.uniformity_cov_weight) > 0.0) or (float(c.uniformity_var_weight) > 0.0)
    if want_unif:
        cov_loss, var_loss = compute_aspect_uniformity_loss(
            z_asp_leaf,
            valid_mask=u_vm,
            mean_norm_weight=float(c.mean_norm_weight),
            include_taste_direct=(not c.pure_audio_only),
        )
        unif_loss = float(c.uniformity_cov_weight) * cov_loss + float(c.uniformity_var_weight) * var_loss
    else:
        cov_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        var_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        unif_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)

    if float(c.cross_aspect_decorr_weight) > 0.0:
        decorr_loss = compute_cross_aspect_decorrelation_loss(
            z_asp_leaf,
            valid_mask=u_vm,
            include_taste_direct=(not c.pure_audio_only),
        )
        decorr_term = float(c.cross_aspect_decorr_weight) * decorr_loss
    else:
        decorr_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        decorr_term = z_asp_leaf.new_zeros((), dtype=torch.float32)

    if want_dino and ema_full_all is not None:
        dino_loss = compute_preview_parity_dino_loss(z_asp_leaf, ema_full_all, valid_mask=u_vm)
        dino_term = float(c.dino_preview_weight) * dino_loss
    else:
        dino_loss = z_asp_leaf.new_zeros((), dtype=torch.float32)
        dino_term = z_asp_leaf.new_zeros((), dtype=torch.float32)

    full_reg = unif_loss + decorr_term + dino_term
    if full_reg.requires_grad:
        full_reg.backward()
    g_asp = (
        z_asp_leaf.grad.detach() if z_asp_leaf.grad is not None else torch.zeros_like(z_asp_leaf)
    ) * u_vm[:, None, None].float()
    if is_xla:
        xla_sync()

    # Pass 2: micro-batched VJP + frozen #622b/v3_aspect anchor + optional vocal teacher
    total_valid_f = u_vm.float().sum().clamp_min(1.0)
    want_vocal = (vocal_teacher_emb is not None) and (float(c.vocal_teacher_weight) > 0.0)
    if want_vocal:
        full_voc_ok = (
            (u_vm & vocal_teacher_mask.to(device=device, dtype=torch.bool))
            if vocal_teacher_mask is not None
            else u_vm
        )
        if vocal_teacher_weight is not None:
            vw_full = vocal_teacher_weight.to(device=device, dtype=torch.float32)
            vw_full_clean = torch.where(
                full_voc_ok & torch.isfinite(vw_full),
                torch.nan_to_num(vw_full, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0, max=1.0),
                torch.zeros_like(vw_full),
            )
            total_voc_f = vw_full_clean.sum().clamp_min(1.0)
        else:
            vw_full_clean = None
            total_voc_f = full_voc_ok.float().sum().clamp_min(1.0)
    else:
        vw_full_clean = None
        total_voc_f = total_valid_f

    aux_total_acc = full_reg.detach()
    anc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    anc_v3_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)
    dino_acc = dino_loss.detach()
    voc_acc = z_asp_leaf.new_zeros((), dtype=torch.float32)

    for ci in range(n_chunks):
        s0 = ci * int(micro_bs)
        s1 = s0 + int(micro_bs)
        mb_vm = u_vm[s0:s1]
        mb_wf = _stage_mb_tensor(unique_window_feats, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
        mb_wa = _stage_mb_tensor(unique_window_aux, s0, s1, device=device, cast_compute_dtype=mb_compute_dtype)
        mb_wm = _stage_mb_tensor(eff_window_mask, s0, s1, device=device)

        if cached_ref_outputs_s1 is not None:
            ref_slice: dict[str, torch.Tensor] | None = {
                k: _stage_mb_tensor(v, s0, s1, device=device) for k, v in cached_ref_outputs_s1.items()
            }
        else:
            ref_slice = None

        _restore_rng_state(mb_rng_states[ci], device)
        with amp_ctx:
            mb_out = encoder.forward_windows(
                mb_wf,
                mb_wa,
                mb_wm,
                include_cf=(not c.pure_audio_only),
                zero_taste_direct=c.pure_audio_only,
                return_teacher_preds=want_vocal,
                packed_window_cap=packed_cap,
            )

        vjp = (mb_out["aspects"].float() * g_asp[s0:s1]).sum()
        voc_e_mb = _stage_mb_tensor(vocal_teacher_emb, s0, s1, device=device) if vocal_teacher_emb is not None else None
        voc_m_mb = _stage_mb_tensor(vocal_teacher_mask, s0, s1, device=device) if vocal_teacher_mask is not None else None
        voc_w_mb = (
            _stage_mb_tensor(vocal_teacher_weight, s0, s1, device=device)
            if vocal_teacher_weight is not None
            else None
        )
        aux = compute_encoder_v3_aux_losses(
            mb_out,
            valid_mask=mb_vm,
            ref_622b_outputs=ref_slice,
            ema_full_aspects=None,
            vocal_teacher_emb=voc_e_mb,
            vocal_teacher_mask=voc_m_mb,
            vocal_teacher_weight=voc_w_mb,
            uniformity_cov_weight=0.0,
            uniformity_var_weight=0.0,
            cross_aspect_decorr_weight=0.0,
            anchor_622b_weight=c.anchor_622b_weight,
            anchor_v3_aspect_weight=c.anchor_v3_aspect_weight,
            dino_preview_weight=0.0,
            optional_teacher_weight=c.vocal_teacher_weight if want_vocal else 0.0,
            include_taste_direct=(not c.pure_audio_only),
            require_ref_if_anchor_enabled=(ref_622b_encoder is not None or ref_622b_outputs is not None),
        )
        chunk_w = mb_vm.float().sum() / total_valid_f
        if want_vocal and vw_full_clean is not None:
            voc_w = vw_full_clean[s0:s1].sum() / total_voc_f
        elif want_vocal and voc_m_mb is not None:
            voc_w = (mb_vm & voc_m_mb.to(device=device, dtype=torch.bool)).float().sum() / total_voc_f
        else:
            voc_w = chunk_w

        l_anc_v3 = aux.anchor_v3_aspect if aux.anchor_v3_aspect is not None else z_asp_leaf.new_zeros((), dtype=torch.float32)
        aux_chunk_weighted = (
            float(c.anchor_622b_weight) * chunk_w * aux.anchor_622b
            + float(c.anchor_v3_aspect_weight) * chunk_w * l_anc_v3
            + (float(c.vocal_teacher_weight) if want_vocal else 0.0) * voc_w * aux.optional_teachers
        )
        (vjp + aux_chunk_weighted).backward()
        aux_total_acc = aux_total_acc + aux_chunk_weighted.detach()
        anc_acc = anc_acc + (chunk_w * aux.anchor_622b.detach())
        anc_v3_acc = anc_v3_acc + (chunk_w * l_anc_v3.detach())
        voc_acc = voc_acc + (voc_w * aux.optional_teachers.detach())
        if is_xla:
            xla_sync()

    _restore_rng_state(post_pass1_rng, device)
    return {
        "loss_total": aux_total_acc,
        "loss_aux": aux_total_acc,
        "loss_cov": cov_loss.detach(),
        "loss_decorr": decorr_loss.detach(),
        "loss_anchor_622b": anc_acc,
        "loss_anchor_v3_aspect": anc_v3_acc,
        "loss_dino": dino_acc,
        "loss_vocal_teacher": voc_acc,
    }


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def build_optimizer(
    encoder: EncoderV3ChunkAggNet | None,
    hstu: AudioHSTUColBERT | None,
    cfg: Train731Config,
    *,
    is_xla: bool = False,
    is_tpu: bool = False,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """Build parameter-grouped AdamW (differential LRs + XLA/TPU-safe `capturable=True, foreach=False`)."""
    no_decay_tokens = ("bias", "norm", "ln_", "subln", "ls_", "gate", "logit", "alpha", "beta", "margin", "temperature", "raw_")
    groups_map: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("trunk", True): [],
        ("trunk", False): [],
        ("new_v3", True): [],
        ("new_v3", False): [],
        ("hstu", True): [],
        ("hstu", False): [],
    }
    if encoder is not None:
        for name, p in encoder.named_parameters():
            if not p.requires_grad:
                continue
            is_trunk = name.startswith("chunk_encoder.")
            bucket = "trunk" if is_trunk else "new_v3"
            decay = (p.ndim >= 2) and not any(tok in name.lower() for tok in no_decay_tokens)
            groups_map[(bucket, decay)].append(p)
    if hstu is not None:
        for name, p in hstu.named_parameters():
            if not p.requires_grad:
                continue
            decay = (p.ndim >= 2) and not any(tok in name.lower() for tok in no_decay_tokens)
            groups_map[("hstu", decay)].append(p)

    lr_map = {"trunk": cfg.lr_encoder, "new_v3": cfg.lr_new_heads, "hstu": cfg.lr_hstu}
    use_device_lr = bool(is_xla or is_tpu)
    param_groups: list[dict[str, Any]] = []
    for (bucket, decay), params in groups_map.items():
        if not params:
            continue
        lr_val = float(lr_map[bucket])
        g: dict[str, Any] = {
            "params": params,
            "lr": torch.tensor(lr_val, dtype=torch.float32).to(device=device) if (use_device_lr and device is not None) else lr_val,
            "weight_decay": float(cfg.weight_decay) if decay else 0.0,
        }
        if use_device_lr:
            g["_xla_lr_float"] = lr_val
        param_groups.append(g)

    use_tensor_lr = use_device_lr or any(isinstance(g.get("lr"), torch.Tensor) for g in param_groups)
    if use_tensor_lr:
        # Match encoder_v2/distill.py:4034-4042 so PyTorch AdamW accepts tensor LRs without XLA/capturable crashes
        return torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=False,
            foreach=False,
            capturable=True,
        )
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)


def run_synthetic_smoke(cfg: Train731Config, *, out_dir: Path, uploader: NativeDriveV3Uploader | None = None) -> dict[str, Any]:
    """Deterministic CPU/XLA static-shape smoke run verifying end-to-end 3-pass GradCache + export folding."""
    torch.manual_seed(cfg.seed)
    device = resolve_torch_device("auto")
    is_xla = is_xla_device(device)
    is_tpu = is_tpu_device(device)

    enc_cfg = EncoderV3Config.tiny(
        pool_cf_temperature=cfg.pool_cf_temperature,
        preview_crop_prob=cfg.preview_crop_prob,
        preview_crop_windows=cfg.preview_crop_windows,
    )
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    encoder = EncoderV3ChunkAggNet(enc_cfg).to(device)
    hstu = AudioHSTUColBERT(hstu_cfg).to(device)
    encoder.configure_stage2_unfreezing(min(cfg.unfreeze_top_blocks, enc_cfg.n_layers))

    ema_encoder = copy.deepcopy(encoder).eval() if cfg.enable_self_distill else None
    if ema_encoder is not None:
        for p in ema_encoder.parameters():
            p.requires_grad = False

    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = MoCoAspectQueue(
        queue_size=max(4, min(cfg.queue_size, 16)),
        n_aspects=enc_cfg.n_aspects,
        d_aspect=enc_cfg.d_aspect,
        n_arc=enc_cfg.n_arc_tokens,
        dyn_dim=enc_cfg.dynamics_dim,
    ).to(device)
    opt = build_optimizer(encoder, hstu, cfg, is_xla=is_xla, is_tpu=is_tpu, device=device)
    sched = build_xla_safe_lambda_lr(opt, lr_lambda=lambda s: min(1.0, (s + 1) / max(1, min(10, cfg.steps))))
    hb = ForegroundHeartbeat(interval_sec=cfg.heartbeat_sec)

    U = max(4, min(cfg.u_static, 8))
    mb = max(2, min(cfg.micro_bs, 4))
    U = (U // mb) * mb
    B = max(2, min(cfg.batch_size, 4))
    L_f = min(cfg.l_fast, 8)
    L_s = min(cfg.l_slow, 6)
    S_max = enc_cfg.max_windows
    T_frames = 36  # 6 tokens per window for fast smoke

    wf = torch.randn(U, S_max, 240, T_frames, device=device)
    wa = torch.randn(U, S_max, T_frames, 4, device=device)
    wm = torch.ones(U, S_max, device=device, dtype=torch.bool)
    wm[U // 2 :, 2:] = False  # mix of W=6 full tracks and W=2 30s previews
    u_vm = torch.ones(U, device=device, dtype=torch.bool)

    h_idx = torch.randint(0, U, (B, L_f), device=device)
    h_mask = torch.ones(B, L_f, device=device, dtype=torch.bool)
    eng = GradedEngagement(
        tier=torch.tensor([[1, 2, -1, -2, 1, 2, 1, 1][:L_f]] * B, device=device, dtype=torch.long),
        delta_prev_sec=torch.rand(B, L_f, device=device) * 300.0,
        session_id=torch.cumsum((torch.rand(B, L_f, device=device) > 0.7).long(), dim=1),
        play_count=torch.randint(1, 5, (B, L_f), device=device).float(),
        completion_ratio=torch.rand(B, L_f, device=device),
    )
    s_idx = torch.randint(0, U, (B, L_s), device=device)
    s_plays = torch.randint(1, 10, (B, L_s), device=device).float()
    s_sticky = (s_plays >= 3).float()
    s_mask = torch.ones(B, L_s, device=device, dtype=torch.bool)
    cand_idx = torch.arange(U, device=device)
    pos_mask = torch.zeros(B, U, device=device, dtype=torch.bool)
    pos_mask[:, 0] = True
    voc_emb = torch.randn(U, enc_cfg.teacher_vocal_lyric_dim, device=device)
    voc_mask = torch.zeros(U, device=device, dtype=torch.bool)  # default absent (static 0 mask!)

    last_metrics: dict[str, float] = {}
    trainable_params = [p for p in list(encoder.parameters()) + list(hstu.parameters()) if p.requires_grad]
    log_every = max(1, int(cfg.log_every))
    any_nonfinite_since_log = torch.tensor(False, device=device, dtype=torch.bool)
    for step in range(1, int(cfg.steps) + 1):
        opt.zero_grad(set_to_none=True)
        res = run_v3_gradcache_step(
            encoder=encoder,
            hstu=hstu,
            hstu_loss_fn=loss_fn,
            moco_queue=moco,
            unique_window_feats=wf,
            unique_window_aux=wa,
            unique_window_mask=wm,
            unique_valid_mask=u_vm,
            hist_local_idx=h_idx,
            hist_mask=h_mask,
            eng=eng,
            slow_local_idx=s_idx,
            slow_plays=s_plays,
            slow_sticky=s_sticky,
            slow_mask=s_mask,
            cand_local_idx=cand_idx,
            pos_mask_live=pos_mask,
            micro_bs=mb,
            cfg=cfg,
            ema_encoder=ema_encoder,
            vocal_teacher_emb=voc_emb,
            vocal_teacher_mask=voc_mask,
            use_bf16=(device.type != "cpu"),
        )
        grad_norm_t, step_finite_t = clip_and_check_finite_on_device(
            trainable_params,
            res["loss_total"],
            max_norm=float(cfg.grad_clip),
        )
        # W1 audit_12 F2: raise NonFiniteStepError STRICTLY BEFORE opt.step() on eager devices,
        # and zero LR on-device on XLA/TPU so momentum/weight-decay never mutates weights!
        if (not is_xla) and (not is_tpu):
            if not bool(step_finite_t.item()):
                raise NonFiniteStepError(f"Non-finite loss or gradient detected BEFORE opt.step() at step {step}")
        else:
            any_nonfinite_since_log = any_nonfinite_since_log | (~step_finite_t)
            for g in opt.param_groups:
                if isinstance(g.get("lr"), torch.Tensor):
                    g["lr"].mul_(step_finite_t.to(dtype=g["lr"].dtype))
        opt.step()
        _step_scheduler_xla_safe(sched, opt, is_xla=is_xla or is_tpu)
        if ema_encoder is not None:
            _ema_lerp_update(list(ema_encoder.parameters()), list(encoder.parameters()), 1.0 - float(cfg.ema_decay))
        if is_xla:
            xla_sync(wait=False)
        elif is_tpu:
            tpu_sync(wait=False)

        # Single host-sync boundary ONLY on log_every (or final step): ZERO per-param / per-step `.item()`!
        if (step % log_every == 0) or (step == int(cfg.steps)):
            if bool(any_nonfinite_since_log.item()):
                raise NonFiniteStepError(f"Non-finite loss or gradient detected at/before step {step}")
            any_nonfinite_since_log.zero_()
            last_metrics = {k: float(v.detach().cpu().item()) for k, v in res.items()}
            last_metrics["grad_norm"] = float(grad_norm_t.detach().cpu().item())
            hb.maybe_emit(step, last_metrics, force=(step == int(cfg.steps)))

    # Save atomic checkpoint + optional fused standalone export + optional Drive API v3 upload
    smoke_payload: dict[str, Any] = {
        "step": int(cfg.steps),
        "mode": cfg.mode,
        "arch_version": enc_cfg.arch_version,
        "encoder_cfg": enc_cfg.to_dict(),
        "hstu_cfg": hstu_cfg.to_dict(),
        "train_cfg": asdict(cfg),
        "encoder_state": encoder.state_dict(),
        "hstu_state": hstu.state_dict(),
        "moco_queue_state": moco.state_dict(),
        "optimizer_state": _export_optimizer_state_portable(opt),
        "scheduler_state": sched.state_dict(),
        "metrics": last_metrics,
    }
    if ema_encoder is not None:
        smoke_payload["ema_encoder_state"] = ema_encoder.state_dict()
    ckpt_path = _save_atomic_checkpoint(out_dir / "ckpt_731_latest.pt", smoke_payload)
    upload_res = uploader.upload_file(ckpt_path) if (uploader is not None and uploader.enabled) else {"uploaded": False}

    # Verify standalone fused export cleanly on a copy
    enc_export = copy.deepcopy(encoder).eval()
    hstu_export = copy.deepcopy(hstu).eval()
    fuse_info = fuse_item_projection_into_encoder(enc_export, hstu_export)

    return {
        "steps": int(cfg.steps),
        "metrics": last_metrics,
        "checkpoint": str(ckpt_path),
        "drive_upload": upload_res,
        "fuse_export": fuse_info,
    }


def compute_hstu_geometry_diagnostics(
    q_pos: torch.Tensor,
    g_u: torch.Tensor,
    *,
    scores: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """On-device static-shape geometry monitor catching query collapse & aspect-gate death immediately."""
    qp = q_pos.detach().float()  # (B, K_u, 8, Da)
    gf = g_u.detach().float()  # (B, 8)
    B, K_u, M, _Da = qp.shape
    device = qp.device
    zero = qp.new_zeros(())

    active_a = (qp.norm(dim=-1).mean(dim=(0, 1)) > 1e-4).float()  # (8,)
    n_act = active_a.sum().clamp_min(1.0)

    if K_u > 1:
        gp = torch.einsum("bmad,bnad->bamn", qp, qp)
        off_p = (~torch.eye(K_u, device=device, dtype=torch.bool)).float()
        w_ba = (gp * off_p[None, None, :, :]).sum(dim=(-2, -1)) / float(K_u * (K_u - 1))
        within_cos = (w_ba.mean(dim=0) * active_a).sum() / n_act
    else:
        within_cos = zero

    if B > 1:
        qm = qp.mean(dim=1)  # (B, 8, Da)
        qm_n = qm.norm(dim=-1, keepdim=True)
        qbar = torch.where(qm_n > 1e-6, qm / qm_n.clamp_min(1e-6), torch.zeros_like(qm))
        gu_mat = torch.einsum("bad,cad->abc", qbar, qbar)  # (8, B, B)
        off_u = (~torch.eye(B, device=device, dtype=torch.bool)).float()
        x_a = (gu_mat * off_u.unsqueeze(0)).sum(dim=(-2, -1)) / float(B * (B - 1))
        xuser_cos = (x_a * active_a).sum() / n_act
    else:
        xuser_cos = zero

    g_eff = (1.0 / gf.pow(2).sum(dim=-1).clamp_min(1e-6)).mean()
    g_mean_a = gf.mean(dim=0)  # (8,)
    g_min = torch.where(active_a > 0.5, g_mean_a, torch.ones_like(g_mean_a)).min()

    out = {
        "within_user_proto_cos": within_cos,
        "cross_user_qmean_cos": xuser_cos,
        "g_u_eff": g_eff,
        "g_u_min": g_min,
    }
    if scores is not None and int(scores.shape[0]) > 1:
        sf = scores.detach().float()
        sc = sf - sf.mean(dim=-1, keepdim=True)
        sd = sc.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-6)
        sz = sc / sd
        cmat = (sz @ sz.T) / float(max(1, int(sf.shape[1])))
        off_s = (~torch.eye(int(sf.shape[0]), device=device, dtype=torch.bool)).float()
        out["cross_user_score_corr"] = (cmat * off_s).sum() / float(int(sf.shape[0]) * (int(sf.shape[0]) - 1))
    return out


def _normalize_sha256(value: Any, *, label: str) -> str:
    """Return a lowercase sha256 pin or reject anything except exactly 64 hex digits."""
    if not isinstance(value, (str, np.str_)):
        raise ValueError(f"FAIL-CLOSED: {label} must be a string of exactly 64 hexadecimal characters.")
    normalized = str(value).strip().lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError(
            f"FAIL-CLOSED: {label} must be exactly 64 hexadecimal characters; "
            f"got length {len(normalized)} with non-hex or malformed content."
        )
    return normalized


def _online_ug1k_guard_ok(
    *,
    xcorr: float,
    g_eff: float,
    aspect_cos_max: float,
    live_pr_ok: bool,
    mean_ndcg: float,
    min_ndcg_gate: float,
    bank_stale: bool,
) -> bool:
    """Fail-closed online ug1k collapse guard (#731 v3: xcorr < 0.40, asp_cos_max < 0.25, g_eff >= 5.0).

    Wave-7 p0-2: a STALE item bank (live encoder present but the bank could not be refreshed)
    never passes, even when every geometric clause is healthy, because the gate would score a
    frozen bank. Any non-finite input also fails closed (NaN/Inf never PASS).
    """
    vals = (xcorr, g_eff, aspect_cos_max, mean_ndcg, min_ndcg_gate)
    if not all(math.isfinite(float(v)) for v in vals):
        return False
    if bool(bank_stale):
        return False
    return bool(
        (abs(float(xcorr)) < 0.40)
        and (float(g_eff) >= 5.0)
        and (float(aspect_cos_max) < 0.25)
        and bool(live_pr_ok)
        and (float(mean_ndcg) >= float(min_ndcg_gate))
    )


def _sha256_file_stream(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute SHA256 of a file in bounded-RAM streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _advise_mmap_dontneed(arr: Any) -> None:
    """Drop faulted read-only memmap pages from process RSS after streaming a mini-batch (B4)."""
    if not isinstance(arr, np.memmap):
        return
    mm = getattr(arr, "_mmap", None)
    if mm is None or not hasattr(mmap, "MADV_DONTNEED"):
        return
    try:
        mm.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        pass


def _ndcg_at_k_from_logits(
    logits: np.ndarray,
    pos_mask: np.ndarray,
    cand_mask: np.ndarray | None = None,
    *,
    k: int = 20,
) -> float:
    """Mean ndcg@k over rows with >= 1 positive, ranking valid candidates by logit desc.

    #1026 P0-5: `val_ndcg@20` on the same pool as the val loss, so checkpoint selection can use a
    ranking metric instead of the quality-inverted `val_loss_total` / `val_loss_infonce`.
    """
    lg = np.asarray(logits, dtype=np.float64)
    pm = np.asarray(pos_mask, dtype=bool)
    cm = np.ones_like(pm) if cand_mask is None else np.asarray(cand_mask, dtype=bool)
    pm = pm & cm
    vals: list[float] = []
    for i in range(lg.shape[0]):
        n_pos = int(pm[i].sum())
        if n_pos == 0 or not bool(cm[i].any()):
            continue
        scores = np.where(cm[i], lg[i], -np.inf)
        order = np.argsort(-scores, kind="stable")
        ranked_pos = pm[i][order][:k].astype(np.float64)
        discounts = 1.0 / np.log2(np.arange(2, ranked_pos.size + 2))
        dcg = float((ranked_pos * discounts).sum())
        n_ideal = min(n_pos, k)
        ideal = np.ones(n_ideal, dtype=np.float64)
        idcg = float((ideal * (1.0 / np.log2(np.arange(2, n_ideal + 2)))).sum())
        vals.append(dcg / idcg if idcg > 0.0 else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def shuffled_positives_null_metrics(
    scores: np.ndarray,
    pools: list[np.ndarray],
    targets: list[set[int]],
    *,
    arts: np.ndarray,
    seed: int = 1233,
    top_k: int = 20,
) -> dict[str, float]:
    """#1026 P0-5 shuffled-positives null control for the online ug1k gate.

    Replaces each user's positive targets with an equal number of uniformly sampled pool items
    (seeded) and recomputes ndcg@20 / roc_auc through the SAME ranking code paths
    (`fast_rank_subset_artist_capped` / `extended_rank_metrics` / `fast_roc_auc`). A healthy eval
    pipeline must produce null auc ~ 0.50 and null ndcg ~ 0; a null auc far from 0.50 means the
    gate itself is leaking or degenerate, independent of model quality.
    """
    from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
    from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, fast_roc_auc

    rng = np.random.default_rng(int(seed))
    sc_all = np.asarray(scores, dtype=np.float32)
    nd_all: list[float] = []
    auc_all: list[float] = []
    for i in range(len(pools)):
        pool = np.asarray(pools[i], dtype=np.int64)
        n_t = len(targets[i])
        if pool.size == 0 or n_t == 0:
            continue
        sc_u = sc_all[i]
        k = min(n_t, int(pool.size))
        null_tgts = {int(x) for x in rng.choice(pool, size=k, replace=False)}
        top = fast_rank_subset_artist_capped(sc_u, pool, arts, top_k=top_k, max_per_artist=None)
        nd_all.append(float(extended_rank_metrics(top, null_tgts)["ndcg@20"]))
        pos_m = np.isin(pool, np.fromiter(null_tgts, dtype=np.int64, count=len(null_tgts)))
        auc_all.append(float(fast_roc_auc(sc_u[pool], pos_m)))
    return {
        "null_ndcg@20": float(np.mean(nd_all)) if nd_all else 0.0,
        "null_roc_auc": float(np.mean(auc_all)) if auc_all else 0.5,
    }


class OnlineUG1kEvaluator:
    """Fast zero-leakage 128-user `ug1k` retrieval & collapse gate (`final_test` STRICTLY untouched!).

    Supports BOTH:
      - Primary B4 mmap `.npy` directory bundle (`online_ug1k_bundle/` with `manifest.json` +
        per-file SHA256 verification and `np.load(..., mmap_mode='r')` for zero 35.88 GB RAM spike)
      - Legacy small `.npz` bundles (<= 2 GiB, with optional embedded `array_sha256_json` verification)
    """

    MAX_LEGACY_NPZ_BYTES = 2 * (1024 ** 3)

    def __init__(
        self,
        v3_ug1k_npz: str | Path,
        *,
        n_users: int = 128,
        l_fast: int = 256,
        l_slow: int = 256,
        seed: int = 7,
        ug1k_dir: str | Path | None = None,
        apply_p01_zca: bool = False,
        whiten_eps_ratio: float = 0.02,
        aspect_zca_state: dict[str, Any] | None = None,
        item_aspect_proj: torch.Tensor | np.ndarray | None = None,
        expected_v3_init_sha256: str | None = None,
        expected_bundle_sha256: str | None = None,
    ):
        from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
        from eigenrhythm.bench.underground_1k.evaluate import (
            extended_rank_metrics,
            fast_roc_auc,
            load_ug1k_corpus,
        )

        self._extended_rank_metrics = extended_rank_metrics
        self._fast_rank = fast_rank_subset_artist_capped
        self._fast_roc_auc = fast_roc_auc
        self._cpu_hstu: AudioHSTUColBERT | None = None
        self._saved_zca_state = aspect_zca_state
        self._apply_p01_zca = bool(apply_p01_zca)
        self._whiten_eps_ratio = float(whiten_eps_ratio)
        self.bank_refresh_count: int = 0
        self.npz_provenance_sha256: str | None = None
        self.npz_provenance_keys: dict[str, str] = {}
        self.bundle_content_sha256: str | None = None
        self.bundle_format: str = "legacy_npz"
        self._null_seed = int(seed)  # #1026 P0-5 shuffled-positives null-control seed
        self._bank_windows: dict[str, np.ndarray] | None = None

        bundle_path = Path(v3_ug1k_npz)
        user_keys = (
            "arts",
            "h_idx",
            "h_mask",
            "h_tier",
            "h_dt",
            "h_sess",
            "h_plays",
            "h_comp",
            "s_idx",
            "s_plays",
            "s_sticky",
            "s_mask",
            "pool_ptr",
            "pool_idx",
            "target_ptr",
            "target_idx",
        )
        bundle_data: dict[str, np.ndarray] = {}
        bundle_zca_mu: np.ndarray | None = None
        bundle_zca_mat: np.ndarray | None = None
        bundle_zca_fp: str | None = None
        npz_has_zca = False
        is_self_contained = False

        if bundle_path.is_dir():
            # Primary B4 mmap directory format: verify actual SHA256 of EVERY bundle file + mmap windows!
            self.bundle_format = "online_ug1k_mmap_v1"
            manifest_path = bundle_path / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError(
                    f"FAIL-CLOSED (B4): online_ug1k mmap directory {bundle_path} missing manifest.json"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
                raise ValueError(
                    f"FAIL-CLOSED (B4): online_ug1k manifest {manifest_path} missing non-empty 'files' checksum table"
                )
            files_meta: dict[str, Any] = manifest["files"]
            verified_hashes: dict[str, str] = {}
            for fname, fmeta in files_meta.items():
                fp = bundle_path / str(fname)
                if not fp.is_file():
                    raise ValueError(f"FAIL-CLOSED (B4): online_ug1k bundle missing file {fp}")
                exp_fsha = _normalize_sha256(
                    fmeta["sha256"] if isinstance(fmeta, dict) else fmeta,
                    label=f"bundle file {fname} sha256",
                )
                act_fsha = _sha256_file_stream(fp)
                if act_fsha != exp_fsha:
                    raise ValueError(
                        f"FAIL-CLOSED (B4): online_ug1k bundle SHA256 mismatch for {fname}: "
                        f"actual={act_fsha[:12]}... != manifest={exp_fsha[:12]}..."
                    )
                verified_hashes[str(fname)] = act_fsha

            h_canon = hashlib.sha256()
            for fname in sorted(verified_hashes):
                h_canon.update(f"{fname}:{verified_hashes[fname]}\n".encode("utf-8"))
            canon_bundle_sha = h_canon.hexdigest()
            if "bundle_sha256" in manifest and manifest["bundle_sha256"] is not None:
                decl_bsha = _normalize_sha256(manifest["bundle_sha256"], label="manifest bundle_sha256")
                if decl_bsha != canon_bundle_sha:
                    raise ValueError(
                        f"FAIL-CLOSED (B4): online_ug1k manifest bundle_sha256 mismatch: "
                        f"declared={decl_bsha[:12]}... != computed={canon_bundle_sha[:12]}..."
                    )
            self.bundle_content_sha256 = canon_bundle_sha

            for pk in ("v3_init_sha256", "source_ckpt_sha256", "ckpt_sha256"):
                if pk in manifest and manifest[pk] is not None:
                    self.npz_provenance_keys[pk] = _normalize_sha256(
                        manifest[pk],
                        label=f"bundle provenance {pk}",
                    )
            npz_has_zca = bool(manifest.get("aspect_zca_enabled", False))
            if (bundle_path / "zca_mu.npy").is_file() and (bundle_path / "zca_mat.npy").is_file():
                bundle_zca_mu = np.asarray(np.load(bundle_path / "zca_mu.npy"), dtype=np.float32)
                bundle_zca_mat = np.asarray(np.load(bundle_path / "zca_mat.npy"), dtype=np.float32)
            if manifest.get("zca_transform_sha256") is not None:
                bundle_zca_fp = normalize_zca_fingerprint(
                    manifest["zca_transform_sha256"],
                    label="bundle zca_transform_sha256",
                )

            asp = np.asarray(np.load(bundle_path / "aspects.npy"), dtype=np.float32)
            asp = asp / np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
            arc = np.asarray(np.load(bundle_path / "arc_tokens.npy"), dtype=np.float32)
            dyn = np.asarray(np.load(bundle_path / "dynamics_16.npy"), dtype=np.float32)

            wf_p = bundle_path / "window_feats.npy"
            wa_p = bundle_path / "window_aux.npy"
            wm_p = bundle_path / "window_mask.npy"
            if wf_p.is_file() and wa_p.is_file() and wm_p.is_file():
                # Strictly mmap_mode="r": ZERO 35.88 GB RAM allocation!
                self._bank_windows = {
                    "window_feats": np.load(wf_p, mmap_mode="r"),
                    "window_aux": np.load(wa_p, mmap_mode="r"),
                    "window_mask": np.load(wm_p, mmap_mode="r"),
                }

            is_self_contained = all((bundle_path / f"{bk}.npy").is_file() for bk in ("h_idx", "arts", "pool_ptr"))
            if is_self_contained:
                for bk in user_keys:
                    bundle_data[bk] = np.asarray(np.load(bundle_path / f"{bk}.npy"))
        else:
            if not bundle_path.is_file():
                raise FileNotFoundError(f"online_ug1k bundle not found: {bundle_path}")
            fsize = int(bundle_path.stat().st_size)
            if fsize > self.MAX_LEGACY_NPZ_BYTES:
                raise ValueError(
                    f"FAIL-CLOSED (B4): refusing to load monolithic {fsize / (1024 ** 3):.2f} GiB .npz "
                    f"into host RAM ({bundle_path}); rebuild as mmap directory bundle via "
                    "scripts/cat3_build_online_ug1k_bundle.py!"
                )
            self.bundle_content_sha256 = _sha256_file_stream(bundle_path)
            with np.load(bundle_path, allow_pickle=False) as z:
                if "array_sha256_json" in z.files:
                    decl_arr_hashes = json.loads(str(np.asarray(z["array_sha256_json"]).item()))
                    if not isinstance(decl_arr_hashes, dict):
                        raise ValueError("FAIL-CLOSED (B4): malformed array_sha256_json in .npz bundle")
                    for arr_k, exp_ah in decl_arr_hashes.items():
                        if arr_k not in z.files:
                            raise ValueError(f"FAIL-CLOSED (B4): .npz bundle missing checksummed array {arr_k!r}")
                        exp_norm = _normalize_sha256(exp_ah, label=f"npz array {arr_k} sha256")
                        v_chk = np.asarray(z[arr_k])
                        h_arr = hashlib.sha256()
                        h_arr.update(f"{tuple(v_chk.shape)}:{v_chk.dtype.str}:".encode("utf-8"))
                        h_arr.update(np.ascontiguousarray(v_chk).tobytes())
                        if h_arr.hexdigest() != exp_norm:
                            raise ValueError(
                                f"FAIL-CLOSED (B4): online_ug1k .npz array SHA256 mismatch for {arr_k!r}"
                            )
                asp = np.asarray(z["aspects"], dtype=np.float32)
                asp = asp / np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
                arc = np.asarray(z["arc_tokens"], dtype=np.float32)
                dyn = np.asarray(z["dynamics_16"], dtype=np.float32)
                npz_has_zca = bool(np.asarray(z["aspect_zca_enabled"]).item()) if "aspect_zca_enabled" in z.files else False
                bundle_zca_mu = np.asarray(z["zca_mu"], dtype=np.float32) if "zca_mu" in z.files else None
                bundle_zca_mat = np.asarray(z["zca_mat"], dtype=np.float32) if "zca_mat" in z.files else None
                bundle_zca_fp = (
                    normalize_zca_fingerprint(
                        np.asarray(z["zca_transform_sha256"]).item(),
                        label="bundle zca_transform_sha256",
                    )
                    if "zca_transform_sha256" in z.files
                    else None
                )
                for pk in ("v3_init_sha256", "source_ckpt_sha256", "ckpt_sha256"):
                    if pk in z.files:
                        self.npz_provenance_keys[pk] = _normalize_sha256(
                            np.asarray(z[pk]).item(),
                            label=f"bundle provenance {pk}",
                        )
                if "window_feats" in z.files and "window_aux" in z.files and "window_mask" in z.files:
                    self._bank_windows = {
                        "window_feats": np.asarray(z["window_feats"]),
                        "window_aux": np.asarray(z["window_aux"]),
                        "window_mask": np.asarray(z["window_mask"], dtype=bool),
                    }
                is_self_contained = "h_idx" in z.files and "arts" in z.files and "pool_ptr" in z.files
                if is_self_contained:
                    for bk in user_keys:
                        bundle_data[bk] = np.asarray(z[bk])

        if expected_bundle_sha256 is not None and str(expected_bundle_sha256).strip():
            exp_bsha = _normalize_sha256(expected_bundle_sha256, label="expected_bundle_sha256")
            if self.bundle_content_sha256 != exp_bsha:
                raise ValueError(
                    f"FAIL-CLOSED (B4): online_ug1k bundle content SHA256 mismatch: "
                    f"actual={str(self.bundle_content_sha256)[:12]}... != expected={exp_bsha[:12]}..."
                )

        # Wave-7 p0-3: provenance is STRICT always (no warning-only bypass, no stale-key shadowing).
        # A bundle's own hash is only a claim; an external pin is required before it can be trusted.
        distinct_prov = {v.strip().lower() for v in self.npz_provenance_keys.values()}
        if len(distinct_prov) > 1:
            raise ValueError(
                f"FAIL-CLOSED: online_ug1k_npz={v3_ug1k_npz} has CONFLICTING provenance keys "
                f"{self.npz_provenance_keys}; a stale key must never shadow a fresh one. Rebuild the bundle."
            )
        if self.npz_provenance_keys:
            self.npz_provenance_sha256 = next(iter(self.npz_provenance_keys.values()))
        if expected_v3_init_sha256 is None or (
            isinstance(expected_v3_init_sha256, (str, np.str_))
            and not str(expected_v3_init_sha256).strip()
        ):
            raise ValueError(
                f"FAIL-CLOSED: online_ug1k_npz={v3_ug1k_npz} has no external expected sha256; "
                "bundle origin is unverifiable because self-described provenance is not external verification. "
                "Derive the expected sha from the init encoder checkpoint, pass "
                "--online-ug1k-expected-sha256, or resume from a checkpoint pinning online_ug1k_provenance "
                "(wave-7 p0-3 strict provenance)."
            )
        exp_sha = _normalize_sha256(expected_v3_init_sha256, label="expected_v3_init_sha256")
        if self.npz_provenance_sha256 is None:
            raise ValueError(
                f"FAIL-CLOSED: online_ug1k_npz={v3_ug1k_npz} has no provenance metadata "
                f"(expected {exp_sha[:12]}...); rebuild the bundle with v3_init_sha256! "
                "(wave-7 p0-3: warning-only bypass removed, provenance is strict by default)"
            )
        if self.npz_provenance_sha256.lower() != exp_sha:
            raise ValueError(
                f"FAIL-CLOSED: online_ug1k_npz provenance mismatch! "
                f"bundle={self.npz_provenance_sha256[:12]}... != expected v3_init={exp_sha[:12]}... "
                f"({v3_ug1k_npz})"
            )
        bundle_arts: np.ndarray | None = None
        bundle_targets: np.ndarray | None = None
        if is_self_contained:
            n_items_bundle = int(asp.shape[0])
            bundle_arts = validate_integer_ids(
                bundle_data["arts"],
                label="OnlineUG1kEvaluator arts",
            )
            if bundle_arts.shape[0] != n_items_bundle:
                raise ValueError(
                    f"FAIL-CLOSED: OnlineUG1kEvaluator allow_only ZCA requires per-track artist ids "
                    f"(arts has {bundle_arts.shape[0]} rows != n_items {n_items_bundle}); cannot verify "
                    "artist-sibling exclusion."
                )
            bundle_data["arts"] = bundle_arts
            if "target_idx" in bundle_data:
                bundle_targets = validate_integer_ids(
                    bundle_data["target_idx"],
                    label="OnlineUG1kEvaluator target_idx",
                    n_items=n_items_bundle,
                )
                bundle_data["target_idx"] = bundle_targets

        self.aspect_zca_mode: str = "none"
        # Fingerprint of the exact ZCA (mu, mat) transform that produced self.cat_asp.
        # None means "raw" (mode none) or "whitened but unverifiable" (npz_baked bundle
        # without zca_mu/zca_mat/zca_transform_sha256) -- refresh_item_bank fails closed
        # on the latter when the refresh side is also whitened.
        self._bank_zca_fingerprint: str | None = None
        if npz_has_zca:
            self.aspect_zca_mode = "npz_baked"
            if bundle_zca_mu is not None and bundle_zca_mat is not None:
                self._bank_zca_fingerprint = zca_transform_fingerprint(bundle_zca_mu, bundle_zca_mat)
            elif bundle_zca_fp is not None:
                self._bank_zca_fingerprint = bundle_zca_fp
        elif (
            isinstance(aspect_zca_state, dict)
            and aspect_zca_state.get("enabled", True)
            and "mu" in aspect_zca_state
            and "mat" in aspect_zca_state
        ):
            mu_z = torch.as_tensor(aspect_zca_state["mu"], dtype=torch.float32).detach().cpu().numpy()
            mat_z = torch.as_tensor(aspect_zca_state["mat"], dtype=torch.float32).detach().cpu().numpy()
            asp = apply_aspect_p01_zca(asp, mu_z, mat_z)
            self.aspect_zca_mode = "train_aspect_zca_state"
            self._bank_zca_fingerprint = zca_transform_fingerprint(mu_z, mat_z)
        elif apply_p01_zca:
            # er6_a001: NEVER fit P0-1 ZCA on held-out target_idx rows (zero target-in-fit leakage).
            if (
                not is_self_contained
                or "target_idx" not in bundle_data
                or bundle_targets is None
                or bundle_arts is None
            ):
                raise ValueError(
                    "FAIL-CLOSED: OnlineUG1kEvaluator apply_p01_zca=True requires a train-fitted "
                    "aspect_zca_state or a self-contained bundle with target_idx for allow_only fit."
                )
            allow_mask = np.ones((int(asp.shape[0]),), dtype=bool)
            t_all = bundle_targets
            allow_mask[t_all] = False
            # Wave-7 p1-5: also exclude held-out ARTIST SIBLINGS (any track sharing an artist with a
            # target track), not just the target rows, so artist-level statistics cannot leak into the fit.
            arts_b = bundle_arts
            if t_all.size:
                target_artists = np.unique(arts_b[t_all])
                allow_mask[np.isin(arts_b, target_artists)] = False
            fit_idx = np.flatnonzero(allow_mask)
            if fit_idx.size < 2:
                raise ValueError(
                    f"FAIL-CLOSED: OnlineUG1kEvaluator allow_only ZCA has only {fit_idx.size} rows after "
                    "excluding target tracks and their artist siblings."
                )
            mu_z, mat_z = fit_aspect_p01_zca(asp, eps_ratio=float(whiten_eps_ratio), fit_indices=fit_idx)
            asp = apply_aspect_p01_zca(asp, mu_z, mat_z)
            self.aspect_zca_mode = "allow_only_p01_zca"
            self._bank_zca_fingerprint = zca_transform_fingerprint(mu_z, mat_z)
        if item_aspect_proj is not None:
            w_np = torch.as_tensor(item_aspect_proj, dtype=torch.float32).detach().cpu().numpy()
            if w_np.shape != (asp.shape[1], asp.shape[2], asp.shape[2]):
                raise ValueError(f"item_aspect_proj shape {w_np.shape} != {(asp.shape[1], asp.shape[2], asp.shape[2])}")
            if not np.all(np.isfinite(w_np)):
                raise ValueError("item_aspect_proj contains non-finite values")
            asp_proj = np.einsum("mad,nmd->nma", w_np, asp).astype(np.float32)
            asp = asp_proj / np.maximum(np.linalg.norm(asp_proj, axis=-1, keepdims=True), 1e-6)
        self.cat_asp = asp
        self.cat_arc = arc
        self.cat_dyn = dyn
        self.n_items = int(asp.shape[0])

        if is_self_contained:
            # bundle_data["arts"] and target_idx were validated before any sibling exclusion or cast.
            self.arts = bundle_data["arts"]
            u_avail = int(bundle_data["h_idx"].shape[0])
            self.n_users = max(2, min(int(n_users), u_avail))
            U = self.n_users
            self.ub = {
                "h_idx": bundle_data["h_idx"][:U, :l_fast].astype(np.int64, copy=False),
                "h_mask": bundle_data["h_mask"][:U, :l_fast].astype(bool, copy=False),
                "h_tier": bundle_data["h_tier"][:U, :l_fast].astype(np.int64, copy=False),
                "h_dt": bundle_data["h_dt"][:U, :l_fast].astype(np.float32, copy=False),
                "h_sess": bundle_data["h_sess"][:U, :l_fast].astype(np.int64, copy=False),
                "h_plays": bundle_data["h_plays"][:U, :l_fast].astype(np.float32, copy=False),
                "h_comp": bundle_data["h_comp"][:U, :l_fast].astype(np.float32, copy=False),
                "s_idx": bundle_data["s_idx"][:U, :l_slow].astype(np.int64, copy=False),
                "s_plays": bundle_data["s_plays"][:U, :l_slow].astype(np.float32, copy=False),
                "s_sticky": bundle_data["s_sticky"][:U, :l_slow].astype(np.float32, copy=False),
                "s_mask": bundle_data["s_mask"][:U, :l_slow].astype(bool, copy=False),
            }
            p_ptr = bundle_data["pool_ptr"]
            p_idx = bundle_data["pool_idx"]
            t_ptr = bundle_data["target_ptr"]
            t_idx = bundle_data["target_idx"]
            self.pools = [np.asarray(p_idx[int(p_ptr[i]) : int(p_ptr[i + 1])], dtype=np.int64) for i in range(U)]
            self.targets = [set(t_idx[int(t_ptr[i]) : int(t_ptr[i + 1])].tolist()) for i in range(U)]
            return

        ug_path = Path(ug1k_dir) if ug1k_dir else (_REPO_ROOT / "data" / "bench_underground_1k")
        corpus = load_ug1k_corpus(ug_path, r6_seed=int(seed))
        self.arts = validate_integer_ids(
            corpus["track_artist_id"],
            label="ug1k corpus track_artist_id",
        )
        if self.arts.shape[0] != self.n_items:
            raise ValueError(
                f"FAIL-CLOSED: ug1k corpus track_artist_id has {self.arts.shape[0]} rows != "
                f"n_items {self.n_items}; cannot verify artist-sibling exclusion."
            )
        all_splits = corpus["c_splits"]
        self.splits = all_splits[: max(2, min(int(n_users), len(all_splits)))]
        self.n_users = len(self.splits)

        U = self.n_users
        h_idx = np.zeros((U, l_fast), dtype=np.int64)
        h_mask = np.zeros((U, l_fast), dtype=bool)
        h_tier = np.full((U, l_fast), ENGAGEMENT_TIER_PAD, dtype=np.int64)
        h_dt = np.zeros((U, l_fast), dtype=np.float32)
        h_sess = np.zeros((U, l_fast), dtype=np.int64)
        h_plays = np.zeros((U, l_fast), dtype=np.float32)
        h_comp = np.ones((U, l_fast), dtype=np.float32)
        s_idx = np.zeros((U, l_slow), dtype=np.int64)
        s_plays = np.zeros((U, l_slow), dtype=np.float32)
        s_sticky = np.zeros((U, l_slow), dtype=np.float32)
        s_mask = np.zeros((U, l_slow), dtype=bool)
        self.pools: list[np.ndarray] = []
        self.targets: list[set[int]] = []

        for u_i, sp in enumerate(self.splits):
            test_tracks = validate_integer_ids(
                sp.test_tracks,
                label=f"ug1k corpus split {u_i} test_tracks",
                n_items=self.n_items,
            )
            ev = sp.train_events
            if not ev:
                seen = validate_integer_ids(sp.seen_artists, label=f"ug1k split {u_i} seen_artists")
                self.pools.append(np.where(~np.isin(self.arts, seen))[0])
                self.targets.append(set(test_tracks.tolist()))
                continue
            cum_counts: dict[int, int] = {}
            ev_plays = np.empty(len(ev), dtype=np.float32)
            ev_dt = np.empty(len(ev), dtype=np.float32)
            ev_sess = np.empty(len(ev), dtype=np.int64)
            sess = 0
            prev_ts = int(ev[0][0])
            for j, (ts, tid) in enumerate(ev):
                t_int = int(tid)
                c = cum_counts.get(t_int, 0) + 1
                cum_counts[t_int] = c
                ev_plays[j] = float(c)
                dt = max(0, int(ts) - prev_ts) if j > 0 else 0
                if j > 0 and dt >= 1800:
                    sess += 1
                prev_ts = int(ts)
                ev_dt[j] = float(dt)
                ev_sess[j] = sess
            start = max(0, len(ev) - l_fast)
            ev_f = ev[start:]
            pl_f = ev_plays[start:]
            dt_f = ev_dt[start:]
            sess_f = ev_sess[start:]
            for j, (_ts, tid) in enumerate(ev_f):
                h_idx[u_i, j] = int(tid)
                h_mask[u_i, j] = True
                h_dt[u_i, j] = dt_f[j]
                h_sess[u_i, j] = sess_f[j]
                h_plays[u_i, j] = pl_f[j]
                h_tier[u_i, j] = ENGAGEMENT_TIER_STICKY if pl_f[j] >= 3.0 else ENGAGEMENT_TIER_EXPLORATORY
            items_sorted = sorted(cum_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:l_slow]
            for j, (tid, cnt) in enumerate(items_sorted):
                s_idx[u_i, j] = int(tid)
                s_plays[u_i, j] = float(cnt)
                s_sticky[u_i, j] = 1.0 if cnt >= 3 else 0.0
                s_mask[u_i, j] = True
            seen = validate_integer_ids(sp.seen_artists, label=f"ug1k split {u_i} seen_artists")
            self.pools.append(np.where(~np.isin(self.arts, seen))[0])
            self.targets.append(set(test_tracks.tolist()))

        self.ub = {
            "h_idx": h_idx, "h_mask": h_mask, "h_tier": h_tier, "h_dt": h_dt,
            "h_sess": h_sess, "h_plays": h_plays, "h_comp": h_comp,
            "s_idx": s_idx, "s_plays": s_plays, "s_sticky": s_sticky, "s_mask": s_mask,
        }

    @torch.no_grad()
    def refresh_item_bank(
        self,
        encoder: EncoderV3ChunkAggNet,
        *,
        window_feats: np.ndarray | torch.Tensor,
        window_aux: np.ndarray | torch.Tensor,
        window_mask: np.ndarray | torch.Tensor,
        pure_audio_only: bool = False,
        batch_size: int = 64,
    ) -> None:
        """Re-extract live `cat_asp`/`cat_arc`/`cat_dyn` from co-training `EncoderV3` (w2_audit_er_04 fix)."""
        # Wave-7 p0-4: fail closed on ANY raw-vs-whitened ZCA mode change between bank init and refresh.
        # A silent flip would score the live encoder against a bank in the wrong space mid-training.
        enc_baked_zca = bool(encoder.has_aspect_zca())
        saved_zca_ok = bool(
            isinstance(self._saved_zca_state, dict)
            and self._saved_zca_state.get("enabled", True)
            and "mu" in self._saved_zca_state
            and "mat" in self._saved_zca_state
        )
        refresh_whitened = bool(enc_baked_zca or saved_zca_ok)
        init_whitened = str(self.aspect_zca_mode) != "none"
        if refresh_whitened != init_whitened:
            raise ValueError(
                "FAIL-CLOSED: refresh_item_bank ZCA mode change detected: bank init mode="
                f"{self.aspect_zca_mode!r} ({'whitened' if init_whitened else 'raw'} space) but refresh would "
                f"produce a {'whitened' if refresh_whitened else 'raw'} bank (encoder_has_aspect_zca={enc_baked_zca}, "
                f"saved_zca_state={saved_zca_ok}). Raw-vs-whitened flips silently corrupt the online gate; "
                "rebuild the bundle or pass a matching aspect_zca_state."
            )
        if init_whitened and refresh_whitened:
            # Wave-7 p0-4 follow-up (cat2 residual gap): the mode check above cannot see two
            # DIFFERENT whitened spaces, so a whitened-to-whitened refresh is only allowed when
            # the ZCA transform is IDENTICAL on both sides. Verify the (mu, mat) fingerprint
            # recorded at bank init against the transform this refresh would actually apply
            # (the encoder's baked transform when enc_baked_zca, else the saved state that the
            # refresh path applies below). Missing material on either side fails closed.
            refresh_fp: str | None = None
            if enc_baked_zca:
                enc_zca_state = encoder.get_aspect_zca_state()
                if enc_zca_state is not None:
                    refresh_fp = zca_transform_fingerprint(enc_zca_state["mu"], enc_zca_state["mat"])
            elif saved_zca_ok:
                refresh_fp = zca_transform_fingerprint(
                    self._saved_zca_state["mu"], self._saved_zca_state["mat"]
                )
            init_fp = self._bank_zca_fingerprint
            if init_fp is None or refresh_fp is None or init_fp != refresh_fp:
                raise ValueError(
                    "FAIL-CLOSED: refresh_item_bank whitened-to-whitened ZCA transform identity "
                    f"unverified: bank init fingerprint={init_fp!r} vs refresh fingerprint={refresh_fp!r} "
                    f"(init mode={self.aspect_zca_mode!r}, encoder_has_aspect_zca={enc_baked_zca}, "
                    f"saved_zca_state={saved_zca_ok}). Two different whitened spaces corrupt the online "
                    "gate silently; rebuild the bundle with zca_mu/zca_mat (or zca_transform_sha256) "
                    "matching the encoder's baked transform, or pass the matching aspect_zca_state."
                )
        enc_was_train = encoder.training
        encoder.eval()
        enc_dev = next(encoder.parameters()).device
        enc_is_xla = is_xla_device(enc_dev)
        enc_is_tpu = is_tpu_device(enc_dev)
        amp_dev_r = amp_device_type(enc_dev)
        use_bf16_r = (enc_dev.type != "cpu") and amp_dev_r in ("cuda", "xla", "tpu")
        amp_ctx_r = torch.amp.autocast(device_type=amp_dev_r, dtype=torch.bfloat16) if use_bf16_r else nullcontext()
        in_dtype = torch.bfloat16 if use_bf16_r else next(encoder.parameters()).dtype
        N = int(window_feats.shape[0])
        if N != self.n_items:
            raise ValueError(f"refresh_item_bank N={N} != evaluator n_items={self.n_items}")
        asp_parts: list[np.ndarray] = []
        arc_parts: list[np.ndarray] = []
        dyn_parts: list[np.ndarray] = []
        bs = max(1, int(batch_size))
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            n_real = i1 - i0
            wf_sl = np.array(window_feats[i0:i1], copy=True) if isinstance(window_feats, np.ndarray) else window_feats[i0:i1]
            wa_sl = np.array(window_aux[i0:i1], copy=True) if isinstance(window_aux, np.ndarray) else window_aux[i0:i1]
            wm_sl = np.array(window_mask[i0:i1], dtype=bool, copy=True) if isinstance(window_mask, np.ndarray) else window_mask[i0:i1]
            wf = torch.as_tensor(wf_sl, device=enc_dev, dtype=in_dtype)
            wa = torch.as_tensor(wa_sl, device=enc_dev, dtype=in_dtype)
            wm = torch.as_tensor(wm_sl, device=enc_dev, dtype=torch.bool)
            # Static-pad the final tail chunk on XLA/TPU so refresh_item_bank never triggers a 2nd XLA compile!
            if (enc_is_xla or enc_is_tpu) and n_real < bs:
                pad_n = bs - n_real
                wf = torch.cat([wf, wf.new_zeros((pad_n, *wf.shape[1:]))], dim=0)
                wa = torch.cat([wa, wa.new_zeros((pad_n, *wa.shape[1:]))], dim=0)
                wm = torch.cat([wm, torch.zeros((pad_n, *wm.shape[1:]), device=enc_dev, dtype=torch.bool)], dim=0)
            with amp_ctx_r:
                out = encoder.forward_windows(
                    wf,
                    wa,
                    wm,
                    include_cf=(not pure_audio_only),
                    zero_taste_direct=pure_audio_only,
                    return_teacher_preds=False,
                )
            asp_parts.append(out["aspects"][:n_real].detach().float().cpu().numpy())
            arc_parts.append(out["arc_tokens"][:n_real].detach().float().cpu().numpy())
            dyn_parts.append(out["dynamics_16"][:n_real].detach().float().cpu().numpy())
            del wf_sl, wa_sl, wm_sl, wf, wa, wm, out
            _advise_mmap_dontneed(window_feats)
            _advise_mmap_dontneed(window_aux)
            _advise_mmap_dontneed(window_mask)
        encoder.train(enc_was_train)
        asp = np.concatenate(asp_parts, axis=0)
        asp = asp / np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
        if not enc_baked_zca:
            if saved_zca_ok:
                mu_z = torch.as_tensor(self._saved_zca_state["mu"], dtype=torch.float32).detach().cpu().numpy()
                mat_z = torch.as_tensor(self._saved_zca_state["mat"], dtype=torch.float32).detach().cpu().numpy()
                asp = apply_aspect_p01_zca(asp, mu_z, mat_z)
        self.cat_asp = asp
        self.cat_arc = np.concatenate(arc_parts, axis=0)
        self.cat_dyn = np.concatenate(dyn_parts, axis=0)
        self.bank_refresh_count += 1

    @torch.no_grad()
    def evaluate(
        self,
        hstu: AudioHSTUColBERT,
        device: torch.device,
        *,
        pure_audio_only: bool = False,
        user_bs: int = 32,
        cand_chunk: int = 4096,
        run_on_cpu: bool | None = None,
        encoder: EncoderV3ChunkAggNet | None = None,
        probe_windows: dict[str, torch.Tensor] | None = None,
        refresh_bank_windows: dict[str, np.ndarray | torch.Tensor] | None = None,
        live_aspects: torch.Tensor | None = None,
        live_valid_mask: torch.Tensor | None = None,
        live_aspect_cos_max: float | None = None,
        live_aspect_pr_min: float | None = None,
        min_live_pr: float | None = None,
        min_ndcg_gate: float = 0.0,
    ) -> dict[str, float]:
        # w2_audit_er_04: refresh item bank from live co-training encoder when bank windows are available
        bank_refreshed = False
        bw = refresh_bank_windows if refresh_bank_windows is not None else self._bank_windows
        if encoder is not None and bw is not None:
            self.refresh_item_bank(
                encoder,
                window_feats=bw["window_feats"],
                window_aux=bw["window_aux"],
                window_mask=bw["window_mask"],
                pure_audio_only=pure_audio_only,
            )
            bank_refreshed = True
        bank_stale = bool(encoder is not None and not bank_refreshed)
        # On XLA/TPU, run periodic 128-user ug1k eval on a CPU shadow copy of HSTU so the TPU
        # training graph stays 100% static with zero extra XLA compilations or HBM spikes.
        use_cpu_shadow = is_xla_device(device) if run_on_cpu is None else bool(run_on_cpu)
        if use_cpu_shadow:
            if is_xla_device(device):
                xla_sync(wait=True)
            if self._cpu_hstu is None:
                self._cpu_hstu = AudioHSTUColBERT(hstu.cfg).eval()
            self._cpu_hstu.load_state_dict({k: v.detach().cpu() for k, v in hstu.state_dict().items()}, strict=True)
            eval_model = self._cpu_hstu
            eval_dev = torch.device("cpu")
            was_train = False
        else:
            eval_model = hstu
            eval_dev = device
            was_train = eval_model.training
            eval_model.eval()
        U, N = self.n_users, self.n_items
        cat_asp_t = torch.from_numpy(self.cat_asp).to(device=eval_dev, dtype=torch.float32)
        cat_arc_t = torch.from_numpy(self.cat_arc).to(device=eval_dev, dtype=torch.float32)
        cat_dyn_t = torch.from_numpy(self.cat_dyn).to(device=eval_dev, dtype=torch.float32)
        cat_feat = TrackV3Features(aspects=cat_asp_t, arc_tokens=cat_arc_t, dynamics_16=cat_dyn_t)

        c_proj = eval_model.project_item_aspects(cat_asp_t[: min(N, 1024)], pure_audio_only=pure_audio_only).float()
        n_s = int(c_proj.shape[0])
        aspect_cos_vals = []
        for a in range(int(c_proj.shape[1])):
            if pure_audio_only and a == int(eval_model.cfg.taste_direct_index):
                continue
            va = c_proj[:, a, :]
            gm = va @ va.T
            aspect_cos_vals.append(float(((gm.sum() - n_s) / max(1, n_s * (n_s - 1))).item()))
        max_aspect_cos = max(aspect_cos_vals) if aspect_cos_vals else 0.0

        # P0-2: Live EncoderV3 collapse check (Phase 2 cannot hide rank-1 EncoderV3 collapse behind frozen npz!)
        live_nonfinite = False
        if live_aspects is None and encoder is not None and probe_windows is not None:
            enc_was_train = encoder.training
            encoder.eval()
            enc_dev = next(encoder.parameters()).device
            pw_f = probe_windows["window_feats"].to(device=enc_dev)
            pw_a = probe_windows["window_aux"].to(device=enc_dev)
            pw_m = probe_windows["window_mask"].to(device=enc_dev)
            enc_out = encoder.forward_windows(
                pw_f,
                pw_a,
                pw_m,
                include_cf=(not pure_audio_only),
                zero_taste_direct=pure_audio_only,
                return_teacher_preds=False,
            )
            live_aspects = enc_out["aspects"].detach().float().cpu()
            if live_valid_mask is None and "valid_mask" in probe_windows:
                live_valid_mask = probe_windows["valid_mask"].detach().cpu()
            encoder.train(enc_was_train)

        if live_aspects is not None:
            la = live_aspects.detach().to(device=eval_dev, dtype=torch.float32)
            lvm = (
                live_valid_mask.detach().to(device=eval_dev, dtype=torch.bool)
                if live_valid_mask is not None
                else torch.ones((int(la.shape[0]),), device=eval_dev, dtype=torch.bool)
            )
            if bool(lvm.any().item()) and not bool(torch.isfinite(la[lvm]).all().item()):
                live_nonfinite = True
            else:
                la_proj = eval_model.project_item_aspects(la, pure_audio_only=pure_audio_only).float()
                l_cos_t, l_pr_t = _compute_live_aspect_geometry(
                    la_proj,
                    lvm,
                    pure_audio_only=pure_audio_only,
                    taste_direct_index=int(eval_model.cfg.taste_direct_index),
                )
                live_aspect_cos_max = float(l_cos_t.detach().cpu().item())
                live_aspect_pr_min = float(l_pr_t.detach().cpu().item())

        eff_aspect_cos_max = max_aspect_cos
        if live_aspect_cos_max is not None:
            if not math.isfinite(float(live_aspect_cos_max)):
                live_nonfinite = True
            else:
                eff_aspect_cos_max = max(eff_aspect_cos_max, float(live_aspect_cos_max))
        if live_aspect_pr_min is not None and not math.isfinite(float(live_aspect_pr_min)):
            live_nonfinite = True
        eff_min_pr = float(min_live_pr) if min_live_pr is not None else min(4.0, 0.25 * float(eval_model.cfg.d_aspect))
        live_pr_ok = (live_aspect_pr_min is None) or (float(live_aspect_pr_min) >= eff_min_pr)

        scores = np.empty((U, N), dtype=np.float32)
        q_pos_list: list[torch.Tensor] = []
        g_u_list: list[torch.Tensor] = []
        # Install exact allow-only catalog background Gram G_all (zero target/sibling leakage!) and restore after eval
        saved_bg_gram = eval_model.catalog_bg_gram.detach().clone()
        saved_bg_init = eval_model.catalog_bg_gram_initialized.detach().clone()
        try:
            held_set: set[int] = set()
            for tg in self.targets:
                held_set.update(int(x) for x in tg)
            allow_bg = np.ones((N,), dtype=bool)
            if held_set:
                held_arr = np.fromiter(held_set, dtype=np.int64, count=len(held_set))
                held_arr = held_arr[(held_arr >= 0) & (held_arr < N)]
                if held_arr.size > 0:
                    allow_bg[held_arr] = False
                    if self.arts is not None and int(self.arts.shape[0]) == N:
                        held_arts = np.unique(self.arts[held_arr])
                        allow_bg[np.isin(self.arts, held_arts)] = False
            if bool(allow_bg.any()):
                allow_t = torch.from_numpy(allow_bg).to(device=eval_dev, dtype=torch.bool)
                c_proj_full = eval_model.project_item_aspects(cat_asp_t, pure_audio_only=pure_audio_only).float()
                g_allow, _ = compute_catalog_bg_gram(c_proj_full, valid_mask=allow_t)
                eval_model.set_catalog_bg_gram(g_allow)
                del c_proj_full, g_allow, allow_t

            for u0 in range(0, U, user_bs):
                u1 = min(u0 + user_bs, U)
                h_idx = torch.from_numpy(self.ub["h_idx"][u0:u1]).to(device=eval_dev, dtype=torch.long)
                h_mask = torch.from_numpy(self.ub["h_mask"][u0:u1]).to(device=eval_dev, dtype=torch.bool)
                eng = GradedEngagement(
                    tier=torch.from_numpy(self.ub["h_tier"][u0:u1]).to(device=eval_dev, dtype=torch.long),
                    delta_prev_sec=torch.from_numpy(self.ub["h_dt"][u0:u1]).to(device=eval_dev, dtype=torch.float32),
                    session_id=torch.from_numpy(self.ub["h_sess"][u0:u1]).to(device=eval_dev, dtype=torch.long),
                    play_count=torch.from_numpy(self.ub["h_plays"][u0:u1]).to(device=eval_dev, dtype=torch.float32),
                    completion_ratio=torch.from_numpy(self.ub["h_comp"][u0:u1]).to(device=eval_dev, dtype=torch.float32),
                    is_skip_proxy=None,
                )
                s_idx = torch.from_numpy(self.ub["s_idx"][u0:u1]).to(device=eval_dev, dtype=torch.long)
                s_mask = torch.from_numpy(self.ub["s_mask"][u0:u1]).to(device=eval_dev, dtype=torch.bool)
                s_rec_arr = self.ub.get("s_rec")
                slow_mem = SlowMemoryInput(
                    aspects=cat_feat.gather_leading(s_idx).aspects,
                    play_count=torch.from_numpy(self.ub["s_plays"][u0:u1]).to(device=eval_dev, dtype=torch.float32),
                    sticky_flag=torch.from_numpy(self.ub["s_sticky"][u0:u1]).to(device=eval_dev, dtype=torch.float32),
                    valid_mask=s_mask,
                    recency=(
                        torch.from_numpy(s_rec_arr[u0:u1]).to(device=eval_dev, dtype=torch.float32)
                        if s_rec_arr is not None
                        else None
                    ),
                )
                us = eval_model.encode_user_state(
                    cat_feat.gather_leading(h_idx), eng, h_mask, slow_memory=slow_mem, pure_audio_only=pure_audio_only
                )
                q_pos_list.append(us["q_pos"].float().cpu())
                g_u_list.append(us["g_u"].float().cpu())
                for c0 in range(0, N, cand_chunk):
                    c1 = min(c0 + cand_chunk, N)
                    cand_sub = TrackV3Features(
                        aspects=cat_asp_t[c0:c1], arc_tokens=cat_arc_t[c0:c1], dynamics_16=cat_dyn_t[c0:c1]
                    )
                    out_s = eval_model.score_candidates(us, cand_sub, apply_csls=False, pure_audio_only=pure_audio_only)
                    scores[u0:u1, c0:c1] = out_s["logits"].float().cpu().numpy()
        finally:
            eval_model.catalog_bg_gram.copy_(saved_bg_gram)
            eval_model.catalog_bg_gram_initialized.copy_(saved_bg_init)

        if not use_cpu_shadow:
            eval_model.train(was_train)
        del cat_asp_t, cat_arc_t, cat_dyn_t, cat_feat, c_proj

        if (not np.isfinite(scores).all()) or live_nonfinite:
            return {
                "ug1k_cold_ndcg@20": 0.0,
                "ug1k_roc_auc": 0.5,
                "ug1k_null_shuffled_auc": 0.5,
                "ug1k_null_shuffled_ndcg@20": 0.0,
                "ug1k_cov@20_pct": 0.0,
                "ug1k_xuser_score_corr": 1.0,
                "ug1k_g_u_eff": 0.0,
                "ug1k_aspect_cos_max": 1.0,
                "ug1k_live_aspect_cos_max": 1.0,
                "ug1k_live_aspect_pr_min": 0.0,
                "ug1k_bank_refreshed": 1.0 if bank_refreshed else 0.0,
                "ug1k_bank_stale": 1.0 if bank_stale else 0.0,
                "collapse_guard_pass": 0.0,
            }

        nd_all, auc_all = [], []
        cov_set: set[int] = set()
        for i in range(U):
            pool = self.pools[i]
            tgts = self.targets[i]
            sc_u = scores[i]
            top = self._fast_rank(sc_u, pool, self.arts, top_k=20, max_per_artist=None)
            nd_all.append(float(self._extended_rank_metrics(top, tgts)["ndcg@20"]))
            cov_set.update(int(x) for x in top[:20])
            pos_m = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
            auc_all.append(float(self._fast_roc_auc(sc_u[pool], pos_m)))

        # #1026 P0-5: shuffled-positives null control on the SAME scores/pool (healthy pipeline => auc ~ 0.50)
        null_m = shuffled_positives_null_metrics(
            scores, self.pools, self.targets, arts=self.arts, seed=int(self._null_seed) + 777
        )

        geom = compute_hstu_geometry_diagnostics(
            torch.cat(q_pos_list, dim=0),
            torch.cat(g_u_list, dim=0),
            scores=torch.from_numpy(scores),
        )
        xcorr = float(geom["cross_user_score_corr"].item())
        g_eff = float(geom["g_u_eff"].item())
        within_c = float(geom["within_user_proto_cos"].item())
        xuser_q = float(geom["cross_user_qmean_cos"].item())
        mean_ndcg = float(np.mean(nd_all))
        # #731 v3 tightened fail-closed collapse guard + wave-7 p0-2: stale bank NEVER passes.
        guard_ok = _online_ug1k_guard_ok(
            xcorr=xcorr,
            g_eff=g_eff,
            aspect_cos_max=eff_aspect_cos_max,
            live_pr_ok=live_pr_ok,
            mean_ndcg=mean_ndcg,
            min_ndcg_gate=float(min_ndcg_gate),
            bank_stale=bank_stale,
        )
        out_m = {
            "ug1k_cold_ndcg@20": round(mean_ndcg, 5),
            "ug1k_beats_774_inductive": 1.0 if mean_ndcg > 0.15956 else 0.0,
            "ug1k_roc_auc": round(float(np.mean(auc_all)), 5),
            "ug1k_null_shuffled_auc": round(null_m["null_roc_auc"], 5),
            "ug1k_null_shuffled_ndcg@20": round(null_m["null_ndcg@20"], 5),
            "ug1k_cov@20_pct": round(100.0 * len(cov_set) / float(N), 3),
            "ug1k_xuser_score_corr": round(xcorr, 4),
            "ug1k_xuser_qmean_cos": round(xuser_q, 4),
            "ug1k_bank_refreshed": 1.0 if bank_refreshed else 0.0,
            "ug1k_bank_stale": 1.0 if bank_stale else 0.0,
            "ug1k_within_proto_cos": round(within_c, 4),
            "ug1k_g_u_eff": round(g_eff, 3),
            "ug1k_g_u_min": round(float(geom["g_u_min"].item()), 4),
            "ug1k_aspect_cos_max": round(eff_aspect_cos_max, 4),
            "collapse_guard_pass": 1.0 if guard_ok else 0.0,
        }
        if live_aspect_cos_max is not None:
            out_m["ug1k_live_aspect_cos_max"] = round(float(live_aspect_cos_max), 4)
        if live_aspect_pr_min is not None:
            out_m["ug1k_live_aspect_pr_min"] = round(float(live_aspect_pr_min), 3)
        return out_m


def run_mega_training(
    cfg: Train731Config,
    *,
    mega_shard_dir: str | Path,
    out_dir: Path,
    audio_shard_dir: str | Path | None = None,
    vocal_teacher_dir: str | Path | None = None,
    preextracted_emb_path: str | Path | None = None,
    preextracted_expected_sha256: str | None = None,
    resume_path: str | Path | None = None,
    init_hstu_ckpt: str | Path | None = None,
    init_encoder_ckpt: str | Path | None = None,
    uploader: NativeDriveV3Uploader | None = None,
    device_spec: str = "auto",
    val_batches: int = 0,
    best_ckpt_name: str = "ckpt_731_best.pt",
    online_ug1k_npz: str | Path | None = None,
    online_ug1k_users: int = 128,
    online_ug1k_p01_zca: bool = False,
    online_ug1k_expected_sha256: str | None = None,
    apply_p01_zca_train: bool = False,
    aspect_zca_path: str | Path | None = None,
    eval_every: int = 0,
    allow_synthetic_smoke: bool = False,
    halt_on_collapse: bool | None = None,
    local_tar_root: str | Path | None = None,
) -> dict[str, Any]:
    """Real non-synthetic `--mega-shard-dir` training loop (Phase-1 HSTU warmup & Phase-2/3 GradCache co-train)."""
    if resume_path and (init_hstu_ckpt or init_encoder_ckpt):
        raise ValueError("Cannot specify --resume together with --init-hstu-ckpt or --init-encoder-ckpt")
    if bool(cfg.v6e1_locked_profile):
        validate_v6e1_locked_profile(
            cfg,
            allow_synthetic_smoke=bool(allow_synthetic_smoke),
            online_ug1k_npz=online_ug1k_npz,
            allow_pop_prior_zero=bool(cfg.allow_pop_prior_zero),
        )
    eff_halt_on_collapse = bool(cfg.halt_on_collapse) if halt_on_collapse is None else bool(halt_on_collapse)

    torch.manual_seed(cfg.seed)
    device = resolve_torch_device(device_spec)
    if device.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    is_xla = is_xla_device(device)
    is_tpu = is_tpu_device(device)
    _maybe_init_xla_persistent_cache(is_xla=is_xla)

    # P1-2: Pre-load resume / init checkpoints BEFORE constructing configs so saved non-tensor
    # hstu_cfg / encoder_cfg fields (scoring_mode, aspect_gate_floor, aspect_gate_temp, etc.) are restored!
    rc_preloaded: dict[str, Any] | None = None
    hp_preloaded: dict[str, Any] | None = None
    ep_preloaded: dict[str, Any] | None = None
    if resume_path:
        rp = Path(resume_path)
        if not rp.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {rp}")
        rc_obj = torch.load(rp, map_location="cpu", weights_only=False)
        if not isinstance(rc_obj, dict):
            raise RuntimeError(f"Invalid resume checkpoint format at {rp}")
        if rc_obj.get("mode") is not None and str(rc_obj["mode"]) != cfg.mode:
            raise ValueError(f"Resume checkpoint mode {rc_obj['mode']!r} != requested mode {cfg.mode!r}")
        rc_preloaded = rc_obj
    if init_hstu_ckpt:
        hp_obj = torch.load(init_hstu_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(hp_obj, dict) or "hstu_state" not in hp_obj:
            raise RuntimeError(f"FAIL-CLOSED: --init-hstu-ckpt {init_hstu_ckpt} missing 'hstu_state'")
        hp_preloaded = hp_obj
    if init_encoder_ckpt:
        ep_obj = torch.load(init_encoder_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(ep_obj, dict) or "encoder_state" not in ep_obj:
            raise RuntimeError(f"FAIL-CLOSED: --init-encoder-ckpt {init_encoder_ckpt} missing 'encoder_state'")
        ep_preloaded = ep_obj

    # #1026 P0 knobs: explicit CLI/config overrides on top of AudioHSTUConfig defaults
    hstu_p0_overrides: dict[str, Any] = {}
    if cfg.history_anchor_res_gate_max is not None:
        hstu_p0_overrides["history_anchor_res_gate_max"] = float(cfg.history_anchor_res_gate_max)
    if cfg.history_anchor_res_gate_init is not None:
        hstu_p0_overrides["history_anchor_res_gate_init"] = float(cfg.history_anchor_res_gate_init)
    if cfg.dropout is not None:
        hstu_p0_overrides["dropout"] = float(cfg.dropout)
    if cfg.in_context_ridge_chunk_l is not None:
        hstu_p0_overrides["in_context_ridge_chunk_l"] = int(cfg.in_context_ridge_chunk_l)

    if cfg.preset == "base":
        enc_cfg = (
            EncoderV3Config.from_622b_warmstart(
                pool_cf_temperature=cfg.pool_cf_temperature,
                preview_crop_prob=cfg.preview_crop_prob,
                preview_crop_windows=cfg.preview_crop_windows,
                grad_checkpoint=True,
            )
            if cfg.warmstart_622b
            else EncoderV3Config.base(
                pool_cf_temperature=cfg.pool_cf_temperature,
                preview_crop_prob=cfg.preview_crop_prob,
                preview_crop_windows=cfg.preview_crop_windows,
                grad_checkpoint=True,
            )
        )
        hstu_cfg = AudioHSTUConfig.base(
            init_logit_scale=cfg.init_logit_scale,
            scoring_mode=cfg.scoring_mode,
            hybrid_centroid_weight_init=cfg.hybrid_centroid_weight_init,
            aspect_gate_floor=cfg.aspect_gate_floor,
            aspect_gate_temp=cfg.aspect_gate_temp,
            top4_aspect_prior_logit=cfg.top4_aspect_prior_logit,
            history_anchor_enabled=cfg.history_anchor_enabled,
            in_context_ridge_enabled=cfg.in_context_ridge_enabled,
            maxsim_temp=cfg.maxsim_temp_start,
            maxsim_temp_start=cfg.maxsim_temp_start,
            maxsim_temp_end=cfg.maxsim_temp_end,
            **hstu_p0_overrides,
        )
    else:
        enc_cfg = EncoderV3Config.tiny(
            pool_cf_temperature=cfg.pool_cf_temperature,
            preview_crop_prob=cfg.preview_crop_prob,
            preview_crop_windows=cfg.preview_crop_windows,
        )
        hstu_cfg = AudioHSTUConfig.tiny(
            d_aspect=enc_cfg.d_aspect,
            init_logit_scale=cfg.init_logit_scale,
            scoring_mode=cfg.scoring_mode,
            hybrid_centroid_weight_init=cfg.hybrid_centroid_weight_init,
            aspect_gate_floor=cfg.aspect_gate_floor,
            aspect_gate_temp=cfg.aspect_gate_temp,
            top4_aspect_prior_logit=cfg.top4_aspect_prior_logit,
            history_anchor_enabled=cfg.history_anchor_enabled,
            in_context_ridge_enabled=cfg.in_context_ridge_enabled,
            maxsim_temp=cfg.maxsim_temp_start,
            maxsim_temp_start=cfg.maxsim_temp_start,
            maxsim_temp_end=cfg.maxsim_temp_end,
            **hstu_p0_overrides,
        )

    if rc_preloaded is not None:
        # Killer #6: restore Train731Config fields from checkpoint on resume (preserving runtime
        # extension/cadence knobs: steps, save_every, log_every, heartbeat_sec, v6e1_locked_profile).
        if isinstance(rc_preloaded.get("train_cfg"), dict):
            saved_tc = rc_preloaded["train_cfg"]
            preserve_keys = {
                "steps",
                "save_every",
                "log_every",
                "heartbeat_sec",
                "v6e1_locked_profile",
                "halt_on_collapse",
                "async_prefetch",
                "drive_backup_interval_sec",
            }
            cfg_dict_cur = asdict(cfg)
            for k_tc, v_tc in saved_tc.items():
                if k_tc in cfg_dict_cur and k_tc not in preserve_keys:
                    setattr(cfg, k_tc, v_tc)
        # B6: Re-validate --v6e1-locked-profile AFTER saved train_cfg overwrites cfg so resuming an
        # unlocked checkpoint with --v6e1-locked-profile ALWAYS fails closed!
        if bool(cfg.v6e1_locked_profile):
            validate_v6e1_locked_profile(
                cfg,
                allow_synthetic_smoke=bool(allow_synthetic_smoke),
                online_ug1k_npz=online_ug1k_npz,
                allow_pop_prior_zero=bool(cfg.allow_pop_prior_zero),
            )
        if isinstance(rc_preloaded.get("encoder_cfg"), dict):
            gc_flag = enc_cfg.grad_checkpoint
            enc_cfg = EncoderV3Config.from_dict(rc_preloaded["encoder_cfg"])
            enc_cfg.grad_checkpoint = gc_flag
        if isinstance(rc_preloaded.get("hstu_cfg"), dict):
            hstu_cfg = AudioHSTUConfig.from_dict(rc_preloaded["hstu_cfg"])
    else:
        if ep_preloaded is not None and isinstance(ep_preloaded.get("encoder_cfg"), dict):
            gc_flag = enc_cfg.grad_checkpoint
            enc_cfg = EncoderV3Config.from_dict(ep_preloaded["encoder_cfg"])
            enc_cfg.grad_checkpoint = gc_flag
        if hp_preloaded is not None and isinstance(hp_preloaded.get("hstu_cfg"), dict):
            hstu_cfg = AudioHSTUConfig.from_dict(hp_preloaded["hstu_cfg"])
    if int(enc_cfg.n_aspects) != int(hstu_cfg.n_aspects) or int(enc_cfg.d_aspect) != int(hstu_cfg.d_aspect):
        raise ValueError(
            f"FAIL-CLOSED (P1-2): encoder_cfg (n_aspects={enc_cfg.n_aspects}, d_aspect={enc_cfg.d_aspect}) "
            f"!= hstu_cfg (n_aspects={hstu_cfg.n_aspects}, d_aspect={hstu_cfg.d_aspect})"
        )

    sampler = MegaTasteGraphSampler(
        mega_shard_dir,
        batch_size=cfg.batch_size,
        l_fast=cfg.l_fast,
        l_slow=cfg.l_slow,
        k_causal=cfg.k_causal,
        n_shared_negs=int(cfg.n_uniform_negs),
        seed=cfg.seed,
    )

    if cfg.mode not in ("hstu_only", "stage1_encoder", "joint_cotrain"):
        raise ValueError(f"Unsupported training mode {cfg.mode!r}; expected 'hstu_only', 'stage1_encoder', or 'joint_cotrain'")

    # Enforce static U_static exact multiple of micro_bs and valid packed_windows_per_mb before launching
    mb = max(1, int(cfg.micro_bs))
    u_static = max(mb, (int(cfg.u_static) // mb) * mb)
    if int(cfg.packed_windows_per_mb) > 0 and int(cfg.packed_windows_per_mb) < mb:
        raise ValueError(
            f"packed_windows_per_mb={cfg.packed_windows_per_mb} must be >= micro_bs={mb} so every valid track keeps >= 1 window"
        )

    hstu: AudioHSTUColBERT | None = None
    loss_fn: AudioHSTULoss | None = None
    moco: MoCoAspectQueue | None = None
    if cfg.mode in ("hstu_only", "joint_cotrain"):
        hstu = AudioHSTUColBERT(hstu_cfg).to(device)
        loss_fn = AudioHSTULoss(
            AudioHSTULossConfig(
                corrected_logq=bool(cfg.corrected_logq),
                pop_prior_alpha=float(cfg.pop_prior_alpha),
                proto_balance_weight=float(cfg.proto_balance_weight),
                xuser_unif_weight=float(cfg.xuser_unif_weight),
                q_vicreg_weight=float(cfg.q_vicreg_weight),
                hard_neg_weight=float(cfg.hard_neg_weight),
                gate_entropy_weight=float(cfg.gate_entropy_weight),
                batch_hubness_alpha=float(cfg.batch_hubness_alpha),
                batch_hubness_beta=float(cfg.batch_hubness_beta),
                mask_same_artist_negatives=bool(cfg.mask_same_artist_negatives),  # #1026 P0-7
            )
        )
        moco = MoCoAspectQueue(
            queue_size=max(4, int(cfg.queue_size)),
            n_aspects=enc_cfg.n_aspects,
            d_aspect=enc_cfg.d_aspect,
            n_arc=enc_cfg.n_arc_tokens,
            dyn_dim=enc_cfg.dynamics_dim,
        ).to(device)

    hb = ForegroundHeartbeat(interval_sec=cfg.heartbeat_sec)
    log_every = max(1, int(cfg.log_every))
    save_every_disabled = int(cfg.save_every) <= 0
    save_every = int(cfg.save_every) if not save_every_disabled else 0

    encoder: EncoderV3ChunkAggNet | None = None
    ema_encoder: EncoderV3ChunkAggNet | None = None
    ref_622b_encoder: EncoderV3ChunkAggNet | None = None
    unfreeze_info: dict[str, Any] | None = None
    ws_info: dict[str, Any] | None = None
    handoff_fuse_info: dict[str, Any] | None = None
    p1_folded_w_item: torch.Tensor | None = None
    emb_store: PreExtractedV3EmbeddingStore | DeterministicHashAudioStore | None = None
    raw_store: RawAudioWindowStore | DeterministicHashAudioStore | None = None

    if cfg.mode == "hstu_only":
        assert hstu is not None
        if hp_preloaded is not None:
            hstu.load_state_dict(hp_preloaded["hstu_state"], strict=True)
        # P0-5 / w2_audit_er_01: configure W_item_a AFTER load_state_dict so --freeze-w-item is never overwritten!
        hstu.configure_item_projection_trainable(not bool(cfg.freeze_w_item), reset_to_identity=bool(cfg.freeze_w_item))
        if preextracted_emb_path:
            saved_zca_state: dict[str, Any] | None = None
            if rc_preloaded is not None and isinstance(rc_preloaded.get("aspect_zca_state"), dict):
                saved_zca_state = rc_preloaded["aspect_zca_state"]
            elif hp_preloaded is not None and isinstance(hp_preloaded.get("aspect_zca_state"), dict):
                saved_zca_state = hp_preloaded["aspect_zca_state"]
            eff_pre_sha: str | None = preextracted_expected_sha256 or None
            if eff_pre_sha is None and online_ug1k_expected_sha256:
                pre_p = Path(preextracted_emb_path)
                if pre_p.is_dir() and (pre_p / "store_meta.json").is_file():
                    eff_pre_sha = online_ug1k_expected_sha256
            emb_store = PreExtractedV3EmbeddingStore(
                preextracted_emb_path,
                n_aspects=enc_cfg.n_aspects,
                d_aspect=enc_cfg.d_aspect,
                n_arc_tokens=enc_cfg.n_arc_tokens,
                dynamics_dim=enc_cfg.dynamics_dim,
                apply_p01_zca=bool(apply_p01_zca_train),
                whiten_eps_ratio=float(cfg.whiten_eps_ratio),
                fit_item_ids=sampler._train_items,
                aspect_zca_state=saved_zca_state,
                expected_v3_init_sha256=eff_pre_sha,
            )
            if saved_zca_state is not None and emb_store.aspect_zca_state is not None:
                print(
                    "[train_731_v6e1] P1-2: auto-restored saved aspect_zca_state into PreExtractedV3EmbeddingStore",
                    flush=True,
                )
            audio_source = f"preextracted:{preextracted_emb_path}"
        elif bool(allow_synthetic_smoke):
            emb_store = DeterministicHashAudioStore(
                n_aspects=enc_cfg.n_aspects,
                d_aspect=enc_cfg.d_aspect,
                n_arc_tokens=enc_cfg.n_arc_tokens,
                dynamics_dim=enc_cfg.dynamics_dim,
                seed=cfg.seed,
            )
            audio_source = "deterministic_item_hash_fallback"
        else:
            raise ValueError(
                "FAIL-CLOSED (Killer #2): --preextracted-emb-path is required for mode='hstu_only'; "
                "refusing silent fallback to DeterministicHashAudioStore (pass --allow-synthetic-smoke ONLY for smoke tests)."
            )
    elif cfg.mode in ("stage1_encoder", "joint_cotrain"):
        encoder = EncoderV3ChunkAggNet(enc_cfg).to(device)
        anchor_enabled = (float(cfg.anchor_622b_weight) > 0.0) or (float(cfg.anchor_v3_aspect_weight) > 0.0)
        if cfg.warmstart_622b:
            ws_info = encoder.load_from_encoder_v2_622b(cfg.warmstart_622b)
            print(f"[train_731_v6e1] warm-started from #622b: {ws_info}", flush=True)
            if anchor_enabled:
                ref_622b_encoder = copy.deepcopy(encoder).eval()
                for p in ref_622b_encoder.parameters():
                    p.requires_grad = False
                if device.type != "cpu":
                    ref_622b_encoder = ref_622b_encoder.to(dtype=torch.bfloat16)
        if ep_preloaded is not None:
            encoder.load_state_dict(ep_preloaded["encoder_state"], strict=True)
        if anchor_enabled and ref_622b_encoder is None:
            if ep_preloaded is not None:
                ref_622b_encoder = copy.deepcopy(encoder).eval()
                for p in ref_622b_encoder.parameters():
                    p.requires_grad = False
                if device.type != "cpu":
                    ref_622b_encoder = ref_622b_encoder.to(dtype=torch.bfloat16)
                print(
                    f"[train_731_v6e1] P1-3: initialized ref_622b_encoder from --init-encoder-ckpt "
                    f"(anchor_622b_weight={float(cfg.anchor_622b_weight):.4f}, "
                    f"anchor_v3_aspect_weight={float(cfg.anchor_v3_aspect_weight):.4f})",
                    flush=True,
                )
            elif rc_preloaded is not None:
                # Killer #6: on resume, ref_622b_encoder MUST be restored strictly from ckpt['ref_622b_encoder_state']
                must_have_ref = (
                    cfg.preset == "base"
                    or bool(rc_preloaded.get("anchor_622b_active", False))
                    or bool(cfg.warmstart_622b)
                    or float(cfg.anchor_v3_aspect_weight) > 0.0
                )
                if isinstance(rc_preloaded.get("ref_622b_encoder_state"), dict):
                    ref_622b_encoder = EncoderV3ChunkAggNet(enc_cfg).to(device).eval()
                    ref_622b_encoder.load_state_dict(rc_preloaded["ref_622b_encoder_state"], strict=True)
                    for p in ref_622b_encoder.parameters():
                        p.requires_grad = False
                    if device.type != "cpu":
                        ref_622b_encoder = ref_622b_encoder.to(dtype=torch.bfloat16)
                elif must_have_ref:
                    raise RuntimeError(
                        "FAIL-CLOSED (Killer #6): anchor loss is enabled on --resume but resume checkpoint "
                        "is missing 'ref_622b_encoder_state'; refusing to corrupt or zero the anchor reference!"
                    )
            elif cfg.preset == "base":
                raise ValueError(
                    "FAIL-CLOSED (P1-3): --anchor-622b-weight > 0 or --anchor-v3-aspect-weight > 0 on preset='base' requires "
                    "--warmstart-622b or --init-encoder-ckpt so anchor loss is never silently zeroed"
                )
        if aspect_zca_path:
            zp = Path(aspect_zca_path)
            if not zp.exists():
                raise FileNotFoundError(f"aspect_zca_path not found: {zp}")
            if zp.suffix == ".npz":
                zd = np.load(zp)
                encoder.set_aspect_zca(
                    torch.from_numpy(np.asarray(zd["zca_mu"], dtype=np.float32)),
                    torch.from_numpy(np.asarray(zd["zca_mat"], dtype=np.float32)),
                )
            else:
                zd = torch.load(zp, map_location="cpu", weights_only=False)
                z_mu = zd["mu"] if "mu" in zd else zd["zca_mu"]
                z_mat = zd["mat"] if "mat" in zd else zd["zca_mat"]
                encoder.set_aspect_zca(torch.as_tensor(z_mu, dtype=torch.float32), torch.as_tensor(z_mat, dtype=torch.float32))
        if cfg.mode == "joint_cotrain":
            assert hstu is not None
            if hp_preloaded is not None:
                hstu.load_state_dict(hp_preloaded["hstu_state"], strict=True)
                # P0-1: Restore Phase-1 frozen P0-1 ZCA transform into EncoderV3 BEFORE folding W_item_a,
                # so Phase-1 and Phase-2 share the EXACT same aspect geometry (max|d_logits| < 1e-5)!
                if not encoder.has_aspect_zca() and isinstance(hp_preloaded.get("aspect_zca_state"), dict):
                    zs = hp_preloaded["aspect_zca_state"]
                    if zs.get("enabled", True) and "mu" in zs and "mat" in zs:
                        encoder.set_aspect_zca(
                            torch.as_tensor(zs["mu"], dtype=torch.float32),
                            torch.as_tensor(zs["mat"], dtype=torch.float32),
                        )
                        print("[train_731_v6e1] P0-1: installed Phase-1 frozen aspect_zca_state into EncoderV3", flush=True)
                # P0-1: NEVER load stale Phase-1 moco_queue_state into Phase-2 live EncoderV3!
                # Starting Phase 2 with a fresh empty MoCo queue guarantees 100% space parity.
                # Phase-1 -> Phase-2 handoff: fold Phase-1's learned W_item_a into EncoderV3 BEFORE freezing W_item_a = I!
                if not encoder.has_aspect_zca():
                    p1_folded_w_item = hstu.item_aspect_proj.detach().cpu().float().clone()
                handoff_fuse_info = fuse_item_projection_into_encoder(encoder, hstu, reset_hstu_proj=True)
                print(f"[train_731_v6e1] Phase-1 -> Phase-2 W_item_a folded into EncoderV3: {handoff_fuse_info}", flush=True)
            # P0-5: Freeze W_item_a = I in joint co-train so EncoderV3.agg_net.final_aspect_proj is the single linear head!
            if hstu_cfg.freeze_item_proj_in_joint or bool(cfg.freeze_w_item):
                hstu.configure_item_projection_trainable(False, reset_to_identity=True)
            # #731 v3 Part 2: sync ref_622b_encoder with encoder's step-0 ZCA + folded W_item_a so
            # anchor_v3_aspect starts at exact 0.0 at step 0 (ONLY on fresh start, NEVER overwriting resumed ref!).
            if rc_preloaded is None and ref_622b_encoder is not None and float(cfg.anchor_v3_aspect_weight) > 0.0:
                ref_622b_encoder.load_state_dict(encoder.state_dict(), strict=True)
                ref_622b_encoder.eval()
                for p in ref_622b_encoder.parameters():
                    p.requires_grad = False
                if device.type != "cpu":
                    ref_622b_encoder = ref_622b_encoder.to(dtype=torch.bfloat16)
        unfreeze_info = encoder.configure_stage2_unfreezing(min(int(cfg.unfreeze_top_blocks), enc_cfg.n_layers))
        if cfg.enable_self_distill:
            ema_encoder = copy.deepcopy(encoder).eval()
            for p in ema_encoder.parameters():
                p.requires_grad = False
        if audio_shard_dir:
            eff_vocal_dir = vocal_teacher_dir if (vocal_teacher_dir is not None and str(vocal_teacher_dir).strip()) else None
            if eff_vocal_dir is not None and not Path(eff_vocal_dir).is_dir():
                raise FileNotFoundError(
                    f"FAIL-CLOSED: --vocal-teacher-dir not found: {eff_vocal_dir}"
                )
            raw_store = open_raw_audio_window_store(
                audio_shard_dir,
                vocal_dim=enc_cfg.teacher_vocal_lyric_dim,
                vocal_teacher_dir=eff_vocal_dir,
                local_tar_root=local_tar_root,
            )
            if eff_vocal_dir is not None and not raw_store.has_vocal_teachers:
                raise RuntimeError(
                    f"FAIL-CLOSED: --vocal-teacher-dir {eff_vocal_dir} was specified, "
                    "but required vocal_teacher_{emb,mask,weight}.npy arrays were not loaded!"
                )
            audio_source = f"raw_audio_shards:{audio_shard_dir}"
        elif bool(allow_synthetic_smoke):
            raw_store = DeterministicHashAudioStore(
                n_aspects=enc_cfg.n_aspects,
                d_aspect=enc_cfg.d_aspect,
                n_arc_tokens=enc_cfg.n_arc_tokens,
                dynamics_dim=enc_cfg.dynamics_dim,
                max_windows=enc_cfg.max_windows,
                t_frames=36 if cfg.preset == "tiny" else 128,
                vocal_dim=enc_cfg.teacher_vocal_lyric_dim,
                seed=cfg.seed,
            )
            audio_source = "deterministic_item_hash_fallback"
        else:
            raise ValueError(
                f"FAIL-CLOSED (Killer #2): --audio-shard-dir is required for mode={cfg.mode!r}; "
                "refusing silent fallback to DeterministicHashAudioStore (pass --allow-synthetic-smoke ONLY for smoke tests)."
            )

    tier_counts: dict[int, int] = {
        ENGAGEMENT_TIER_SKIP: 0,
        ENGAGEMENT_TIER_ONE_AND_DONE: 0,
        ENGAGEMENT_TIER_EXPLORATORY: 0,
        ENGAGEMENT_TIER_STICKY: 0,
    }
    last_metrics: dict[str, float] = {}
    start_step = 0
    resumed_from: str | None = None

    data_hashes: dict[str, str] = {
        "manifest_sha256": str(getattr(sampler, "manifest_sha256", "")),
        "audio_source_kind": "raw" if isinstance(raw_store, RawAudioWindowStore) else ("emb" if isinstance(emb_store, PreExtractedV3EmbeddingStore) else "synthetic"),
        "store_content_hash": str(getattr(raw_store, "content_hash", "")) if raw_store is not None else "",
    }
    if isinstance(emb_store, PreExtractedV3EmbeddingStore):
        data_hashes["store_content_hash"] = hashlib.sha256(
            f"{emb_store.n_items}:{emb_store.aspects.shape}:{emb_store.aspects.dtype}".encode("utf-8")
        ).hexdigest()

    audio_catalog_sampler: AudioCatalogSampler | None = None
    if cfg.mode == "stage1_encoder" and float(cfg.audio_catalog_mix_prob) > 0.0 and isinstance(raw_store, RawAudioWindowStore):
        # P0-X2: Stage-2 full-lake encoder pretraining samples ALL 0..n_slots-1 lake slots directly
        # (NEVER truncated by Stage-3 catalog item_to_slot.npy!).
        audio_catalog_sampler = AudioCatalogSampler(
            raw_store.n_slots,
            item_to_slot=None,
            use_slot_ids=True,
            seed=int(cfg.seed) + 997,
        )

    # B6 P1: Restore model states and freeze_w_item BEFORE build_optimizer() so optimizer param groups
    # and trainable_params ALWAYS match the exact post-resume requires_grad flags!
    if rc_preloaded is not None:
        rp = Path(resume_path)  # type: ignore[arg-type]
        rc = rc_preloaded
        # Killer #6: verify data/store content hashes on resume when recorded in checkpoint
        saved_hashes = rc.get("data_hashes")
        if isinstance(saved_hashes, dict):
            for hk, hv in saved_hashes.items():
                if hv and data_hashes.get(hk) and str(data_hashes[hk]) != str(hv):
                    raise ValueError(
                        f"FAIL-CLOSED (Killer #6): resume data/store hash mismatch for {hk!r}: "
                        f"ckpt={str(hv)[:12]} != current={str(data_hashes[hk])[:12]}"
                    )
        if encoder is not None:
            if "encoder_state" not in rc:
                raise RuntimeError(f"Resume checkpoint {rp} missing 'encoder_state'")
            encoder.load_state_dict(rc["encoder_state"], strict=True)
        if hstu is not None:
            if "hstu_state" not in rc:
                raise RuntimeError(f"Resume checkpoint {rp} missing 'hstu_state'")
            hstu.load_state_dict(rc["hstu_state"], strict=True)
            ckpt_tc = rc.get("train_cfg") if isinstance(rc.get("train_cfg"), dict) else {}
            freeze_item_proj = bool(cfg.freeze_w_item) or (
                cfg.mode == "joint_cotrain" and bool(hstu_cfg.freeze_item_proj_in_joint)
            )
            if freeze_item_proj:
                # er6_a002 F2: do not wipe a learned W_item_a to identity when resuming a freeze_w_item=False ckpt
                ckpt_froze_w = bool(ckpt_tc.get("freeze_w_item", True)) or (
                    cfg.mode == "joint_cotrain" and bool(hstu_cfg.freeze_item_proj_in_joint)
                )
                hstu.configure_item_projection_trainable(False, reset_to_identity=ckpt_froze_w)
            else:
                hstu.configure_item_projection_trainable(True, reset_to_identity=False)
        # Killer #6: restore ref_622b_encoder_state strictly when present or required
        if ref_622b_encoder is not None:
            if not isinstance(rc.get("ref_622b_encoder_state"), dict):
                raise RuntimeError(
                    f"FAIL-CLOSED (Killer #6): resume checkpoint {rp} missing 'ref_622b_encoder_state' "
                    "while anchor loss is active!"
                )
            ref_622b_encoder.load_state_dict(rc["ref_622b_encoder_state"], strict=True)
            ref_622b_encoder.eval()
            for p in ref_622b_encoder.parameters():
                p.requires_grad = False
        if ema_encoder is not None:
            if not isinstance(rc.get("ema_encoder_state"), dict):
                raise RuntimeError(f"FAIL-CLOSED (Killer #6): resume checkpoint {rp} missing 'ema_encoder_state'")
            ema_encoder.load_state_dict(rc["ema_encoder_state"], strict=True)
        if moco is not None:
            if not isinstance(rc.get("moco_queue_state"), dict):
                raise RuntimeError(f"FAIL-CLOSED (Killer #6): resume checkpoint {rp} missing 'moco_queue_state'")
            moco.load_state_dict(rc["moco_queue_state"], strict=True)

    opt = build_optimizer(encoder, hstu, cfg, is_xla=is_xla, is_tpu=is_tpu, device=device)
    all_mods: list[nn.Parameter] = []
    if encoder is not None:
        all_mods.extend(encoder.parameters())
    if hstu is not None:
        all_mods.extend(hstu.parameters())
    trainable_params = [p for p in all_mods if p.requires_grad]

    warmup_steps = max(1, min(100, int(cfg.steps)))
    if cfg.lr_schedule == "cosine" and int(cfg.steps) > warmup_steps:
        def _lr_lambda(s: int) -> float:
            if s < warmup_steps:
                return float(s + 1) / float(warmup_steps)
            prog = min(1.0, float(s - warmup_steps) / float(max(1, int(cfg.steps) - warmup_steps)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        def _lr_lambda(s: int) -> float:
            return min(1.0, float(s + 1) / float(warmup_steps))
    sched = build_xla_safe_lambda_lr(opt, lr_lambda=_lr_lambda)

    if rc_preloaded is not None:
        rp = Path(resume_path)  # type: ignore[arg-type]
        rc = rc_preloaded
        if not isinstance(rc.get("optimizer_state"), dict):
            raise RuntimeError(f"FAIL-CLOSED (Killer #6): resume checkpoint {rp} missing 'optimizer_state'")
        _load_optimizer_state_portable(opt, rc["optimizer_state"], is_xla=is_xla or is_tpu, device=device)
        if not isinstance(rc.get("scheduler_state"), dict):
            raise RuntimeError(f"FAIL-CLOSED (Killer #6): resume checkpoint {rp} missing 'scheduler_state'")
        sched_sd = copy.deepcopy(rc["scheduler_state"])
        if "base_lrs" in sched_sd:
            sched_sd["base_lrs"] = [float(x) for x in sched_sd["base_lrs"]]
        sched.load_state_dict(sched_sd)
        start_step = int(rc.get("step", 0))
        if isinstance(rc.get("tier_counts"), dict):
            for k, v in rc["tier_counts"].items():
                ik = int(k)
                if ik in tier_counts:
                    tier_counts[ik] = int(v)
        if isinstance(rc.get("metrics"), dict):
            last_metrics = {str(k): float(v) for k, v in rc["metrics"].items()}
        # Killer #6: restore full RNG states (Python, NumPy sampler, PyTorch CPU/CUDA/XLA)
        saved_rng = rc.get("rng_state")
        if isinstance(saved_rng, dict):
            if "python" in saved_rng:
                random.setstate(saved_rng["python"])
            if "sampler_bitgen" in saved_rng:
                sampler.rng.bit_generator.state = saved_rng["sampler_bitgen"]
            else:
                sampler.rng = np.random.default_rng(int(cfg.seed) + start_step)
            if "audio_catalog_bitgen" in saved_rng and audio_catalog_sampler is not None:
                audio_catalog_sampler.rng.bit_generator.state = saved_rng["audio_catalog_bitgen"]
            if "torch" in saved_rng and isinstance(saved_rng["torch"], dict):
                _restore_rng_state(saved_rng["torch"], device)
        else:
            sampler.rng = np.random.default_rng(int(cfg.seed) + start_step)
        resumed_from = str(rp)

    any_nonfinite_since_log = torch.tensor(False, device=device, dtype=torch.bool)
    ckpt_path = out_dir / "ckpt_731_latest.pt"
    best_ckpt_path = out_dir / str(best_ckpt_name)
    hist_path = out_dir / "train_history.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_win_host = device.type != "cpu"
    win_fetch_dtype = torch.bfloat16 if device.type != "cpu" else torch.float32

    best_val_loss = float("inf")
    best_online_score = -1.0
    best_val_ndcg = -1.0  # #1026 P0-5: val_ndcg@20 replaces val_loss for best-ckpt selection
    if resume_path and "rc" in locals() and isinstance(rc, dict):
        if rc.get("best_val_loss") is not None:
            best_val_loss = float(rc["best_val_loss"])
        if rc.get("best_online_score") is not None:
            best_online_score = float(rc["best_online_score"])
        # B6: Inspect existing ckpt_731_best.pt on disk so preemption between eval_every and
        # save_every NEVER overwrites a better best checkpoint!
        if best_ckpt_path.is_file():
            try:
                best_disk = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise RuntimeError(
                    f"FAIL-CLOSED (B6): existing best checkpoint {best_ckpt_path} unreadable on resume: {exc}"
                ) from exc
            if isinstance(best_disk, dict):
                disk_vl = best_disk.get("best_val_loss")
                if disk_vl is None and isinstance(best_disk.get("metrics"), dict):
                    disk_vl = best_disk["metrics"].get("val_loss_total")
                if disk_vl is not None and math.isfinite(float(disk_vl)):
                    best_val_loss = min(best_val_loss, float(disk_vl))
                disk_os = best_disk.get("best_online_score")
                if disk_os is None and isinstance(best_disk.get("metrics"), dict):
                    disk_os = best_disk["metrics"].get("ug1k_cold_ndcg@20")
                if disk_os is not None and math.isfinite(float(disk_os)):
                    best_online_score = max(best_online_score, float(disk_os))
                disk_vn = best_disk.get("best_val_ndcg")
                if disk_vn is None and isinstance(best_disk.get("metrics"), dict):
                    disk_vn = best_disk["metrics"].get("val_ndcg@20")
                if disk_vn is not None and math.isfinite(float(disk_vn)):
                    best_val_ndcg = max(best_val_ndcg, float(disk_vn))

    use_logq_mixture = str(cfg.logq_proposal) == "mixture"
    online_eval: OnlineUG1kEvaluator | None = None
    if online_ug1k_npz and cfg.mode in ("hstu_only", "joint_cotrain"):
        online_zca_state: dict[str, Any] | None = None
        online_w_item: torch.Tensor | None = None
        if cfg.mode == "hstu_only" and emb_store is not None:
            online_zca_state = getattr(emb_store, "aspect_zca_state", None)
        elif cfg.mode == "joint_cotrain" and encoder is not None:
            if encoder.has_aspect_zca():
                # Includes Phase-1 folded W_item_a inside aspect_zca_mat (W_zca @ W_item_a^T)!
                online_zca_state = encoder.get_aspect_zca_state()
            elif p1_folded_w_item is not None:
                online_w_item = p1_folded_w_item
        resume_pin_sha: str | None = None
        resume_bundle_sha: str | None = None
        if rc_preloaded is not None:
            pin = rc_preloaded.get("online_ug1k_provenance")
            if isinstance(pin, dict) and "sha256" in pin:
                resume_pin_sha = _normalize_sha256(
                    pin["sha256"],
                    label="resume checkpoint online_ug1k_provenance.sha256",
                )
            if isinstance(pin, dict) and pin.get("bundle_content_sha256"):
                resume_bundle_sha = _normalize_sha256(
                    pin["bundle_content_sha256"],
                    label="resume checkpoint online_ug1k_provenance.bundle_content_sha256",
                )
            if isinstance(pin, dict) and isinstance(pin.get("provenance_keys"), dict):
                for pk, pv in pin["provenance_keys"].items():
                    normalized_pv = _normalize_sha256(
                        pv,
                        label=f"resume checkpoint provenance {pk}",
                    )
                    if resume_pin_sha is not None and normalized_pv != resume_pin_sha:
                        raise ValueError(
                            "FAIL-CLOSED: resume checkpoint has CONFLICTING online_ug1k_provenance values; "
                            "refusing to select a self-described or stale pin."
                        )
        expected_v3_sha: str | None = online_ug1k_expected_sha256 or None
        if expected_v3_sha is not None:
            expected_v3_sha = _normalize_sha256(
                expected_v3_sha,
                label="online_ug1k_expected_sha256",
            )
        if expected_v3_sha is None and init_encoder_ckpt:
            iep = Path(init_encoder_ckpt)
            if iep.is_file():
                h_sha = hashlib.sha256()
                with iep.open("rb") as fh_sha:
                    for blk_sha in iter(lambda: fh_sha.read(1 << 20), b""):
                        h_sha.update(blk_sha)
                expected_v3_sha = _normalize_sha256(
                    h_sha.hexdigest(),
                    label="init_encoder_ckpt sha256",
                )
        if expected_v3_sha is None and rc_preloaded is not None:
            # Wave-7 p0-3: resume paths MUST verify bundle provenance against the sha pinned by the
            # original run instead of skipping the provenance check entirely.
            if resume_pin_sha is None:
                raise ValueError(
                    "FAIL-CLOSED: resuming with an online ug1k gate but the resume checkpoint pins no "
                    "online_ug1k_provenance sha256 and --online-ug1k-expected-sha256 was not given; "
                    "refusing to run the gate without verifiable bundle provenance (wave-7 p0-3)."
                )
            expected_v3_sha = resume_pin_sha
        online_eval = OnlineUG1kEvaluator(
            online_ug1k_npz,
            n_users=int(online_ug1k_users),
            l_fast=cfg.l_fast,
            l_slow=cfg.l_slow,
            seed=7,
            apply_p01_zca=bool(online_ug1k_p01_zca),
            whiten_eps_ratio=float(cfg.whiten_eps_ratio),
            aspect_zca_state=online_zca_state,
            item_aspect_proj=online_w_item,
            expected_v3_init_sha256=expected_v3_sha,
            expected_bundle_sha256=resume_bundle_sha,
        )
        print(
            f"[train_731_v6e1] online zero-leakage ug1k gate active: n_users={online_eval.n_users} "
            f"n_items={online_eval.n_items} zca_mode={online_eval.aspect_zca_mode} "
            f"folded_w_item={online_w_item is not None} (final_test untouched)",
            flush=True,
        )
    eff_eval_every = (
        int(eval_every)
        if int(eval_every) > 0
        else (save_every if save_every > 0 else int(cfg.steps) + 1)
    )

    val_sampler: MegaTasteGraphSampler | None = None
    if int(val_batches) > 0 and cfg.mode in ("hstu_only", "joint_cotrain"):
        val_sampler = MegaTasteGraphSampler(
            mega_shard_dir,
            batch_size=cfg.batch_size,
            l_fast=cfg.l_fast,
            l_slow=cfg.l_slow,
            k_causal=cfg.k_causal,
            n_shared_negs=int(cfg.n_uniform_negs),
            seed=int(cfg.seed) + 9999,
            split=1,
        )

    def _eval_val_loss() -> dict[str, float]:
        if val_sampler is None or hstu is None or loss_fn is None:
            return {}
        val_sampler.rng = np.random.default_rng(int(cfg.seed) + 9999)
        was_hstu_train = hstu.training
        was_enc_train = encoder.training if encoder is not None else False
        hstu.eval()
        if encoder is not None:
            encoder.eval()
        amp_dev_v = amp_device_type(next(hstu.parameters()))
        amp_ctx_v = (
            torch.amp.autocast(device_type=amp_dev_v, dtype=torch.bfloat16)
            if (device.type != "cpu") and amp_dev_v in ("cuda", "cpu", "xla", "tpu")
            else nullcontext()
        )
        tot_loss = 0.0
        tot_nce = 0.0
        tot_nce_null = 0.0
        tot_ndcg = 0.0
        n_v = max(1, int(val_batches))
        with torch.no_grad():
            for _ in range(n_v):
                vb = val_sampler.sample_batch()
                vp = pack_mega_batch_to_static_u(
                    vb, u_static=u_static, device=device, item_artist_table=sampler._item_artist_id
                )
                v_cand_np = vp["cand_local_idx_np"]
                v_cand_ids = vp["unique_item_ids"][v_cand_np]
                v_cand_vm = vp["unique_valid_mask_np"][v_cand_np]
                v_log_q = torch.from_numpy(
                    sampler.lookup_log_q(
                        v_cand_ids,
                        v_cand_vm,
                        use_mixture=use_logq_mixture,
                        n_uniform_kept=vp["n_extra_negs_kept"],
                    )
                ).to(device=device, dtype=torch.float32)
                v_log_p_prior = (
                    torch.from_numpy(sampler.lookup_log_q(v_cand_ids, v_cand_vm, use_mixture=False)).to(
                        device=device, dtype=torch.float32
                    )
                    if float(cfg.pop_prior_alpha) > 0.0
                    else None
                )
                if cfg.mode == "hstu_only":
                    assert emb_store is not None
                    v_bank = emb_store.fetch_features(vp["unique_item_ids"], vp["unique_valid_mask_np"], device=device)
                else:
                    assert encoder is not None and raw_store is not None
                    vw = raw_store.fetch_windows(
                        vp["unique_item_ids"],
                        vp["unique_valid_mask_np"],
                        device=device,
                        keep_windows_on_host=keep_win_host,
                        window_dtype=win_fetch_dtype,
                    )
                    n_ch = u_static // mb
                    packed_cap_v = int(cfg.packed_windows_per_mb) if int(cfg.packed_windows_per_mb) > 0 else None
                    a_p, r_p, d_p = [], [], []
                    for ci in range(n_ch):
                        s0 = ci * mb
                        s1 = s0 + mb
                        mwf = _stage_mb_tensor(vw["window_feats"], s0, s1, device=device, cast_compute_dtype=win_fetch_dtype)
                        mwa = _stage_mb_tensor(vw["window_aux"], s0, s1, device=device, cast_compute_dtype=win_fetch_dtype)
                        mwm = _stage_mb_tensor(vw["window_mask"], s0, s1, device=device)
                        with amp_ctx_v:
                            mo = encoder.forward_windows(
                                mwf,
                                mwa,
                                mwm,
                                include_cf=(not cfg.pure_audio_only),
                                zero_taste_direct=cfg.pure_audio_only,
                                packed_window_cap=packed_cap_v,
                            )
                        a_p.append(mo["aspects"].float())
                        r_p.append(mo["arc_tokens"].float())
                        d_p.append(mo["dynamics_16"].float())
                        if is_xla:
                            xla_sync()
                    v_bank = TrackV3Features(
                        aspects=torch.cat(a_p, dim=0),
                        arc_tokens=torch.cat(r_p, dim=0),
                        dynamics_16=torch.cat(d_p, dim=0),
                    )
                v_hist = v_bank.gather_leading(vp["hist_local_idx"])
                v_cand = v_bank.gather_leading(vp["cand_local_idx"])
                v_slow = None
                if vp["slow_local_idx"] is not None:
                    v_sa = v_bank.gather_leading(vp["slow_local_idx"])
                    v_slow = SlowMemoryInput(
                        aspects=v_sa.aspects,
                        play_count=vp["slow_plays"],
                        sticky_flag=vp["slow_sticky"],
                        valid_mask=vp["slow_mask"],
                        recency=vp.get("slow_recency"),
                    )
                B_v = int(vp["hist_local_idx"].shape[0])
                C_v = int(vp["cand_local_idx"].shape[0])
                v_cmask_pool = vp["unique_valid_mask"][vp["cand_local_idx"]].to(device=device, dtype=torch.bool)
                v_cmask = v_cmask_pool.unsqueeze(0).expand(B_v, C_v) & (~vp["self_exclude_mask_live"])
                v_pos_mask = vp["pos_mask_live"]
                v_pos_w = vp["pos_weights_live"]
                v_oad = vp["oad_neg_mask_live"]
                v_skip = vp["skip_neg_mask_live"]
                # P1-3: Pad candidate dim by Q_sz (zeros, valid=False) to match training shape (C_live + Q_sz)
                # so _eval_val_loss never triggers an extra XLA HLO compilation!
                if moco is not None and int(moco.queue_size) > 0:
                    Q_pad = int(moco.queue_size)
                    v_cand = TrackV3Features(
                        aspects=torch.cat(
                            [v_cand.aspects, v_cand.aspects.new_zeros((Q_pad, *v_cand.aspects.shape[1:]))],
                            dim=0,
                        ),
                        arc_tokens=torch.cat(
                            [v_cand.arc_tokens, v_cand.arc_tokens.new_zeros((Q_pad, *v_cand.arc_tokens.shape[1:]))],
                            dim=0,
                        ),
                        dynamics_16=torch.cat(
                            [v_cand.dynamics_16, v_cand.dynamics_16.new_zeros((Q_pad, *v_cand.dynamics_16.shape[1:]))],
                            dim=0,
                        ),
                    )
                    v_cmask_pool = torch.cat([v_cmask_pool, torch.zeros((Q_pad,), device=device, dtype=torch.bool)], dim=0)
                    v_cmask = torch.cat([v_cmask, torch.zeros((B_v, Q_pad), device=device, dtype=torch.bool)], dim=1)
                    v_pos_mask = torch.cat([v_pos_mask, torch.zeros((B_v, Q_pad), device=device, dtype=torch.bool)], dim=1)
                    v_pos_w = torch.cat([v_pos_w, torch.zeros((B_v, Q_pad), device=device, dtype=torch.float32)], dim=1)
                    v_oad = torch.cat([v_oad, torch.zeros((B_v, Q_pad), device=device, dtype=torch.bool)], dim=1)
                    v_skip = torch.cat([v_skip, torch.zeros((B_v, Q_pad), device=device, dtype=torch.bool)], dim=1)
                    v_log_q = torch.cat([v_log_q, torch.zeros((Q_pad,), device=device, dtype=torch.float32)], dim=0)
                    if v_log_p_prior is not None:
                        v_log_p_prior = torch.cat([v_log_p_prior, torch.zeros((Q_pad,), device=device, dtype=torch.float32)], dim=0)
                with amp_ctx_v:
                    v_out = hstu(
                        v_hist,
                        vp["eng"],
                        vp["hist_mask"],
                        v_cand,
                        slow_memory=v_slow,
                        cand_mask=v_cmask_pool,
                        apply_csls=False,
                        pure_audio_only=cfg.pure_audio_only,
                    )
                    v_loss = loss_fn(
                        v_out["logits"],
                        v_pos_mask,
                        cand_mask=v_cmask,
                        pos_weights=v_pos_w,
                        oad_neg_mask=v_oad,
                        skip_neg_mask=v_skip,
                        log_q_cand=v_log_q,
                        log_p_prior=v_log_p_prior,
                        q_pos=v_out["q_pos"],
                        sim_pm=v_out["sim_pm"],
                        g_u=v_out["g_u"],
                    )
                # #1026 P0-5: batch-internal null control (same loss, shuffled positives) plus
                # val_ndcg@20 on the same pool, so the quality-inverted val_loss never picks ckpts.
                v_pos_null, v_pos_w_null = shuffled_positives_null_control(
                    v_pos_mask, v_pos_w, seed=int(cfg.seed) + 777
                )
                with amp_ctx_v:
                    v_loss_null = loss_fn(
                        v_out["logits"],
                        v_pos_null,
                        cand_mask=v_cmask,
                        pos_weights=v_pos_w_null,
                        oad_neg_mask=v_oad,
                        skip_neg_mask=v_skip,
                        log_q_cand=v_log_q,
                        log_p_prior=v_log_p_prior,
                        q_pos=v_out["q_pos"],
                        sim_pm=v_out["sim_pm"],
                        g_u=v_out["g_u"],
                    )
                if is_xla:
                    xla_sync(wait=True)
                elif is_tpu:
                    tpu_sync(wait=True)
                tot_loss += float(v_loss.total.detach().cpu().item())
                tot_nce += float(v_loss.infonce.detach().cpu().item())
                tot_nce_null += float(v_loss_null.infonce.detach().cpu().item())
                tot_ndcg += _ndcg_at_k_from_logits(
                    v_out["logits"].detach().float().cpu().numpy(),
                    v_pos_mask.detach().cpu().numpy(),
                    v_cmask.detach().cpu().numpy(),
                    k=20,
                )
        hstu.train(was_hstu_train)
        if encoder is not None:
            encoder.train(was_enc_train)
        return {
            "val_loss_total": tot_loss / n_v,
            "val_loss_infonce": tot_nce / n_v,
            "val_loss_infonce_null": tot_nce_null / n_v,
            "val_ndcg@20": tot_ndcg / n_v,
        }

    val_history: list[dict[str, Any]] = []
    t_window_start = time.monotonic()
    last_drive_backup_t = t_window_start
    steps_in_window = 0
    run_status = "completed"
    halted_reason: str | None = None
    drive_upload_errors: list[str] = []
    steps_completed = int(start_step)

    def _produce_step_inputs_host(step_idx: int) -> dict[str, Any]:
        """CPU-only, deterministic step-keyed batch producer (NEVER touches CUDA/XLA or shared RNG!)."""
        mix_rng = _derive_step_rng(int(cfg.seed), int(step_idx), stream_id=1)
        if (
            cfg.mode == "stage1_encoder"
            and audio_catalog_sampler is not None
            and float(cfg.audio_catalog_mix_prob) > 0.0
            and float(mix_rng.random()) < float(cfg.audio_catalog_mix_prob)
        ):
            cat_rng = _derive_step_rng(int(cfg.seed), int(step_idx), stream_id=2)
            u_ids, u_vm = audio_catalog_sampler.sample_unique_items(u_static, rng=cat_rng)
            assert raw_store is not None
            win_b = raw_store.fetch_windows(
                u_ids,
                u_vm,
                device=torch.device("cpu"),
                keep_windows_on_host=True,
                window_dtype=win_fetch_dtype,
                by_slot=bool(audio_catalog_sampler.use_slot_ids),
            )
            return {
                "catalog_only": True,
                "unique_item_ids": u_ids,
                "unique_valid_mask_np": u_vm,
                "unique_valid_mask": torch.from_numpy(u_vm).to(dtype=torch.bool),
                "win_batch": win_b,
            }
        step_rng = _derive_step_rng(int(cfg.seed), int(step_idx), stream_id=0)
        rb = sampler.sample_batch(rng=step_rng)
        pk = pack_mega_batch_to_static_u(
            rb, u_static=u_static, device="cpu", item_artist_table=sampler._item_artist_id
        )
        out_in: dict[str, Any] = {"catalog_only": False, "raw_batch": rb, "packed": pk}
        if cfg.mode in ("stage1_encoder", "joint_cotrain"):
            assert raw_store is not None
            out_in["win_batch"] = raw_store.fetch_windows(
                pk["unique_item_ids"],
                pk["unique_valid_mask_np"],
                device=torch.device("cpu"),
                keep_windows_on_host=True,
                window_dtype=win_fetch_dtype,
            )
        return out_in

    prefetcher: AsyncBatchPrefetcher | None = None
    if bool(cfg.async_prefetch) and int(cfg.steps) > start_step:
        prefetcher = AsyncBatchPrefetcher(
            _produce_step_inputs_host,
            maxsize=2,
            start_step=start_step + 1,
            end_step=int(cfg.steps),
        )

    hb.start()
    try:
        for step in range(start_step + 1, int(cfg.steps) + 1):
            steps_completed = step
            # P1: Smooth-to-sharp cosine schedule for ColBERT maxsim_temp (0.12 -> 0.03, zero XLA HLO constant bake!)
            if hstu is not None and float(hstu_cfg.maxsim_temp) > 0.0:
                hstu.set_maxsim_temp(
                    scheduled_maxsim_temp(
                        step,
                        int(cfg.steps),
                        t_start=hstu_cfg.maxsim_temp_start,
                        t_end=hstu_cfg.maxsim_temp_end,
                    )
                )
            step_in_host = (
                prefetcher.next_item(expected_step=step)
                if prefetcher is not None
                else _produce_step_inputs_host(step)
            )
            step_in = _move_step_inputs_to_device(
                step_in_host,
                device=device,
                keep_windows_on_host=keep_win_host,
            )
            opt.zero_grad(set_to_none=True)

            if step_in["catalog_only"]:
                assert encoder is not None
                win_batch = step_in["win_batch"]
                res = run_stage1_encoder_step(
                    encoder=encoder,
                    unique_window_feats=win_batch["window_feats"],
                    unique_window_aux=win_batch["window_aux"],
                    unique_window_mask=win_batch["window_mask"],
                    unique_valid_mask=step_in["unique_valid_mask"],
                    micro_bs=mb,
                    cfg=cfg,
                    ref_622b_encoder=ref_622b_encoder,
                    ema_encoder=ema_encoder,
                    vocal_teacher_emb=win_batch.get("vocal_teacher_emb"),
                    vocal_teacher_mask=win_batch.get("vocal_teacher_mask"),
                    vocal_teacher_weight=win_batch.get("vocal_teacher_weight"),
                    use_bf16=(device.type != "cpu"),
                )
            else:
                raw_batch = step_in["raw_batch"]
                valid_tiers = raw_batch["h_tier"][raw_batch["h_mask"]]
                for tv in (ENGAGEMENT_TIER_SKIP, ENGAGEMENT_TIER_ONE_AND_DONE, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_STICKY):
                    tier_counts[tv] += int(np.sum(valid_tiers == tv))

                packed = step_in["packed"]
                # Pure CPU numpy indexing via `cand_local_idx_np` (ZERO `.cpu().numpy()` sync on device tensors!)
                cand_local_np = packed["cand_local_idx_np"]
                cand_ids_np = packed["unique_item_ids"][cand_local_np]
                cand_vm_np = packed["unique_valid_mask_np"][cand_local_np]
                log_q_live = torch.from_numpy(
                    sampler.lookup_log_q(
                        cand_ids_np,
                        cand_vm_np,
                        use_mixture=use_logq_mixture,
                        n_uniform_kept=packed["n_extra_negs_kept"],
                    )
                ).to(device=device, dtype=torch.float32)
                log_p_prior_live = (
                    torch.from_numpy(sampler.lookup_log_q(cand_ids_np, cand_vm_np, use_mixture=False)).to(
                        device=device, dtype=torch.float32
                    )
                    if float(cfg.pop_prior_alpha) > 0.0
                    else None
                )

                # Always construct a static-shape (k_moco,) selection vector for MoCo queue (zero XLA recompiles!)
                moco_sidx: torch.Tensor | None = None
                if moco is not None:
                    n_val_live = int(cand_vm_np.sum())
                    k_moco = max(1, int(moco.queue_size) // 4)
                    hi_moco = max(0, n_val_live - 1) if n_val_live >= k_moco else min(int(cand_vm_np.size) - 1, k_moco - 1)
                    moco_sidx = torch.from_numpy(np.linspace(0, max(0, hi_moco), k_moco, dtype=np.int64)).to(device=device)

                if cfg.mode == "hstu_only":
                    assert emb_store is not None and hstu is not None and loss_fn is not None and moco is not None
                    bank_feats = emb_store.fetch_features(
                        packed["unique_item_ids"],
                        packed["unique_valid_mask_np"],
                        device=device,
                    )
                    res = run_phase1_hstu_step(
                        hstu=hstu,
                        hstu_loss_fn=loss_fn,
                        moco_queue=moco,
                        bank_feats=bank_feats,
                        unique_valid_mask=packed["unique_valid_mask"],
                        hist_local_idx=packed["hist_local_idx"],
                        hist_mask=packed["hist_mask"],
                        eng=packed["eng"],
                        slow_local_idx=packed["slow_local_idx"],
                        slow_plays=packed["slow_plays"],
                        slow_sticky=packed["slow_sticky"],
                        slow_mask=packed["slow_mask"],
                        slow_recency=packed.get("slow_recency"),
                        cand_local_idx=packed["cand_local_idx"],
                        pos_mask_live=packed["pos_mask_live"],
                        pos_weights_live=packed["pos_weights_live"],
                        oad_neg_mask_live=packed["oad_neg_mask_live"],
                        skip_neg_mask_live=packed["skip_neg_mask_live"],
                        self_exclude_mask_live=packed["self_exclude_mask_live"],
                        cand_artist_ids_live=packed.get("cand_artist_ids_live"),
                        exclude_artist_ids=packed.get("exclude_artist_ids"),
                        unique_item_ids=packed["unique_item_ids_t"],
                        hist_item_ids_raw=packed["hist_item_ids_raw"],
                        slow_item_ids_raw=packed["slow_item_ids_raw"],
                        pos_item_ids_raw=packed["pos_item_ids_raw"],
                        log_q_live=log_q_live,
                        log_p_prior_live=log_p_prior_live,
                        uniformity_weight=cfg.uniformity_cov_weight,
                        uniformity_var_weight=cfg.uniformity_var_weight,
                        mean_norm_weight=cfg.mean_norm_weight,
                        cross_aspect_decorr_weight=cfg.cross_aspect_decorr_weight,
                        w_item_norm_reg_weight=cfg.w_item_norm_reg_weight,
                        w_item_id_reg_weight=cfg.w_item_id_reg_weight,
                        moco_select_idx=moco_sidx,
                        pure_audio_only=cfg.pure_audio_only,
                        use_bf16=(device.type != "cpu"),
                    )
                elif cfg.mode == "stage1_encoder":
                    assert encoder is not None
                    win_batch = step_in["win_batch"]
                    res = run_stage1_encoder_step(
                        encoder=encoder,
                        unique_window_feats=win_batch["window_feats"],
                        unique_window_aux=win_batch["window_aux"],
                        unique_window_mask=win_batch["window_mask"],
                        unique_valid_mask=packed["unique_valid_mask"],
                        micro_bs=mb,
                        cfg=cfg,
                        ref_622b_encoder=ref_622b_encoder,
                        ema_encoder=ema_encoder,
                        vocal_teacher_emb=win_batch.get("vocal_teacher_emb"),
                        vocal_teacher_mask=win_batch.get("vocal_teacher_mask"),
                        vocal_teacher_weight=win_batch.get("vocal_teacher_weight"),
                        use_bf16=(device.type != "cpu"),
                    )
                else:
                    assert encoder is not None and hstu is not None and loss_fn is not None and moco is not None
                    win_batch = step_in["win_batch"]
                    step_diag_out: dict[str, torch.Tensor] = {}
                    res = run_v3_gradcache_step(
                        encoder=encoder,
                        hstu=hstu,
                        hstu_loss_fn=loss_fn,
                        moco_queue=moco,
                        unique_window_feats=win_batch["window_feats"],
                        unique_window_aux=win_batch["window_aux"],
                        unique_window_mask=win_batch["window_mask"],
                        unique_valid_mask=packed["unique_valid_mask"],
                        hist_local_idx=packed["hist_local_idx"],
                        hist_mask=packed["hist_mask"],
                        eng=packed["eng"],
                        slow_local_idx=packed["slow_local_idx"],
                        slow_plays=packed["slow_plays"],
                        slow_sticky=packed["slow_sticky"],
                        slow_mask=packed["slow_mask"],
                        slow_recency=packed.get("slow_recency"),
                        cand_local_idx=packed["cand_local_idx"],
                        pos_mask_live=packed["pos_mask_live"],
                        pos_weights_live=packed["pos_weights_live"],
                        oad_neg_mask_live=packed["oad_neg_mask_live"],
                        skip_neg_mask_live=packed["skip_neg_mask_live"],
                        self_exclude_mask_live=packed["self_exclude_mask_live"],
                        cand_artist_ids_live=packed.get("cand_artist_ids_live"),
                        exclude_artist_ids=packed.get("exclude_artist_ids"),
                        unique_item_ids=packed["unique_item_ids_t"],
                        hist_item_ids_raw=packed["hist_item_ids_raw"],
                        slow_item_ids_raw=packed["slow_item_ids_raw"],
                        pos_item_ids_raw=packed["pos_item_ids_raw"],
                        log_q_live=log_q_live,
                        log_p_prior_live=log_p_prior_live,
                        moco_select_idx=moco_sidx,
                        micro_bs=mb,
                        cfg=cfg,
                        ref_622b_encoder=ref_622b_encoder,
                        ema_encoder=ema_encoder,
                        vocal_teacher_emb=win_batch.get("vocal_teacher_emb"),
                        vocal_teacher_mask=win_batch.get("vocal_teacher_mask"),
                        vocal_teacher_weight=win_batch.get("vocal_teacher_weight"),
                        diag_out=step_diag_out,
                        use_bf16=(device.type != "cpu"),
                    )

            grad_norm_t, step_finite_t = clip_and_check_finite_on_device(
                trainable_params,
                res["loss_total"],
                max_norm=float(cfg.grad_clip),
            )
            # B3: Fold device-side Ridge PCG convergence status into step_finite_t with ZERO `.item()`!
            if hstu is not None:
                pcg_st = hstu.get_ridge_pcg_status()
                if "pcg_ok" in pcg_st:
                    step_finite_t = step_finite_t & pcg_st["pcg_ok"].to(device=step_finite_t.device, dtype=torch.bool)
                if "max_rel_res_sq" in pcg_st:
                    res["ridge_pcg_max_rel_res"] = pcg_st["max_rel_res_sq"].clamp_min(0.0).sqrt()
            # W1 audit_12 F2: raise NonFiniteStepError STRICTLY BEFORE opt.step() on eager devices,
            # and zero LR on-device on XLA/TPU so momentum/weight-decay never mutates weights!
            if (not is_xla) and (not is_tpu):
                if not bool(step_finite_t.item()):
                    raise NonFiniteStepError(f"Non-finite loss or gradient detected BEFORE opt.step() at step {step}")
            else:
                any_nonfinite_since_log = any_nonfinite_since_log | (~step_finite_t)
                for g in opt.param_groups:
                    if isinstance(g.get("lr"), torch.Tensor):
                        g["lr"].mul_(step_finite_t.to(dtype=g["lr"].dtype))
            opt.step()
            _step_scheduler_xla_safe(sched, opt, is_xla=is_xla or is_tpu)
            if ema_encoder is not None and encoder is not None:
                _ema_lerp_update(list(ema_encoder.parameters()), list(encoder.parameters()), 1.0 - float(cfg.ema_decay))
            if is_xla:
                xla_sync(wait=False)
            elif is_tpu:
                tpu_sync(wait=False)

            steps_in_window += 1
            if (step % log_every == 0) or (step == int(cfg.steps)):
                if bool(any_nonfinite_since_log.item()):
                    raise NonFiniteStepError(f"Non-finite loss or gradient detected at/before step {step}")
                any_nonfinite_since_log.zero_()
                now_m = time.monotonic()
                dt_win = max(1e-6, now_m - t_window_start)
                sps = steps_in_window / dt_win
                step_ms = 1000.0 * dt_win / max(1, steps_in_window)
                t_window_start = now_m
                steps_in_window = 0
                last_metrics = {k: float(v.detach().cpu().item()) for k, v in res.items()}
                last_metrics["grad_norm"] = float(grad_norm_t.detach().cpu().item())
                if not step_in["catalog_only"]:
                    if cfg.mode == "hstu_only" and "bank_feats" in locals() and hstu is not None and sampler._item_counts is not None:
                        pc_np = sampler.lookup_play_counts(packed["unique_item_ids"], packed["unique_valid_mask_np"])
                        with torch.no_grad():
                            w_cpu = hstu.item_aspect_proj.detach().float().cpu()
                            a_cpu = bank_feats.aspects.detach().float().cpu()
                            pre_l2_diag = torch.einsum("aij,naj->nai", w_cpu, a_cpu)
                        norm_diag = compute_emb_norm_vs_playcount_corr(
                            pre_l2_diag,
                            torch.from_numpy(pc_np),
                            valid_mask=torch.from_numpy(packed["unique_valid_mask_np"]),
                        )
                        last_metrics["emb_norm_vs_playcount_corr"] = float(norm_diag["corr_log_playcount"])
                    elif cfg.mode == "joint_cotrain" and "step_diag_out" in locals() and "pre_l2_aspect_norms" in step_diag_out and sampler._item_counts is not None:
                        pc_np = sampler.lookup_play_counts(packed["unique_item_ids"], packed["unique_valid_mask_np"])
                        pn_cpu = step_diag_out["pre_l2_aspect_norms"].detach().float().cpu().unsqueeze(-1)
                        norm_diag = compute_emb_norm_vs_playcount_corr(
                            pn_cpu,
                            torch.from_numpy(pc_np),
                            valid_mask=torch.from_numpy(packed["unique_valid_mask_np"]),
                        )
                        last_metrics["emb_norm_vs_playcount_corr"] = float(norm_diag["corr_log_playcount"])
                last_metrics["step_ms"] = round(step_ms, 2)
                last_metrics["steps_per_sec"] = round(sps, 3)
                hb.maybe_emit(step, last_metrics, force=(step == int(cfg.steps) or step <= start_step + 30))
                if is_xla and (step == start_step + 30 or step == int(cfg.steps)):
                    try:
                        import torch_xla.debug.metrics as _xmet  # type: ignore[import-not-found]

                        rep = _xmet.metrics_report()
                        xla_lines = [
                            ln
                            for ln in rep.splitlines()
                            if any(k in ln for k in ("CompileTime", "ExecuteTime", "CachedCompile", "aten::", "TransferToDevice"))
                        ]
                        print(f"[train_731_v6e1] xla_metrics step={step}:\n" + "\n".join(xla_lines[:40]), flush=True)
                    except Exception as exc:
                        print(f"[train_731_v6e1] xla_metrics unavailable: {exc}", flush=True)
                with hist_path.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps({"step": step, **last_metrics}) + "\n")

            do_eval = (step % eff_eval_every == 0) or (step == int(cfg.steps))
            do_save = (not save_every_disabled) and ((step % save_every == 0) or (step == int(cfg.steps)))
            do_wall_drive_backup = (
                uploader is not None
                and uploader.enabled
                and float(cfg.drive_backup_interval_sec) > 0.0
                and (time.monotonic() - last_drive_backup_t) >= float(cfg.drive_backup_interval_sec)
            )
            if do_eval or do_save or do_wall_drive_backup:
                val_m = _eval_val_loss() if do_eval else {}
                if val_m:
                    last_metrics.update(val_m)
                    print(
                        f"[train_731_v6e1] val step={step} val_loss_total={val_m['val_loss_total']:.4f} "
                        f"val_loss_infonce={val_m['val_loss_infonce']:.4f} "
                        f"val_loss_infonce_null={val_m.get('val_loss_infonce_null', float('nan')):.4f} "
                        f"val_ndcg@20={val_m.get('val_ndcg@20', 0.0):.5f}"
                        " (P0-5: val_loss is quality-inverted; selection uses online ndcg / val_ndcg@20 only)",
                        flush=True,
                    )
                online_m: dict[str, float] = {}
                if do_eval and online_eval is not None and hstu is not None:
                    live_cos_v = (
                        float(res["live_aspect_cos_max"].detach().cpu().item())
                        if cfg.mode == "joint_cotrain" and "live_aspect_cos_max" in res
                        else None
                    )
                    live_pr_v = (
                        float(res["live_aspect_pr_min"].detach().cpu().item())
                        if cfg.mode == "joint_cotrain" and "live_aspect_pr_min" in res
                        else None
                    )
                    online_m = online_eval.evaluate(
                        hstu,
                        device,
                        pure_audio_only=cfg.pure_audio_only,
                        encoder=(encoder if cfg.mode == "joint_cotrain" else None),
                        live_aspect_cos_max=live_cos_v,
                        live_aspect_pr_min=live_pr_v,
                        min_ndcg_gate=float(cfg.online_ug1k_min_ndcg),
                    )
                    last_metrics.update(online_m)
                    hb.update(step, last_metrics)
                    guard_str = "PASS" if online_m["collapse_guard_pass"] >= 0.5 else "COLLAPSE_GUARD_FAIL"
                    live_str = (
                        f" live_pr={online_m['ug1k_live_aspect_pr_min']:.2f}"
                        if "ug1k_live_aspect_pr_min" in online_m
                        else ""
                    )
                    print(
                        f"[train_731_v6e1] online_ug1k step={step} cold_ndcg@20={online_m['ug1k_cold_ndcg@20']:.5f} "
                        f"auc={online_m['ug1k_roc_auc']:.5f} cov@20={online_m['ug1k_cov@20_pct']:.2f}% "
                        f"xcorr={online_m['ug1k_xuser_score_corr']:.4f} g_eff={online_m['ug1k_g_u_eff']:.2f} "
                        f"asp_cos={online_m['ug1k_aspect_cos_max']:.4f}{live_str} [{guard_str}]",
                        flush=True,
                    )
                if val_m or online_m:
                    val_history.append({"step": step, **val_m, **online_m})

                # Killer #5: Online collapse gate HALTS training cleanly on collapse (and does NOT overwrite latest/best!)
                if online_m and online_m["collapse_guard_pass"] < 0.5 and eff_halt_on_collapse:
                    run_status = "halted_collapse_guard"
                    halted_reason = (
                        f"online_collapse_guard_fail at step {step}: "
                        f"bank_stale={online_m.get('ug1k_bank_stale', 0.0)} "
                        f"xcorr={online_m.get('ug1k_xuser_score_corr', 1.0)} "
                        f"g_eff={online_m.get('ug1k_g_u_eff', 0.0)} "
                        f"asp_cos={online_m.get('ug1k_aspect_cos_max', 1.0)} "
                        f"ndcg={online_m.get('ug1k_cold_ndcg@20', 0.0)}"
                    )
                    print(f"[train_731_v6e1] HALTING TRAINING CLEANLY: {halted_reason}", flush=True)
                    break

                # Killer #7: Compute is_best and update best_online_score / best_val_ndcg BEFORE building
                # ckpt_731_latest.pt payload so resume NEVER overwrites a better ckpt_731_best.pt!
                if online_m:
                    is_best = (online_m["collapse_guard_pass"] >= 0.5) and (online_m["ug1k_cold_ndcg@20"] > best_online_score)
                    if is_best:
                        best_online_score = float(online_m["ug1k_cold_ndcg@20"])
                else:
                    # #1026 P0-5: val_loss_total / val_loss_infonce are quality-inverted (pearson
                    # +0.82/+0.70 with cold_ndcg@20 over #835's 20 checkpoints) and pool-dependent,
                    # so they NEVER pick checkpoints. Fall back to val_ndcg@20 on the same pool;
                    # with no ranking metric at all, keep only the final step.
                    val_ndcg = float(val_m.get("val_ndcg@20", 0.0)) if val_m else 0.0
                    is_best = (bool(val_m) and val_ndcg > best_val_ndcg) or (not val_m and step == int(cfg.steps))
                    if is_best and val_m:
                        best_val_ndcg = val_ndcg
                    if val_m:
                        best_val_loss = min(best_val_loss, float(val_m["val_loss_total"]))  # logging only, never selection

                if (not save_every_disabled) and (do_save or do_wall_drive_backup or is_best):
                    rng_state_payload: dict[str, Any] = {
                        "python": random.getstate(),
                        "sampler_bitgen": copy.deepcopy(sampler.rng.bit_generator.state),
                        "torch": _capture_rng_state(device),
                    }
                    if audio_catalog_sampler is not None:
                        rng_state_payload["audio_catalog_bitgen"] = copy.deepcopy(audio_catalog_sampler.rng.bit_generator.state)
                    payload: dict[str, Any] = {
                        "step": step,
                        "mode": cfg.mode,
                        "arch_version": enc_cfg.arch_version,
                        "encoder_cfg": enc_cfg.to_dict(),
                        "hstu_cfg": hstu_cfg.to_dict(),
                        "train_cfg": asdict(cfg),
                        "optimizer_state": _export_optimizer_state_portable(opt),
                        "scheduler_state": sched.state_dict(),
                        "rng_state": rng_state_payload,
                        "data_hashes": dict(data_hashes),
                        "metrics": last_metrics,
                        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
                        "best_val_ndcg": None if best_val_ndcg < 0.0 else best_val_ndcg,
                        "best_online_score": None if best_online_score < 0.0 else best_online_score,
                        "tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
                    }
                    if hstu is not None:
                        payload["hstu_state"] = hstu.state_dict()
                    if encoder is not None:
                        payload["encoder_state"] = encoder.state_dict()
                    payload["anchor_622b_active"] = bool(ref_622b_encoder is not None)
                    if ref_622b_encoder is not None:
                        payload["ref_622b_encoder_state"] = ref_622b_encoder.state_dict()
                    if ema_encoder is not None:
                        payload["ema_encoder_state"] = ema_encoder.state_dict()
                    if moco is not None:
                        payload["moco_queue_state"] = moco.state_dict()
                    if emb_store is not None and getattr(emb_store, "aspect_zca_state", None) is not None:
                        payload["aspect_zca_state"] = emb_store.aspect_zca_state
                    elif encoder is not None and encoder.has_aspect_zca():
                        payload["aspect_zca_state"] = encoder.get_aspect_zca_state()
                    if online_eval is not None:
                        # Wave-7 p0-3 + B4: pin both v3_init provenance and actual bundle content SHA256.
                        payload["online_ug1k_provenance"] = {
                            "npz_path": str(online_ug1k_npz),
                            "sha256": online_eval.npz_provenance_sha256,
                            "bundle_content_sha256": online_eval.bundle_content_sha256,
                            "bundle_format": online_eval.bundle_format,
                            "provenance_keys": dict(online_eval.npz_provenance_keys),
                            "zca_mode": online_eval.aspect_zca_mode,
                        }
                    if do_save or do_wall_drive_backup:
                        _save_atomic_checkpoint(ckpt_path, payload)
                    if is_best:
                        _save_atomic_checkpoint(best_ckpt_path, payload)
                    # Killer #8 + B6: isolate Drive upload exceptions + honor wall-clock backup cadence & 750 GB/24h quota
                    if uploader is not None and uploader.enabled:
                        if do_save or do_wall_drive_backup:
                            try:
                                up_res = uploader.upload_file(ckpt_path)
                                last_drive_backup_t = time.monotonic()
                                if not up_res.get("uploaded") and up_res.get("reason") == "drive_daily_quota_cap_reached":
                                    print(
                                        f"[train_731_v6e1] WARNING step={step} Drive 24h quota cap reached; "
                                        f"skipping latest upload (used={up_res.get('uploaded_24h_bytes')}B)",
                                        flush=True,
                                    )
                            except Exception as exc:
                                msg = f"step={step} latest upload failed (isolated): {exc}"
                                drive_upload_errors.append(msg)
                                print(f"[train_731_v6e1] WARNING {msg}", flush=True)
                        if is_best:
                            try:
                                up_b = uploader.upload_file(best_ckpt_path)
                                if not up_b.get("uploaded") and up_b.get("reason") == "drive_daily_quota_cap_reached":
                                    print(
                                        f"[train_731_v6e1] WARNING step={step} Drive 24h quota cap reached; "
                                        f"skipping best upload (used={up_b.get('uploaded_24h_bytes')}B)",
                                        flush=True,
                                    )
                            except Exception as exc:
                                msg = f"step={step} best upload failed (isolated): {exc}"
                                drive_upload_errors.append(msg)
                                print(f"[train_731_v6e1] WARNING {msg}", flush=True)
    finally:
        hb.stop()
        if prefetcher is not None:
            prefetcher.close()
        if raw_store is not None and hasattr(raw_store, "close"):
            raw_store.close()

    fuse_info: dict[str, Any] | None = None
    if encoder is not None and hstu is not None:
        enc_export = copy.deepcopy(encoder).eval()
        hstu_export = copy.deepcopy(hstu).eval()
        fuse_info = fuse_item_projection_into_encoder(enc_export, hstu_export)

    return {
        "status": run_status,
        "halted_reason": halted_reason,
        "mode": cfg.mode,
        "device": str(device),
        "audio_source": audio_source,
        "start_step": int(start_step),
        "steps": int(cfg.steps),
        "steps_completed": int(steps_completed),
        "resumed_from": resumed_from,
        "train_users": int(sampler.train_users.size),
        "n_train_items": int(sampler._train_items.size),
        "tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        "warmstart_info": ws_info,
        "handoff_fuse_info": handoff_fuse_info,
        "anchor_622b_active": bool(ref_622b_encoder is not None),
        "unfreeze_info": unfreeze_info,
        "metrics": last_metrics,
        "val_history": val_history,
        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
        "best_online_score": None if best_online_score < 0.0 else best_online_score,
        "drive_upload_errors": drive_upload_errors,
        "checkpoint": str(ckpt_path) if ckpt_path.is_file() else None,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "fuse_export": fuse_info,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="#731 V6E1 XLA-native EncoderV3 + AudioHSTU-ColBERT Trainer")
    p.add_argument("--mode", choices=("joint_cotrain", "stage1_encoder", "hstu_only"), default="joint_cotrain")
    p.add_argument("--preset", choices=("base", "tiny"), default="base")
    p.add_argument("--warmstart-622b", type=str, default="", help="Path to #622b encoder_cotrain_best.pt")
    p.add_argument("--resume", type=str, default="", help="Resume full training state from ckpt_731_latest.pt")
    p.add_argument("--init-hstu-ckpt", type=str, default="", help="Phase-1 AudioHSTU checkpoint for Phase-2 handoff (folds W_item_a!)")
    p.add_argument("--init-encoder-ckpt", type=str, default="", help="Optional EncoderV3 checkpoint to initialize joint co-train")
    p.add_argument("--mega-shard-dir", type=str, default="", help="Path to outputs/wave0_multi_source_mega/shards")
    p.add_argument("--audio-shard-dir", type=str, default="", help="Optional read-only dir of multi-window audio .npy shards")
    p.add_argument("--vocal-teacher-dir", type=str, default="", help="Optional read-only dir containing slot-aligned AuT vocal_teacher_{emb,mask,weight}.npy (defaults to --audio-shard-dir)")
    p.add_argument("--local-tar-root", type=str, default="", help="Optional local/Drive root dir for on_the_fly tar window stores")
    p.add_argument("--preextracted-emb-path", type=str, default="", help="Optional pre-extracted embeddings dir/.npz/.pt for hstu_only")
    p.add_argument(
        "--preextracted-expected-sha256",
        type=str,
        default="",
        help="Optional fail-closed v3_init_sha256 check on --preextracted-emb-path store_meta.json",
    )
    p.add_argument("--out-dir", type=str, default="data/train_731_v6e1")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--l-fast", type=int, default=256)
    p.add_argument("--l-slow", type=int, default=256)
    p.add_argument("--u-static", type=int, default=1024)
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--packed-windows-per-mb", type=int, default=0, help="Static active-window cap per micro-batch (0=disabled, >=micro_bs)")
    p.add_argument("--k-causal", type=int, default=24)
    p.add_argument("--queue-size", type=int, default=512)
    p.add_argument("--unfreeze-top-blocks", type=int, default=4)
    p.add_argument("--preview-crop-prob", type=float, default=0.50)
    p.add_argument("--enable-self-distill", action="store_true", help="Opt-in DINO-A EMA self-distillation (OFF by default)")
    p.add_argument("--anchor-622b-weight", type=float, default=0.05)
    p.add_argument("--anchor-v3-aspect-weight", type=float, default=None, help="V3-aspect cosine anchor to v3_init (default 0.25 in joint_cotrain, 0.0 otherwise)")
    p.add_argument("--pool-cf-temperature", type=float, default=3.0)
    p.add_argument("--whiten-eps-ratio", type=float, default=0.02)
    p.add_argument("--pure-audio-only", action="store_true")
    p.add_argument("--corrected-logq", action="store_true", help="Opt-in arXiv:2507.09331 corrected log-Q (default OFF)")
    p.add_argument("--pop-prior-alpha", type=float, default=0.0, help="Causal popularity prior weight (1.0 => exact PMI(u,i) optimum)")
    p.add_argument("--logq-proposal", choices=("mixture", "unigram"), default="mixture")
    p.add_argument("--n-uniform-negs", type=int, default=256)
    p.add_argument("--lr-encoder", type=float, default=3e-5)
    p.add_argument("--lr-new-heads", type=float, default=5e-5)
    p.add_argument("--lr-hstu", type=float, default=None, help="HSTU learning rate (default 5e-5 in joint_cotrain, 3e-4 in hstu_only)")
    p.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--uniformity-cov-weight", type=float, default=None, help="Aspect uniformity cov weight (default 2.0 in joint_cotrain, 0.05 otherwise)")
    p.add_argument("--uniformity-var-weight", type=float, default=None, help="Aspect uniformity var weight (default 0.30 in joint_cotrain, 0.05 otherwise)")
    p.add_argument("--mean-norm-weight", type=float, default=5.0, help="Post-agg_net aspect mean-centering penalty weight (>= 5.0 anti-drift)")
    # #1026 P0-3/P0-4: item-blind query-spreading auxiliaries default to 0.0 (measured pure drift on
    # #835: the item cloud is provably un-collapsed, asp_cos 0.0527 / live_pr 100+, so these
    # regularizers only random-walk the query side away from its good init, -94 bps over 5k steps).
    p.add_argument("--proto-balance-weight", type=float, default=0.0)
    p.add_argument("--xuser-unif-weight", type=float, default=0.0)
    p.add_argument("--q-vicreg-weight", type=float, default=0.0)
    p.add_argument("--hard-neg-weight", type=float, default=0.25)
    p.add_argument("--gate-entropy-weight", type=float, default=0.0)
    p.add_argument("--w-item-norm-reg-weight", type=float, default=0.10)
    p.add_argument("--w-item-id-reg-weight", type=float, default=0.0)
    p.add_argument("--freeze-w-item", action="store_true", default=None, help="Freeze W_item_a = I (default True in joint_cotrain)")
    p.add_argument("--no-freeze-w-item", dest="freeze_w_item", action="store_false", help="Explicitly unfreeze W_item_a")
    p.add_argument("--init-logit-scale", type=float, default=12.0)
    p.add_argument("--scoring-mode", choices=("aspect_maxsim", "coupled_maxsim", "hybrid_coupled"), default="hybrid_coupled")
    p.add_argument("--hybrid-centroid-weight-init", type=float, default=0.85)
    # #1026 P0-4: gate floor 0.0 (was 0.55, forcing g_u near-uniform; measured Spearman 0.9982 vs uniform)
    p.add_argument("--aspect-gate-floor", type=float, default=0.0)
    p.add_argument("--aspect-gate-temp", type=float, default=1.5)
    p.add_argument("--no-history-anchor", action="store_true")
    p.add_argument("--no-in-context-ridge", action="store_true")
    # #1026 P0 knobs (default None => AudioHSTUConfig default applies)
    p.add_argument("--history-anchor-res-gate-max", type=float, default=None, help="P0-1: un-mute transformer residual cap (config default 1.0, was 0.30)")
    p.add_argument("--history-anchor-res-gate-init", type=float, default=None, help="P0-1: transformer residual gate init (config default 0.5, was 0.10)")
    p.add_argument("--dropout", type=float, default=None, help="AudioHSTU dropout (config default 0.0; no CLI existed before #1026)")
    p.add_argument("--weight-decay", type=float, default=None, help="Optimizer weight decay (default 0.02; raw_*/gate/logit/bias/norm/alpha/beta/margin/temperature names excluded)")
    p.add_argument("--in-context-ridge-chunk-l", type=int, default=None, help="P0-2: chunked Gram/dedup L-block for l_slow > block (config default 512; 0 disables chunking)")
    p.add_argument("--allow-pop-prior-zero", action="store_true", help="P0-6 recorded exception: permit --pop-prior-alpha 0.0 under --v6e1-locked-profile (train/inference spectrum match)")
    p.add_argument("--no-mask-same-artist-negatives", action="store_true", help="P0-7: stop masking same-artist negatives in the train loss (match the inference negative spectrum)")
    p.add_argument("--maxsim-temp-start", type=float, default=0.15)
    p.add_argument("--maxsim-temp-end", type=float, default=0.08)
    p.add_argument("--online-ug1k-npz", type=str, default="", help="Cached online_ug1k_bundle/ mmap dir (preferred) or small legacy .npz for 128-user zero-leakage gate")
    p.add_argument("--online-ug1k-expected-sha256", type=str, default="", help="Optional expected v3_init SHA256 for fail-closed online bundle provenance check")
    p.add_argument("--online-ug1k-users", type=int, default=128)
    p.add_argument("--online-ug1k-p01-zca", action="store_true", help="Apply unsupervised audio-only P0-1 ZCA to online ug1k aspects")
    p.add_argument("--online-ug1k-min-ndcg", type=float, default=0.0, help="Fail-closed minimum online ug1k NDCG@20 gate (e.g. 0.15956 for Phase-2 promotion)")
    p.add_argument("--batch-hubness-alpha", type=float, default=0.0, help="Differentiable LOO batch QueryBank LogMeanExp hubness suppression weight (e.g. 0.50)")
    p.add_argument("--batch-hubness-beta", type=float, default=1.0, help="Temperature beta for batch QueryBank LogMeanExp hubness")
    p.add_argument("--top4-aspect-prior", type=float, default=0.0, help="Warm logit prior on #774 top-4 aspects [7,6,2,5] (e.g. 0.35)")
    p.add_argument("--apply-p01-zca", action="store_true", help="Fit train-only P0-1 ZCA on pre-extracted Phase-1 aspects and save into ckpt")
    p.add_argument("--aspect-zca-path", type=str, default="", help="Optional saved P0-1 ZCA (.npz/.pt) to embed into EncoderV3")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--heartbeat-sec", type=float, default=45.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=0)
    p.add_argument("--best-ckpt-name", type=str, default="ckpt_731_best.pt")
    p.add_argument("--gdrive-folder-id", type=str, default="")
    p.add_argument("--gdrive-token-file", type=str, default="")
    p.add_argument("--drive-backup-interval-sec", type=float, default=2100.0, help="Wall-clock Drive backup cadence in seconds (default 2100s = 35m; 0 disables wall-clock timer)")
    p.add_argument("--allow-synthetic-smoke", action="store_true", help="Explicitly allow DeterministicHashAudioStore fallback (smoke tests ONLY)")
    p.add_argument("--v6e1-locked-profile", action="store_true", help="Fail-closed preset requiring all mandatory V6E1 locked-plan flags")
    p.add_argument("--audio-catalog-mix-prob", type=float, default=0.0, help="Probability of sampling full audio catalog (~700k tracks) in stage1_encoder")
    p.add_argument("--async-prefetch", action="store_true", help="Overlap host batch sampling/window gather with device compute via background queue")
    p.add_argument("--no-halt-on-collapse", action="store_true", help="Disable clean training halt when online collapse gate fails (forbidden in locked profile)")
    p.add_argument("--synthetic-smoke", action="store_true", help="Run fast static-shape synthetic smoke test")
    p.add_argument("--print-hbm-budget", action="store_true", help="Print V6E1 HBM estimate and exit")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    is_joint = str(args.mode) == "joint_cotrain"
    eff_lr_hstu = float(args.lr_hstu) if args.lr_hstu is not None else (5e-5 if is_joint else 3e-4)
    eff_unif_cov = float(args.uniformity_cov_weight) if args.uniformity_cov_weight is not None else (2.0 if is_joint else 0.05)
    eff_unif_var = float(args.uniformity_var_weight) if args.uniformity_var_weight is not None else (0.30 if is_joint else 0.05)
    eff_anc_v3 = float(args.anchor_v3_aspect_weight) if args.anchor_v3_aspect_weight is not None else (0.25 if is_joint else 0.0)
    eff_freeze_w = bool(args.freeze_w_item) if args.freeze_w_item is not None else is_joint
    cfg = Train731Config(
        mode=args.mode,
        preset=args.preset,
        warmstart_622b=args.warmstart_622b,
        unfreeze_top_blocks=args.unfreeze_top_blocks,
        batch_size=args.batch_size,
        l_fast=args.l_fast,
        l_slow=args.l_slow,
        k_causal=args.k_causal,
        u_static=args.u_static,
        micro_bs=args.micro_bs,
        packed_windows_per_mb=args.packed_windows_per_mb,
        queue_size=args.queue_size,
        steps=args.steps,
        preview_crop_prob=args.preview_crop_prob,
        enable_self_distill=bool(args.enable_self_distill),
        anchor_622b_weight=args.anchor_622b_weight,
        anchor_v3_aspect_weight=eff_anc_v3,
        pool_cf_temperature=args.pool_cf_temperature,
        whiten_eps_ratio=args.whiten_eps_ratio,
        pure_audio_only=bool(args.pure_audio_only),
        corrected_logq=bool(args.corrected_logq),
        pop_prior_alpha=float(args.pop_prior_alpha),
        logq_proposal=str(args.logq_proposal),
        n_uniform_negs=int(args.n_uniform_negs),
        lr_encoder=float(args.lr_encoder),
        lr_new_heads=float(args.lr_new_heads),
        lr_hstu=eff_lr_hstu,
        lr_schedule=str(args.lr_schedule),
        weight_decay=(float(args.weight_decay) if args.weight_decay is not None else 0.02),
        uniformity_cov_weight=eff_unif_cov,
        uniformity_var_weight=eff_unif_var,
        mean_norm_weight=float(args.mean_norm_weight),
        proto_balance_weight=float(args.proto_balance_weight),
        xuser_unif_weight=float(args.xuser_unif_weight),
        q_vicreg_weight=float(args.q_vicreg_weight),
        hard_neg_weight=float(args.hard_neg_weight),
        gate_entropy_weight=float(args.gate_entropy_weight),
        w_item_norm_reg_weight=float(args.w_item_norm_reg_weight),
        w_item_id_reg_weight=float(args.w_item_id_reg_weight),
        freeze_w_item=eff_freeze_w,
        init_logit_scale=float(args.init_logit_scale),
        scoring_mode=str(args.scoring_mode),
        hybrid_centroid_weight_init=float(args.hybrid_centroid_weight_init),
        aspect_gate_floor=float(args.aspect_gate_floor),
        aspect_gate_temp=float(args.aspect_gate_temp),
        top4_aspect_prior_logit=float(args.top4_aspect_prior),
        batch_hubness_alpha=float(args.batch_hubness_alpha),
        batch_hubness_beta=float(args.batch_hubness_beta),
        online_ug1k_min_ndcg=float(args.online_ug1k_min_ndcg),
        history_anchor_enabled=(not bool(args.no_history_anchor)),
        in_context_ridge_enabled=(not bool(args.no_in_context_ridge)),
        history_anchor_res_gate_max=(float(args.history_anchor_res_gate_max) if args.history_anchor_res_gate_max is not None else None),
        history_anchor_res_gate_init=(float(args.history_anchor_res_gate_init) if args.history_anchor_res_gate_init is not None else None),
        dropout=(float(args.dropout) if args.dropout is not None else None),
        in_context_ridge_chunk_l=(int(args.in_context_ridge_chunk_l) if args.in_context_ridge_chunk_l is not None else None),
        allow_pop_prior_zero=bool(args.allow_pop_prior_zero),
        mask_same_artist_negatives=(not bool(args.no_mask_same_artist_negatives)),
        maxsim_temp_start=float(args.maxsim_temp_start),
        maxsim_temp_end=float(args.maxsim_temp_end),
        audio_catalog_mix_prob=float(args.audio_catalog_mix_prob),
        async_prefetch=bool(args.async_prefetch),
        halt_on_collapse=(not bool(args.no_halt_on_collapse)),
        v6e1_locked_profile=bool(args.v6e1_locked_profile),
        drive_backup_interval_sec=float(args.drive_backup_interval_sec),
        heartbeat_sec=args.heartbeat_sec,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
    )

    enc_cfg = (
        EncoderV3Config.from_622b_warmstart()
        if cfg.preset == "base"
        else EncoderV3Config.tiny()
    )
    hstu_cfg = AudioHSTUConfig.base() if cfg.preset == "base" else AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    anchor_budget_active = (cfg.mode in ("stage1_encoder", "joint_cotrain")) and (
        float(cfg.anchor_622b_weight) > 0.0 or float(cfg.anchor_v3_aspect_weight) > 0.0
    ) and (bool(cfg.warmstart_622b) or bool(args.init_encoder_ckpt) or bool(args.print_hbm_budget))
    budget = estimate_v6e1_hbm_gib(
        enc_cfg,
        hstu_cfg,
        mode=cfg.mode,
        batch_size=cfg.batch_size,
        u_static=cfg.u_static,
        micro_bs=cfg.micro_bs,
        packed_windows_per_mb=cfg.packed_windows_per_mb,
        queue_size=cfg.queue_size,
        unfreeze_top_blocks=cfg.unfreeze_top_blocks,
        enable_self_distill=cfg.enable_self_distill,
        anchor_622b_active=anchor_budget_active,
    )
    if args.print_hbm_budget:
        print(json.dumps(budget, indent=2), flush=True)
        return 0

    uploader = NativeDriveV3Uploader(
        folder_id=args.gdrive_folder_id or None,
        token_file=args.gdrive_token_file or None,
    )
    out_dir = Path(args.out_dir)

    if args.synthetic_smoke:
        summary = run_synthetic_smoke(cfg, out_dir=out_dir, uploader=uploader)
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    if not args.mega_shard_dir:
        raise SystemExit("--mega-shard-dir is required unless --synthetic-smoke or --print-hbm-budget is set")

    summary = run_mega_training(
        cfg,
        mega_shard_dir=args.mega_shard_dir,
        out_dir=out_dir,
        audio_shard_dir=args.audio_shard_dir or None,
        vocal_teacher_dir=args.vocal_teacher_dir or None,
        preextracted_emb_path=args.preextracted_emb_path or None,
        preextracted_expected_sha256=args.preextracted_expected_sha256 or None,
        resume_path=args.resume or None,
        init_hstu_ckpt=args.init_hstu_ckpt or None,
        init_encoder_ckpt=args.init_encoder_ckpt or None,
        uploader=uploader,
        val_batches=args.val_batches,
        best_ckpt_name=args.best_ckpt_name,
        online_ug1k_npz=args.online_ug1k_npz or None,
        online_ug1k_users=int(args.online_ug1k_users),
        online_ug1k_p01_zca=bool(args.online_ug1k_p01_zca),
        online_ug1k_expected_sha256=args.online_ug1k_expected_sha256 or None,
        apply_p01_zca_train=bool(args.apply_p01_zca),
        aspect_zca_path=args.aspect_zca_path or None,
        eval_every=int(args.eval_every),
        allow_synthetic_smoke=bool(args.allow_synthetic_smoke),
        halt_on_collapse=(not bool(args.no_halt_on_collapse)),
        local_tar_root=args.local_tar_root or None,
    )
    summary["hbm_budget"] = budget
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
