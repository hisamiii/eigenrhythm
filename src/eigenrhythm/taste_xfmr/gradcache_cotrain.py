"""Mathematically Exact 3-Pass `GradCache` End-to-End `TasteXfmr -> AudioEncoder` Co-Training (`#622`).

Allows sequential user-taste + skip-veto gradients from `UserTasteTransformer` to flow
directly into unfrozen top blocks and readout heads of `EncoderV2Base` (`v2.3-w4-wide`)
within `32 GiB` `V6E1` TPU HBM (or ROCm / CPU) without holding all `U` audio-encoder
activation graphs in memory simultaneously.

Exact 3-Pass Algorithm:
  - **Static-shape unique-track packing** (`pack_unique_track_batch`):
    Packs the `U` unique catalog track IDs referenced by a `TasteXfmr` batch into a fixed
    `U_static` buffer (multiple of `micro_bs`, padded with dummy track `0` + boolean
    `valid_unique_mask`) and remaps `hist_item_idx` / `cand_item_idx` into `[0, U_static)`.
    Handles rare `U > U_static` overflow cleanly via deterministic priority selection +
    frozen-catalog blending (explicitly logged) or fail-closed error.
  - **Pass 1 (`no_grad` micro-batched `AudioEncoder` forward)**:
    Runs `feats_u8` / `feats_fp16` of the `U_static` tracks through `EncoderMicroBatchForward`
    (exact head geometry parity with `scripts/extract_v2_catalog_embeddings.py`) in fixed
    `micro_bs` chunks under `torch.no_grad()`, assembling detached leaf `TrackAudioFeatures`
    tables `Z_leaf` (`requires_grad=True`). Zero `.item()` syncs inside micro-batch loops.
  - **Pass 2 (`TasteXfmr` forward + backward on `Z_leaf`)**:
    Gathers history/candidate features from `Z_leaf`, runs `UserTasteTransformer` +
    `TasteXfmrLoss`, calls `loss_taste.backward()`, and extracts masked upstream gradients
    `G_z = {k: z.grad.detach() * valid_unique_mask}` (exact `0.0` on padded slots).
  - **Pass 3 (micro-batched `AudioEncoder` forward + exact VJP surrogate + Stage-1 anchor)**:
    For each fixed micro-batch slice `s` of `U_static`: runs `EncoderMicroBatchForward` WITH
    grad (restoring per-micro-batch RNG state if `encoder` is in `.train()` mode with dropout),
    computes exact vector-Jacobian product surrogate
    `sum((z_mb[k] * G_z[k][s]).sum()) + anchor_weight * stage1_anchor_loss(z_mb, z_ref_mb)`,
    and calls `surrogate.backward()`, accumulating exact gradients across all micro-batches.
    Zero `.item()` syncs inside inner micro-batch loops; fail-closed NaN/Inf guard runs
    strictly BEFORE `opt.step()`.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.device import (
    amp_device_type,
    is_tpu_device,
    is_xla_device,
    tpu_sync,
    xla_sync,
)
from eigenrhythm.encoder_v2.distill import (
    CFOnlyModelEMA,
    UnwrappedModelEMA,
    apply_cautious_weight_decay_from_update,
    compute_cross_head_vicreg_loss,
    compute_koleo_loss,
    convert_param_groups_to_cautious_wd,
    load_v2_checkpoint,
    save_v2_checkpoint,
    snapshot_cautious_wd_params,
)
from eigenrhythm.encoder_v2.model import (
    EncoderV2Base,
    estimate_encoder_v2_base_step_flops,
)
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    configure_end_to_end_finetuning,
    pool_track_section_vectors,
)
from eigenrhythm.taste_xfmr.train import (
    CatalogAudioStore,
    TasteLossConfig,
    TasteModelEMA,
    TasteXfmrLoss,
    _amp_autocast_ctx,
    _device_sync,
    build_cosine_warmup_scheduler,
    build_taste_optimizer_param_groups,
    estimate_taste_xfmr_step_flops,
    load_taste_checkpoint,
    maybe_compile_taste_module,
    save_taste_checkpoint,
    validate_catalog_index_bounds,
)

log = logging.getLogger("gradcache_cotrain")

LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER: tuple[str, ...] = ("mulan_emb", "clap2_emb", "mert_emb")
GLOBAL_ACOUSTIC_HEAD_ORDER: tuple[str, ...] = (
    "mulan_emb",
    "clap2_emb",
    "mert_emb",
    "clap2_l_emb",
)
# #727 + Audit1 P0-1: Scope anti-cone mean-norm penalty strictly to isotropic heads
# (`mulan_emb`, `clap2_l_emb`, `cf_emb`). `clap2_emb` and `mert_emb` inherit Stage-1
# teacher cones (`||mu||^2 ~ 0.96-0.98`) so penalizing them fights `anchor_weight=1.50`.
ANTI_CONE_HEAD_NAMES: tuple[str, ...] = ("mulan_emb", "clap2_l_emb", "cf_emb")
_GLOBAL_HEAD_DIM_ATTR: dict[str, str] = {
    "mulan_emb": "mulan_dim",
    "clap2_emb": "clap2_dim",
    "mert_emb": "mert_dim",
    "clap2_l_emb": "clap2_l_dim",
}
TRACK_AUDIO_FIELDS: tuple[str, ...] = (
    "stream_compact",
    "trajectory",
    "dynamics_16",
    "stem_active",
    "global_acoustic",
    "acoustic_mrl_emb",
    "clap2_l_emb",
    "cf_emb",
)
_NO_DECAY_TOKENS: tuple[str, ...] = (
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
)
_TEACHER_ONLY_PREFIXES: tuple[str, ...] = (
    "teacher_proj.",
    "mert_ep_alf_proj.",
    "mert_teacher_groups_proj.",
    "clap2_mid_proj.",
    "cf_branch.svd_head.",
)


class GradCacheNaNError(RuntimeError):
    """Fail-closed exception raised when non-finite loss, features, or gradients are detected before opt.step()."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


GRADCACHE_COTRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "622b": {
        "hist_len": 128,
        "batch_size": 16,
        "n_candidates": 64,
        "u_static": 1920,
        "micro_bs": 64,
        "steps": 1600,
        "warmup_steps": 80,
        "encoder_lr": 2.0e-5,
        "tastexfmr_lr": 5e-5,
        "anchor_weight": 0.50,
        "anchor_include_cf": False,
        "clap2_l_chunk_consistency_weight": 0.50,
        "clap2_l_pair_k": 128,
        "cross_head_vicreg_cov_weight": 0.005,
        "cross_head_vicreg_var_weight": 0.05,
        "cf_koleo_weight": 0.10,
        "cf_var_weight": 0.05,
        "log_every": 20,
        "ckpt_every": 200,
        "no_hf_push": True,
    },
    "622b_h256": {
        "hist_len": 256,
        "batch_size": 16,
        "n_candidates": 64,
        "u_static": 2048,
        "micro_bs": 64,
        "steps": 1600,
        "warmup_steps": 80,
        "encoder_lr": 2.0e-5,
        "tastexfmr_lr": 5e-5,
        "anchor_weight": 0.50,
        "anchor_include_cf": False,
        "clap2_l_chunk_consistency_weight": 0.50,
        "cross_head_vicreg_cov_weight": 0.005,
        "cross_head_vicreg_var_weight": 0.05,
        "cf_koleo_weight": 0.10,
        "cf_var_weight": 0.05,
        "log_every": 20,
        "ckpt_every": 200,
        "no_hf_push": True,
    },
    "622c": {
        "hist_len": 128,
        "batch_size": 16,
        "n_candidates": 64,
        "u_static": 1920,
        "micro_bs": 64,
        "steps": 1600,
        "warmup_steps": 80,
        "encoder_lr": 2.0e-5,
        "tastexfmr_lr": 5e-5,
        "anchor_weight": 0.50,
        "anchor_include_cf": False,
        "clap2_l_chunk_consistency_weight": 0.50,
        "clap2_l_pair_k": 128,
        "cross_head_vicreg_cov_weight": 0.005,
        "cross_head_vicreg_var_weight": 0.05,
        "cf_koleo_weight": 0.10,
        "cf_var_weight": 0.05,
        "head_mean_norm_weight": 0.50,
        "k_causal": 24,
        "shared_cand_pool": True,
        "moco_neg_k": 4096,
        "cautious_wd": True,
        "wave0_aspect6": True,
        "n_aspects": 6,
        "n_pos_prototypes": 24,
        "use_v2_session_recency_emb": True,
        "use_shards_v2": True,
        "log_every": 20,
        "ckpt_every": 200,
        "no_hf_push": True,
    },
    "622d": {
        "hist_len": 128,
        "batch_size": 16,
        "n_candidates": 64,
        "u_static": 1920,
        "micro_bs": 64,
        "steps": 800,
        "warmup_steps": 80,
        "freeze_encoder_steps": 50,
        "encoder_lr": 2.0e-5,
        "tastexfmr_lr": 5e-5,
        "anchor_weight": 1.50,
        "anchor_include_cf": False,
        "clap2_l_chunk_consistency_weight": 0.50,
        "clap2_l_pair_k": 128,
        "cross_head_vicreg_cov_weight": 0.005,
        "cross_head_vicreg_var_weight": 0.05,
        "cf_koleo_weight": 0.10,
        "cf_var_weight": 0.05,
        "head_mean_norm_weight": 0.50,
        "k_causal": 24,
        "shared_cand_pool": True,
        "moco_neg_k": 4096,
        "cautious_wd": True,
        "wave0_aspect6": True,
        "n_aspects": 6,
        "n_pos_prototypes": 24,
        "use_v2_session_recency_emb": True,
        "use_shards_v2": True,
        "log_every": 20,
        "ckpt_every": 200,
        "no_hf_push": True,
    },
}


@dataclass
class GradCacheCoTrainConfig:
    """Configuration for exact 3-pass `GradCache` `TasteXfmr -> AudioEncoder` co-training."""

    u_static: int = 512
    micro_bs: int = 32
    encoder_unfreeze_blocks: int = 2
    unfreeze_readout_heads: bool = True
    unfreeze_cf_branch: bool = True
    encoder_lr: float = 1e-5
    encoder_lr_decay: float = 0.85
    encoder_weight_decay: float = 0.05
    encoder_grad_clip: float = 1.0
    tastexfmr_lr: float = 1e-4
    tastexfmr_weight_decay: float = 0.05
    tastexfmr_grad_clip: float = 1.0
    freeze_tastexfmr: bool = False
    freeze_encoder_steps: int = 0
    anchor_weight: float = 0.05
    anchor_include_cf: bool = False
    # Optional Step 2 V6E1 representation regularizers (all default 0.0 for exact backward compat)
    clap2_l_chunk_consistency_weight: float = 0.0
    clap2_l_chunk_spread_target: float = 0.15
    clap2_l_pair_k: int = 0  # 0 => all u_static when live 2nd-chunk pair forward is used; >0 => static K_pair subset
    cross_head_vicreg_cov_weight: float = 0.0
    cross_head_vicreg_var_weight: float = 0.0
    cross_head_vicreg_var_gamma: float = 1.0
    cf_koleo_weight: float = 0.0
    cf_koleo_eps: float = 1e-4
    cf_var_weight: float = 0.0
    cf_var_gamma: float = 1.0
    head_mean_norm_weight: float = 0.0
    encoder_ema_decay: float = 0.999
    tastexfmr_ema_decay: float = 0.999
    use_bf16: bool = True
    use_compile: bool = False
    compile_mode: str = "default"
    compile_backend: str | None = None
    attn_impl: str = "auto"  # "auto" (CUDA->sdpa, else keep ckpt) | "sdpa" | "diff_fused_math"
    cache_frozen_prefix: str = "auto"  # "auto" | "on" | "off"
    guard_deferred_prealloc: bool = True
    # Opt-in true-FLOPs & MFU optimizations (all default off / backward-compatible)
    shared_cand_pool: bool = False
    k_causal: int = 1
    causal_loss_weight: float = 1.0
    moco_neg_k: int = 0
    subcrop_t: int = 0
    subcrop_frac: float = 0.0
    dynamic_u_bucket: bool = False
    cautious_wd: bool = False
    strip_untrained_trajectory: bool = True
    encoder_eval_mode: bool = True
    overflow_policy: str = "fallback_frozen"  # "fallback_frozen" | "error"
    nan_guard_before_step: bool = True
    warmup_steps: int = 100
    total_steps: int = 2000
    min_lr_ratio: float = 0.05

    def __post_init__(self) -> None:
        if int(self.u_static) <= 0:
            raise ValueError(f"u_static must be > 0, got {self.u_static}")
        if int(self.micro_bs) <= 0:
            raise ValueError(f"micro_bs must be > 0, got {self.micro_bs}")
        if int(self.u_static) % int(self.micro_bs) != 0:
            raise ValueError(
                f"u_static ({self.u_static}) must be an exact multiple of micro_bs ({self.micro_bs}) "
                "for static-shape XLA/TPU compilation with zero tail recompiles"
            )
        if int(self.encoder_unfreeze_blocks) < 0:
            raise ValueError(f"encoder_unfreeze_blocks must be >= 0, got {self.encoder_unfreeze_blocks}")
        if int(self.freeze_encoder_steps) < 0:
            raise ValueError(f"freeze_encoder_steps must be >= 0, got {self.freeze_encoder_steps}")
        if not (0.0 < float(self.encoder_lr_decay) <= 1.0):
            raise ValueError(f"encoder_lr_decay must be in (0, 1], got {self.encoder_lr_decay}")
        if float(self.anchor_weight) < 0.0:
            raise ValueError(f"anchor_weight must be >= 0.0, got {self.anchor_weight}")
        for attr in (
            "clap2_l_chunk_consistency_weight",
            "cross_head_vicreg_cov_weight",
            "cross_head_vicreg_var_weight",
            "cf_koleo_weight",
            "cf_var_weight",
            "head_mean_norm_weight",
        ):
            if float(getattr(self, attr)) < 0.0:
                raise ValueError(f"{attr} must be >= 0.0, got {getattr(self, attr)}")
        if float(self.clap2_l_chunk_spread_target) < 0.0:
            raise ValueError(
                f"clap2_l_chunk_spread_target must be >= 0.0, got {self.clap2_l_chunk_spread_target}"
            )
        if int(self.clap2_l_pair_k) < 0:
            raise ValueError(f"clap2_l_pair_k must be >= 0, got {self.clap2_l_pair_k}")
        if int(self.clap2_l_pair_k) > 0:
            if int(self.clap2_l_pair_k) > int(self.u_static):
                raise ValueError(
                    f"clap2_l_pair_k ({self.clap2_l_pair_k}) must be <= u_static ({self.u_static})"
                )
            if int(self.clap2_l_pair_k) % int(self.micro_bs) != 0:
                raise ValueError(
                    f"clap2_l_pair_k ({self.clap2_l_pair_k}) must be a multiple of micro_bs ({self.micro_bs}) "
                    "for static-shape compilation"
                )
        if float(self.cf_koleo_eps) <= 0.0:
            raise ValueError(f"cf_koleo_eps must be > 0.0, got {self.cf_koleo_eps}")
        if self.overflow_policy not in ("fallback_frozen", "error"):
            raise ValueError(
                f"overflow_policy must be 'fallback_frozen' or 'error', got {self.overflow_policy!r}"
            )
        if self.attn_impl not in ("auto", "sdpa", "diff_fused_math"):
            raise ValueError(
                f"attn_impl must be 'auto', 'sdpa', or 'diff_fused_math', got {self.attn_impl!r}"
            )
        if self.cache_frozen_prefix not in ("auto", "on", "off"):
            raise ValueError(
                f"cache_frozen_prefix must be 'auto', 'on', or 'off', got {self.cache_frozen_prefix!r}"
            )
        if int(self.k_causal) < 1:
            raise ValueError(f"k_causal must be >= 1, got {self.k_causal}")
        if float(self.causal_loss_weight) < 0.0:
            raise ValueError(f"causal_loss_weight must be >= 0.0, got {self.causal_loss_weight}")
        if int(self.moco_neg_k) < 0:
            raise ValueError(f"moco_neg_k must be >= 0, got {self.moco_neg_k}")
        if int(self.subcrop_t) < 0:
            raise ValueError(f"subcrop_t must be >= 0, got {self.subcrop_t}")
        if not (0.0 <= float(self.subcrop_frac) <= 1.0):
            raise ValueError(f"subcrop_frac must be in [0.0, 1.0], got {self.subcrop_frac}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_global_acoustic_head_order(
    taste_cfg: TasteXfmrConfig,
    audio_encoder: EncoderV2Base,
) -> tuple[str, ...]:
    """Resolve ordered global acoustic heads matching `(taste_cfg, audio_encoder)`.

    Supports both:
      - `v2.3.1-polish` `2496-d`: `("mulan_emb", "clap2_emb", "mert_emb", "clap2_l_emb")`
      - legacy `1536-d`: `("mulan_emb", "clap2_emb", "mert_emb")`
    """
    glob_dim = int(taste_cfg.global_acoustic_dim)
    if glob_dim <= 0:
        return ()
    base_dim = (
        int(audio_encoder.cfg.mulan_dim)
        + int(audio_encoder.cfg.clap2_dim)
        + int(audio_encoder.cfg.mert_dim)
    )
    has_clap2_l = (
        bool(getattr(audio_encoder.cfg, "use_clap2_l_head", False))
        and getattr(audio_encoder, "clap2_l_head", None) is not None
    )
    clap2_l_dim = int(getattr(audio_encoder.cfg, "clap2_l_dim", 0)) if has_clap2_l else 0
    full_dim = base_dim + clap2_l_dim
    separate_clap2_l = int(getattr(taste_cfg, "clap2_l_dim", 0)) > 0

    if separate_clap2_l:
        if glob_dim == base_dim:
            return LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER
        raise ValueError(
            f"TasteXfmr uses separate clap2_l_dim={taste_cfg.clap2_l_dim}, so global_acoustic_dim={glob_dim} "
            f"must match base_dim={base_dim} (mulan+clap2+mert)"
        )
    if has_clap2_l and glob_dim == full_dim:
        return GLOBAL_ACOUSTIC_HEAD_ORDER
    if glob_dim == base_dim:
        return LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER
    raise ValueError(
        f"TasteXfmr global_acoustic_dim={glob_dim} != AudioEncoder global head sum "
        f"(legacy={base_dim}" + (f", v231_with_clap2_l={full_dim}" if has_clap2_l else "") + ")"
    )


def get_global_head_dims(
    audio_encoder: EncoderV2Base,
    head_order: Sequence[str],
) -> tuple[int, ...]:
    """Return ordered embedding dims for each head name in `head_order`."""
    dims: list[int] = []
    for name in head_order:
        attr = _GLOBAL_HEAD_DIM_ATTR.get(name)
        if attr is None:
            raise ValueError(f"Unknown global acoustic head {name!r}")
        dims.append(int(getattr(audio_encoder.cfg, attr)))
    return tuple(dims)


def split_global_acoustic_heads(
    global_acoustic: torch.Tensor,
    head_order: Sequence[str],
    head_dims: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Slice concatenated `global_acoustic` tensor into per-head embeddings."""
    if len(head_order) != len(head_dims):
        raise ValueError(f"head_order len={len(head_order)} != head_dims len={len(head_dims)}")
    expected = sum(int(d) for d in head_dims)
    if int(global_acoustic.shape[-1]) != expected:
        raise ValueError(
            f"global_acoustic last dim={global_acoustic.shape[-1]} != sum(head_dims)={expected}"
        )
    out: dict[str, torch.Tensor] = {}
    off = 0
    for name, d in zip(head_order, head_dims, strict=True):
        di = int(d)
        out[str(name)] = global_acoustic[..., off : off + di]
        off += di
    return out


def resolve_active_audio_fields(
    taste_cfg: TasteXfmrConfig,
    audio_encoder: EncoderV2Base,
) -> tuple[str, ...]:
    """Return the exact ordered `TrackAudioFeatures` fields active for `(taste_cfg, audio_encoder)`."""
    fields: list[str] = ["stream_compact", "trajectory", "dynamics_16", "stem_active"]
    if int(taste_cfg.global_acoustic_dim) > 0:
        resolve_global_acoustic_head_order(taste_cfg, audio_encoder)
        fields.append("global_acoustic")
    if int(taste_cfg.acoustic_mrl_dim) > 0:
        if not bool(getattr(audio_encoder.cfg, "with_acoustic_mrl_head", False)):
            raise ValueError(
                "TasteXfmr expects acoustic_mrl_emb (acoustic_mrl_dim > 0) "
                "but AudioEncoder has with_acoustic_mrl_head=False"
            )
        if int(taste_cfg.acoustic_mrl_dim) != int(audio_encoder.cfg.acoustic_mrl_dim):
            raise ValueError(
                f"TasteXfmr acoustic_mrl_dim={taste_cfg.acoustic_mrl_dim} != "
                f"AudioEncoder acoustic_mrl_dim={audio_encoder.cfg.acoustic_mrl_dim}"
            )
        fields.append("acoustic_mrl_emb")
    if int(getattr(taste_cfg, "clap2_l_dim", 0)) > 0:
        has_c2l = (
            bool(getattr(audio_encoder.cfg, "use_clap2_l_head", False))
            and getattr(audio_encoder, "clap2_l_head", None) is not None
        )
        if not has_c2l:
            raise ValueError(
                "TasteXfmr expects clap2_l_emb (clap2_l_dim > 0) "
                "but AudioEncoder has use_clap2_l_head=False / clap2_l_head=None"
            )
        if int(taste_cfg.clap2_l_dim) != int(audio_encoder.cfg.clap2_l_dim):
            raise ValueError(
                f"TasteXfmr clap2_l_dim={taste_cfg.clap2_l_dim} != "
                f"AudioEncoder clap2_l_dim={audio_encoder.cfg.clap2_l_dim}"
            )
        fields.append("clap2_l_emb")
    if int(taste_cfg.cf_dim) > 0:
        if int(taste_cfg.cf_dim) != int(audio_encoder.cfg.cf_dim):
            raise ValueError(
                f"TasteXfmr cf_dim={taste_cfg.cf_dim} != AudioEncoder cf_dim={audio_encoder.cfg.cf_dim}"
            )
        fields.append("cf_emb")
    return tuple(fields)


# ---------------------------------------------------------------------------
# Read-Only Aligned Frontend Feature Store (`feats_u8` / `feats_fp16`)
# ---------------------------------------------------------------------------


class _SingleFrontendDirReader:
    """Read-only `os.pread` reader for one staged `DiskFrontendMmapCache` directory."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "frontend_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"DiskFrontendMmapCache frontend_meta.json not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta = meta
        self.n_channels = int(meta["n_channels"])
        self.n_frames = int(meta["n_frames"])
        self.aux_dim = int(meta.get("aux_dim", 4))
        self.dtype_mode = str(meta.get("dtype", "float16"))
        self.scales_dtype = str(meta.get("scales_dtype") or "float32")
        self.use_u8 = self.dtype_mode == "uint8_per_channel"

        all_keys = [str(k) for k in meta.get("keys", [])]
        present_raw = meta.get("present_keys")
        present_set = {str(k) for k in present_raw} if isinstance(present_raw, list) and present_raw else None
        self.keys: list[str] = []
        self.key_to_slot: dict[str, int] = {}
        for slot, k in enumerate(all_keys):
            if present_set is not None and k not in present_set:
                continue
            if k not in self.key_to_slot:
                self.keys.append(k)
                self.key_to_slot[k] = slot

        self.aux_path = self.cache_dir / "frontend_aux_fp16.bin"
        if not self.aux_path.is_file():
            raise FileNotFoundError(f"Missing frontend_aux_fp16.bin in {self.cache_dir}")
        self.aux_row_bytes = self.n_frames * self.aux_dim * 2
        self._aux_fd: int | None = os.open(str(self.aux_path), os.O_RDONLY)

        self._feats_fd: int | None = None
        self._scales_fd: int | None = None
        if self.use_u8:
            self.feats_path = self.cache_dir / "frontend_feats_u8.bin"
            if not self.feats_path.is_file():
                raise FileNotFoundError(f"Missing frontend_feats_u8.bin in {self.cache_dir}")
            scales_f32 = self.cache_dir / "frontend_scales_f32.bin"
            scales_f16 = self.cache_dir / "frontend_scales_f16.bin"
            if self.scales_dtype == "float32" and scales_f32.is_file():
                self.scales_path: Path | None = scales_f32
                self.scales_np_dtype: Any = np.float32
                self.scales_row_bytes = self.n_channels * 2 * 4
            elif scales_f16.is_file():
                self.scales_path = scales_f16
                self.scales_np_dtype = np.float16
                self.scales_row_bytes = self.n_channels * 2 * 2
            elif scales_f32.is_file():
                self.scales_path = scales_f32
                self.scales_np_dtype = np.float32
                self.scales_row_bytes = self.n_channels * 2 * 4
            else:
                raise FileNotFoundError(f"Missing frontend_scales_f32/f16.bin in {self.cache_dir}")
            self.feats_row_bytes = self.n_channels * self.n_frames
            self._feats_fd = os.open(str(self.feats_path), os.O_RDONLY)
            self._scales_fd = os.open(str(self.scales_path), os.O_RDONLY)
        else:
            self.feats_path = self.cache_dir / "frontend_feats_fp16.bin"
            if not self.feats_path.is_file():
                raise FileNotFoundError(f"Missing frontend_feats_fp16.bin in {self.cache_dir}")
            self.feats_row_bytes = self.n_channels * self.n_frames * 2
            self.scales_path = None
            self.scales_np_dtype = np.float32
            self.scales_row_bytes = 0
            self._feats_fd = os.open(str(self.feats_path), os.O_RDONLY)

    def close(self) -> None:
        for attr in ("_feats_fd", "_scales_fd", "_aux_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)

    def read_slot_into(
        self,
        slot: int,
        feats_dst: np.ndarray,
        scales_dst: np.ndarray,
        aux_dst: np.ndarray,
        row_idx: int,
    ) -> None:
        if self._feats_fd is None or self._aux_fd is None:
            raise RuntimeError("Frontend reader has been closed")
        f_raw = os.pread(self._feats_fd, self.feats_row_bytes, int(slot) * self.feats_row_bytes)
        if len(f_raw) != self.feats_row_bytes:
            raise EOFError(
                f"Short read on {self.feats_path} slot={slot}: got {len(f_raw)}/{self.feats_row_bytes}"
            )
        a_raw = os.pread(self._aux_fd, self.aux_row_bytes, int(slot) * self.aux_row_bytes)
        if len(a_raw) != self.aux_row_bytes:
            raise EOFError(
                f"Short read on {self.aux_path} slot={slot}: got {len(a_raw)}/{self.aux_row_bytes}"
            )
        aux_dst[row_idx] = np.frombuffer(a_raw, dtype=np.float16).reshape(self.n_frames, self.aux_dim)
        if self.use_u8:
            assert self._scales_fd is not None
            s_raw = os.pread(self._scales_fd, self.scales_row_bytes, int(slot) * self.scales_row_bytes)
            if len(s_raw) != self.scales_row_bytes:
                raise EOFError(
                    f"Short read on {self.scales_path} slot={slot}: got {len(s_raw)}/{self.scales_row_bytes}"
                )
            feats_dst[row_idx] = np.frombuffer(f_raw, dtype=np.uint8).reshape(self.n_channels, self.n_frames)
            scales_dst[row_idx] = (
                np.frombuffer(s_raw, dtype=self.scales_np_dtype)
                .reshape(self.n_channels, 2)
                .astype(np.float32, copy=False)
            )
        else:
            feats_dst[row_idx] = np.frombuffer(f_raw, dtype=np.float16).reshape(self.n_channels, self.n_frames)


_MULTICHUNK_KEY_RE = re.compile(r"^(?P<base>.+)__c(?P<chunk>\d+)$")


def _parse_multichunk_key(key: str) -> tuple[str, int] | None:
    """Parse `<track_id>__c<chunk_idx>` multi-chunk frontend cache keys."""
    m = _MULTICHUNK_KEY_RE.match(key)
    if m is None:
        return None
    return m.group("base"), int(m.group("chunk"))


class AlignedFrontendStore:
    """Catalog-indexed read-only frontend store returning `(feats, lo_sc, aux_stats)` for `U_static` IDs.

    Aligns one or more `DiskFrontendMmapCache` directories to the exact catalog track index
    ordering (`0..N-1`) used by `PackedTasteSequenceDataset`, failing closed on any missing
    track ID or out-of-bounds index.

    Performance & multi-chunk features:
      - Uses a bounded `ThreadPoolExecutor` (`io_workers`) for parallel `os.pread` across tracks.
      - Optional `pin_memory=True` (on CUDA) returns pinned CPU tensors so `non_blocking=True` H2D
        transfers overlap compute cleanly.
      - `submit_read_batch(...)` runs reads into fresh buffers for double-buffered prefetching.
      - Automatically detects multi-chunk keys (`<track_id>__c0`, `__c1`, `__c2`) and exposes
        `read_pair_batch(...)` returning a distinct second chunk view + `pair_valid_mask`.
    """

    def __init__(
        self,
        frontend_cache_dirs: Sequence[str | Path],
        *,
        ordered_track_ids: Sequence[str] | None = None,
        max_catalog_size: int | None = None,
        io_workers: int = 8,
        pin_memory: bool = False,
        max_pinned_slots: int = 3,
    ):
        dirs = [Path(d) for d in frontend_cache_dirs]
        if not dirs:
            raise ValueError("Must supply at least one frontend_cache_dir")
        self._readers = [_SingleFrontendDirReader(d) for d in dirs]
        r0 = self._readers[0]
        self.n_channels = r0.n_channels
        self.n_frames = r0.n_frames
        self.aux_dim = r0.aux_dim
        self.use_u8 = r0.use_u8
        self.io_workers = max(1, int(io_workers))
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.max_pinned_slots = max(1, int(max_pinned_slots))
        self._io_pool: ThreadPoolExecutor | None = None
        self._io_lock = threading.Lock()
        self._pin_rings: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        self._pin_ring_idxs: dict[int, int] = {}
        self._pin_ring_events: dict[int, list[Any]] = {}
        self._pin_slot_used: dict[int, list[bool]] = {}
        self._pin_ptr_to_slot: dict[int, tuple[int, int]] = {}
        self._pin_event_factory: Any = (
            (lambda: torch.cuda.Event())
            if (self.pin_memory and torch.cuda.is_available())
            else None
        )
        for r in self._readers[1:]:
            if (r.n_channels, r.n_frames, r.aux_dim, r.use_u8) != (
                self.n_channels,
                self.n_frames,
                self.aux_dim,
                self.use_u8,
            ):
                raise ValueError(
                    f"Incompatible DiskFrontendMmapCache {r.cache_dir}: "
                    f"({r.n_channels}, {r.n_frames}, {r.aux_dim}, u8={r.use_u8}) != "
                    f"({self.n_channels}, {self.n_frames}, {self.aux_dim}, u8={self.use_u8})"
                )

        key_to_src: dict[str, tuple[int, int]] = {}
        base_to_chunks: dict[str, list[tuple[int, int, int]]] = {}  # base -> [(chunk_idx, r_idx, slot)]
        default_order: list[str] = []
        for r_idx, r in enumerate(self._readers):
            for k in r.keys:
                slot = r.key_to_slot[k]
                if k not in key_to_src:
                    key_to_src[k] = (r_idx, slot)
                    default_order.append(k)
                parsed = _parse_multichunk_key(k)
                if parsed is not None:
                    base_k, c_idx = parsed
                    base_to_chunks.setdefault(base_k, []).append((c_idx, r_idx, slot))

        # Index multi-chunk tracks (sorted by chunk_idx) if present
        for base_k, clist in base_to_chunks.items():
            clist.sort(key=lambda x: x[0])
            if base_k not in key_to_src:
                # Default primary chunk is the lowest-index chunk (preferring c1/center if 3 chunks exist)
                pref = next((c for c in clist if c[0] == 1), clist[0])
                key_to_src[base_k] = (pref[1], pref[2])

        self._multichunk_default_order: list[str] = [
            b for b, cl in base_to_chunks.items() if len(cl) >= 2
        ]
        if ordered_track_ids is not None:
            keys = [str(k) for k in ordered_track_ids]
            missing = [k for k in keys if k not in key_to_src]
            if missing:
                raise KeyError(
                    f"Fail-closed frontend alignment error: {len(missing)} catalog track_ids missing "
                    f"from frontend caches (first 5: {missing[:5]})"
                )
        elif self._multichunk_default_order and not any(k in key_to_src and _parse_multichunk_key(k) is None for k in default_order):
            keys = sorted(base_to_chunks.keys())
        else:
            keys = default_order

        if max_catalog_size is not None:
            cap = int(max_catalog_size)
            if cap <= 0:
                raise ValueError(f"max_catalog_size must be > 0, got {cap}")
            keys = keys[:cap]

        if not keys:
            raise ValueError("AlignedFrontendStore has zero tracks")

        self.track_ids: list[str] = keys
        self.n_items: int = len(keys)
        self._idx_to_reader = np.asarray([key_to_src[k][0] for k in keys], dtype=np.int32)
        self._idx_to_slot = np.asarray([key_to_src[k][1] for k in keys], dtype=np.int64)

        # Build per-track alternate chunk sources (strictly different `(r_idx, slot)` from primary)
        self._alt_chunks: list[tuple[tuple[int, int], ...]] = []
        n_with_pair = 0
        for i, k in enumerate(keys):
            prim = (int(self._idx_to_reader[i]), int(self._idx_to_slot[i]))
            alts: list[tuple[int, int]] = []
            for _ci, ri, sl in base_to_chunks.get(k, ()):
                cand = (int(ri), int(sl))
                if cand != prim and cand not in alts:
                    alts.append(cand)
            if alts:
                n_with_pair += 1
            self._alt_chunks.append(tuple(alts))
        self.n_items_with_pair: int = n_with_pair
        self.has_multichunk: bool = n_with_pair > 0
        self.has_pair_mask_np: np.ndarray = np.asarray(
            [bool(alts) for alts in self._alt_chunks], dtype=bool
        )

        self._buf_len: int = 0
        self._feats_buf: np.ndarray | None = None
        self._scales_buf: np.ndarray | None = None
        self._aux_buf: np.ndarray | None = None

    def _get_io_pool(self) -> ThreadPoolExecutor:
        with self._io_lock:
            if self._io_pool is None:
                self._io_pool = ThreadPoolExecutor(
                    max_workers=self.io_workers, thread_name_prefix="fe_pread"
                )
            return self._io_pool

    def close(self) -> None:
        with self._io_lock:
            pool = self._io_pool
            self._io_pool = None
        if pool is not None:
            pool.shutdown(wait=True)
        with self._io_lock:
            for n_key, ev_list in self._pin_ring_events.items():
                used_list = self._pin_slot_used.get(n_key, [])
                for si, ev in enumerate(ev_list):
                    if ev is not None and si < len(used_list) and used_list[si]:
                        try:
                            if not ev.query():
                                ev.synchronize()
                        except Exception:
                            pass
            self._pin_rings.clear()
            self._pin_ring_idxs.clear()
            self._pin_ring_events.clear()
            self._pin_slot_used.clear()
            self._pin_ptr_to_slot.clear()
        for r in self._readers:
            r.close()

    def __enter__(self) -> AlignedFrontendStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _alloc_buffers(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.use_u8:
            feats_buf = np.empty((n, self.n_channels, self.n_frames), dtype=np.uint8)
            scales_buf = np.empty((n, self.n_channels, 2), dtype=np.float32)
        else:
            feats_buf = np.empty((n, self.n_channels, self.n_frames), dtype=np.float16)
            scales_buf = np.zeros((n, 1, 1), dtype=np.float32)
        aux_buf = np.empty((n, self.n_frames, self.aux_dim), dtype=np.float16)
        return feats_buf, scales_buf, aux_buf

    def record_pinned_h2d_done(
        self,
        feats_cpu: torch.Tensor,
        device: torch.device | str | None = None,
    ) -> bool:
        """Record a CUDA stream event after queuing async H2D from a pinned ring slot.

        Must be called immediately after `.to(device, non_blocking=True)` completes queuing so
        subsequent ring wraparound strictly waits for DMA completion before overwriting the slot.
        """
        ptr = int(feats_cpu.data_ptr())
        with self._io_lock:
            loc = self._pin_ptr_to_slot.get(ptr)
            if loc is None:
                return False
            n_key, slot_i = loc
            ev_list = self._pin_ring_events.get(n_key)
            if not ev_list or slot_i >= len(ev_list):
                return False
            ev = ev_list[slot_i]
            if ev is None:
                return False
            if device is not None and torch.cuda.is_available() and torch.device(device).type == "cuda":
                ev.record(torch.cuda.current_stream(torch.device(device)))
            else:
                ev.record()
            self._pin_slot_used[n_key][slot_i] = True
            return True

    def _alloc_pinned_submit_buffers(
        self, n: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Return reusable pinned host buffers for zero-copy `os.pread` -> async CUDA H2D when enabled.

        Waits on the slot's previous H2D CUDA event (`query()` / `synchronize()`) before returning
        a wrapped slot so background `os.pread` never races with an in-flight async DMA copy.
        """
        if not self.pin_memory:
            fb, sb, ab = self._alloc_buffers(n)
            return fb, sb, ab, None
        ev_to_wait: Any = None
        with self._io_lock:
            ring = self._pin_rings.get(n)
            if not ring:
                ring = []
                ev_list: list[Any] = []
                used_list: list[bool] = []
                for si in range(self.max_pinned_slots):
                    if self.use_u8:
                        ft = torch.empty((n, self.n_channels, self.n_frames), dtype=torch.uint8, pin_memory=True)
                        st = torch.empty((n, self.n_channels, 2), dtype=torch.float32, pin_memory=True)
                    else:
                        ft = torch.empty((n, self.n_channels, self.n_frames), dtype=torch.float16, pin_memory=True)
                        st = torch.zeros((n, 1, 1), dtype=torch.float32, pin_memory=True)
                    at = torch.empty((n, self.n_frames, self.aux_dim), dtype=torch.float16, pin_memory=True)
                    ring.append((ft, st, at))
                    ev_list.append(self._pin_event_factory() if self._pin_event_factory is not None else None)
                    used_list.append(False)
                    self._pin_ptr_to_slot[int(ft.data_ptr())] = (n, si)
                self._pin_rings[n] = ring
                self._pin_ring_events[n] = ev_list
                self._pin_slot_used[n] = used_list
                self._pin_ring_idxs[n] = 0
            idx = self._pin_ring_idxs[n]
            slot_i = idx % len(ring)
            slot = ring[slot_i]
            self._pin_ring_idxs[n] = idx + 1
            if self._pin_slot_used[n][slot_i]:
                ev_to_wait = self._pin_ring_events[n][slot_i]
        if ev_to_wait is not None and not ev_to_wait.query():
            ev_to_wait.synchronize()
        if ev_to_wait is not None:
            with self._io_lock:
                if n in self._pin_slot_used and slot_i < len(self._pin_slot_used[n]):
                    self._pin_slot_used[n][slot_i] = False
        ft, st, at = slot
        return ft.numpy(), st.numpy(), at.numpy(), slot

    def _ensure_buffers(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._buf_len != n or self._feats_buf is None or self._scales_buf is None or self._aux_buf is None:
            self._feats_buf, self._scales_buf, self._aux_buf = self._alloc_buffers(n)
            self._buf_len = n
        return self._feats_buf, self._scales_buf, self._aux_buf

    def _validate_indices(self, track_indices: torch.Tensor | np.ndarray) -> np.ndarray:
        idx_np = (
            track_indices.detach().cpu().numpy()
            if isinstance(track_indices, torch.Tensor)
            else np.asarray(track_indices)
        ).astype(np.int64, copy=False)
        if idx_np.ndim != 1:
            raise ValueError(f"track_indices must be 1D, got shape {idx_np.shape}")
        if idx_np.size == 0:
            raise ValueError("track_indices must be non-empty")
        lo = int(idx_np.min())
        hi = int(idx_np.max())
        if lo < 0 or hi >= self.n_items:
            raise ValueError(
                f"Fail-closed frontend index bounds violation: min={lo}, max={hi}, n_items={self.n_items}"
            )
        return idx_np

    def _to_cpu_tensors(
        self, feats_buf: np.ndarray, scales_buf: np.ndarray, aux_buf: np.ndarray, *, copy: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ft = torch.from_numpy(feats_buf.copy() if copy else feats_buf)
        st = torch.from_numpy(scales_buf.copy() if copy else scales_buf)
        at = torch.from_numpy(aux_buf.copy() if copy else aux_buf)
        if self.pin_memory:
            ft = ft.pin_memory()
            st = st.pin_memory()
            at = at.pin_memory()
        return ft, st, at

    def _read_sources_into(
        self,
        sources: Sequence[tuple[int, int]],
        feats_buf: np.ndarray,
        scales_buf: np.ndarray,
        aux_buf: np.ndarray,
    ) -> None:
        n = len(sources)
        if self.io_workers > 1 and n > 4:
            pool = self._get_io_pool()

            def _do_chunk(row_slice: range) -> None:
                for row_i in row_slice:
                    r_idx, slot = sources[row_i]
                    self._readers[r_idx].read_slot_into(slot, feats_buf, scales_buf, aux_buf, row_i)

            n_chunks = min(self.io_workers, n)
            step = (n + n_chunks - 1) // n_chunks
            futs = [pool.submit(_do_chunk, range(s, min(n, s + step))) for s in range(0, n, step)]
            for fut in futs:
                fut.result()
        else:
            for row_i, (r_idx, slot) in enumerate(sources):
                self._readers[r_idx].read_slot_into(slot, feats_buf, scales_buf, aux_buf, row_i)

    def read_batch(
        self,
        track_indices: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read `(feats, lo_sc, aux_stats)` CPU tensors for 1D catalog `track_indices` (fail-closed bounds)."""
        idx_np = self._validate_indices(track_indices)
        n = int(idx_np.shape[0])
        feats_buf, scales_buf, aux_buf = self._ensure_buffers(n)
        sources = [
            (int(self._idx_to_reader[cat_idx]), int(self._idx_to_slot[cat_idx]))
            for cat_idx in idx_np.tolist()
        ]
        self._read_sources_into(sources, feats_buf, scales_buf, aux_buf)
        return self._to_cpu_tensors(feats_buf, scales_buf, aux_buf, copy=True)

    def submit_read_batch(
        self,
        track_indices: torch.Tensor | np.ndarray,
    ) -> Future[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Schedule an asynchronous read into freshly allocated (optionally pinned) CPU buffers.

        Dispatches chunk reads directly onto `self._io_pool` and resolves the returned `Future`
        from chunk completion callbacks so workers never call `.result()` on sibling pool tasks
        (prevents nested-pool thread starvation deadlock under any `io_workers >= 1`).
        """
        idx_np = self._validate_indices(track_indices).copy()
        n = int(idx_np.shape[0])
        feats_buf, scales_buf, aux_buf, pinned_slot = self._alloc_pinned_submit_buffers(n)
        sources = [
            (int(self._idx_to_reader[cat_idx]), int(self._idx_to_slot[cat_idx]))
            for cat_idx in idx_np.tolist()
        ]
        pool = self._get_io_pool()

        if self.io_workers <= 1 or n <= 4:

            def _single() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                for row_i, (r_idx, slot) in enumerate(sources):
                    self._readers[r_idx].read_slot_into(slot, feats_buf, scales_buf, aux_buf, row_i)
                if pinned_slot is not None:
                    return pinned_slot
                return self._to_cpu_tensors(feats_buf, scales_buf, aux_buf, copy=False)

            return pool.submit(_single)

        n_chunks = min(self.io_workers, n)
        step = (n + n_chunks - 1) // n_chunks
        ranges = [range(s, min(n, s + step)) for s in range(0, n, step)]
        out_fut: Future[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = Future()
        cb_lock = threading.Lock()
        state: dict[str, Any] = {"remaining": len(ranges), "failed": False}

        def _do_chunk(row_slice: range) -> None:
            for row_i in row_slice:
                r_idx, slot = sources[row_i]
                self._readers[r_idx].read_slot_into(slot, feats_buf, scales_buf, aux_buf, row_i)

        def _on_chunk_done(cf: Future[None]) -> None:
            try:
                exc = cf.exception()
            except BaseException as err:  # pragma: no cover - defensive for CancelledError
                exc = err
            if exc is not None:
                with cb_lock:
                    if not state["failed"]:
                        state["failed"] = True
                        if not out_fut.done():
                            out_fut.set_exception(exc)
                return
            with cb_lock:
                state["remaining"] -= 1
                is_last = (state["remaining"] == 0) and (not state["failed"])
            if is_last:
                try:
                    res = (
                        pinned_slot
                        if pinned_slot is not None
                        else self._to_cpu_tensors(feats_buf, scales_buf, aux_buf, copy=False)
                    )
                except BaseException as err:
                    with cb_lock:
                        if not state["failed"] and not out_fut.done():
                            state["failed"] = True
                            out_fut.set_exception(err)
                    return
                with cb_lock:
                    if not out_fut.done():
                        out_fut.set_result(res)

        for row_slice in ranges:
            cf = pool.submit(_do_chunk, row_slice)
            cf.add_done_callback(_on_chunk_done)
        return out_fut

    def read_pair_batch(
        self,
        track_indices: torch.Tensor | np.ndarray,
        *,
        seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read an alternate chunk view for each track in `track_indices` plus `pair_valid_mask` (CPU bool)."""
        idx_np = self._validate_indices(track_indices)
        n = int(idx_np.shape[0])
        feats_buf, scales_buf, aux_buf = self._alloc_buffers(n)
        pair_valid = np.zeros((n,), dtype=bool)
        sources: list[tuple[int, int]] = []
        s_int = int(seed)
        for row_i, cat_idx in enumerate(idx_np.tolist()):
            alts = self._alt_chunks[cat_idx]
            if alts:
                pick = alts[(cat_idx + s_int + row_i) % len(alts)]
                sources.append(pick)
                pair_valid[row_i] = True
            else:
                sources.append((int(self._idx_to_reader[cat_idx]), int(self._idx_to_slot[cat_idx])))
        self._read_sources_into(sources, feats_buf, scales_buf, aux_buf)
        ft, st, at = self._to_cpu_tensors(feats_buf, scales_buf, aux_buf, copy=False)
        return ft, st, at, torch.from_numpy(pair_valid)


class InMemoryFrontendStore:
    """In-memory `(feats, lo_sc, aux_stats)` store matching `AlignedFrontendStore` for unit tests and CPU runs."""

    def __init__(
        self,
        feats: torch.Tensor,
        aux_stats: torch.Tensor,
        lo_sc: torch.Tensor | None = None,
    ):
        if feats.ndim != 3:
            raise ValueError(f"feats must be 3D (N, C, T), got shape {tuple(feats.shape)}")
        if aux_stats.ndim != 3 or int(aux_stats.shape[0]) != int(feats.shape[0]):
            raise ValueError(
                f"aux_stats must be (N, T, aux_dim) matching feats N={feats.shape[0]}, got {tuple(aux_stats.shape)}"
            )
        self.feats = feats.detach().cpu().contiguous()
        self.aux_stats = aux_stats.detach().cpu().contiguous()
        self.use_u8 = self.feats.dtype == torch.uint8
        self.n_items = int(self.feats.shape[0])
        self.n_channels = int(self.feats.shape[1])
        self.n_frames = int(self.feats.shape[2])
        self.aux_dim = int(self.aux_stats.shape[2])
        if self.use_u8:
            if lo_sc is None:
                raise ValueError("lo_sc is required when feats.dtype == torch.uint8")
            if tuple(lo_sc.shape) != (self.n_items, self.n_channels, 2):
                raise ValueError(
                    f"lo_sc must have shape {(self.n_items, self.n_channels, 2)}, got {tuple(lo_sc.shape)}"
                )
            self.lo_sc = lo_sc.detach().cpu().float().contiguous()
        else:
            self.lo_sc = torch.zeros((self.n_items, 1, 1), dtype=torch.float32)

    def read_batch(
        self,
        track_indices: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = (
            track_indices.detach().cpu().to(dtype=torch.long)
            if isinstance(track_indices, torch.Tensor)
            else torch.as_tensor(track_indices, dtype=torch.long)
        )
        if idx.ndim != 1 or idx.numel() == 0:
            raise ValueError(f"track_indices must be non-empty 1D, got shape {tuple(idx.shape)}")
        validate_catalog_index_bounds(idx, self.n_items, label="frontend_track_indices")
        return (
            torch.index_select(self.feats, 0, idx),
            torch.index_select(self.lo_sc, 0, idx),
            torch.index_select(self.aux_stats, 0, idx),
        )


def load_ordered_track_ids_from_manifest(path: str | Path) -> list[str]:
    """Load ordered catalog `track_ids` from a JSON manifest (`extract_v2_catalog_embeddings.py`), NPZ, or text file."""
    p = Path(path)
    if p.is_dir():
        cand = p / "manifest.json"
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"No manifest.json found inside directory: {path}")
    if not p.is_file():
        raise FileNotFoundError(f"Catalog track_ids manifest not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = "track_ids" if "track_ids" in z else ("keys" if "keys" in z else None)
            if key is None:
                raise ValueError(f"NPZ manifest missing 'track_ids'/'keys': {p}")
            return [str(k) for k in z[key].tolist()]
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, dict):
            for field in ("track_ids", "keys", "present_keys"):
                vals = raw.get(field)
                if isinstance(vals, list) and vals:
                    return [str(x) for x in vals]
        raise ValueError(f"Unsupported JSON manifest format (missing track_ids/keys): {p}")
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Static-Shape Unique-Track Packing
# ---------------------------------------------------------------------------


@dataclass
class PackedUniqueTrackBatch:
    """Static-shape unique-track index mapping for a `TasteXfmr` batch."""

    unique_track_ids: torch.Tensor  # (U_static,) int64 catalog indices (padded with pad_track_id)
    valid_unique_mask: torch.Tensor  # (U_static,) bool
    hist_local_idx: torch.Tensor  # (B, T) int64 in [0, U_static)
    cand_local_idx: torch.Tensor  # (B, C) int64 in [0, U_static)
    hist_in_cache: torch.Tensor  # (B, T) bool (False only for overflow tracks)
    cand_in_cache: torch.Tensor  # (B, C) bool (False only for overflow tracks)
    n_unique_total: int
    n_unique_cached: int
    n_overflow_tracks: int
    overflow_track_ids: tuple[int, ...]
    has_overflow: bool


def pack_unique_track_batch(
    hist_item_idx: torch.Tensor,
    cand_item_idx: torch.Tensor,
    *,
    u_static: int,
    n_catalog_items: int,
    hist_mask: torch.Tensor | None = None,
    cand_valid_mask: torch.Tensor | None = None,
    pos_mask: torch.Tensor | None = None,
    extra_item_idx: torch.Tensor | None = None,
    extra_valid_mask: torch.Tensor | None = None,
    pad_track_id: int = 0,
    overflow_policy: str = "fallback_frozen",
) -> PackedUniqueTrackBatch:
    """Pack all unique catalog track IDs in a batch into a fixed-size `[U_static]` table.

    Fail-closed on any out-of-bounds index (`< 0` or `>= n_catalog_items`).
    When `U <= U_static`, every referenced track is refreshed live through `AudioEncoder`,
    padded tail slots `[U:U_static)` hold `pad_track_id` with `valid_unique_mask=False`,
    and `hist_local_idx` / `cand_local_idx` remap directly into `[0, U_static)`.
    When `U > U_static`:
      - `overflow_policy="error"` raises `ValueError` immediately.
      - `overflow_policy="fallback_frozen"` deterministically selects the top-`U_static`
        highest-priority tracks (positive targets first, then most-frequently referenced)
        for live `AudioEncoder` refresh and marks overflow positions `in_cache=False` so
        Pass 2 blends frozen catalog embeddings on those slots with exact `0.0` encoder grad.
    """
    u_cap = int(u_static)
    n_cat = int(n_catalog_items)
    if u_cap <= 0:
        raise ValueError(f"u_static must be > 0, got {u_static}")
    if n_cat <= 0:
        raise ValueError(f"n_catalog_items must be > 0, got {n_catalog_items}")
    if not (0 <= int(pad_track_id) < n_cat):
        raise ValueError(f"pad_track_id={pad_track_id} out of range [0, {n_cat})")
    if overflow_policy not in ("fallback_frozen", "error"):
        raise ValueError(f"overflow_policy must be 'fallback_frozen' or 'error', got {overflow_policy!r}")

    h_cpu = hist_item_idx.detach().cpu().to(dtype=torch.int64)
    c_cpu = cand_item_idx.detach().cpu().to(dtype=torch.int64)
    validate_catalog_index_bounds(h_cpu, n_cat, label="hist_item_idx")
    validate_catalog_index_bounds(c_cpu, n_cat, label="cand_item_idx")

    hm = (
        hist_mask.detach().cpu().to(dtype=torch.bool)
        if hist_mask is not None
        else torch.ones_like(h_cpu, dtype=torch.bool)
    )
    cm = (
        cand_valid_mask.detach().cpu().to(dtype=torch.bool)
        if cand_valid_mask is not None
        else torch.ones_like(c_cpu, dtype=torch.bool)
    )
    pm = (
        (pos_mask.detach().cpu().to(dtype=torch.bool) & cm)
        if pos_mask is not None
        else torch.zeros_like(cm, dtype=torch.bool)
    )
    # Support 1D shared candidate pools `(C_pool,)` alongside 2D `(B, C_pool)` masks.
    if c_cpu.ndim == 1 and cm.ndim == 2:
        cm_pack = cm.any(dim=0)
        pm_pack = pm.any(dim=0)
    else:
        cm_pack = cm
        pm_pack = pm

    h_np = h_cpu.numpy()
    c_np = c_cpu.numpy()
    hm_np = hm.numpy()
    cm_np = cm_pack.numpy()
    pm_np = pm_pack.numpy()

    active_h = h_np[hm_np]
    active_c = c_np[cm_np]
    active_extra = np.empty((0,), dtype=np.int64)
    if extra_item_idx is not None:
        ex_cpu = extra_item_idx.detach().cpu().to(dtype=torch.int64)
        validate_catalog_index_bounds(ex_cpu, n_cat, label="extra_item_idx")
        ex_np = ex_cpu.numpy()
        if extra_valid_mask is not None:
            exm_np = extra_valid_mask.detach().cpu().to(dtype=torch.bool).numpy()
            active_extra = ex_np[exm_np]
        else:
            active_extra = ex_np.reshape(-1)
    if active_h.size == 0 and active_c.size == 0 and active_extra.size == 0:
        unique_ids = np.full((u_cap,), int(pad_track_id), dtype=np.int64)
        valid_mask = np.zeros((u_cap,), dtype=bool)
        return PackedUniqueTrackBatch(
            unique_track_ids=torch.from_numpy(unique_ids),
            valid_unique_mask=torch.from_numpy(valid_mask),
            hist_local_idx=torch.zeros_like(h_cpu),
            cand_local_idx=torch.zeros_like(c_cpu),
            hist_in_cache=torch.ones_like(h_cpu, dtype=torch.bool),
            cand_in_cache=torch.ones_like(c_cpu, dtype=torch.bool),
            n_unique_total=0,
            n_unique_cached=0,
            n_overflow_tracks=0,
            overflow_track_ids=(),
            has_overflow=False,
        )

    all_active = np.concatenate([active_h, active_c, active_extra], axis=0)
    uniq_all, counts_all = np.unique(all_active, return_counts=True)
    n_unique_total = int(uniq_all.size)

    if n_unique_total <= u_cap:
        selected = uniq_all  # already sorted ascending
        n_cached = n_unique_total
        overflow_ids: tuple[int, ...] = ()
        has_overflow = False
    else:
        if overflow_policy == "error":
            raise ValueError(
                f"Batch references U={n_unique_total} unique tracks > u_static={u_cap} "
                "(increase --u-static or set overflow_policy='fallback_frozen' with a frozen catalog)"
            )
        pos_ids = np.unique(c_np[pm_np]) if pm_np.any() else np.empty((0,), dtype=np.int64)
        is_pos = np.isin(uniq_all, pos_ids, assume_unique=True).astype(np.int64)
        # Priority: positive candidates first, then higher reference count, then smaller track_id
        order = np.lexsort((uniq_all, -counts_all, -is_pos))
        selected = np.sort(uniq_all[order[:u_cap]])
        overflow_arr = np.sort(uniq_all[order[u_cap:]])
        n_cached = u_cap
        overflow_ids = tuple(int(x) for x in overflow_arr.tolist())
        has_overflow = True

    unique_ids = np.full((u_cap,), int(pad_track_id), dtype=np.int64)
    unique_ids[:n_cached] = selected
    valid_mask = np.zeros((u_cap,), dtype=bool)
    valid_mask[:n_cached] = True

    pad_slot = (u_cap - 1) if n_cached < u_cap else 0

    def _remap(arr: np.ndarray, active_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = arr.reshape(-1)
        pos = np.searchsorted(selected, flat)
        pos_clamped = np.minimum(pos, max(n_cached - 1, 0))
        matched = (pos < n_cached) & (selected[pos_clamped] == flat)
        matched_2d = matched.reshape(arr.shape)
        local_2d = pos_clamped.reshape(arr.shape).astype(np.int64, copy=False)
        # Inactive padding positions map to pad_slot and stay in_cache=True (masked out by TasteXfmr)
        local_2d = np.where(active_mask & matched_2d, local_2d, pad_slot)
        in_cache_2d = np.where(active_mask, matched_2d, True)
        return local_2d, in_cache_2d

    h_local_np, h_in_cache_np = _remap(h_np, hm_np)
    c_local_np, c_in_cache_np = _remap(c_np, cm_np)

    return PackedUniqueTrackBatch(
        unique_track_ids=torch.from_numpy(unique_ids),
        valid_unique_mask=torch.from_numpy(valid_mask),
        hist_local_idx=torch.from_numpy(h_local_np),
        cand_local_idx=torch.from_numpy(c_local_np),
        hist_in_cache=torch.from_numpy(h_in_cache_np),
        cand_in_cache=torch.from_numpy(c_in_cache_np),
        n_unique_total=n_unique_total,
        n_unique_cached=n_cached,
        n_overflow_tracks=len(overflow_ids),
        overflow_track_ids=overflow_ids,
        has_overflow=has_overflow,
    )


# ---------------------------------------------------------------------------
# Unfreezing & Layer-Wise LR Decay Controls
# ---------------------------------------------------------------------------


def configure_gradcache_encoder_unfreezing(
    audio_encoder: EncoderV2Base,
    *,
    unfreeze_blocks: int = 2,
    unfreeze_readout_heads: bool = True,
    include_global_heads: bool = True,
    include_clap2_l: bool = True,
    include_acoustic_mrl: bool = True,
    include_cf: bool = True,
    unfreeze_cf_branch: bool = True,
    strip_untrained_trajectory: bool = True,
) -> dict[str, Any]:
    """Configure `EncoderV2Base` for exact `GradCache` co-training (reusing `configure_end_to_end_finetuning`).

    Crucially:
      1. Exits Stage-2 frozen-trunk mode (`_stage2_frozen_trunk=False`) so `stage2_best.pt`
         checkpoints do NOT silently wrap `_forward_acoustic_trunk` in `torch.no_grad()`.
      2. Sets `drop_ratio=0.0` so Pass 1 and Pass 3 never randomly drop mismatched tokens.
      3. Strips untrained `trajectory_delta` identically to `scripts/extract_v2_catalog_embeddings.py`.
      4. Delegates core trunk & acoustic readout unfreezing to `configure_end_to_end_finetuning`
         (single source of truth), then optionally unfreezes `acoustic_mrl_head` and serving
         `cf_branch` (excluding teacher-only `cf_branch.svd_head`).
    """
    n_blocks = int(unfreeze_blocks)
    if n_blocks < 0:
        raise ValueError(f"unfreeze_blocks must be >= 0, got {unfreeze_blocks}")

    if hasattr(audio_encoder, "exit_stage2_frozen_trunk") and callable(audio_encoder.exit_stage2_frozen_trunk):
        audio_encoder.exit_stage2_frozen_trunk()
    if hasattr(audio_encoder, "set_drop_ratio") and callable(audio_encoder.set_drop_ratio):
        audio_encoder.set_drop_ratio(0.0)

    traj_was_untrained = (
        bool(audio_encoder.is_trajectory_delta_untrained())
        if hasattr(audio_encoder, "is_trajectory_delta_untrained")
        else False
    )
    traj_stripped = False
    if strip_untrained_trajectory and traj_was_untrained:
        audio_encoder.set_trajectory_delta_enabled(False)
        traj_stripped = True

    report = configure_end_to_end_finetuning(
        audio_encoder,
        unfreeze_top_n=n_blocks,
        unfreeze_readout_heads=bool(unfreeze_readout_heads),
        include_global_heads=bool(include_global_heads),
    )
    unfrozen_modules: list[str] = list(report["unfrozen_modules"])

    if n_blocks > 0 and unfreeze_readout_heads:
        if include_global_heads and include_clap2_l:
            pool_c2l = getattr(audio_encoder, "pool_clap2_l", None)
            if pool_c2l is not None:
                for p in pool_c2l.parameters():
                    p.requires_grad = True
                unfrozen_modules.append("pool_clap2_l")
            c2l_head = getattr(audio_encoder, "clap2_l_head", None)
            if c2l_head is not None:
                for p in c2l_head.parameters():
                    p.requires_grad = True
                unfrozen_modules.append("clap2_l_head")
            head_norms = getattr(audio_encoder, "head_norms", None)
            if isinstance(head_norms, nn.ModuleDict) and "clap2_l" in head_norms:
                for p in head_norms["clap2_l"].parameters():
                    p.requires_grad = True
                unfrozen_modules.append("head_norms[clap2_l]")
            layer_weights = getattr(audio_encoder, "layer_weights", None)
            if (
                isinstance(layer_weights, nn.ModuleDict)
                and getattr(audio_encoder, "use_layer_weighting", len(layer_weights) > 0)
                and "clap2_l" in layer_weights
            ):
                for p in layer_weights["clap2_l"].parameters():
                    p.requires_grad = True
                unfrozen_modules.append("layer_weights[clap2_l]")
        if include_acoustic_mrl and getattr(audio_encoder, "acoustic_mrl_head", None) is not None:
            for p in audio_encoder.acoustic_mrl_head.parameters():
                p.requires_grad = True
            unfrozen_modules.append("acoustic_mrl_head")
        if include_cf and unfreeze_cf_branch and getattr(audio_encoder, "cf_branch", None) is not None:
            for name, p in audio_encoder.cf_branch.named_parameters():
                if name.startswith("svd_head."):
                    p.requires_grad = False
                else:
                    p.requires_grad = True
            unfrozen_modules.append("cf_branch")

    # Safety invariant: teacher-only heads ALWAYS stay frozen
    for name, p in audio_encoder.named_parameters():
        if name.startswith(_TEACHER_ONLY_PREFIXES):
            p.requires_grad = False

    n_layers = len(audio_encoder.layers)
    start_idx = max(0, n_layers - n_blocks) if n_blocks > 0 else n_layers
    frozen_blocks = list(range(0, start_idx))
    unfrozen_block_indices = list(range(start_idx, n_layers))

    trainable_params = sum(p.numel() for p in audio_encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in audio_encoder.parameters())
    return {
        "unfreeze_blocks": n_blocks,
        "n_total_layers": n_layers,
        "frozen_block_indices": frozen_blocks,
        "unfrozen_block_indices": unfrozen_block_indices,
        "unfrozen_modules": unfrozen_modules,
        "trainable_audio_params": trainable_params,
        "total_audio_params": total_params,
        "trajectory_delta_was_untrained": traj_was_untrained,
        "trajectory_delta_stripped": traj_stripped,
        "stage2_frozen_trunk": bool(getattr(audio_encoder, "stage2_frozen_trunk", False)),
        "drop_ratio": float(getattr(audio_encoder, "drop_ratio", 0.0)),
    }


def _param_is_no_decay(name: str, param: torch.nn.Parameter) -> bool:
    lname = name.lower()
    return param.ndim < 2 or any(tok in lname for tok in _NO_DECAY_TOKENS)


def build_encoder_layerwise_param_groups(
    audio_encoder: EncoderV2Base,
    *,
    base_lr: float,
    lr_decay: float = 0.85,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with layer-wise LR decay across unfrozen `EncoderV2Base` blocks.

    Depth mapping:
      - Depth `0` (`lr = base_lr`): readout heads, `head_norms`, `layer_weights`, `acoustic_mrl_head`, `cf_branch`.
      - Depth `L - idx` (`lr = base_lr * lr_decay^(L - idx)`): upper transformer block `layers[idx]`.
      - Depth `L + 1` (`lr = base_lr * lr_decay^(L + 1)`): any deeper unfrozen stem/early parameters.
    """
    raw = getattr(audio_encoder, "_orig_mod", audio_encoder)
    n_layers = len(raw.layers)
    buckets: dict[tuple[int, bool], list[torch.nn.Parameter]] = {}

    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("layers."):
            parts = name.split(".")
            blk_idx = int(parts[1])
            depth = max(1, n_layers - blk_idx)
        elif name.startswith(("early_layers.", "stem.", "frontend.")):
            depth = n_layers + 1
        else:
            depth = 0
        use_decay = not _param_is_no_decay(name, p)
        key = (depth, use_decay)
        buckets.setdefault(key, []).append(p)

    groups: list[dict[str, Any]] = []
    for (depth, use_decay) in sorted(buckets.keys()):
        params = buckets[(depth, use_decay)]
        if not params:
            continue
        lr_val = float(base_lr) * (float(lr_decay) ** int(depth))
        groups.append({
            "params": params,
            "lr": lr_val,
            "weight_decay": float(weight_decay) if use_decay else 0.0,
            "layer_depth": int(depth),
        })

    # Fail-closed completeness check
    grouped_ids = {id(p) for g in groups for p in g["params"]}
    trainable_ids = {id(p) for p in raw.parameters() if p.requires_grad}
    if grouped_ids != trainable_ids:
        raise RuntimeError(
            f"Layer-wise param group mismatch: grouped={len(grouped_ids)} vs trainable={len(trainable_ids)}"
        )
    return groups


# ---------------------------------------------------------------------------
# Zero-Graph-Break Compiled Modules (Micro-Batch Encoder + TasteXfmr Loss)
# ---------------------------------------------------------------------------


class EncoderMicroBatchForward(nn.Module):
    """Fixed-shape micro-batch `AudioEncoder` forward matching `extract_v2_catalog_embeddings.py` 1:1.

    Dequantizes `feats_u8` on-device (`feats * scale + lo`), runs `forward_features`, and returns
    a flat tuple of fp32 feature tensors in exact `active_fields` order with `0` Dynamo graph breaks.
    """

    def __init__(
        self,
        audio_encoder: EncoderV2Base,
        *,
        active_fields: Sequence[str],
        use_u8: bool,
        use_bf16: bool = False,
        amp_dev: str = "cpu",
        global_head_order: Sequence[str] | None = None,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.active_fields: tuple[str, ...] = tuple(str(f) for f in active_fields)
        self.use_u8 = bool(use_u8)
        self.use_bf16 = bool(use_bf16)
        self.amp_dev = str(amp_dev)
        self.include_global_heads = "global_acoustic" in self.active_fields
        self.include_acoustic_mrl = "acoustic_mrl_emb" in self.active_fields
        self.include_cf = "cf_emb" in self.active_fields
        if global_head_order is not None:
            self.global_head_order: tuple[str, ...] = tuple(str(k) for k in global_head_order)
        elif (
            bool(getattr(audio_encoder.cfg, "use_clap2_l_head", False))
            and getattr(audio_encoder, "clap2_l_head", None) is not None
        ):
            self.global_head_order = GLOBAL_ACOUSTIC_HEAD_ORDER
        else:
            self.global_head_order = LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER

    def forward(
        self,
        feats: torch.Tensor,
        lo_sc: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if self.use_u8:
            ls = lo_sc.float()
            f_in = feats.float() * ls[..., 1:2] + ls[..., 0:1]
        else:
            f_in = feats.float()
        a_in = aux_stats.float()

        ctx = (
            torch.amp.autocast(device_type=self.amp_dev, dtype=torch.bfloat16)
            if self.use_bf16
            else nullcontext()
        )
        with ctx:
            out = self.audio_encoder.forward_features(
                f_in,
                a_in,
                return_teacher=False,
                include_cf=self.include_cf,
            )

        res: list[torch.Tensor] = []
        for field_name in self.active_fields:
            if field_name == "global_acoustic":
                res.append(
                    torch.cat([out[k].float() for k in self.global_head_order], dim=-1)
                )
            else:
                res.append(out[field_name].float())
        return tuple(res)


class EncoderFrozenPrefixForward(nn.Module):
    """Fixed-shape `no_grad` frozen prefix (`dequant + stem + early_layers + layers[:start_idx]`)."""

    def __init__(
        self,
        audio_encoder: EncoderV2Base,
        *,
        start_idx: int,
        use_u8: bool,
        use_bf16: bool = False,
        amp_dev: str = "cpu",
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.start_idx = int(start_idx)
        self.use_u8 = bool(use_u8)
        self.use_bf16 = bool(use_bf16)
        self.amp_dev = str(amp_dev)

    def forward(
        self,
        feats: torch.Tensor,
        lo_sc: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_u8:
            ls = lo_sc.float()
            f_in = feats.float() * ls[..., 1:2] + ls[..., 0:1]
        else:
            f_in = feats.float()
        ctx = (
            torch.amp.autocast(device_type=self.amp_dev, dtype=torch.bfloat16)
            if self.use_bf16
            else nullcontext()
        )
        with ctx:
            return self.audio_encoder.forward_frozen_prefix(f_in, start_idx=self.start_idx)


class EncoderTrainableSuffixForward(nn.Module):
    """Fixed-shape unfrozen suffix (`layers[start_idx:] + readout + cf_branch`) from cached prefix."""

    def __init__(
        self,
        audio_encoder: EncoderV2Base,
        *,
        start_idx: int,
        active_fields: Sequence[str],
        use_bf16: bool = False,
        amp_dev: str = "cpu",
        global_head_order: Sequence[str] | None = None,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.start_idx = int(start_idx)
        self.active_fields: tuple[str, ...] = tuple(str(f) for f in active_fields)
        self.use_bf16 = bool(use_bf16)
        self.amp_dev = str(amp_dev)
        self.include_cf = "cf_emb" in self.active_fields
        if global_head_order is not None:
            self.global_head_order: tuple[str, ...] = tuple(str(k) for k in global_head_order)
        elif (
            bool(getattr(audio_encoder.cfg, "use_clap2_l_head", False))
            and getattr(audio_encoder, "clap2_l_head", None) is not None
        ):
            self.global_head_order = GLOBAL_ACOUSTIC_HEAD_ORDER
        else:
            self.global_head_order = LEGACY_GLOBAL_ACOUSTIC_HEAD_ORDER

    def forward(
        self,
        frozen_prefix_outs: torch.Tensor,
        aux_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        a_in = aux_stats.float()
        ctx = (
            torch.amp.autocast(device_type=self.amp_dev, dtype=torch.bfloat16)
            if self.use_bf16
            else nullcontext()
        )
        with ctx:
            out = self.audio_encoder.forward_features_from_prefix(
                frozen_prefix_outs,
                a_in,
                start_idx=self.start_idx,
                return_teacher=False,
                include_cf=self.include_cf,
            )
        res: list[torch.Tensor] = []
        for field_name in self.active_fields:
            if field_name == "global_acoustic":
                res.append(
                    torch.cat([out[k].float() for k in self.global_head_order], dim=-1)
                )
            else:
                res.append(out[field_name].float())
        return tuple(res)


def _has_module_hooks(mod: nn.Module) -> bool:
    for m in mod.modules():
        if (
            getattr(m, "_forward_hooks", None)
            or getattr(m, "_forward_pre_hooks", None)
            or getattr(m, "_backward_hooks", None)
            or getattr(m, "_backward_pre_hooks", None)
        ):
            return True
    return False


def can_cache_frozen_prefix(
    audio_encoder: EncoderV2Base,
    cfg: GradCacheCoTrainConfig,
) -> tuple[bool, int, str]:
    """Check whether deterministic frozen-prefix caching between Pass 1 and Pass 3 is exact."""
    raw_enc = getattr(audio_encoder, "_orig_mod", audio_encoder)
    if not bool(cfg.encoder_eval_mode):
        return False, 0, "encoder_eval_mode=False"
    if not hasattr(raw_enc, "forward_frozen_prefix") or not hasattr(raw_enc, "forward_features_from_prefix"):
        return False, 0, "encoder_missing_prefix_methods"
    if bool(getattr(raw_enc, "_stage2_frozen_trunk", False)):
        return False, 0, "stage2_frozen_trunk=True"
    n_layers = len(getattr(raw_enc, "layers", ()))
    unfreeze = int(cfg.encoder_unfreeze_blocks)
    if unfreeze <= 0 or n_layers <= 0:
        return False, 0, "no_unfrozen_blocks"
    start_idx = n_layers - min(unfreeze, n_layers)
    if start_idx <= 0:
        return False, 0, "all_blocks_unfrozen"
    if int(getattr(raw_enc.cfg, "loop_upper_repeats", 1)) > 1:
        return False, 0, "loop_upper_repeats>1"
    if bool(getattr(raw_enc, "use_block_attnres", False)):
        return False, 0, "use_block_attnres=True"
    if bool(getattr(raw_enc.cfg, "use_esc", False)):
        return False, 0, "use_esc=True"
    if float(getattr(raw_enc, "drop_ratio", 0.0)) > 0.0:
        return False, 0, "drop_ratio>0"
    if _has_module_hooks(raw_enc.stem) or _has_module_hooks(raw_enc.early_layers):
        return False, 0, "stem_or_early_hooks"
    if any(p.requires_grad for p in raw_enc.stem.parameters()):
        return False, 0, "stem_requires_grad"
    if any(p.requires_grad for p in raw_enc.early_layers.parameters()):
        return False, 0, "early_layers_requires_grad"
    for li in range(start_idx):
        if _has_module_hooks(raw_enc.layers[li]):
            return False, 0, f"frozen_layer_{li}_hooks"
        if any(p.requires_grad for p in raw_enc.layers[li].parameters()):
            return False, 0, f"layer_{li}_requires_grad"
    return True, start_idx, "ok"


def estimate_frozen_prefix_cache_gib(
    audio_encoder: EncoderV2Base,
    *,
    u_static: int,
    start_idx: int,
    seq_len: int = 240,
    use_bf16: bool = True,
) -> float:
    """Exact VRAM/RAM size (GiB) of contiguous `(U_static, n_frozen, seq_len, d_model)` prefix cache."""
    raw_enc = getattr(audio_encoder, "_orig_mod", audio_encoder)
    n_early = len(getattr(raw_enc, "early_layers", ()))
    n_frozen = n_early + max(0, int(start_idx))
    d_model = int(getattr(raw_enc.cfg, "d_model", 768))
    elem_b = 2.0 if use_bf16 else 4.0
    return (float(int(u_static)) * float(n_frozen) * float(int(seq_len)) * float(d_model) * elem_b) / float(1024 ** 3)


def select_clap2_l_pair_slots(
    packed: PackedUniqueTrackBatch,
    *,
    k_pair: int,
    global_step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic rotation selecting fixed `k_pair` unique slots for live 2nd-chunk `clap2_l` forward.

    Single source of truth shared between async `_prefetch_one` and `GradCacheCoTrainer`.
    """
    kp = int(k_pair)
    valid_slots_np = np.flatnonzero(packed.valid_unique_mask.numpy())
    sel_slots = np.zeros((kp,), dtype=np.int64)
    sel_track_ids = np.full((kp,), int(packed.unique_track_ids[0].item()), dtype=np.int64)
    sel_active = np.zeros((kp,), dtype=bool)
    if valid_slots_np.size > 0:
        n_pick = min(kp, int(valid_slots_np.size))
        rot = (int(global_step) * kp) % int(valid_slots_np.size)
        rolled = np.roll(valid_slots_np, -rot)[:n_pick]
        sel_slots[:n_pick] = rolled
        sel_track_ids[:n_pick] = packed.unique_track_ids.numpy()[rolled]
        sel_active[:n_pick] = True
    return sel_slots, sel_track_ids, sel_active


def _table_tuple_to_track_audio_features(
    z_tuple: tuple[torch.Tensor, ...],
    active_fields: tuple[str, ...],
) -> TrackAudioFeatures:
    by_name = dict(zip(active_fields, z_tuple, strict=True))
    return TrackAudioFeatures(
        stream_compact=by_name["stream_compact"],
        trajectory=by_name["trajectory"],
        dynamics_16=by_name["dynamics_16"],
        stem_active=by_name["stem_active"],
        global_acoustic=by_name.get("global_acoustic"),
        acoustic_mrl_emb=by_name.get("acoustic_mrl_emb"),
        clap2_l_emb=by_name.get("clap2_l_emb"),
        cf_emb=by_name.get("cf_emb"),
    )


def _blend_track_audio_features(
    refreshed: TrackAudioFeatures,
    frozen: TrackAudioFeatures,
    in_cache_mask: torch.Tensor,
) -> TrackAudioFeatures:
    """Blend `refreshed` (with grad) and `frozen` (detached) per `(B, L)` boolean `in_cache_mask`."""
    def _sel(r: torch.Tensor | None, f: torch.Tensor | None) -> torch.Tensor | None:
        if r is None:
            return None
        if f is None:
            raise ValueError("Frozen fallback catalog missing active audio field required for overflow blend")
        m = in_cache_mask
        while m.ndim < r.ndim:
            m = m.unsqueeze(-1)
        return torch.where(m, r, f.to(device=r.device, dtype=r.dtype).detach())

    return TrackAudioFeatures(
        stream_compact=_sel(refreshed.stream_compact, frozen.stream_compact),  # type: ignore[arg-type]
        trajectory=_sel(refreshed.trajectory, frozen.trajectory),  # type: ignore[arg-type]
        dynamics_16=_sel(refreshed.dynamics_16, frozen.dynamics_16),  # type: ignore[arg-type]
        stem_active=_sel(refreshed.stem_active, frozen.stem_active),  # type: ignore[arg-type]
        global_acoustic=_sel(refreshed.global_acoustic, frozen.global_acoustic),
        acoustic_mrl_emb=_sel(refreshed.acoustic_mrl_emb, frozen.acoustic_mrl_emb),
        clap2_l_emb=_sel(refreshed.clap2_l_emb, frozen.clap2_l_emb),
        cf_emb=_sel(refreshed.cf_emb, frozen.cf_emb),
    )


class TasteGradCacheForwardLossModule(nn.Module):
    """Single-graph `TasteXfmr` gather-from-`Z_leaf` + `TasteXfmrLoss` module (`0` Dynamo graph breaks).

    Holds ZERO catalog buffers (so `state_dict()` never leaks catalog tables). Receives the
    refreshed `[U_static, ...]` leaf tensors explicitly as forward inputs so gradients flow
    cleanly into `Z_leaf` in Pass 2.
    """

    def __init__(
        self,
        taste_model: UserTasteTransformer,
        criterion: TasteXfmrLoss,
        *,
        active_fields: Sequence[str],
    ):
        super().__init__()
        self.taste_model = taste_model
        self.criterion = criterion
        self.active_fields: tuple[str, ...] = tuple(str(f) for f in active_fields)

    def forward(
        self,
        hist_local_idx: torch.Tensor,
        cand_local_idx: torch.Tensor,
        completion_ratio: torch.Tensor,
        play_count: torch.Tensor,
        recency_sec: torch.Tensor,
        delta_prev_sec: torch.Tensor,
        session_boundary: torch.Tensor,
        hist_mask: torch.Tensor,
        pos_mask: torch.Tensor,
        cand_valid_mask: torch.Tensor | None,
        log_q_correction: torch.Tensor | None,
        skip_cand_mask: torch.Tensor | None,
        *z_table_tensors: torch.Tensor,
        rel_age_days: torch.Tensor | None = None,
        prev_is_skip_proxy: torch.Tensor | None = None,
        is_skip_proxy: torch.Tensor | None = None,
        causal_completion_v2: torch.Tensor | None = None,
        completion_is_proxy: bool = False,
    ) -> torch.Tensor:
        table = _table_tuple_to_track_audio_features(z_table_tensors, self.active_fields)
        hist_audio = table.gather_leading(hist_local_idx)
        cand_audio = table.gather_leading(cand_local_idx)
        hist_eng = ImplicitEngagement(
            completion_ratio=completion_ratio,
            play_count=play_count,
            recency_sec=recency_sec,
            delta_prev_sec=delta_prev_sec,
            session_boundary=session_boundary,
            rel_age_days=rel_age_days,
            prev_is_skip_proxy=prev_is_skip_proxy,
            is_skip_proxy=is_skip_proxy,
            causal_completion_v2=causal_completion_v2,
            completion_is_proxy=bool(completion_is_proxy),
        )
        out = self.taste_model(hist_audio, hist_eng, hist_mask, cand_audio=cand_audio)
        loss, _ = self.criterion(
            out,
            pos_mask,
            cand_valid_mask=cand_valid_mask,
            log_q_correction=log_q_correction,
            skip_cand_mask=skip_cand_mask,
            return_metrics=False,
        )
        return loss


# ---------------------------------------------------------------------------
# Stage-1 Acoustic EMA Anchor Loss
# ---------------------------------------------------------------------------


def stage1_anchor_loss(
    z_mb: Mapping[str, torch.Tensor],
    z_ref_mb: Mapping[str, torch.Tensor],
    valid_mask_mb: torch.Tensor,
    *,
    total_valid_count: torch.Tensor,
    include_cf: bool = False,
    global_head_dims: Sequence[int] | None = None,
    center_batch: bool = False,
    head_means: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Micro-batch-invariant Stage-1 acoustic anchor loss strictly zeroed on padded slots.

    Normalizes by `total_valid_count` (count of valid unique tracks across the entire
    `U_static` buffer) so summing across micro-batches equals the exact full-batch mean
    independently of `micro_bs` and `U_static` padding.

    `stream_compact` is a pure-acoustic representation and remains anchored even when
    `include_cf=False` (only `cf_emb` is gated on `include_cf`). When `global_head_dims`
    is provided, each sub-head slice inside `global_acoustic` receives its own cosine
    anchor term rather than a single concatenated cosine.

    Audit3 P0-2: When `center_batch=True` or `head_means` is supplied, centers both `z`
    and `z_ref` (by valid batch mean or running/catalog mean) and re-L2-normalizes before
    cosine comparison so Stage-2 anchoring never locks in a collapsed Stage-1 cone!
    """
    m = valid_mask_mb.to(device=total_valid_count.device, dtype=torch.float32)
    denom = total_valid_count.to(dtype=torch.float32).clamp(min=1.0)
    per_track = torch.zeros_like(m)
    n_terms = 0
    m_sum = m.sum()

    def _maybe_center(
        z_in: torch.Tensor, zr_in: torch.Tensor, key: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if head_means is not None and key in head_means:
            mu = head_means[key].to(device=z_in.device, dtype=torch.float32)
            z_u = F.normalize(z_in, dim=-1, eps=1e-6) - mu
            zr_u = F.normalize(zr_in, dim=-1, eps=1e-6) - mu
            return F.normalize(z_u, dim=-1, eps=1e-6), F.normalize(zr_u, dim=-1, eps=1e-6)
        if center_batch and int(z_in.shape[0]) >= 2:
            w = m.to(device=z_in.device, dtype=torch.float32)
            while w.ndim < z_in.ndim:
                w = w.unsqueeze(-1)
            w_den = m_sum.clamp(min=1.0)
            z_u = F.normalize(z_in, dim=-1, eps=1e-6)
            zr_u = F.normalize(zr_in, dim=-1, eps=1e-6)
            mu_z = (z_u * w).sum(dim=0, keepdim=True) / w_den
            mu_zr = (zr_u * w).sum(dim=0, keepdim=True) / w_den
            return F.normalize(z_u - mu_z, dim=-1, eps=1e-6), F.normalize(zr_u - mu_zr, dim=-1, eps=1e-6)
        return z_in, zr_in

    if "stream_compact" in z_mb and "stream_compact" in z_ref_mb:
        z, zr = _maybe_center(
            F.normalize(z_mb["stream_compact"].float(), dim=-1),
            F.normalize(z_ref_mb["stream_compact"].detach().float(), dim=-1),
            "stream_compact",
        )
        per_track = per_track + (1.0 - (z * zr).sum(dim=-1)).mean(dim=(-2, -1))
        n_terms += 1

    if "global_acoustic" in z_mb and "global_acoustic" in z_ref_mb:
        z = z_mb["global_acoustic"].float()
        zr = z_ref_mb["global_acoustic"].detach().float()
        if global_head_dims is not None:
            dims = [int(d) for d in global_head_dims]
            if not dims or any(d <= 0 for d in dims) or sum(dims) != int(z.shape[-1]):
                raise ValueError(
                    f"global_head_dims {dims} must be positive and sum to global_acoustic dim {int(z.shape[-1])}"
                )
            if tuple(z.shape) != tuple(zr.shape):
                raise ValueError(
                    f"global_acoustic shape mismatch: z={tuple(z.shape)} vs z_ref={tuple(zr.shape)}"
                )
            off = 0
            for hi, d in enumerate(dims):
                zh, zrh = _maybe_center(z[..., off : off + d], zr[..., off : off + d], f"global_head_{hi}")
                per_track = per_track + (1.0 - F.cosine_similarity(zh, zrh, dim=-1, eps=1e-6))
                n_terms += 1
                off += d
        else:
            zc, zrc = _maybe_center(z, zr, "global_acoustic")
            per_track = per_track + (1.0 - F.cosine_similarity(zc, zrc, dim=-1, eps=1e-6))
            n_terms += 1

    if "acoustic_mrl_emb" in z_mb and "acoustic_mrl_emb" in z_ref_mb:
        z, zr = _maybe_center(
            F.normalize(z_mb["acoustic_mrl_emb"].float(), dim=-1),
            F.normalize(z_ref_mb["acoustic_mrl_emb"].detach().float(), dim=-1),
            "acoustic_mrl_emb",
        )
        per_track = per_track + (1.0 - (z * zr).sum(dim=-1))
        n_terms += 1

    if "clap2_l_emb" in z_mb and "clap2_l_emb" in z_ref_mb:
        z, zr = _maybe_center(
            F.normalize(z_mb["clap2_l_emb"].float(), dim=-1),
            F.normalize(z_ref_mb["clap2_l_emb"].detach().float(), dim=-1),
            "clap2_l_emb",
        )
        per_track = per_track + (1.0 - (z * zr).sum(dim=-1))
        n_terms += 1

    if include_cf and "cf_emb" in z_mb and "cf_emb" in z_ref_mb:
        z = F.normalize(z_mb["cf_emb"].float(), dim=-1)
        zr = F.normalize(z_ref_mb["cf_emb"].detach().float(), dim=-1)
        per_track = per_track + (1.0 - (z * zr).sum(dim=-1))
        n_terms += 1

    if "stem_active" in z_mb and "stem_active" in z_ref_mb:
        z = z_mb["stem_active"].float()
        zr = z_ref_mb["stem_active"].detach().float()
        per_track = per_track + F.mse_loss(z, zr, reduction="none").mean(dim=(-2, -1))
        n_terms += 1

    if "dynamics_16" in z_mb and "dynamics_16" in z_ref_mb:
        z = z_mb["dynamics_16"].float()
        zr = z_ref_mb["dynamics_16"].detach().float()
        per_track = per_track + F.smooth_l1_loss(z, zr, beta=0.5, reduction="none").mean(dim=-1)
        n_terms += 1

    if "trajectory" in z_mb and "trajectory" in z_ref_mb:
        z = z_mb["trajectory"].float()
        zr = z_ref_mb["trajectory"].detach().float()
        per_track = per_track + F.smooth_l1_loss(z, zr, beta=0.25, reduction="none").mean(dim=-1)
        n_terms += 1

    if n_terms == 0:
        return denom.new_zeros(())
    per_track = per_track / float(n_terms)
    return (per_track * m).sum() / denom


# ---------------------------------------------------------------------------
# Step 2 V6E1 Representation Regularizers (clap2_l consistency, VICReg, CF KoLeo)
# ---------------------------------------------------------------------------


def clap2_l_chunk_consistency_loss(
    clap2_l_a: torch.Tensor,
    clap2_l_b: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    target_spread: float = 0.15,
    total_valid_count: torch.Tensor | None = None,
) -> torch.Tensor:
    """Excess intra-track Euclidean chunk spread hinge `ReLU(||z_a - z_b||_2 - target_spread)`.

    Uses unit-normalized vectors matching `encoder_v2.distill._chunk_consistency_loss` spread metric
    so `clap2_l` jitter (`0.4868`) is pushed down toward `<= target_spread` (`0.15`).
    """
    vm = valid_mask.to(device=clap2_l_a.device, dtype=torch.bool)
    a_f = torch.where(vm.unsqueeze(-1), clap2_l_a.float(), torch.zeros_like(clap2_l_a.float()))
    b_f = torch.where(vm.unsqueeze(-1), clap2_l_b.float(), torch.zeros_like(clap2_l_b.float()))
    a_n = F.normalize(a_f, dim=-1)
    b_n = F.normalize(b_f, dim=-1)
    spread = torch.sqrt((a_n - b_n).pow(2).sum(dim=-1).clamp(min=0.0) + 1e-8)
    hinge = F.relu(spread - float(target_spread))
    num = (hinge * vm.float()).sum()
    denom = (
        total_valid_count.to(device=clap2_l_a.device, dtype=torch.float32).clamp(min=1.0)
        if total_valid_count is not None
        else vm.float().sum().clamp(min=1.0)
    )
    has_any = vm.any()
    return torch.where(has_any, num / denom, clap2_l_a.new_zeros((), dtype=torch.float32))


def compute_head_mean_norm_loss(
    heads: Mapping[str, torch.Tensor],
    valid_mask: torch.Tensor,
    *,
    head_names: Sequence[str] = ANTI_CONE_HEAD_NAMES,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-head anti-cone mean-norm penalty `mean_h ||mean_{i in valid} unit(z_h[i])||^2`.

    Explicitly penalizes global mean-vector drift (cone collapse) independently of
    `cross_head_vicreg_cov_weight`. Strictly zeroed on padded rows (`valid_mask=False`)
    and returns `(0.0, {h: 0.0})` when fewer than 2 valid tracks are present.
    """
    ref = next(iter(heads.values())) if heads else valid_mask
    zero = ref.new_zeros((), dtype=torch.float32)
    vm = valid_mask.to(device=ref.device, dtype=torch.bool)
    cnt = vm.float().sum()
    has_pair = cnt >= 2.0
    w = vm.float().unsqueeze(-1)
    denom = cnt.clamp(min=1.0)

    mu_norms: dict[str, torch.Tensor] = {}
    sq_sum = zero
    n_heads = 0
    for hname in head_names:
        if hname not in heads:
            continue
        z_f = heads[hname].float()
        z_clean = torch.where(vm.unsqueeze(-1), z_f, torch.zeros_like(z_f))
        z_unit = F.normalize(z_clean, dim=-1)
        mu = (z_unit * w).sum(dim=0) / denom
        mu_sq = torch.where(has_pair, mu.pow(2).sum(), zero)
        mu_norm = torch.where(has_pair, torch.sqrt(mu_sq.clamp(min=0.0) + 1e-12), zero)
        mu_norms[hname] = mu_norm
        sq_sum = sq_sum + mu_sq
        n_heads += 1

    if n_heads == 0:
        return zero, mu_norms
    return sq_sum / float(n_heads), mu_norms


def compute_gradcache_aux_losses(
    z_map: Mapping[str, torch.Tensor],
    valid_mask: torch.Tensor,
    *,
    global_head_order: Sequence[str],
    global_head_dims: Sequence[int],
    cfg: GradCacheCoTrainConfig,
    total_valid_count: torch.Tensor | None = None,
    clap2_l_pair_mb: torch.Tensor | None = None,
    pair_valid_mask_mb: torch.Tensor | None = None,
    total_pair_count: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute optional Step 2 V6E1 auxiliary regularizers on the full Pass-2 `Z_leaf` (`U_static`).

    Computing VICReg covariance and KoLeo nearest-neighbor penalties on the full `U_static`
    Pass-2 leaf table (instead of per Pass-3 micro-batch) avoids ~16x Wishart covariance blowup
    and preserves exact `micro_bs`-invariance with zero extra encoder activation memory.

    Reuses `compute_koleo_loss` and `compute_cross_head_vicreg_loss` from `encoder_v2.distill`
    (single source of truth). All terms default to exact zero when weights are `0.0`.
    """
    ref = next(iter(z_map.values()))
    zero = ref.new_zeros((), dtype=torch.float32)
    vm = valid_mask.to(device=ref.device, dtype=torch.bool)
    denom = (
        total_valid_count.to(device=ref.device, dtype=torch.float32).clamp(min=1.0)
        if total_valid_count is not None
        else vm.float().sum().clamp(min=1.0)
    )
    mb_scale = vm.float().sum() / denom

    out: dict[str, torch.Tensor] = {
        "clap2_l_cons": zero,
        "vicreg_cov": zero,
        "vicreg_var": zero,
        "cf_koleo": zero,
        "cf_var": zero,
        "head_mean_norm": zero,
        "weighted_total": zero,
    }

    want_c2l = float(cfg.clap2_l_chunk_consistency_weight) > 0.0
    want_vic_cov = float(cfg.cross_head_vicreg_cov_weight) > 0.0
    want_vic_var = float(cfg.cross_head_vicreg_var_weight) > 0.0
    want_cf_koleo = float(cfg.cf_koleo_weight) > 0.0
    want_cf_var = float(cfg.cf_var_weight) > 0.0
    want_head_mu = float(cfg.head_mean_norm_weight) > 0.0
    if not (want_c2l or want_vic_cov or want_vic_var or want_cf_koleo or want_cf_var or want_head_mu):
        return out

    heads: dict[str, torch.Tensor] = {}
    if "global_acoustic" in z_map and global_head_order:
        heads = split_global_acoustic_heads(z_map["global_acoustic"], global_head_order, global_head_dims)
    if "clap2_l_emb" not in heads and "clap2_l_emb" in z_map:
        heads["clap2_l_emb"] = z_map["clap2_l_emb"]

    weighted = zero
    if want_c2l and "clap2_l_emb" in heads:
        c2l = heads["clap2_l_emb"]
        if clap2_l_pair_mb is not None:
            pvm = vm if pair_valid_mask_mb is None else (vm & pair_valid_mask_mb.to(device=ref.device, dtype=torch.bool))
            l_c2l = clap2_l_chunk_consistency_loss(
                c2l,
                clap2_l_pair_mb,
                pvm,
                target_spread=float(cfg.clap2_l_chunk_spread_target),
                total_valid_count=total_pair_count if total_pair_count is not None else denom,
            )
            out["clap2_l_cons"] = l_c2l
            weighted = weighted + float(cfg.clap2_l_chunk_consistency_weight) * l_c2l
        elif pair_valid_mask_mb is not None and int(c2l.shape[0]) >= 2 and (int(c2l.shape[0]) % 2 == 0):
            pvm = pair_valid_mask_mb.to(device=ref.device, dtype=torch.bool) & vm[0::2] & vm[1::2]
            l_c2l = clap2_l_chunk_consistency_loss(
                c2l[0::2],
                c2l[1::2],
                pvm,
                target_spread=float(cfg.clap2_l_chunk_spread_target),
                total_valid_count=total_pair_count,
            )
            out["clap2_l_cons"] = l_c2l
            weighted = weighted + float(cfg.clap2_l_chunk_consistency_weight) * l_c2l

    if want_vic_cov or want_vic_var:
        entries: list[tuple[str, torch.Tensor, torch.Tensor]] = [
            (k, t, vm) for k, t in heads.items()
        ]
        if "acoustic_mrl_emb" in z_map:
            entries.append(("acoustic_mrl_emb", z_map["acoustic_mrl_emb"], vm))
        if entries:
            l_cov_raw, l_var_raw = compute_cross_head_vicreg_loss(
                entries,
                cov_weight=float(cfg.cross_head_vicreg_cov_weight),
                var_weight=float(cfg.cross_head_vicreg_var_weight),
                var_gamma=float(cfg.cross_head_vicreg_var_gamma),
            )
            if want_vic_cov:
                l_cov = l_cov_raw * mb_scale
                out["vicreg_cov"] = l_cov
                weighted = weighted + float(cfg.cross_head_vicreg_cov_weight) * l_cov
            if want_vic_var:
                l_var = l_var_raw * mb_scale
                out["vicreg_var"] = l_var
                weighted = weighted + float(cfg.cross_head_vicreg_var_weight) * l_var

    if (want_cf_koleo or want_cf_var) and "cf_emb" in z_map:
        cf_t = z_map["cf_emb"]
        if want_cf_koleo:
            l_kol_raw, _ = compute_koleo_loss(cf_t, vm, eps=float(cfg.cf_koleo_eps))
            l_kol = l_kol_raw * mb_scale
            out["cf_koleo"] = l_kol
            weighted = weighted + float(cfg.cf_koleo_weight) * l_kol
        if want_cf_var:
            _, l_cf_var_raw = compute_cross_head_vicreg_loss(
                [("cf_emb", cf_t, vm)],
                cov_weight=0.0,
                var_weight=float(cfg.cf_var_weight),
                var_gamma=float(cfg.cf_var_gamma),
            )
            l_cf_var = l_cf_var_raw * mb_scale
            out["cf_var"] = l_cf_var
            weighted = weighted + float(cfg.cf_var_weight) * l_cf_var

    if want_head_mu:
        mu_heads = dict(heads)
        if "cf_emb" in z_map:
            mu_heads["cf_emb"] = z_map["cf_emb"]
        if mu_heads:
            l_mu_raw, _ = compute_head_mean_norm_loss(mu_heads, vm)
            l_mu = l_mu_raw * mb_scale
            out["head_mean_norm"] = l_mu
            weighted = weighted + float(cfg.head_mean_norm_weight) * l_mu

    out["weighted_total"] = weighted
    return out


# ---------------------------------------------------------------------------
# RNG State Helpers (for Exact Dropout Parity When `encoder_eval_mode=False`)
# ---------------------------------------------------------------------------


def _capture_device_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.get_rng_state()
    cuda_state: torch.Tensor | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state(device)
    return cpu_state, cuda_state


def _restore_device_rng_state(device: torch.device, state: tuple[torch.Tensor, torch.Tensor | None]) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_state, device)


# ---------------------------------------------------------------------------
# Checkpoint Persistence (v2.3 Encoder + Clean TasteXfmr)
# ---------------------------------------------------------------------------


def assert_no_catalog_buffer_leakage(taste_model: UserTasteTransformer) -> None:
    """Fail-closed check ensuring zero `_cat_*` catalog buffers exist in `taste_model.state_dict()`."""
    raw = getattr(taste_model, "_orig_mod", taste_model)
    leaked = [k for k in raw.state_dict().keys() if "_cat_" in k or k.startswith("_cat")]
    if leaked:
        raise RuntimeError(
            f"Fail-closed checkpoint guard: leaked catalog buffers in UserTasteTransformer state_dict: {leaked}"
        )


def save_cotrain_checkpoints(
    output_dir: str | Path,
    *,
    audio_encoder: EncoderV2Base,
    taste_model: UserTasteTransformer,
    enc_optimizer: torch.optim.Optimizer | None = None,
    taste_optimizer: torch.optim.Optimizer | None = None,
    enc_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    taste_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    enc_ema: UnwrappedModelEMA | CFOnlyModelEMA | None = None,
    taste_ema: TasteModelEMA | None = None,
    step: int = 0,
    tag: str = "best",
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Atomically save both `encoder_cotrain_{tag}.pt` (`v2.3` format) and `tastexfmr_cotrain_{tag}.pt`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_taste = getattr(taste_model, "_orig_mod", taste_model)
    assert_no_catalog_buffer_leakage(raw_taste)
    if taste_ema is not None:
        leaked_ema = [k for k in taste_ema.shadow.keys() if "_cat_" in k or k.startswith("_cat")]
        if leaked_ema:
            raise RuntimeError(
                f"Fail-closed checkpoint guard: leaked catalog buffers in taste_ema.shadow: {leaked_ema}"
            )

    enc_path = save_v2_checkpoint(
        out_dir / f"encoder_cotrain_{tag}.pt",
        model=audio_encoder,
        optimizer=enc_optimizer,
        scheduler=enc_scheduler,
        ema=enc_ema,
        step=int(step),
        stage="cotrain_gradcache",
        extra=extra,
    )
    # `save_taste_checkpoint` requires an optimizer object; supply a no-op dummy if frozen
    eff_taste_opt = taste_optimizer
    if eff_taste_opt is None:
        eff_taste_opt = torch.optim.SGD([torch.zeros(1)], lr=0.0)
    taste_path = save_taste_checkpoint(
        out_dir / f"tastexfmr_cotrain_{tag}.pt",
        model=raw_taste,
        optimizer=eff_taste_opt,
        scheduler=taste_scheduler,
        ema=taste_ema,
        step=int(step),
        extra=extra,
    )
    return enc_path, taste_path


# ---------------------------------------------------------------------------
# Exact 3-Pass `GradCacheCoTrainer`
# ---------------------------------------------------------------------------


def _is_nvidia_cuda(device: torch.device) -> bool:
    """True strictly on NVIDIA CUDA (never ROCm/HIP such as gfx1151)."""
    return device.type == "cuda" and getattr(torch.version, "hip", None) is None


def enable_cuda_tf32_if_nvidia(device: torch.device) -> bool:
    """Enable TF32 matmul/cuDNN fast paths strictly on NVIDIA CUDA (no-op on ROCm/CPU/TPU)."""
    if not _is_nvidia_cuda(device):
        return False
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    return True


def configure_cuda_encoder_attn_impl(
    audio_encoder: EncoderV2Base,
    attn_impl: str,
    device: torch.device,
) -> str:
    """Configure `DiffV2Attention.attn_impl` (`auto` -> `sdpa` on NVIDIA CUDA, else preserve ckpt).

    On NVIDIA CUDA (A100/H100/L4), `sdpa` routes DiffV2 to Flash/cuDNN SDPA (O(T) HBM, zero
    materialized `(B, 2H, T, T)` fp32 softmax) while remaining mathematically equivalent to
    `diff_fused_math`. TPU/ROCm/CPU retain the checkpoint's setting unless overridden explicitly.
    """
    raw_enc = getattr(audio_encoder, "_orig_mod", audio_encoder)
    mode = str(attn_impl)
    cur = str(getattr(raw_enc.cfg, "attn_impl", "diff_fused_math"))
    if mode == "auto":
        target = "sdpa" if _is_nvidia_cuda(device) else cur
    elif mode in ("sdpa", "diff_fused_math"):
        target = mode
    else:
        raise ValueError(f"Unsupported attn_impl={attn_impl!r}; expected 'auto', 'sdpa', or 'diff_fused_math'")
    if target != cur:
        raw_enc.cfg.attn_impl = target
    for blk in getattr(raw_enc, "layers", ()):
        attn = getattr(blk, "attn", None)
        if attn is not None and hasattr(attn, "attn_impl"):
            attn.attn_impl = target
    return target


def should_allow_torch_compile(enable_compile: bool, device: torch.device) -> bool:
    """Explicit ROCm/HIP (`gfx1151`) and XLA safety guard for `torch.compile`."""
    if not enable_compile or not hasattr(torch, "compile"):
        return False
    if is_xla_device(device):
        return False
    # Strictly forbid torch.compile whenever torch.version.hip is set (ROCm gfx1151).
    if getattr(torch.version, "hip", None) is not None:
        return False
    return True


def compute_active_subcrop_range(
    n_frames: int,
    *,
    subcrop_t: int,
    subcrop_frac: float,
    step: int,
    total_steps: int,
    frames_per_token: int = 6,
) -> tuple[int, int] | None:
    """Deterministic contiguous center sub-crop `(start_frame, end_frame)` or `None` for full input.

    Returns a token-aligned center crop of `subcrop_t` tokens (`subcrop_t * frames_per_token`
    frames) for the first `floor(subcrop_frac * total_steps)` steps, then transitions cleanly
    to `None` (full `n_frames`, e.g. `T=240`) for the cooldown tail. Zero randomness preserves
    100% deterministic `can_cache_frozen_prefix` caching.
    """
    nf = int(n_frames)
    st = int(subcrop_t)
    sf = float(subcrop_frac)
    fpt = max(1, int(frames_per_token))
    ts = int(total_steps)
    if st <= 0 or sf <= 0.0 or ts <= 0:
        return None
    cutoff = int(math.floor(sf * float(ts)))
    if int(step) >= cutoff:
        return None
    target_frames = st * fpt
    if target_frames <= 0 or target_frames >= nf:
        return None
    start = ((nf - target_frames) // (2 * fpt)) * fpt
    return (start, start + target_frames)


def round_u_to_micro_bs(n_unique: int, *, micro_bs: int, u_max: int) -> int:
    """Round unique-track count `U` up to the nearest `micro_bs` multiple clamped to `[micro_bs, u_max]`."""
    mb = max(1, int(micro_bs))
    cap = max(mb, int(u_max))
    if int(n_unique) <= 0:
        return min(mb, cap)
    rounded = ((int(n_unique) + mb - 1) // mb) * mb
    return min(max(mb, rounded), cap)


def resolve_pack_hist_mask(batch: Mapping[str, Any]) -> torch.Tensor | None:
    """Return union of `hist_mask` and `causal_hist_mask` so k_causal>1 never remaps valid tracks to pad_slot."""
    hm = batch.get("hist_mask")
    chm = batch.get("causal_hist_mask")
    if chm is None:
        return hm
    if hm is None:
        return chm
    return hm.to(dtype=torch.bool) | chm.to(dtype=torch.bool)


def count_unique_active_tracks(
    hist_item_idx: torch.Tensor,
    cand_item_idx: torch.Tensor,
    *,
    hist_mask: torch.Tensor | None = None,
    cand_valid_mask: torch.Tensor | None = None,
    extra_item_idx: torch.Tensor | None = None,
    extra_valid_mask: torch.Tensor | None = None,
) -> int:
    """Count unique active catalog IDs across `hist_item_idx`, `cand_item_idx`, and optional `extra_item_idx`."""
    h_np = hist_item_idx.detach().cpu().numpy()
    c_np = cand_item_idx.detach().cpu().numpy()
    act_h = h_np[hist_mask.detach().cpu().numpy().astype(bool)] if hist_mask is not None else h_np.reshape(-1)
    if cand_valid_mask is not None:
        cm_np = cand_valid_mask.detach().cpu().numpy().astype(bool)
        act_c = c_np[cm_np.any(axis=0)] if (c_np.ndim == 1 and cm_np.ndim == 2) else c_np[cm_np]
    else:
        act_c = c_np.reshape(-1)
    parts = [act_h, act_c]
    if extra_item_idx is not None:
        ex_np = extra_item_idx.detach().cpu().numpy()
        if extra_valid_mask is not None:
            exm_np = extra_valid_mask.detach().cpu().numpy().astype(bool)
            parts.append(ex_np[exm_np])
        else:
            parts.append(ex_np.reshape(-1))
    if all(p.size == 0 for p in parts):
        return 0
    return int(np.unique(np.concatenate(parts, axis=0)).size)


def resolve_effective_u_cap(
    n_unique_total: int,
    *,
    u_static: int,
    micro_bs: int,
    dynamic_u_bucket: bool,
    device: torch.device,
) -> int:
    """Use dynamic `micro_bs`-rounded `U` on NVIDIA CUDA; keep static `u_static` on XLA/TPU/ROCm."""
    if not dynamic_u_bucket or not _is_nvidia_cuda(device):
        return int(u_static)
    return round_u_to_micro_bs(int(n_unique_total), micro_bs=int(micro_bs), u_max=int(u_static))


def _maybe_compile_encoder_mb(
    mod: nn.Module,
    *,
    enable_compile: bool,
    compile_mode: str,
    compile_backend: str | None,
    device: torch.device,
) -> nn.Module:
    if not should_allow_torch_compile(enable_compile, device):
        return mod
    eff_backend = compile_backend
    if eff_backend is None and is_tpu_device(device):
        eff_backend = "tpu"
    if eff_backend is not None:
        return torch.compile(mod, backend=str(eff_backend), dynamic=False)
    return torch.compile(mod, mode=str(compile_mode), dynamic=False)


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif is_tpu_device(device):
        tpu_sync(wait=True)
    elif is_xla_device(device):
        xla_sync(wait=True)


def _compute_grad_norm_no_clip(
    params: Sequence[torch.nn.Parameter],
    ref_tensor: torch.Tensor,
) -> torch.Tensor:
    """Compute exact L2 norm of parameter gradients as a single device scalar without mutating `.grad`."""
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return ref_tensor.detach().new_zeros((), dtype=torch.float32)
    if not is_xla_device(grads[0].device) and hasattr(torch, "_foreach_norm"):
        norms = torch._foreach_norm(grads, 2.0)
        sq_sum = torch.stack([(n.float() * n.float()) for n in norms]).sum()
        return torch.sqrt(sq_sum)
    sq_norms = torch.stack([(g.float() * g.float()).sum() for g in grads])
    return torch.sqrt(sq_norms.sum())


def estimate_cotrain_step_flops_breakdown(
    audio_encoder: EncoderV2Base,
    taste_model: UserTasteTransformer,
    *,
    u_static: int,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    seq_len: int = 240,
    n_pair_tracks: int = 0,
    unfreeze_blocks: int | None = None,
    include_cf: bool = True,
    frozen_prefix_cached: bool = False,
) -> dict[str, float]:
    """Honest analytical FLOP breakdown per 3-pass `GradCache` step (single source of truth).

    Fixes the `#622` v1 `1.613x` FLOP overcount where Pass 3 blindly counted `3x` fwd+bwd on all
    12 blocks even when `layers[0..9]` + `stem` had `requires_grad=False` and omitted `cf_branch`.
    Also returns `legacy_step_flops` for apples-to-apples comparison against `#622` v1 (`25.99%`).
    """
    raw_enc = getattr(audio_encoder, "_orig_mod", audio_encoder)
    raw_taste = getattr(taste_model, "_orig_mod", taste_model)
    cfg = raw_enc.cfg
    U = int(u_static)
    T = int(seq_len)

    # Evaluate both stage1 and stage2 with `with_teacher_heads=False` since GradCache runs
    # `return_teacher=False`; otherwise subtracting stage1 (with teacher heads) from stage2
    # (without teacher heads) undercounts `fwd_cf` (by ~5% when `with_teacher_heads=True`).
    cfg_no_teacher = copy.copy(cfg)
    cfg_no_teacher.with_teacher_heads = False
    enc_stage1_fb = float(
        estimate_encoder_v2_base_step_flops(
            cfg_no_teacher,
            U,
            seq_len=T,
            active_drop_ratio=0.0,
            stage="stage1",
            include_grad_checkpoint_recompute=False,
        )
    )
    fwd_trunk = enc_stage1_fb / 3.0
    if include_cf:
        enc_stage2 = float(
            estimate_encoder_v2_base_step_flops(
                cfg_no_teacher,
                U,
                seq_len=T,
                active_drop_ratio=0.0,
                stage="stage2",
                include_grad_checkpoint_recompute=False,
            )
        )
        fwd_cf = max(0.0, (enc_stage2 - fwd_trunk) / 3.0)
    else:
        fwd_cf = 0.0

    # Compute exact per-block & stem forward FLOPs matching `estimate_encoder_v2_base_step_flops`
    D = int(cfg.d_model)
    H = int(cfg.n_heads)
    Hkv = int(cfg.n_kv_heads or H)
    Dh = D // H
    ffn = int(cfg.ffn_dim)
    k_conv = int(cfg.conv_kernel)
    T_frames = T * 6
    if getattr(cfg, "stem_type", "legacy") == "mxu_patch":
        in_c = cfg.n_mels_mid + cfg.n_mels_side + cfg.n_cqt_bins + cfg.n_energy_feats
        patch_dim = 8 * in_c
        stem_ffn = int(getattr(cfg, "stem_ffn_dim", 2048))
        fwd_stem = 2.0 * U * T * (patch_dim * D + 3 * D * D + 3 * D * stem_ffn)
    else:
        c1 = max(8, cfg.stem_c2d // 2)
        c2 = cfg.stem_c2d
        ca = cfg.stem_c_aux
        fwd_stem = 2.0 * U * (1 * c1 * 3 * 5 * 48 * (T_frames // 2) + c1 * c2 * 3 * 5 * 16 * T)
        fwd_stem += 2.0 * U * (1 * c1 * 3 * 5 * 42 * (T_frames // 2) + c1 * c2 * 3 * 5 * 14 * T)
        aux_in = cfg.n_mels_side + cfg.n_energy_feats
        fwd_stem += 2.0 * U * (aux_in * ca * 5 * (T_frames // 2) + ca * ca * 5 * T)
        fwd_stem += 2.0 * U * T * ((16 + 14) * c2 + ca) * D
    fwd_early = float(int(cfg.n_early_layers)) * 2.0 * U * T * (D * k_conv + 3 * D * int(cfg.early_ffn_dim))
    attn_proj = D * (2 * H * Dh + 2 * Hkv * Dh + Hkv * Dh + H + D)
    attn_qk_av = 4.0 * H * T * T * Dh
    one_blk_fwd = 2.0 * U * (T * attn_proj + attn_qk_av + T * (3 * D * ffn))
    eff_u = int(getattr(cfg, "effective_upper_layers", cfg.n_layers))
    n_layers_tot = max(1, int(getattr(cfg, "n_layers", 1)))

    if unfreeze_blocks is None or int(unfreeze_blocks) < 0 or int(unfreeze_blocks) >= n_layers_tot:
        n_frozen_blks = 0
        fwd_frozen = 0.0
    elif int(unfreeze_blocks) == 0:
        n_frozen_blks = eff_u
        fwd_frozen = fwd_trunk
    else:
        n_frozen_blks = max(0, eff_u - min(int(unfreeze_blocks), eff_u))
        fwd_frozen = fwd_stem + fwd_early + float(n_frozen_blks) * one_blk_fwd

    fwd_trainable_trunk = max(0.0, fwd_trunk - fwd_frozen)
    fwd_enc_total = fwd_trunk + fwd_cf
    pass1_flops = fwd_enc_total
    pair_scale = (float(int(n_pair_tracks)) / float(max(U, 1))) if int(n_pair_tracks) > 0 else 0.0
    pair_flops = pair_scale * fwd_enc_total
    taste_fb = float(
        estimate_taste_xfmr_step_flops(
            raw_taste.cfg,
            batch_size=int(batch_size),
            hist_len=int(hist_len),
            n_candidates=int(n_candidates),
            n_params=sum(p.numel() for p in raw_taste.parameters()),
        )
    )
    if unfreeze_blocks is not None and int(unfreeze_blocks) == 0:
        # Only readout + cf_branch (approx) run backward; trunk stays frozen
        frozen_recompute_flops = 0.0 if frozen_prefix_cached else fwd_frozen
        pass3_flops = frozen_recompute_flops + 3.0 * fwd_cf
    else:
        frozen_recompute_flops = 0.0 if frozen_prefix_cached else fwd_frozen
        pass3_flops = frozen_recompute_flops + 3.0 * (fwd_trainable_trunk + fwd_cf)

    total_hw_flops = pass1_flops + pair_flops + taste_fb + pass3_flops
    # Non-redundant model FLOPs (minimum forward+backward of active trainable layers + 1x frozen + taste)
    model_flops = (
        (fwd_frozen if n_frozen_blks > 0 else 0.0)
        + 3.0 * (fwd_trainable_trunk + fwd_cf)
        + taste_fb
    )
    legacy_pair = (
        float(
            estimate_encoder_v2_base_step_flops(
                cfg,
                int(n_pair_tracks),
                seq_len=T,
                active_drop_ratio=0.0,
                stage="stage1",
                include_grad_checkpoint_recompute=False,
            )
        )
        / 3.0
        if int(n_pair_tracks) > 0
        else 0.0
    )
    legacy_step_flops = (enc_stage1_fb / 3.0) + legacy_pair + taste_fb + enc_stage1_fb
    return {
        "pass1_flops": pass1_flops,
        "pair_flops": pair_flops,
        "pass2_taste_flops": taste_fb,
        "pass3_flops": pass3_flops,
        "frozen_recompute_flops": frozen_recompute_flops,
        "fwd_frozen_flops": fwd_frozen,
        "fwd_trainable_trunk_flops": fwd_trainable_trunk,
        "fwd_cf_flops": fwd_cf,
        "total_hw_flops": total_hw_flops,
        "model_flops": model_flops,
        "legacy_step_flops": legacy_step_flops,
    }


def estimate_cotrain_step_flops(
    audio_encoder: EncoderV2Base,
    taste_model: UserTasteTransformer,
    *,
    u_static: int,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    seq_len: int = 240,
    n_pair_tracks: int = 0,
    unfreeze_blocks: int | None = None,
    include_cf: bool = True,
    frozen_prefix_cached: bool = False,
) -> float:
    """Honest executed FLOPs per 3-pass `GradCache` step reusing repo single-source-of-truth estimators."""
    return float(
        estimate_cotrain_step_flops_breakdown(
            audio_encoder,
            taste_model,
            u_static=u_static,
            batch_size=batch_size,
            hist_len=hist_len,
            n_candidates=n_candidates,
            seq_len=seq_len,
            n_pair_tracks=n_pair_tracks,
            unfreeze_blocks=unfreeze_blocks,
            include_cf=include_cf,
            frozen_prefix_cached=frozen_prefix_cached,
        )["total_hw_flops"]
    )


def estimate_gradcache_peak_vram_gib(
    audio_encoder: EncoderV2Base,
    taste_model: UserTasteTransformer,
    *,
    u_static: int,
    micro_bs: int,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    unfreeze_blocks: int = 2,
    use_bf16: bool = True,
    has_ref_encoder: bool = False,
    n_channels: int = 128,
    n_frames: int = 240,
    aux_dim: int = 16,
    use_u8_frontend: bool = True,
    cache_frozen_prefix: bool = False,
    guard_deferred_prealloc: bool = False,
    seq_len: int | None = None,
) -> dict[str, float]:
    """Conservative analytical peak VRAM estimate (GiB) for 3-pass `GradCache` co-training.

    Calibrated against the measured `#622` v1 `A100-SXM4-40GB` run (`17.237 GiB` peak VRAM
    at `total_enc=234.8M, trainable_enc=63.8M, taste=11.3M, bf16=True, u_static=1280, micro_bs=64,
    batch_size=16, hist_len=64, n_candidates=64, unfreeze_blocks=2`).
    """
    gib = float(1024 ** 3)
    raw_enc = getattr(audio_encoder, "_orig_mod", audio_encoder)
    raw_taste = getattr(taste_model, "_orig_mod", taste_model)
    enc_cfg = raw_enc.cfg
    t_cfg = raw_taste.cfg

    total_enc_params = sum(p.numel() for p in raw_enc.parameters())
    trainable_enc_params = sum(p.numel() for p in raw_enc.parameters() if p.requires_grad)
    if trainable_enc_params == 0:
        n_layers = max(1, int(getattr(enc_cfg, "n_layers", 12)))
        est_frac = min(1.0, (max(0, int(unfreeze_blocks)) + 1.2) / float(n_layers))
        trainable_enc_params = int(total_enc_params * est_frac)
    taste_params = sum(p.numel() for p in raw_taste.parameters())

    enc_weights_gib = float(total_enc_params * 4) / gib
    enc_opt_grad_ema_gib = float(trainable_enc_params * (4 + 8 + 4)) / gib
    taste_all_gib = float(taste_params * (4 + 4 + 8 + 4)) / gib
    ref_enc_gib = enc_weights_gib if has_ref_encoder else 0.0

    # Static buffers for `U_static`: frontend inputs + `Z_leaf`, `G_z`, `Z_ref` in fp32
    fe_elem_b = 1 if use_u8_frontend else 2
    fe_bytes_per_track = int(n_channels) * int(n_frames) * (fe_elem_b + 2) + int(n_frames) * int(aux_dim) * 2
    z_dims_per_track = (
        int(t_cfg.n_streams) * int(t_cfg.temporal_k) * int(t_cfg.compact_dim)
        + int(t_cfg.trajectory_dim)
        + int(t_cfg.dynamics_dim)
        + int(t_cfg.n_stems_gate) * 3
        + int(t_cfg.global_acoustic_dim)
        + int(t_cfg.acoustic_mrl_dim)
        + int(getattr(t_cfg, "clap2_l_dim", 0))
        + int(t_cfg.cf_dim)
    )
    z_bytes_per_track = 3 * z_dims_per_track * 4
    static_buf_gib = float(int(u_static) * (fe_bytes_per_track + z_bytes_per_track)) / gib

    # Pass 3 micro-batched AudioEncoder activations (linear in micro_bs, scaled by unfrozen depth & dtype).
    # Use transformer token length `eff_seq` (e.g. 240), NOT raw frontend frames (e.g. 1440).
    eff_seq = (
        int(seq_len)
        if seq_len is not None
        else (max(1, int(n_frames) // 6) if int(n_frames) > 512 else max(1, int(n_frames)))
    )
    enc_d = int(getattr(enc_cfg, "d_model", 768))
    enc_heads = int(getattr(enc_cfg, "n_heads", 12))
    enc_dtype_b = 2.0 if use_bf16 else 4.0
    n_active_blocks = max(1, int(unfreeze_blocks)) + 3  # unfrozen blocks + readout cross-attn heads
    enc_act_per_track = (
        float(n_active_blocks)
        * (
            float(eff_seq) * float(enc_d) * 14.0
            + float(enc_heads) * float(eff_seq) * float(eff_seq) * 2.5
        )
        * enc_dtype_b
    )
    # Conservative calibration factor (4.10x) matching measured #622 v1 A100-40GB peak (17.24 GiB)
    # including diff_fused_math fp32 intermediates, cf_side_adapter, and 6 readout cross-attn heads.
    enc_pass3_act_gib = (float(int(micro_bs)) * enc_act_per_track * 4.10) / gib

    # Pass 2 TasteXfmr activations (linear in B, quadratic in hist_len)
    t_d = int(t_cfg.d_model)
    t_sec_d = int(t_cfg.d_section)
    t_heads = int(t_cfg.n_heads)
    t_layers = max(1, int(t_cfg.n_layers) + int(getattr(t_cfg, "n_pos_cross_layers", 0)))
    t_tokens = int(t_cfg.n_streams) * int(t_cfg.temporal_k)
    t_dtype_b = 2.0 if use_bf16 else 4.0
    sec_bytes = float(batch_size) * float(hist_len) * float(t_tokens) * float(t_sec_d) * t_dtype_b * 3.0
    xf_bytes = float(batch_size) * float(hist_len + n_candidates) * float(t_d) * t_dtype_b * float(t_layers) * 14.0
    attn_bytes = float(batch_size) * float(t_heads) * float(hist_len * hist_len) * t_dtype_b * float(t_layers) * 4.0
    taste_pass2_act_gib = (sec_bytes + xf_bytes + attn_bytes) / gib

    frozen_prefix_cache_gib = 0.0
    if cache_frozen_prefix:
        n_layers_tot = len(getattr(raw_enc, "layers", ()))
        s_idx = max(0, n_layers_tot - min(max(0, int(unfreeze_blocks)), n_layers_tot))
        if s_idx > 0:
            frozen_prefix_cache_gib = estimate_frozen_prefix_cache_gib(
                raw_enc,
                u_static=int(u_static),
                start_idx=s_idx,
                seq_len=eff_seq,
                use_bf16=use_bf16,
            )
    guard_buf_gib = (
        float((trainable_enc_params + taste_params) * (4 + 8 + 4)) / gib
        if guard_deferred_prealloc
        else 0.0
    )

    cuda_overhead_gib = 2.0
    subtotal_gib = (
        enc_weights_gib
        + enc_opt_grad_ema_gib
        + taste_all_gib
        + ref_enc_gib
        + static_buf_gib
        + frozen_prefix_cache_gib
        + guard_buf_gib
        + enc_pass3_act_gib
        + taste_pass2_act_gib
        + cuda_overhead_gib
    )
    # Peak is max(Pass2, Pass3) in practice; summing both + 1.10x fragmentation margin stays conservative
    est_peak_gib = subtotal_gib * 1.10
    return {
        "enc_weights_gib": round(enc_weights_gib, 3),
        "enc_opt_grad_ema_gib": round(enc_opt_grad_ema_gib, 3),
        "taste_all_gib": round(taste_all_gib, 3),
        "ref_enc_gib": round(ref_enc_gib, 3),
        "static_buf_gib": round(static_buf_gib, 3),
        "frozen_prefix_cache_gib": round(frozen_prefix_cache_gib, 3),
        "guard_buf_gib": round(guard_buf_gib, 3),
        "enc_pass3_act_gib": round(enc_pass3_act_gib, 3),
        "taste_pass2_act_gib": round(taste_pass2_act_gib, 3),
        "cuda_overhead_gib": round(cuda_overhead_gib, 3),
        "est_peak_vram_gib": round(est_peak_gib, 3),
    }


class GradCacheCoTrainer:
    """Mathematically exact 3-pass `GradCache` co-trainer for `TasteXfmr -> AudioEncoder`."""

    def __init__(
        self,
        audio_encoder: EncoderV2Base,
        taste_model: UserTasteTransformer,
        frontend_store: AlignedFrontendStore | InMemoryFrontendStore,
        cfg: GradCacheCoTrainConfig | None = None,
        *,
        loss_cfg: TasteLossConfig | None = None,
        device: torch.device | str = "cpu",
        frozen_catalog_store: CatalogAudioStore | None = None,
        ref_audio_encoder: EncoderV2Base | None = None,
        ref_catalog_store: CatalogAudioStore | None = None,
        pair_frontend_store: AlignedFrontendStore | InMemoryFrontendStore | None = None,
        clap2_l_pair_table: np.ndarray | torch.Tensor | None = None,
        clap2_l_pair_valid_table: np.ndarray | torch.Tensor | None = None,
        configure_unfreezing: bool = True,
        use_ema: bool = True,
        est_batch_size: int = 16,
        est_hist_len: int = 128,
        est_n_candidates: int = 64,
    ):
        self.cfg = cfg if cfg is not None else GradCacheCoTrainConfig()
        self.device = torch.device(device)
        self.audio_encoder = audio_encoder.to(self.device)
        self.taste_model = taste_model.to(self.device)
        self.frontend_store = frontend_store
        self.pair_frontend_store = pair_frontend_store
        self.clap2_l_pair_table = clap2_l_pair_table
        self.clap2_l_pair_valid_table = clap2_l_pair_valid_table
        if self.clap2_l_pair_table is not None and int(self.clap2_l_pair_table.shape[0]) != int(self.frontend_store.n_items):
            raise ValueError(
                f"clap2_l_pair_table rows={self.clap2_l_pair_table.shape[0]} != "
                f"frontend_store.n_items={self.frontend_store.n_items}"
            )
        if self.clap2_l_pair_valid_table is not None and int(self.clap2_l_pair_valid_table.shape[0]) != int(self.frontend_store.n_items):
            raise ValueError(
                f"clap2_l_pair_valid_table rows={self.clap2_l_pair_valid_table.shape[0]} != "
                f"frontend_store.n_items={self.frontend_store.n_items}"
            )
        self.frozen_catalog_store = frozen_catalog_store
        self.ref_catalog_store = ref_catalog_store
        self.ref_audio_encoder = ref_audio_encoder.to(self.device).eval() if ref_audio_encoder is not None else None
        if self.ref_audio_encoder is not None:
            for p in self.ref_audio_encoder.parameters():
                p.requires_grad = False

        self.global_head_order: tuple[str, ...] = resolve_global_acoustic_head_order(
            self.taste_model.cfg, self.audio_encoder
        )
        self.global_head_dims: tuple[int, ...] = get_global_head_dims(
            self.audio_encoder, self.global_head_order
        )
        self.active_fields: tuple[str, ...] = resolve_active_audio_fields(
            self.taste_model.cfg, self.audio_encoder
        )
        self.criterion = TasteXfmrLoss(loss_cfg if loss_cfg is not None else TasteLossConfig()).to(self.device)

        if configure_unfreezing:
            self.unfreeze_report = configure_gradcache_encoder_unfreezing(
                self.audio_encoder,
                unfreeze_blocks=self.cfg.encoder_unfreeze_blocks,
                unfreeze_readout_heads=self.cfg.unfreeze_readout_heads,
                include_global_heads="global_acoustic" in self.active_fields,
                include_clap2_l=("clap2_l_emb" in self.global_head_order) or ("clap2_l_emb" in self.active_fields),
                include_acoustic_mrl="acoustic_mrl_emb" in self.active_fields,
                include_cf="cf_emb" in self.active_fields,
                unfreeze_cf_branch=self.cfg.unfreeze_cf_branch,
                strip_untrained_trajectory=self.cfg.strip_untrained_trajectory,
            )
        else:
            if hasattr(self.audio_encoder, "exit_stage2_frozen_trunk"):
                self.audio_encoder.exit_stage2_frozen_trunk()
            if hasattr(self.audio_encoder, "set_drop_ratio"):
                self.audio_encoder.set_drop_ratio(0.0)
            self.unfreeze_report = {
                "trainable_audio_params": sum(p.numel() for p in self.audio_encoder.parameters() if p.requires_grad),
                "total_audio_params": sum(p.numel() for p in self.audio_encoder.parameters()),
            }

        if self.cfg.freeze_tastexfmr:
            for p in self.taste_model.parameters():
                p.requires_grad = False

        self.use_bf16 = bool(self.cfg.use_bf16) and self.device.type in ("cuda", "tpu", "xla", "cpu")
        self.amp_dev = amp_device_type(self.device)
        self.eff_attn_impl: str = configure_cuda_encoder_attn_impl(
            self.audio_encoder, self.cfg.attn_impl, self.device
        )

        # Enforce eval mode before checking drop_ratio/frozen-prefix eligibility
        if self.cfg.encoder_eval_mode:
            self.audio_encoder.eval()
        else:
            self.audio_encoder.train()

        # Resolve deterministic frozen-prefix caching (eliminates frozen stem+block recompute in Pass 3)
        pref_mode = str(self.cfg.cache_frozen_prefix)
        can_pref, pref_start_idx, pref_reason = can_cache_frozen_prefix(self.audio_encoder, self.cfg)
        self.frozen_prefix_start_idx: int = pref_start_idx
        self.use_frozen_prefix_cache: bool = False
        self.frozen_prefix_reason: str = pref_reason
        if pref_mode == "off":
            self.frozen_prefix_reason = "disabled_by_config"
        elif pref_mode == "on":
            if not can_pref:
                raise ValueError(
                    f"Fail-closed: cache_frozen_prefix='on' is ineligible ({pref_reason})"
                )
            self.use_frozen_prefix_cache = True
        else:  # "auto"
            if can_pref and self.device.type == "cuda" and torch.cuda.is_available():
                n_f_est = int(getattr(self.frontend_store, "n_frames", 1440))
                seq_len_est = max(1, n_f_est // 6) if n_f_est > 512 else max(1, n_f_est)
                vram_with_pref = estimate_gradcache_peak_vram_gib(
                    self.audio_encoder,
                    self.taste_model,
                    u_static=int(self.cfg.u_static),
                    micro_bs=int(self.cfg.micro_bs),
                    batch_size=int(est_batch_size),
                    hist_len=int(est_hist_len),
                    n_candidates=int(est_n_candidates),
                    unfreeze_blocks=int(self.cfg.encoder_unfreeze_blocks),
                    use_bf16=self.use_bf16,
                    has_ref_encoder=(self.ref_audio_encoder is not None),
                    n_channels=int(getattr(self.frontend_store, "n_channels", 240)),
                    n_frames=int(getattr(self.frontend_store, "n_frames", 1440)),
                    aux_dim=int(getattr(self.frontend_store, "aux_dim", 4)),
                    use_u8_frontend=bool(self.frontend_store.use_u8),
                    cache_frozen_prefix=True,
                    guard_deferred_prealloc=bool(self.cfg.guard_deferred_prealloc),
                    seq_len=seq_len_est,
                )["est_peak_vram_gib"]
                dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
                total_vram_gib = float(torch.cuda.get_device_properties(dev_idx).total_memory) / float(1024 ** 3)
                if vram_with_pref <= 0.85 * total_vram_gib:
                    self.use_frozen_prefix_cache = True
                    self.frozen_prefix_reason = f"auto_enabled_vram_{vram_with_pref:.1f}/{total_vram_gib:.1f}GiB"
                else:
                    self.frozen_prefix_reason = f"auto_disabled_vram_{vram_with_pref:.1f}/{total_vram_gib:.1f}GiB"
            elif can_pref:
                self.frozen_prefix_reason = f"auto_disabled_device_{self.device.type}"

        self.encoder_mb_raw = EncoderMicroBatchForward(
            self.audio_encoder,
            active_fields=self.active_fields,
            use_u8=bool(self.frontend_store.use_u8),
            use_bf16=self.use_bf16,
            amp_dev=self.amp_dev,
            global_head_order=self.global_head_order,
        )
        self.encoder_mb_mod: nn.Module = _maybe_compile_encoder_mb(
            self.encoder_mb_raw,
            enable_compile=self.cfg.use_compile,
            compile_mode=self.cfg.compile_mode,
            compile_backend=self.cfg.compile_backend,
            device=self.device,
        )

        self.encoder_prefix_raw: EncoderFrozenPrefixForward | None = None
        self.encoder_prefix_mod: nn.Module | None = None
        self.encoder_suffix_raw: EncoderTrainableSuffixForward | None = None
        self.encoder_suffix_mod: nn.Module | None = None
        self._frozen_prefix_buf: torch.Tensor | None = None
        if self.use_frozen_prefix_cache:
            self.encoder_prefix_raw = EncoderFrozenPrefixForward(
                self.audio_encoder,
                start_idx=self.frozen_prefix_start_idx,
                use_u8=bool(self.frontend_store.use_u8),
                use_bf16=self.use_bf16,
                amp_dev=self.amp_dev,
            )
            self.encoder_prefix_mod = _maybe_compile_encoder_mb(
                self.encoder_prefix_raw,
                enable_compile=self.cfg.use_compile,
                compile_mode=self.cfg.compile_mode,
                compile_backend=self.cfg.compile_backend,
                device=self.device,
            )
            self.encoder_suffix_raw = EncoderTrainableSuffixForward(
                self.audio_encoder,
                start_idx=self.frozen_prefix_start_idx,
                active_fields=self.active_fields,
                use_bf16=self.use_bf16,
                amp_dev=self.amp_dev,
                global_head_order=self.global_head_order,
            )
            self.encoder_suffix_mod = _maybe_compile_encoder_mb(
                self.encoder_suffix_raw,
                enable_compile=self.cfg.use_compile,
                compile_mode=self.cfg.compile_mode,
                compile_backend=self.cfg.compile_backend,
                device=self.device,
            )

        self.taste_step_raw = TasteGradCacheForwardLossModule(
            self.taste_model,
            self.criterion,
            active_fields=self.active_fields,
        )
        allow_taste_compile = (
            should_allow_torch_compile(bool(self.cfg.use_compile), self.device)
            and not bool(self.cfg.dynamic_u_bucket)
        )
        if bool(self.cfg.use_compile) and not allow_taste_compile:
            if bool(self.cfg.dynamic_u_bucket):
                log.info(
                    "Keeping taste_step_mod eager when dynamic_u_bucket=True to prevent per-bucket "
                    "Dynamo recompiles / CUDAGraph thrashing on dynamic dim-0 z_leaf "
                    "(fixed-shape micro_bs encoder modules remain compiled)."
                )
            else:
                log.warning(
                    "torch.compile disabled by safety guard (device=%s, torch.version.hip=%s)",
                    self.device,
                    getattr(torch.version, "hip", None),
                )
        self.taste_compile_enabled: bool = allow_taste_compile
        self.taste_step_mod: nn.Module = maybe_compile_taste_module(
            self.taste_step_raw,
            enable_compile=allow_taste_compile,
            compile_mode=self.cfg.compile_mode,
            backend=self.cfg.compile_backend,
            device=self.device,
        )

        # Lazily allocated rollback buffers for zero-sync deferred NaN guard (avoids ~1.5 GiB/step clone churn)
        self._guard_param_bufs: dict[int, torch.Tensor] = {}
        self._guard_opt_bufs: dict[tuple[int, str], torch.Tensor] = {}
        self._guard_ema_bufs: dict[tuple[int, str], torch.Tensor] = {}
        self._guard_zero_scalars: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        # Optimizers & schedulers
        enc_groups = build_encoder_layerwise_param_groups(
            self.audio_encoder,
            base_lr=self.cfg.encoder_lr,
            lr_decay=self.cfg.encoder_lr_decay,
            weight_decay=self.cfg.encoder_weight_decay,
        )
        if self.cfg.cautious_wd:
            convert_param_groups_to_cautious_wd(enc_groups)
        self.enc_trainable_params: list[torch.nn.Parameter] = [
            p for g in enc_groups for p in g["params"]
        ]
        use_fused_adamw = self.device.type == "cuda"
        self.enc_optimizer: torch.optim.Optimizer | None = (
            torch.optim.AdamW(
                enc_groups,
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=use_fused_adamw,
            )
            if enc_groups
            else None
        )
        enc_total_steps = max(1, int(self.cfg.total_steps) - int(self.cfg.freeze_encoder_steps))
        enc_warmup_steps = min(int(self.cfg.warmup_steps), enc_total_steps)
        self.enc_scheduler = (
            build_cosine_warmup_scheduler(
                self.enc_optimizer,
                warmup_steps=enc_warmup_steps,
                total_steps=enc_total_steps,
                min_lr_ratio=self.cfg.min_lr_ratio,
            )
            if self.enc_optimizer is not None
            else None
        )

        taste_groups = (
            build_taste_optimizer_param_groups(
                self.taste_model,
                weight_decay=self.cfg.tastexfmr_weight_decay,
            )
            if not self.cfg.freeze_tastexfmr
            else []
        )
        if self.cfg.cautious_wd and taste_groups:
            convert_param_groups_to_cautious_wd(taste_groups)
        self.taste_trainable_params: list[torch.nn.Parameter] = [
            p for g in taste_groups for p in g["params"]
        ]
        self.taste_optimizer: torch.optim.Optimizer | None = (
            torch.optim.AdamW(
                taste_groups,
                lr=float(self.cfg.tastexfmr_lr),
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=use_fused_adamw,
            )
            if taste_groups
            else None
        )
        self.taste_scheduler = (
            build_cosine_warmup_scheduler(
                self.taste_optimizer,
                warmup_steps=self.cfg.warmup_steps,
                total_steps=self.cfg.total_steps,
                min_lr_ratio=self.cfg.min_lr_ratio,
            )
            if self.taste_optimizer is not None
            else None
        )

        # EMAs (restrict encoder EMA strictly to trainable params so frozen weights never drift or waste HBM)
        self.enc_ema: CFOnlyModelEMA | None = (
            CFOnlyModelEMA(
                self.audio_encoder,
                decay=self.cfg.encoder_ema_decay,
                use_foreach=False if self.device.type in ("tpu", "xla") else None,
            )
            if (use_ema and self.enc_trainable_params)
            else None
        )
        self.taste_ema: TasteModelEMA | None = (
            TasteModelEMA(self.taste_model, decay=self.cfg.tastexfmr_ema_decay)
            if use_ema
            else None
        )

        self.global_step: int = 0
        self.n_overflow_steps: int = 0
        self.n_overflow_tracks_total: int = 0

        # Detached MoCo ring-buffer queue for shared candidate pools (Rank 1)
        self._moco_queue_feats: dict[str, torch.Tensor] | None = None
        self._moco_queue_track_ids: torch.Tensor | None = None
        self._moco_queue_artist_ids: torch.Tensor | None = None
        self._moco_queue_valid: torch.Tensor | None = None
        self._moco_queue_ptr: torch.Tensor | None = None

    def estimate_step_flops_breakdown(
        self,
        *,
        batch_size: int,
        hist_len: int,
        n_candidates: int,
        seq_len: int = 240,
        u_static_override: int | None = None,
    ) -> dict[str, float]:
        eff_u = int(u_static_override) if (u_static_override is not None and int(u_static_override) > 0) else int(self.cfg.u_static)
        has_live_pair = (
            float(self.cfg.clap2_l_chunk_consistency_weight) > 0.0
            and self.clap2_l_pair_table is None
            and (
                self.pair_frontend_store is not None
                or bool(getattr(self.frontend_store, "has_multichunk", False))
            )
        )
        n_pair = (
            (int(self.cfg.clap2_l_pair_k) if int(self.cfg.clap2_l_pair_k) > 0 else eff_u)
            if has_live_pair
            else 0
        )
        return estimate_cotrain_step_flops_breakdown(
            self.audio_encoder,
            self.taste_model,
            u_static=eff_u,
            batch_size=int(batch_size),
            hist_len=int(hist_len),
            n_candidates=int(n_candidates),
            seq_len=int(seq_len),
            n_pair_tracks=n_pair,
            unfreeze_blocks=int(self.cfg.encoder_unfreeze_blocks),
            include_cf=("cf_emb" in self.active_fields),
            frozen_prefix_cached=bool(self.use_frozen_prefix_cache),
        )

    def estimate_step_flops(
        self,
        *,
        batch_size: int,
        hist_len: int,
        n_candidates: int,
        seq_len: int = 240,
    ) -> float:
        return float(
            self.estimate_step_flops_breakdown(
                batch_size=batch_size,
                hist_len=hist_len,
                n_candidates=n_candidates,
                seq_len=seq_len,
            )["total_hw_flops"]
        )

    def _cudagraph_mark_step_begin(self) -> None:
        if self.cfg.use_compile and _is_nvidia_cuda(self.device):
            compiler_mod = getattr(torch, "compiler", None)
            mark_fn = getattr(compiler_mod, "cudagraph_mark_step_begin", None)
            if callable(mark_fn):
                mark_fn()

    def _build_clap2_l_pair_from_sources(
        self,
        packed: PackedUniqueTrackBatch,
        *,
        valid_mask_dev: torch.Tensor,
        non_blocking: bool,
        prefetched_pair: tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        """Resolve real 2nd-chunk `clap2_l` reference `(U_curr, D_c2l)` + bool mask from configured stores."""
        u_curr = int(packed.unique_track_ids.shape[0])
        micro_bs = int(self.cfg.micro_bs)
        c2l_separate = "clap2_l_emb" in self.active_fields
        c2l_in_global = "clap2_l_emb" in self.global_head_order
        if not (c2l_separate or c2l_in_global):
            raise ValueError(
                "clap2_l_chunk_consistency_weight > 0 requires 'clap2_l_emb' in active_fields or global_head_order "
                "(v2.3.1-polish 2496-d checkpoint or wave0_aspect6 separate clap2_l_emb)"
            )
        if c2l_separate:
            glob_idx = self.active_fields.index("clap2_l_emb")
            c2l_dim = int(self.audio_encoder.cfg.clap2_l_dim)
            c2l_off = 0
        else:
            glob_idx = self.active_fields.index("global_acoustic")
            c2l_dim = int(self.global_head_dims[self.global_head_order.index("clap2_l_emb")])
            c2l_off = sum(int(d) for d in self.global_head_dims[: self.global_head_order.index("clap2_l_emb")])

        # Path A: pre-extracted 2nd-chunk clap2_l table (zero extra encoder forward!)
        if self.clap2_l_pair_table is not None:
            ids_cpu = packed.unique_track_ids.numpy() if isinstance(packed.unique_track_ids, np.ndarray) else packed.unique_track_ids.detach().cpu().numpy()
            if isinstance(self.clap2_l_pair_table, torch.Tensor):
                pair_cpu = torch.index_select(self.clap2_l_pair_table, 0, torch.as_tensor(ids_cpu, dtype=torch.long)).float()
            else:
                pair_cpu = torch.from_numpy(np.asarray(self.clap2_l_pair_table[ids_cpu], dtype=np.float32).copy())
            if self.clap2_l_pair_valid_table is not None:
                if isinstance(self.clap2_l_pair_valid_table, torch.Tensor):
                    pv_cpu = torch.index_select(self.clap2_l_pair_valid_table, 0, torch.as_tensor(ids_cpu, dtype=torch.long)).to(dtype=torch.bool)
                else:
                    pv_cpu = torch.from_numpy(np.asarray(self.clap2_l_pair_valid_table[ids_cpu], dtype=bool).copy())
            else:
                pv_cpu = torch.ones((u_curr,), dtype=torch.bool)
            pv_eff_cpu = pv_cpu & packed.valid_unique_mask
            n_valid = int(pv_eff_cpu.sum().item())
            return (
                pair_cpu.to(device=self.device, dtype=torch.float32, non_blocking=non_blocking),
                pv_eff_cpu.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking),
                n_valid,
            )

        # Path B: live no_grad 2nd-chunk encoder forward on fixed K_pair subset (zero extra activation HBM)
        raw_kp = int(self.cfg.clap2_l_pair_k) if int(self.cfg.clap2_l_pair_k) > 0 else u_curr
        k_pair = min(raw_kp, u_curr)
        k_pair = max(micro_bs, (k_pair // micro_bs) * micro_bs) if u_curr >= micro_bs else u_curr
        if prefetched_pair is not None:
            pf_cpu, ps_cpu, pa_cpu, sel_slots, pv_pair_cpu = prefetched_pair
            if int(sel_slots.shape[0]) != k_pair or int(pf_cpu.shape[0]) != k_pair:
                raise ValueError(
                    f"prefetched_pair size mismatch: sel_slots={sel_slots.shape}, pf_cpu={pf_cpu.shape}, k_pair={k_pair}"
                )
            if int(sel_slots.min()) < 0 or int(sel_slots.max()) >= u_curr:
                raise ValueError(
                    f"prefetched_pair sel_slots out of bounds [0, {u_curr})"
                )
        else:
            use_ext_pair = self.pair_frontend_store is not None
            use_self_mc = (not use_ext_pair) and bool(getattr(self.frontend_store, "has_multichunk", False))
            if not (use_ext_pair or use_self_mc):
                return None, None, 0

            sel_slots, sel_track_ids, sel_active = select_clap2_l_pair_slots(
                packed, k_pair=k_pair, global_step=int(self.global_step)
            )
            if use_ext_pair:
                assert self.pair_frontend_store is not None
                pf_cpu, ps_cpu, pa_cpu = self.pair_frontend_store.read_batch(sel_track_ids)
                pv_pair_cpu = torch.from_numpy(sel_active)
            else:
                pf_cpu, ps_cpu, pa_cpu, raw_pv = self.frontend_store.read_pair_batch(  # type: ignore[union-attr]
                    sel_track_ids, seed=int(self.global_step)
                )
                pv_pair_cpu = raw_pv & torch.from_numpy(sel_active)

        n_valid = int(pv_pair_cpu.sum().item())
        if n_valid == 0:
            return None, pv_pair_cpu, 0

        pf_dev = pf_cpu.to(device=self.device, non_blocking=non_blocking)
        ps_dev = ps_cpu.to(device=self.device, non_blocking=non_blocking)
        pa_dev = pa_cpu.to(device=self.device, non_blocking=non_blocking)

        n_pair_micro = k_pair // micro_bs
        c2l_chunks: list[torch.Tensor] = []
        clone_out = self.cfg.use_compile and _is_nvidia_cuda(self.device)
        with torch.no_grad():
            for mb_i in range(n_pair_micro):
                s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                self._cudagraph_mark_step_begin()
                outs_mb = self.encoder_mb_mod(pf_dev[s], ps_dev[s], pa_dev[s])
                c2l_mb = outs_mb[glob_idx][:, c2l_off : c2l_off + c2l_dim].float()
                c2l_chunks.append(c2l_mb.clone() if clone_out else c2l_mb)
        c2l_sel = torch.cat(c2l_chunks, dim=0).detach()

        c2l_full = c2l_sel.new_zeros((u_curr, c2l_dim))
        pvm_int = valid_mask_dev.new_zeros((u_curr,), dtype=torch.int32)
        sel_slots_dev = torch.from_numpy(sel_slots).to(device=self.device, dtype=torch.long, non_blocking=non_blocking)
        sel_act_dev = pv_pair_cpu.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking)
        # Use index_add_ with zeroed inactive rows so padded tail slots (pointing to slot 0) never overwrite valid slot 0
        c2l_masked = torch.where(sel_act_dev.unsqueeze(-1), c2l_sel, torch.zeros_like(c2l_sel))
        c2l_full.index_add_(0, sel_slots_dev, c2l_masked)
        pvm_int.index_add_(0, sel_slots_dev, sel_act_dev.to(dtype=torch.int32))
        pvm_full = (pvm_int > 0) & valid_mask_dev
        return c2l_full, pvm_full, n_valid

    def _gather_ref_unique_features(
        self,
        unique_track_ids_cpu: torch.Tensor,
        u_feats_dev: torch.Tensor,
        u_scales_dev: torch.Tensor,
        u_aux_dev: torch.Tensor,
    ) -> dict[str, torch.Tensor] | None:
        if float(self.cfg.anchor_weight) <= 0.0:
            return None
        if self.ref_catalog_store is not None:
            ref_taf = self.ref_catalog_store.gather(unique_track_ids_cpu).to(
                device=self.device, dtype=torch.float32
            )
            out: dict[str, torch.Tensor] = {}
            for k in self.active_fields:
                v = getattr(ref_taf, k)
                if v is not None:
                    out[k] = v.detach()
            return out
        if self.ref_audio_encoder is not None:
            ref_mb_mod = EncoderMicroBatchForward(
                self.ref_audio_encoder,
                active_fields=self.active_fields,
                use_u8=bool(self.frontend_store.use_u8),
                use_bf16=self.use_bf16,
                amp_dev=self.amp_dev,
                global_head_order=self.global_head_order,
            )
            micro_bs = int(self.cfg.micro_bs)
            n_micro = int(u_feats_dev.shape[0]) // micro_bs
            chunks: list[list[torch.Tensor]] = [[] for _ in self.active_fields]
            with torch.no_grad():
                for mb_i in range(n_micro):
                    s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                    outs = ref_mb_mod(u_feats_dev[s], u_scales_dev[s], u_aux_dev[s])
                    for fi, t in enumerate(outs):
                        chunks[fi].append(t.detach())
            return {
                k: torch.cat(chunks[fi], dim=0).detach()
                for fi, k in enumerate(self.active_fields)
            }
        raise ValueError(
            "anchor_weight > 0 requires either ref_unique_features, ref_catalog_store, or ref_audio_encoder"
        )

    def _init_or_append_moco_queue(
        self,
        z_leaf_tuple: tuple[torch.Tensor, ...],
        cand_local_idx_cpu: torch.Tensor,
        cand_item_idx_cpu: torch.Tensor,
        cand_artist_id_cpu: torch.Tensor | None,
        *,
        finite_ok_t: torch.Tensor | None = None,
    ) -> None:
        """Enqueue detached live candidate embeddings into the fixed-size MoCo ring buffer.

        Zero host syncs on deferred fast steps: when `finite_ok_t` is provided as a device
        scalar bool tensor, updates slots via `torch.where(finite_ok_t, new, old)` so a
        deferred non-finite step can never poison the ring buffer while valid steps fill
        immediately on step 1..N.
        """
        q_cap = int(self.cfg.moco_neg_k)
        if q_cap <= 0 or cand_item_idx_cpu.ndim != 1:
            return
        n_new = int(cand_item_idx_cpu.shape[0])
        if n_new <= 0:
            return
        loc_dev = cand_local_idx_cpu.to(device=self.device, dtype=torch.long)
        if self._moco_queue_feats is None:
            self._moco_queue_feats = {
                k: z_t.detach().new_zeros((q_cap, *z_t.shape[1:]))
                for k, z_t in zip(self.active_fields, z_leaf_tuple, strict=True)
            }
            self._moco_queue_track_ids = torch.full((q_cap,), -1, device=self.device, dtype=torch.long)
            self._moco_queue_artist_ids = torch.full((q_cap,), -1, device=self.device, dtype=torch.long)
            self._moco_queue_valid = torch.zeros((q_cap,), device=self.device, dtype=torch.bool)
            self._moco_queue_ptr = torch.zeros((), device=self.device, dtype=torch.long)

        assert self._moco_queue_track_ids is not None
        assert self._moco_queue_artist_ids is not None
        assert self._moco_queue_valid is not None
        assert self._moco_queue_ptr is not None
        aids_dev = (
            cand_artist_id_cpu.detach().to(device=self.device, dtype=torch.long)
            if cand_artist_id_cpu is not None
            else torch.full((n_new,), -1, device=self.device, dtype=torch.long)
        )
        tids_dev = cand_item_idx_cpu.detach().to(device=self.device, dtype=torch.long)

        # Keep at most the last q_cap items if a single batch exceeds q_cap
        if n_new >= q_cap:
            loc_dev = loc_dev[-q_cap:]
            tids_dev = tids_dev[-q_cap:]
            aids_dev = aids_dev[-q_cap:]
            n_new = q_cap

        dst_idx_dev = (self._moco_queue_ptr + torch.arange(n_new, device=self.device, dtype=torch.long)) % q_cap
        with torch.no_grad():
            ok_scalar: torch.Tensor | None = None
            if finite_ok_t is not None:
                ok_scalar = finite_ok_t.detach().to(device=self.device, dtype=torch.bool).reshape(())
            for k, z_t in zip(self.active_fields, z_leaf_tuple, strict=True):
                new_vals = z_t.detach().index_select(0, loc_dev)
                if ok_scalar is not None:
                    old_vals = self._moco_queue_feats[k].index_select(0, dst_idx_dev)
                    ok_m = ok_scalar
                    while ok_m.ndim < new_vals.ndim:
                        ok_m = ok_m.unsqueeze(-1)
                    new_vals = torch.where(ok_m, new_vals, old_vals)
                self._moco_queue_feats[k].index_copy_(0, dst_idx_dev, new_vals)
            if ok_scalar is not None:
                ok_vec = ok_scalar.expand((n_new,))
                old_tids = self._moco_queue_track_ids.index_select(0, dst_idx_dev)
                old_aids = self._moco_queue_artist_ids.index_select(0, dst_idx_dev)
                old_v = self._moco_queue_valid.index_select(0, dst_idx_dev)
                new_tids = torch.where(ok_vec, tids_dev, old_tids)
                new_aids = torch.where(ok_vec, aids_dev, old_aids)
                new_v = torch.where(ok_vec, torch.ones_like(old_v), old_v)
                new_ptr = torch.where(ok_scalar, (self._moco_queue_ptr + n_new) % q_cap, self._moco_queue_ptr)
            else:
                new_tids = tids_dev
                new_aids = aids_dev
                new_v = torch.ones((n_new,), device=self.device, dtype=torch.bool)
                new_ptr = (self._moco_queue_ptr + n_new) % q_cap
            self._moco_queue_track_ids.index_copy_(0, dst_idx_dev, new_tids)
            self._moco_queue_artist_ids.index_copy_(0, dst_idx_dev, new_aids)
            self._moco_queue_valid.index_copy_(0, dst_idx_dev, new_v)
            self._moco_queue_ptr.copy_(new_ptr)

    def get_moco_queue_state(self) -> dict[str, Any] | None:
        """Serialize the MoCo ring buffer to CPU tensors for exact checkpoint resume."""
        if (
            self._moco_queue_feats is None
            or self._moco_queue_track_ids is None
            or self._moco_queue_artist_ids is None
            or self._moco_queue_valid is None
            or self._moco_queue_ptr is None
        ):
            return None
        return {
            "feats": {k: v.detach().cpu().clone() for k, v in self._moco_queue_feats.items()},
            "track_ids": self._moco_queue_track_ids.detach().cpu().clone(),
            "artist_ids": self._moco_queue_artist_ids.detach().cpu().clone(),
            "valid": self._moco_queue_valid.detach().cpu().clone(),
            "ptr": self._moco_queue_ptr.detach().cpu().clone(),
        }

    def load_moco_queue_state(self, state: Mapping[str, Any] | None) -> bool:
        """Restore a serialized MoCo ring buffer onto `self.device`."""
        if state is None or not isinstance(state, Mapping) or "feats" not in state:
            return False
        feats_in = state["feats"]
        if not isinstance(feats_in, Mapping):
            return False
        self._moco_queue_feats = {
            str(k): v.detach().to(device=self.device).clone()
            for k, v in feats_in.items()
            if str(k) in self.active_fields
        }
        self._moco_queue_track_ids = state["track_ids"].detach().to(device=self.device, dtype=torch.long).clone()
        self._moco_queue_artist_ids = state["artist_ids"].detach().to(device=self.device, dtype=torch.long).clone()
        self._moco_queue_valid = state["valid"].detach().to(device=self.device, dtype=torch.bool).clone()
        self._moco_queue_ptr = state["ptr"].detach().to(device=self.device, dtype=torch.long).clone()
        return True

    def _build_moco_augmented_candidates(
        self,
        live_cand_audio: TrackAudioFeatures,
        batch: Mapping[str, Any],
        batch_dev: Mapping[str, Any],
        hist_item_idx_cpu: torch.Tensor,
        cand_item_idx_cpu: torch.Tensor,
    ) -> tuple[TrackAudioFeatures, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Append detached MoCo queue entries to 1D `live_cand_audio` with per-user scrubbing.

        Also pads optional `log_q_correction` and `skip_cand_mask` to `(B, C_live + Q)`,
        reads actual positive track/artist IDs from `pos_mask` (supports non-diagonal &
        multi-positive masks), and scrubs live-pool duplicate track IDs from the queue.
        """
        pos_mask = batch_dev["pos_mask"]
        cand_valid_mask = batch_dev.get("cand_valid_mask")
        log_q_corr = batch_dev.get("log_q_correction")
        skip_cand_mask = batch_dev.get("skip_cand_mask")
        if (
            self.cfg.moco_neg_k <= 0
            or self._moco_queue_feats is None
            or self._moco_queue_valid is None
            or self._moco_queue_track_ids is None
            or self._moco_queue_artist_ids is None
            or not bool(self._moco_queue_valid.any().item())
        ):
            return live_cand_audio, pos_mask, cand_valid_mask, log_q_corr, skip_cand_mask

        q_valid_idx_dev = torch.nonzero(self._moco_queue_valid.detach(), as_tuple=False).squeeze(-1)
        # Deduplicate intra-queue track IDs, keeping strictly the newest ring-buffer slot per track ID
        q_cap = int(self._moco_queue_valid.shape[0])
        ptr_i = int(self._moco_queue_ptr.detach().item()) if self._moco_queue_ptr is not None else 0
        q_idx_np = q_valid_idx_dev.cpu().numpy()
        q_tids_raw_np = self._moco_queue_track_ids.detach().index_select(0, q_valid_idx_dev).cpu().numpy()
        ages_np = (q_idx_np - ptr_i) % max(q_cap, 1)
        age_order = np.argsort(ages_np, kind="mergesort")
        latest_pos_by_tid: dict[int, int] = {}
        for pos_i in age_order.tolist():
            latest_pos_by_tid[int(q_tids_raw_np[pos_i])] = pos_i
        if len(latest_pos_by_tid) < int(q_idx_np.size):
            keep_pos = np.asarray(sorted(latest_pos_by_tid.values()), dtype=np.int64)
            q_valid_idx_dev = q_valid_idx_dev.index_select(
                0, torch.from_numpy(keep_pos).to(device=self.device, dtype=torch.long)
            )
        q_tids_cpu = self._moco_queue_track_ids.detach().index_select(0, q_valid_idx_dev).cpu()
        q_aids_cpu = self._moco_queue_artist_ids.detach().index_select(0, q_valid_idx_dev).cpu()
        Q = int(q_valid_idx_dev.numel())
        B = int(pos_mask.shape[0])

        q_by_name = {
            k: self._moco_queue_feats[k].index_select(0, q_valid_idx_dev).detach()
            for k in self.active_fields
        }
        q_taf = TrackAudioFeatures(
            stream_compact=q_by_name["stream_compact"],
            trajectory=q_by_name["trajectory"],
            dynamics_16=q_by_name["dynamics_16"],
            stem_active=q_by_name["stem_active"],
            global_acoustic=q_by_name.get("global_acoustic"),
            acoustic_mrl_emb=q_by_name.get("acoustic_mrl_emb"),
            clap2_l_emb=q_by_name.get("clap2_l_emb"),
            cf_emb=q_by_name.get("cf_emb"),
        )

        def _cat_opt(a: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor | None:
            if a is None:
                return None
            assert b is not None
            return torch.cat([a, b.to(device=a.device, dtype=a.dtype)], dim=0)

        aug_audio = TrackAudioFeatures(
            stream_compact=torch.cat([live_cand_audio.stream_compact, q_taf.stream_compact], dim=0),
            trajectory=torch.cat([live_cand_audio.trajectory, q_taf.trajectory], dim=0),
            dynamics_16=torch.cat([live_cand_audio.dynamics_16, q_taf.dynamics_16], dim=0),
            stem_active=torch.cat([live_cand_audio.stem_active, q_taf.stem_active], dim=0),
            global_acoustic=_cat_opt(live_cand_audio.global_acoustic, q_taf.global_acoustic),
            acoustic_mrl_emb=_cat_opt(live_cand_audio.acoustic_mrl_emb, q_taf.acoustic_mrl_emb),
            clap2_l_emb=_cat_opt(live_cand_audio.clap2_l_emb, q_taf.clap2_l_emb),
            cf_emb=_cat_opt(live_cand_audio.cf_emb, q_taf.cf_emb),
        )

        # Scrub live-pool duplicates, positive tracks (from actual pos_mask), same-artist, and in-history tracks
        q_tids_np = q_tids_cpu.numpy()
        q_aids_np = q_aids_cpu.numpy()
        q_mask_np = np.ones((B, Q), dtype=bool)
        cand_items_np = cand_item_idx_cpu.numpy() if cand_item_idx_cpu.ndim == 1 else np.empty((0,), dtype=np.int64)
        raw_c_art = batch.get("cand_artist_id")
        cand_arts_np = (
            raw_c_art.detach().cpu().numpy().astype(np.int64)
            if isinstance(raw_c_art, torch.Tensor) and raw_c_art.ndim == 1
            else np.empty((0,), dtype=np.int64)
        )
        # Never duplicate tracks already present in the live candidate pool
        if cand_items_np.size > 0:
            not_in_live = ~np.isin(q_tids_np, cand_items_np)
            q_mask_np &= not_in_live[None, :]

        pos_mask_np = pos_mask.detach().cpu().numpy().astype(bool)
        raw_t_art = batch.get("target_artist_id")
        tgt_arts_np = (
            raw_t_art.detach().cpu().numpy().astype(np.int64)
            if isinstance(raw_t_art, torch.Tensor)
            else np.full((B,), -1, dtype=np.int64)
        )
        h_idx_np = hist_item_idx_cpu.numpy()
        h_mask_src = resolve_pack_hist_mask(batch)
        h_mask_np = h_mask_src.detach().cpu().numpy().astype(bool) if isinstance(h_mask_src, torch.Tensor) else np.ones_like(h_idx_np, dtype=bool)
        for b in range(B):
            pos_cols = np.flatnonzero(pos_mask_np[b])
            if cand_items_np.size > 0 and pos_cols.size > 0:
                pos_tids = cand_items_np[pos_cols]
                q_mask_np[b] &= ~np.isin(q_tids_np, pos_tids)
                if cand_arts_np.size == cand_items_np.size:
                    pos_arts = cand_arts_np[pos_cols]
                    pos_arts = pos_arts[pos_arts >= 0]
                    if pos_arts.size > 0:
                        q_mask_np[b] &= ~np.isin(q_aids_np, pos_arts)
            t_ar = int(tgt_arts_np[b])
            if t_ar >= 0:
                q_mask_np[b] &= (q_aids_np != t_ar)
            vis = h_idx_np[b, h_mask_np[b]]
            if vis.size > 0:
                q_mask_np[b] &= ~np.isin(q_tids_np, vis)

        q_mask_dev = torch.from_numpy(q_mask_np).to(device=pos_mask.device, dtype=torch.bool)
        aug_pos_mask = torch.cat([pos_mask, pos_mask.new_zeros((B, Q))], dim=1)
        base_vm = cand_valid_mask if cand_valid_mask is not None else pos_mask.new_ones(pos_mask.shape, dtype=torch.bool)
        aug_valid_mask = torch.cat([base_vm, q_mask_dev], dim=1)

        aug_log_q: torch.Tensor | None = None
        if log_q_corr is not None:
            if log_q_corr.ndim == 1:
                aug_log_q = torch.cat([log_q_corr, log_q_corr.new_zeros((Q,))], dim=0)
            else:
                aug_log_q = torch.cat([log_q_corr, log_q_corr.new_zeros((B, Q))], dim=1)

        aug_skip: torch.Tensor | None = None
        if skip_cand_mask is not None:
            aug_skip = torch.cat(
                [skip_cand_mask, skip_cand_mask.new_zeros((B, Q), dtype=skip_cand_mask.dtype)],
                dim=1,
            )

        return aug_audio, aug_pos_mask, aug_valid_mask, aug_log_q, aug_skip

    def _compute_multi_target_causal_loss(
        self,
        z_leaf_tuple: tuple[torch.Tensor, ...],
        packed: PackedUniqueTrackBatch,
        batch: Mapping[str, Any],
        batch_dev: Mapping[str, Any],
        hist_item_idx_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """All-position unseen-artist causal InfoNCE reusing already-encoded `Z_leaf` (0 extra encoder FLOPs).

        Supports `packed.has_overflow` via frozen-catalog blending and per-user `cf_keep_mask`
        when `cf_dropout_prob > 0` during training (matching `train_tastexfmr_causal22k.py`).
        """
        c_pos = batch["causal_pos"].to(device=self.device, dtype=torch.long)
        c_item_cpu = batch["causal_item_idx"].detach().cpu().to(dtype=torch.long)
        c_art = batch["causal_artist_id"].to(device=self.device, dtype=torch.long)
        c_valid = batch["causal_valid_mask"].to(device=self.device, dtype=torch.bool)
        c_hist_mask = (
            batch["causal_hist_mask"].to(device=self.device, dtype=torch.bool)
            if batch.get("causal_hist_mask") is not None
            else batch_dev["hist_mask"]
        )

        flat_valid = c_valid.reshape(-1)
        if not bool(flat_valid.any().item()):
            return z_leaf_tuple[0].new_zeros(())

        # Map causal target items onto packed unique slots (with overflow frozen-catalog fallback if needed)
        uniq_np = packed.unique_track_ids.numpy()
        n_cached = int(packed.n_unique_cached)
        selected = uniq_np[:n_cached]
        c_item_np = c_item_cpu.numpy()
        c_valid_np = c_valid.detach().cpu().numpy()
        pos_s = np.searchsorted(selected, c_item_np.reshape(-1))
        pos_c = np.minimum(pos_s, max(n_cached - 1, 0))
        matched = (pos_s < n_cached) & (selected[pos_c] == c_item_np.reshape(-1))
        if not packed.has_overflow and not bool((matched | ~c_valid_np.reshape(-1)).all()):
            missing_n = int((~matched & c_valid_np.reshape(-1)).sum())
            raise RuntimeError(
                f"Fail-closed: {missing_n} valid k_causal targets were missing from packed Z_leaf "
                "(check resolve_pack_hist_mask in batch packing)."
            )

        c_local_dev = torch.from_numpy(pos_c.reshape(c_item_np.shape)).to(device=self.device, dtype=torch.long)
        c_in_cache_dev = torch.from_numpy(matched.reshape(c_item_np.shape)).to(device=self.device, dtype=torch.bool)
        B = int(c_pos.shape[0])
        table = _table_tuple_to_track_audio_features(z_leaf_tuple, self.active_fields)
        hist_audio = table.gather_leading(packed.hist_local_idx.to(device=self.device))
        if packed.has_overflow:
            if self.frozen_catalog_store is None:
                raise ValueError(
                    "k_causal overflow blending requires frozen_catalog_store when overflow_policy='fallback_frozen'"
                )
            h_frozen = self.frozen_catalog_store.gather(hist_item_idx_cpu).to(
                device=self.device, dtype=torch.float32
            )
            hist_audio = _blend_track_audio_features(
                hist_audio, h_frozen, packed.hist_in_cache.to(device=self.device)
            )

        # Match `train_tastexfmr_causal22k.py` per-user CF modality dropout during training
        cf_keep: torch.Tensor | None = None
        if self.taste_model.training and self.taste_model.cfg.cf_dim > 0 and self.taste_model.cfg.cf_dropout_prob > 0.0:
            cf_keep = (
                torch.rand((B,), device=self.device, dtype=torch.float32)
                >= float(self.taste_model.cfg.cf_dropout_prob)
            )

        eng_src: ImplicitEngagement = (
            batch_dev["causal_hist_engagement"]
            if batch_dev.get("causal_hist_engagement") is not None
            else batch_dev["hist_engagement"]
        )
        # Defense-in-depth: causal history encoding must never consume future-anchored
        # recency_sec, unshifted completion_v2 (when causal_completion_v2 is present),
        # or unshifted is_skip_proxy (which depends on ts[t+1] - ts[t]).
        safe_comp = (
            eng_src.causal_completion_v2
            if eng_src.causal_completion_v2 is not None
            else eng_src.completion_ratio
        )
        eng = ImplicitEngagement(
            completion_ratio=safe_comp,
            play_count=eng_src.play_count,
            recency_sec=torch.zeros_like(eng_src.recency_sec),
            delta_prev_sec=eng_src.delta_prev_sec,
            session_boundary=eng_src.session_boundary,
            rel_age_days=eng_src.rel_age_days,
            prev_is_skip_proxy=eng_src.prev_is_skip_proxy,
            is_skip_proxy=None,
            causal_completion_v2=eng_src.causal_completion_v2,
            completion_is_proxy=bool(eng_src.completion_is_proxy),
        )
        enc = self.taste_model.encode_history_causal(hist_audio, eng, c_hist_mask, cf_keep_mask=cf_keep)
        hist_ctx = enc["hist_ctx"]

        flat_b = torch.arange(B, device=self.device).unsqueeze(1).expand_as(c_pos).reshape(-1)[flat_valid]
        flat_t = c_pos.reshape(-1)[flat_valid]
        flat_art = c_art.reshape(-1)[flat_valid]
        flat_item_cpu = c_item_cpu.reshape(-1)[flat_valid.cpu()]
        flat_item = flat_item_cpu.to(device=self.device)
        flat_loc = c_local_dev.reshape(-1)[flat_valid]
        flat_incache = c_in_cache_dev.reshape(-1)[flat_valid]

        h_prev = hist_ctx[flat_b, flat_t]
        h_prev_norm = self.taste_model.pos_out_norm(h_prev)
        q_causal = F.normalize(
            self.taste_model.maxsim_head.query_proj(h_prev_norm).float(),
            dim=-1,
            eps=1e-6,
        )

        # Deduplicate target catalog item IDs (works identically with or without overflow)
        u_items, inv_idx = torch.unique(flat_item, sorted=False, return_inverse=True)
        u_locs = torch.zeros((int(u_items.shape[0]),), device=self.device, dtype=torch.long)
        u_locs.scatter_(0, inv_idx, flat_loc)
        u_incache = torch.ones((int(u_items.shape[0]),), device=self.device, dtype=torch.bool)
        u_incache.scatter_(0, inv_idx, flat_incache)
        u_arts = torch.full((int(u_items.shape[0]),), -1, device=self.device, dtype=torch.long)
        u_arts.scatter_(0, inv_idx, flat_art)

        cand_audio = table.gather_leading(u_locs)
        if packed.has_overflow:
            assert self.frozen_catalog_store is not None
            c_frozen = self.frozen_catalog_store.gather(u_items.detach().cpu()).to(
                device=self.device, dtype=torch.float32
            )
            cand_audio = _blend_track_audio_features(cand_audio, c_frozen, u_incache)

        # Match score_candidate_sections: clamp(1.0, 50.0) and divide by self.taste_model.temperature
        logit_scale = self.taste_model.maxsim_head.log_logit_scale.exp().clamp(1.0, 50.0).float()
        tau = self.taste_model.temperature.float()
        same_art = (flat_art.unsqueeze(1) >= 0) & (flat_art.unsqueeze(1) == u_arts.unsqueeze(0))
        same_trk = flat_item.unsqueeze(1) == u_items.unsqueeze(0)
        # Mask user b's earlier history items h_idx[b, :t] (i.e. positions <= flat_t) from causal negatives
        h_idx_dev = hist_item_idx_cpu.to(device=self.device, dtype=torch.long)
        t_arange = torch.arange(int(h_idx_dev.shape[1]), device=self.device).unsqueeze(0)
        prefix_valid = (t_arange <= flat_t.unsqueeze(1)) & c_hist_mask[flat_b]
        prefix_items = h_idx_dev[flat_b]
        in_hist = (
            (prefix_items.unsqueeze(2) == u_items.unsqueeze(0).unsqueeze(0)) & prefix_valid.unsqueeze(2)
        ).any(dim=1)
        fn_mask = same_art | same_trk | in_hist
        fn_mask.scatter_(1, inv_idx.unsqueeze(1), False)

        use_aspect = self.taste_model.aspect_head is not None and int(self.taste_model.cfg.n_aspects) > 0

        def _score_causal_group(
            q_sub_norm: torch.Tensor,
            q_sub_legacy: torch.Tensor,
            fn_sub: torch.Tensor,
            inv_sub: torch.Tensor,
            cf_cand_mask: torch.Tensor | None,
            cf_active_q: torch.Tensor | None,
            *,
            reduction: str,
        ) -> torch.Tensor:
            if use_aspect:
                assert self.taste_model.aspect_head is not None
                sec_tok, cand_aspects = self.taste_model.encode_candidates(
                    cand_audio, cf_keep_mask=cf_cand_mask, return_aspects=True
                )
                cand_vecs = pool_track_section_vectors(sec_tok, section_valid_mask=None).float()
                legacy_scores = (q_sub_legacy @ cand_vecs.T) * logit_scale
                ua_q, ua_w, ua_g = self.taste_model.aspect_head.project_user_aspects(
                    q_sub_norm.unsqueeze(1), cf_active_mask=cf_active_q
                )
                aspect_scores, _ = self.taste_model.aspect_head.score_aspects(
                    ua_q, ua_w, ua_g, cand_aspects
                )
                alpha = torch.sigmoid(self.taste_model.aspect_head.aspect_blend_logit).float()
                raw_scores = alpha * aspect_scores.float() + (1.0 - alpha) * legacy_scores
            else:
                sec_tok = self.taste_model.encode_candidates(cand_audio, cf_keep_mask=cf_cand_mask)
                cand_vecs = pool_track_section_vectors(sec_tok, section_valid_mask=None).float()
                raw_scores = (q_sub_legacy @ cand_vecs.T) * logit_scale
            logits_sub = (raw_scores / tau).masked_fill(fn_sub, -1e4)
            return F.cross_entropy(logits_sub, inv_sub, reduction=reduction)

        if cf_keep is None:
            cf_active_all: torch.Tensor | None = None
            if use_aspect:
                if hist_audio.cf_emb is None:
                    cf_active_all = torch.zeros((int(h_prev_norm.shape[0]),), device=self.device, dtype=torch.bool)
                else:
                    cf_active_all = torch.ones((int(h_prev_norm.shape[0]),), device=self.device, dtype=torch.bool)
            return _score_causal_group(
                h_prev_norm, q_causal, fn_mask, inv_idx, None, cf_active_all, reduction="mean"
            )

        m_u = int(u_items.shape[0])
        is_on_q = cf_keep[flat_b]
        loss_sum = q_causal.new_zeros(())
        cnt_sum = 0
        if bool(is_on_q.any().item()):
            n_on = int(is_on_q.sum().item())
            loss_sum = loss_sum + _score_causal_group(
                h_prev_norm[is_on_q],
                q_causal[is_on_q],
                fn_mask[is_on_q],
                inv_idx[is_on_q],
                torch.ones((m_u,), device=self.device, dtype=torch.bool),
                torch.ones((n_on,), device=self.device, dtype=torch.bool) if use_aspect else None,
                reduction="sum",
            )
            cnt_sum += n_on
        if bool((~is_on_q).any().item()):
            n_off = int((~is_on_q).sum().item())
            loss_sum = loss_sum + _score_causal_group(
                h_prev_norm[~is_on_q],
                q_causal[~is_on_q],
                fn_mask[~is_on_q],
                inv_idx[~is_on_q],
                torch.zeros((m_u,), device=self.device, dtype=torch.bool),
                torch.zeros((n_off,), device=self.device, dtype=torch.bool) if use_aspect else None,
                reduction="sum",
            )
            cnt_sum += n_off
        return loss_sum / float(max(cnt_sum, 1))

    def _run_pass2_taste_with_overflow(
        self,
        z_leaf_tuple: tuple[torch.Tensor, ...],
        packed: PackedUniqueTrackBatch,
        batch_dev: dict[str, Any],
        hist_item_idx_cpu: torch.Tensor,
        cand_item_idx_cpu: torch.Tensor,
    ) -> torch.Tensor:
        if self.frozen_catalog_store is None:
            raise ValueError(
                f"Batch overflow (U={packed.n_unique_total} > u_static={self.cfg.u_static}) "
                "requires frozen_catalog_store when overflow_policy='fallback_frozen'"
            )
        table = _table_tuple_to_track_audio_features(z_leaf_tuple, self.active_fields)
        h_local = packed.hist_local_idx.to(device=self.device)
        c_local = packed.cand_local_idx.to(device=self.device)
        h_refreshed = table.gather_leading(h_local)
        c_refreshed = table.gather_leading(c_local)

        h_frozen = self.frozen_catalog_store.gather(hist_item_idx_cpu).to(
            device=self.device, dtype=torch.float32
        )
        c_frozen = self.frozen_catalog_store.gather(cand_item_idx_cpu).to(
            device=self.device, dtype=torch.float32
        )
        hist_audio = _blend_track_audio_features(
            h_refreshed, h_frozen, packed.hist_in_cache.to(device=self.device)
        )
        cand_audio = _blend_track_audio_features(
            c_refreshed, c_frozen, packed.cand_in_cache.to(device=self.device)
        )
        out = self.taste_model(
            hist_audio,
            batch_dev["hist_engagement"],
            batch_dev["hist_mask"],
            cand_audio=cand_audio,
        )
        loss, _ = self.criterion(
            out,
            batch_dev["pos_mask"],
            cand_valid_mask=batch_dev.get("cand_valid_mask"),
            log_q_correction=batch_dev.get("log_q_correction"),
            skip_cand_mask=batch_dev.get("skip_cand_mask"),
            return_metrics=False,
        )
        return loss

    def _zero_grads(self) -> None:
        if self.enc_optimizer is not None:
            self.enc_optimizer.zero_grad(set_to_none=True)
        else:
            for p in self.audio_encoder.parameters():
                p.grad = None
        if self.taste_optimizer is not None:
            self.taste_optimizer.zero_grad(set_to_none=True)
        else:
            for p in self.taste_model.parameters():
                p.grad = None

    def step(
        self,
        batch: Mapping[str, Any],
        *,
        ref_unique_features: Mapping[str, torch.Tensor] | None = None,
        clap2_l_pair_ref: torch.Tensor | None = None,
        pair_valid_mask: torch.Tensor | None = None,
        prefetched_frontend: tuple[PackedUniqueTrackBatch, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        prefetched_pair: tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor] | None = None,
        step_optimizers: bool = True,
        corrupt_gz_hook: Any | None = None,
        return_metrics: bool = True,
        check_finite: bool = True,
        sync_timings: bool = False,
        force_unfrozen_encoder: bool = False,
    ) -> dict[str, Any]:
        """Execute one mathematically exact 3-pass `GradCache` step.

        Args:
          batch: Collated `TasteXfmr` batch containing `hist_item_idx`, `cand_item_idx`,
            `hist_engagement`, `hist_mask`, `pos_mask`, and optional `cand_valid_mask`,
            `log_q_correction`, `skip_cand_mask`.
          ref_unique_features: Optional precomputed Stage-1 reference features `(U_static, ...)`
            keyed by `active_fields` for `stage1_anchor_loss`.
          step_optimizers: If `False`, computes and retains exact gradients on both models
            without calling `opt.step()` (useful for exactness verification and grad accum).
          corrupt_gz_hook: Optional callable `(G_z_dict) -> G_z_dict` used strictly by
            adversarial mutant tests to prove Pass 3 depends faithfully on Pass 2 `G_z`.
          return_metrics: When `False`, skips `_sync_if_needed()` and all `.item()` host syncs,
            returning device tensors under `_loss_*_tensor` / `_*_grad_norm_tensor` for
            deferred logging on `step % log_every == 0`.
          check_finite: When `False`, defers the host-side `bool(all_ok_t.item())` guard and
            returns `_finite_ok_tensor` on device (caller must flush before checkpointing).
        """
        u_static = int(self.cfg.u_static)
        micro_bs = int(self.cfg.micro_bs)

        t_step0 = time.perf_counter() if sync_timings else 0.0
        if sync_timings:
            _sync_if_needed(self.device)

        if "hist_item_idx" not in batch or "cand_item_idx" not in batch:
            raise ValueError("GradCacheCoTrainer requires index-based batch with 'hist_item_idx' and 'cand_item_idx'")

        raw_h_idx = batch["hist_item_idx"].detach()
        raw_c_idx = batch["cand_item_idx"].detach()
        hist_item_idx_cpu = raw_h_idx if raw_h_idx.device.type == "cpu" else raw_h_idx.cpu()
        cand_item_idx_cpu = raw_c_idx if raw_c_idx.device.type == "cpu" else raw_c_idx.cpu()

        # 0. Unique-track packing (union hist_mask | causal_hist_mask so k_causal>1 never maps valid tracks to pad_slot)
        pack_hist_mask = resolve_pack_hist_mask(batch)
        if prefetched_frontend is not None:
            packed, u_feats_cpu, u_scales_cpu, u_aux_cpu = prefetched_frontend
            u_eff = int(packed.unique_track_ids.shape[0])
        else:
            u_eff = u_static
            if bool(self.cfg.dynamic_u_bucket) and _is_nvidia_cuda(self.device):
                n_uniq_est = count_unique_active_tracks(
                    hist_item_idx_cpu,
                    cand_item_idx_cpu,
                    hist_mask=pack_hist_mask,
                    cand_valid_mask=batch.get("cand_valid_mask"),
                    extra_item_idx=batch.get("causal_item_idx"),
                    extra_valid_mask=batch.get("causal_valid_mask"),
                )
                u_eff = resolve_effective_u_cap(
                    n_uniq_est,
                    u_static=u_static,
                    micro_bs=micro_bs,
                    dynamic_u_bucket=True,
                    device=self.device,
                )
            packed = pack_unique_track_batch(
                hist_item_idx_cpu,
                cand_item_idx_cpu,
                u_static=u_eff,
                n_catalog_items=self.frontend_store.n_items,
                hist_mask=pack_hist_mask,
                cand_valid_mask=batch.get("cand_valid_mask"),
                pos_mask=batch.get("pos_mask"),
                extra_item_idx=batch.get("causal_item_idx"),
                extra_valid_mask=batch.get("causal_valid_mask"),
                overflow_policy=self.cfg.overflow_policy,
            )
            u_feats_cpu, u_scales_cpu, u_aux_cpu = self.frontend_store.read_batch(packed.unique_track_ids)
        n_micro = u_eff // micro_bs

        if packed.has_overflow:
            self.n_overflow_steps += 1
            self.n_overflow_tracks_total += packed.n_overflow_tracks
            log.warning(
                "GradCache unique-track overflow at step=%d: U=%d > u_static=%d "
                "(%d overflow tracks using frozen catalog fallback; total_overflow_steps=%d)",
                self.global_step,
                packed.n_unique_total,
                u_static,
                packed.n_overflow_tracks,
                self.n_overflow_steps,
            )

        # Move U_static frontend tensors & batch metadata to device
        t_h2d0 = time.perf_counter() if sync_timings else 0.0
        non_blocking = self.device.type == "cuda"
        u_feats_dev = u_feats_cpu.to(device=self.device, non_blocking=non_blocking)
        u_scales_dev = u_scales_cpu.to(device=self.device, non_blocking=non_blocking)
        u_aux_dev = u_aux_cpu.to(device=self.device, non_blocking=non_blocking)
        # Rank 3: deterministic contiguous center sub-crop curriculum (T=128 -> full T=240).
        # Zero randomness keeps drop_ratio=0.0 and can_cache_frozen_prefix 100% deterministic.
        subcrop_range = compute_active_subcrop_range(
            int(u_feats_dev.shape[2]),
            subcrop_t=int(self.cfg.subcrop_t),
            subcrop_frac=float(self.cfg.subcrop_frac),
            step=int(self.global_step),
            total_steps=int(self.cfg.total_steps),
        )
        if subcrop_range is not None:
            sc_s0, sc_s1 = subcrop_range
            u_feats_dev = u_feats_dev[:, :, sc_s0:sc_s1].contiguous()
            u_aux_dev = u_aux_dev[:, sc_s0:sc_s1, :].contiguous()
        if non_blocking and hasattr(self.frontend_store, "record_pinned_h2d_done"):
            self.frontend_store.record_pinned_h2d_done(u_feats_cpu, self.device)
        valid_mask_dev = packed.valid_unique_mask.to(device=self.device, non_blocking=non_blocking)
        total_valid_count = valid_mask_dev.float().sum().clamp(min=1.0)

        eng_in: ImplicitEngagement = batch["hist_engagement"]
        eng_dev = ImplicitEngagement(
            completion_ratio=eng_in.completion_ratio.to(device=self.device, non_blocking=non_blocking),
            play_count=eng_in.play_count.to(device=self.device, non_blocking=non_blocking),
            recency_sec=eng_in.recency_sec.to(device=self.device, non_blocking=non_blocking),
            delta_prev_sec=eng_in.delta_prev_sec.to(device=self.device, non_blocking=non_blocking),
            session_boundary=eng_in.session_boundary.to(device=self.device, non_blocking=non_blocking),
            rel_age_days=(
                eng_in.rel_age_days.to(device=self.device, non_blocking=non_blocking)
                if eng_in.rel_age_days is not None
                else None
            ),
            prev_is_skip_proxy=(
                eng_in.prev_is_skip_proxy.to(device=self.device, non_blocking=non_blocking)
                if eng_in.prev_is_skip_proxy is not None
                else None
            ),
            is_skip_proxy=(
                eng_in.is_skip_proxy.to(device=self.device, non_blocking=non_blocking)
                if eng_in.is_skip_proxy is not None
                else None
            ),
            causal_completion_v2=(
                eng_in.causal_completion_v2.to(device=self.device, non_blocking=non_blocking)
                if eng_in.causal_completion_v2 is not None
                else None
            ),
            completion_is_proxy=bool(eng_in.completion_is_proxy),
        )
        c_eng_in: ImplicitEngagement | None = batch.get("causal_hist_engagement")
        c_eng_dev: ImplicitEngagement | None = None
        if c_eng_in is not None:
            c_eng_dev = ImplicitEngagement(
                completion_ratio=c_eng_in.completion_ratio.to(device=self.device, non_blocking=non_blocking),
                play_count=c_eng_in.play_count.to(device=self.device, non_blocking=non_blocking),
                recency_sec=c_eng_in.recency_sec.to(device=self.device, non_blocking=non_blocking),
                delta_prev_sec=c_eng_in.delta_prev_sec.to(device=self.device, non_blocking=non_blocking),
                session_boundary=c_eng_in.session_boundary.to(device=self.device, non_blocking=non_blocking),
                rel_age_days=(
                    c_eng_in.rel_age_days.to(device=self.device, non_blocking=non_blocking)
                    if c_eng_in.rel_age_days is not None
                    else None
                ),
                prev_is_skip_proxy=(
                    c_eng_in.prev_is_skip_proxy.to(device=self.device, non_blocking=non_blocking)
                    if c_eng_in.prev_is_skip_proxy is not None
                    else None
                ),
                is_skip_proxy=None,
                causal_completion_v2=(
                    c_eng_in.causal_completion_v2.to(device=self.device, non_blocking=non_blocking)
                    if c_eng_in.causal_completion_v2 is not None
                    else None
                ),
                completion_is_proxy=bool(c_eng_in.completion_is_proxy),
            )
        batch_dev: dict[str, Any] = {
            "hist_engagement": eng_dev,
            "causal_hist_engagement": c_eng_dev,
            "hist_mask": batch["hist_mask"].to(device=self.device, non_blocking=non_blocking),
            "pos_mask": batch["pos_mask"].to(device=self.device, non_blocking=non_blocking),
            "cand_valid_mask": (
                batch["cand_valid_mask"].to(device=self.device, non_blocking=non_blocking)
                if batch.get("cand_valid_mask") is not None
                else None
            ),
            "log_q_correction": (
                batch["log_q_correction"].to(device=self.device, non_blocking=non_blocking)
                if batch.get("log_q_correction") is not None
                else None
            ),
            "skip_cand_mask": (
                batch["skip_cand_mask"].to(device=self.device, non_blocking=non_blocking)
                if batch.get("skip_cand_mask") is not None
                else None
            ),
        }

        if ref_unique_features is not None:
            z_ref_full: dict[str, torch.Tensor] | None = {
                k: v.detach().to(device=self.device, dtype=torch.float32)
                for k, v in ref_unique_features.items()
            }
        else:
            z_ref_full = self._gather_ref_unique_features(
                packed.unique_track_ids, u_feats_dev, u_scales_dev, u_aux_dev
            )
        if sync_timings:
            _sync_if_needed(self.device)
        h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0 if sync_timings else 0.0

        # Configure encoder mode (eval/drop=0 by default for exact extraction parity & TPU XLA)
        if self.cfg.encoder_eval_mode:
            self.audio_encoder.eval()
        else:
            self.audio_encoder.train()
        if self.cfg.freeze_tastexfmr:
            self.taste_model.eval()
        else:
            self.taste_model.train()

        self._zero_grads()

        # ------------------------------------------------------------------
        # PASS 1: `no_grad` micro-batched AudioEncoder forward -> `Z_leaf`
        # (Zero `.item()` syncs inside inner micro-batch loop)
        # When `use_frozen_prefix_cache` is True, splits into frozen prefix
        # (saved into preallocated contiguous buffer) + unfrozen suffix so
        # Pass 3 skips 100% of frozen stem/block recomputation.
        # ------------------------------------------------------------------
        t_p10 = time.perf_counter() if sync_timings else 0.0
        rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] | None = (
            [] if not self.cfg.encoder_eval_mode else None
        )
        clone_p1_out = self.cfg.use_compile and _is_nvidia_cuda(self.device)
        p1_chunks: list[list[torch.Tensor]] = [[] for _ in self.active_fields]
        use_pref_cache = (
            self.use_frozen_prefix_cache
            and self.encoder_prefix_mod is not None
            and self.encoder_suffix_mod is not None
        )
        if use_pref_cache:
            pref_ok_now, pref_start_now, pref_reason_now = can_cache_frozen_prefix(
                self.audio_encoder, self.cfg
            )
            if not pref_ok_now or pref_start_now != self.frozen_prefix_start_idx:
                raise RuntimeError(
                    "Fail-closed: frozen-prefix cache invalidated post-init "
                    f"(reason={pref_reason_now}, start_idx={pref_start_now} vs "
                    f"{self.frozen_prefix_start_idx}); aborting so unfrozen prefix "
                    "parameters never silently receive zero gradients."
                )
        with torch.no_grad():
            for mb_i in range(n_micro):
                s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                if rng_states is not None:
                    rng_states.append(_capture_device_rng_state(self.device))
                self._cudagraph_mark_step_begin()
                if use_pref_cache:
                    assert self.encoder_prefix_mod is not None and self.encoder_suffix_mod is not None
                    pref_mb = self.encoder_prefix_mod(u_feats_dev[s], u_scales_dev[s])
                    if (
                        self._frozen_prefix_buf is None
                        or self._frozen_prefix_buf.shape[0] < u_eff
                        or self._frozen_prefix_buf.shape[1:] != pref_mb.shape[1:]
                        or self._frozen_prefix_buf.dtype != pref_mb.dtype
                        or self._frozen_prefix_buf.device != pref_mb.device
                    ):
                        buf_rows = max(u_static, u_eff)
                        self._frozen_prefix_buf = torch.empty(
                            (buf_rows, *pref_mb.shape[1:]),
                            device=pref_mb.device,
                            dtype=pref_mb.dtype,
                        )
                    self._frozen_prefix_buf[s].copy_(pref_mb)
                    outs_mb = self.encoder_suffix_mod(self._frozen_prefix_buf[s], u_aux_dev[s])
                else:
                    outs_mb = self.encoder_mb_mod(u_feats_dev[s], u_scales_dev[s], u_aux_dev[s])
                for fi, t in enumerate(outs_mb):
                    p1_chunks[fi].append(t.clone() if clone_p1_out else t)

        z_leaf_tuple: tuple[torch.Tensor, ...] = tuple(
            torch.cat(p1_chunks[fi], dim=0).detach().requires_grad_(True)
            for fi in range(len(self.active_fields))
        )
        if sync_timings:
            _sync_if_needed(self.device)
        pass1_ms = (time.perf_counter() - t_p10) * 1000.0 if sync_timings else 0.0

        # ------------------------------------------------------------------
        # PASS 2: `TasteXfmr` forward + FULL-`U_static` Step 2 aux losses
        # (`clap2_l` 2-chunk consistency, VICReg, CF KoLeo) -> exact `G_z`
        # ------------------------------------------------------------------
        t_p20 = time.perf_counter() if sync_timings else 0.0
        want_c2l = float(self.cfg.clap2_l_chunk_consistency_weight) > 0.0
        has_aux_reg = any(
            float(getattr(self.cfg, attr)) > 0.0
            for attr in (
                "clap2_l_chunk_consistency_weight",
                "cross_head_vicreg_cov_weight",
                "cross_head_vicreg_var_weight",
                "cf_koleo_weight",
                "cf_var_weight",
                "head_mean_norm_weight",
            )
        )
        c2l_pair_full: torch.Tensor | None = None
        pvm_full: torch.Tensor | None = None
        if want_c2l:
            if not (("clap2_l_emb" in self.global_head_order) or ("clap2_l_emb" in self.active_fields)):
                raise ValueError(
                    "clap2_l_chunk_consistency_weight > 0 requires 'clap2_l_emb' in active_fields or global_head_order"
                )
            raw_c2l_pair = clap2_l_pair_ref if clap2_l_pair_ref is not None else batch.get("clap2_l_pair_ref")
            raw_pvm = pair_valid_mask if pair_valid_mask is not None else batch.get("pair_valid_mask")
            if raw_c2l_pair is not None:
                c2l_pair_full = raw_c2l_pair.detach().to(device=self.device, dtype=torch.float32)
                if raw_pvm is not None:
                    pvm_cpu = raw_pvm.detach().cpu().to(dtype=torch.bool)
                    if pvm_cpu.shape == packed.valid_unique_mask.shape:
                        eff_pvm_cpu = pvm_cpu & packed.valid_unique_mask
                        n_valid_pairs = int(eff_pvm_cpu.sum().item())
                        pvm_full = eff_pvm_cpu.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking)
                    else:
                        n_valid_pairs = int(pvm_cpu.sum().item())
                        pvm_full = pvm_cpu.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking)
                else:
                    n_valid_pairs = int(packed.valid_unique_mask.sum().item())
                    pvm_full = valid_mask_dev
                if n_valid_pairs == 0:
                    raise ValueError(
                        "Fail-closed: clap2_l_chunk_consistency_weight > 0 but pair_valid_mask has 0 valid pairs"
                    )
            elif raw_pvm is not None:
                pvm_cpu = raw_pvm.detach().cpu().to(dtype=torch.bool)
                if int(pvm_cpu.sum().item()) == 0:
                    raise ValueError(
                        "Fail-closed: clap2_l_chunk_consistency_weight > 0 but interleaved pair_valid_mask has 0 valid pairs"
                    )
                pvm_full = pvm_cpu.to(device=self.device, dtype=torch.bool, non_blocking=non_blocking)
            else:
                c2l_pair_full, pvm_full, n_valid_pairs = self._build_clap2_l_pair_from_sources(
                    packed,
                    valid_mask_dev=valid_mask_dev,
                    non_blocking=non_blocking,
                    prefetched_pair=prefetched_pair,
                )
                if c2l_pair_full is None or n_valid_pairs == 0:
                    raise ValueError(
                        "Fail-closed: clap2_l_chunk_consistency_weight > 0 requires a real second-chunk "
                        "source (`clap2_l_pair_ref`, `clap2_l_pair_table`, `pair_frontend_store`, or a "
                        "multi-chunk `__c0/__c1/__c2` frontend store) with >= 1 valid pair."
                    )

        total_pair_count = (
            (pvm_full & valid_mask_dev).float().sum().clamp(min=1.0)
            if (pvm_full is not None and pvm_full.shape == valid_mask_dev.shape)
            else (pvm_full.float().sum().clamp(min=1.0) if pvm_full is not None else total_valid_count)
        )

        encoder_frozen_this_step = (not bool(force_unfrozen_encoder)) and (
            int(self.global_step) < int(self.cfg.freeze_encoder_steps)
        )
        eng: ImplicitEngagement = batch_dev["hist_engagement"]
        use_moco_queue = (
            not packed.has_overflow
            and cand_item_idx_cpu.ndim == 1
            and int(self.cfg.moco_neg_k) > 0
            and self._moco_queue_valid is not None
            and bool(self._moco_queue_valid.any().item())
        )
        loss_causal_t = z_leaf_tuple[0].detach().new_zeros(())
        loss_enc_live: torch.Tensor | None = None
        with _amp_autocast_ctx(self.device, self.use_bf16):
            if not packed.has_overflow:
                h_local_dev = packed.hist_local_idx.to(device=self.device, non_blocking=non_blocking)
                c_local_dev = packed.cand_local_idx.to(device=self.device, non_blocking=non_blocking)
                if use_moco_queue:
                    # P0-1: Decouple AudioEncoder from unbalanced detached MoCo Q negatives!
                    # Keep MoCo strictly for TasteXfmr (z_leaf.detach()) so TasteXfmr gets full Q negatives,
                    # while AudioEncoder contrast routes strictly through balanced live-only InfoNCE
                    # (zero-sum VJP across live candidates => net_cone_pull == 0.0).
                    z_leaf_det_tuple = tuple(z.detach() for z in z_leaf_tuple)
                    table_m = _table_tuple_to_track_audio_features(z_leaf_det_tuple, self.active_fields)
                    hist_audio_m = table_m.gather_leading(h_local_dev)
                    live_cand_audio_m = table_m.gather_leading(c_local_dev)
                    aug_cand_audio, aug_pos_mask, aug_valid_mask, aug_log_q, aug_skip = (
                        self._build_moco_augmented_candidates(
                            live_cand_audio_m, batch, batch_dev, hist_item_idx_cpu, cand_item_idx_cpu
                        )
                    )
                    out_m = self.taste_model(hist_audio_m, eng, batch_dev["hist_mask"], cand_audio=aug_cand_audio)
                    loss_taste, _ = self.criterion(
                        out_m,
                        aug_pos_mask,
                        cand_valid_mask=aug_valid_mask,
                        log_q_correction=aug_log_q,
                        skip_cand_mask=aug_skip,
                        return_metrics=False,
                    )
                    if self.enc_trainable_params and not encoder_frozen_this_step:
                        loss_enc_live = self.taste_step_mod(
                            h_local_dev,
                            c_local_dev,
                            eng.completion_ratio,
                            eng.play_count,
                            eng.recency_sec,
                            eng.delta_prev_sec,
                            eng.session_boundary,
                            batch_dev["hist_mask"],
                            batch_dev["pos_mask"],
                            batch_dev["cand_valid_mask"],
                            batch_dev["log_q_correction"],
                            batch_dev["skip_cand_mask"],
                            *z_leaf_tuple,
                            rel_age_days=eng.rel_age_days,
                            prev_is_skip_proxy=eng.prev_is_skip_proxy,
                            is_skip_proxy=eng.is_skip_proxy,
                            causal_completion_v2=eng.causal_completion_v2,
                            completion_is_proxy=bool(eng.completion_is_proxy),
                        )
                else:
                    loss_taste = self.taste_step_mod(
                        h_local_dev,
                        c_local_dev,
                        eng.completion_ratio,
                        eng.play_count,
                        eng.recency_sec,
                        eng.delta_prev_sec,
                        eng.session_boundary,
                        batch_dev["hist_mask"],
                        batch_dev["pos_mask"],
                        batch_dev["cand_valid_mask"],
                        batch_dev["log_q_correction"],
                        batch_dev["skip_cand_mask"],
                        *z_leaf_tuple,
                        rel_age_days=eng.rel_age_days,
                        prev_is_skip_proxy=eng.prev_is_skip_proxy,
                        is_skip_proxy=eng.is_skip_proxy,
                        causal_completion_v2=eng.causal_completion_v2,
                        completion_is_proxy=bool(eng.completion_is_proxy),
                    )
            else:
                loss_taste = self._run_pass2_taste_with_overflow(
                    z_leaf_tuple, packed, batch_dev, hist_item_idx_cpu, cand_item_idx_cpu
                )

            if (
                int(self.cfg.k_causal) > 1
                and float(self.cfg.causal_loss_weight) > 0.0
                and batch.get("causal_pos") is not None
                and batch.get("causal_item_idx") is not None
                and batch.get("causal_artist_id") is not None
                and batch.get("causal_valid_mask") is not None
            ):
                loss_causal_val = self._compute_multi_target_causal_loss(
                    z_leaf_tuple, packed, batch, batch_dev, hist_item_idx_cpu
                )
                loss_causal_t = loss_causal_val.detach()
                loss_taste = loss_taste + float(self.cfg.causal_loss_weight) * loss_causal_val

        # Compute VICReg + CF KoLeo + clap2_l consistency ONCE on full Pass-2 Z_leaf (U_static) in fp32
        loss_aux_t = loss_taste.detach().new_zeros(())
        aux_vals: dict[str, torch.Tensor] = {
            k: loss_taste.detach().new_zeros(())
            for k in ("clap2_l_cons", "vicreg_cov", "vicreg_var", "cf_koleo", "cf_var", "head_mean_norm")
        }
        if loss_enc_live is not None:
            # Accumulate balanced live-only InfoNCE gradients strictly into `z_leaf_tuple`
            # without touching `taste_model` parameter gradients (which come from MoCo `loss_taste`).
            loss_enc_live.backward(inputs=list(z_leaf_tuple))

        if has_aux_reg:
            z_leaf_map = dict(zip(self.active_fields, z_leaf_tuple, strict=True))
            aux_out = compute_gradcache_aux_losses(
                z_leaf_map,
                valid_mask_dev,
                global_head_order=self.global_head_order,
                global_head_dims=self.global_head_dims,
                cfg=self.cfg,
                total_valid_count=total_valid_count,
                clap2_l_pair_mb=c2l_pair_full,
                pair_valid_mask_mb=pvm_full,
                total_pair_count=total_pair_count,
            )
            loss_aux_t = aux_out["weighted_total"].detach()
            for ak in aux_vals:
                aux_vals[ak] = aux_out[ak].detach()
            (loss_taste + aux_out["weighted_total"]).backward()
        else:
            loss_taste.backward()

        # Extract upstream gradients `G_z` strictly zeroed on padded slots
        gz_dict: dict[str, torch.Tensor] = {}
        for k, z_leaf in zip(self.active_fields, z_leaf_tuple, strict=True):
            if z_leaf.grad is None:
                gz_dict[k] = torch.zeros_like(z_leaf)
            else:
                m_nd = valid_mask_dev.to(dtype=z_leaf.grad.dtype)
                while m_nd.ndim < z_leaf.grad.ndim:
                    m_nd = m_nd.unsqueeze(-1)
                gz_dict[k] = z_leaf.grad.detach() * m_nd

        if corrupt_gz_hook is not None:
            gz_dict = corrupt_gz_hook(gz_dict)
        if sync_timings:
            _sync_if_needed(self.device)
        pass2_ms = (time.perf_counter() - t_p20) * 1000.0 if sync_timings else 0.0

        # ------------------------------------------------------------------
        # PASS 3: Micro-batched `AudioEncoder` forward WITH grad + exact VJP
        # surrogate + light Stage-1 EMA anchor (zero `.item()` syncs inside)
        # ------------------------------------------------------------------
        t_p30 = time.perf_counter() if sync_timings else 0.0
        anchor_w = float(self.cfg.anchor_weight)
        loss_anchor_accum = loss_taste.detach().new_zeros(())
        if self.enc_trainable_params and not encoder_frozen_this_step:
            for mb_i in range(n_micro):
                s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                if rng_states is not None:
                    _restore_device_rng_state(self.device, rng_states[mb_i])
                self._cudagraph_mark_step_begin()
                if use_pref_cache:
                    assert self.encoder_suffix_mod is not None and self._frozen_prefix_buf is not None
                    z_mb_tuple = self.encoder_suffix_mod(self._frozen_prefix_buf[s], u_aux_dev[s])
                else:
                    z_mb_tuple = self.encoder_mb_mod(u_feats_dev[s], u_scales_dev[s], u_aux_dev[s])

                v_mb = valid_mask_dev[s]
                surrogate = z_mb_tuple[0].new_zeros(())
                for k, z_t in zip(self.active_fields, z_mb_tuple, strict=True):
                    g_mb = gz_dict[k][s]
                    m_nd = v_mb.to(dtype=z_t.dtype)
                    while m_nd.ndim < z_t.ndim:
                        m_nd = m_nd.unsqueeze(-1)
                    surrogate = surrogate + (z_t.float() * (g_mb.float() * m_nd.float())).sum()

                if anchor_w > 0.0 and z_ref_full is not None:
                    z_mb_map = dict(zip(self.active_fields, z_mb_tuple, strict=True))
                    z_ref_mb_map = {k: v[s] for k, v in z_ref_full.items()}
                    anc_mb = stage1_anchor_loss(
                        z_mb_map,
                        z_ref_mb_map,
                        v_mb,
                        total_valid_count=total_valid_count,
                        include_cf=bool(self.cfg.anchor_include_cf),
                        global_head_dims=self.global_head_dims,
                    )
                    surrogate = surrogate + anchor_w * anc_mb
                    loss_anchor_accum = loss_anchor_accum + anc_mb.detach()

                surrogate.backward()
        if sync_timings:
            _sync_if_needed(self.device)
        pass3_ms = (time.perf_counter() - t_p30) * 1000.0 if sync_timings else 0.0

        # ------------------------------------------------------------------
        # Fail-Closed NaN/Inf Guard BEFORE `clip_grad_norm_` and `opt.step()`
        # ------------------------------------------------------------------
        t_opt0 = time.perf_counter() if sync_timings else 0.0
        enc_grad_norm_t = _compute_grad_norm_no_clip(self.enc_trainable_params, loss_taste)
        taste_grad_norm_t = _compute_grad_norm_no_clip(self.taste_trainable_params, loss_taste)

        finite_ok_t: torch.Tensor | None = None
        if self.cfg.nan_guard_before_step:
            z_finite = torch.stack([torch.isfinite(z.detach()).all() for z in z_leaf_tuple]).all()
            pair_finite = (
                torch.isfinite(c2l_pair_full).all()
                if c2l_pair_full is not None
                else z_finite.new_tensor(True)
            )
            all_ok_t = (
                torch.isfinite(loss_taste.detach())
                & torch.isfinite(loss_anchor_accum)
                & torch.isfinite(loss_aux_t)
                & torch.isfinite(enc_grad_norm_t)
                & torch.isfinite(taste_grad_norm_t)
                & z_finite
                & pair_finite
            )
            finite_ok_t = all_ok_t
            if (check_finite or return_metrics) and not bool(all_ok_t.item()):
                self._zero_grads()
                raise GradCacheNaNError(
                    f"Fail-closed NaN/Inf guard triggered BEFORE opt.step() at step={self.global_step}: "
                    f"loss_taste={float(loss_taste.detach().item())}, "
                    f"loss_anchor={float(loss_anchor_accum.item())}, "
                    f"loss_aux={float(loss_aux_t.item())}, "
                    f"enc_grad_norm={float(enc_grad_norm_t.item())}, "
                    f"taste_grad_norm={float(taste_grad_norm_t.item())}, "
                    f"z_finite={bool(z_finite.item())}, "
                    f"pair_finite={bool(pair_finite.item())}"
                )

        if step_optimizers:
            # On deferred check_finite=False steps with nan_guard_before_step=True, guard
            # weights, optimizer state, and EMA shadows on-device with zero host syncs so
            # a NaN/Inf step can never poison trainable weights or EMA.
            guard_deferred = (
                finite_ok_t is not None
                and not (check_finite or return_metrics)
            )
            saved_params: list[tuple[torch.Tensor, torch.Tensor]] = []
            saved_opt_state: list[tuple[dict[str, Any], str, torch.Tensor]] = []
            saved_ema_shadows: list[tuple[dict[str, torch.Tensor], str, torch.Tensor]] = []
            if guard_deferred:
                assert finite_ok_t is not None
                use_prealloc = bool(self.cfg.guard_deferred_prealloc)
                all_trainable = list(self.taste_trainable_params) + list(self.enc_trainable_params)
                seen_pids: set[int] = set()
                p_srcs: list[torch.Tensor] = []
                p_dsts: list[torch.Tensor] = []
                for p in all_trainable:
                    pid = id(p)
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    if use_prealloc:
                        buf = self._guard_param_bufs.get(pid)
                        if buf is None or buf.shape != p.shape or buf.dtype != p.dtype or buf.device != p.device:
                            buf = torch.empty_like(p.detach())
                            self._guard_param_bufs[pid] = buf
                        p_srcs.append(p.detach())
                        p_dsts.append(buf)
                        saved_params.append((p, buf))
                    else:
                        saved_params.append((p, p.detach().clone()))
                    if p.grad is not None:
                        zk = (p.grad.device, p.grad.dtype)
                        z_sc = self._guard_zero_scalars.get(zk)
                        if z_sc is None:
                            z_sc = torch.zeros((), device=p.grad.device, dtype=p.grad.dtype)
                            self._guard_zero_scalars[zk] = z_sc
                        p.grad.copy_(torch.where(finite_ok_t, p.grad, z_sc))
                if use_prealloc and p_dsts:
                    if not is_xla_device(finite_ok_t.device) and hasattr(torch, "_foreach_copy_"):
                        torch._foreach_copy_(p_dsts, p_srcs)
                    else:
                        for d_t, s_t in zip(p_dsts, p_srcs, strict=True):
                            d_t.copy_(s_t)

                o_srcs: list[torch.Tensor] = []
                o_dsts: list[torch.Tensor] = []
                for opt in (self.taste_optimizer, self.enc_optimizer):
                    if opt is None:
                        continue
                    for st in opt.state.values():
                        if isinstance(st, dict):
                            for sk, sv in st.items():
                                if (
                                    isinstance(sv, torch.Tensor)
                                    and sv.is_floating_point()
                                    and sv.device == finite_ok_t.device
                                ):
                                    if use_prealloc:
                                        ok_key = (id(st), sk)
                                        buf = self._guard_opt_bufs.get(ok_key)
                                        if buf is None or buf.shape != sv.shape or buf.dtype != sv.dtype or buf.device != sv.device:
                                            buf = torch.empty_like(sv.detach())
                                            self._guard_opt_bufs[ok_key] = buf
                                        o_srcs.append(sv.detach())
                                        o_dsts.append(buf)
                                        saved_opt_state.append((st, sk, buf))
                                    else:
                                        saved_opt_state.append((st, sk, sv.detach().clone()))
                if use_prealloc and o_dsts:
                    if not is_xla_device(finite_ok_t.device) and hasattr(torch, "_foreach_copy_"):
                        torch._foreach_copy_(o_dsts, o_srcs)
                    else:
                        for d_t, s_t in zip(o_dsts, o_srcs, strict=True):
                            d_t.copy_(s_t)

                e_groups: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
                for ema in (self.enc_ema, self.taste_ema):
                    if ema is None or not hasattr(ema, "shadow"):
                        continue
                    eid = id(ema)
                    for ek, ev in ema.shadow.items():
                        if isinstance(ev, torch.Tensor) and not ev.is_meta:
                            if use_prealloc:
                                ek_key = (eid, ek)
                                buf = self._guard_ema_bufs.get(ek_key)
                                if buf is None or buf.shape != ev.shape or buf.dtype != ev.dtype or buf.device != ev.device:
                                    buf = torch.empty_like(ev.detach())
                                    self._guard_ema_bufs[ek_key] = buf
                                srcs_g, dsts_g = e_groups.setdefault(ev.device, ([], []))
                                srcs_g.append(ev.detach())
                                dsts_g.append(buf)
                                saved_ema_shadows.append((ema.shadow, ek, buf))
                            else:
                                saved_ema_shadows.append((ema.shadow, ek, ev.detach().clone()))
                if use_prealloc:
                    for dev_g, (e_srcs, e_dsts) in e_groups.items():
                        if e_dsts:
                            if not is_xla_device(dev_g) and hasattr(torch, "_foreach_copy_"):
                                torch._foreach_copy_(e_dsts, e_srcs)
                            else:
                                for d_t, s_t in zip(e_dsts, e_srcs, strict=True):
                                    d_t.copy_(s_t)

            use_foreach_clip = not is_xla_device(self.device)
            use_cwd = bool(self.cfg.cautious_wd)
            if self.taste_optimizer is not None and not self.cfg.freeze_tastexfmr:
                if float(self.cfg.tastexfmr_grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.taste_trainable_params,
                        max_norm=float(self.cfg.tastexfmr_grad_clip),
                        foreach=use_foreach_clip,
                    )
                taste_pre = snapshot_cautious_wd_params(self.taste_optimizer) if use_cwd else None
                self.taste_optimizer.step()
                if taste_pre is not None:
                    apply_cautious_weight_decay_from_update(self.taste_optimizer, taste_pre)
                if self.taste_scheduler is not None:
                    self.taste_scheduler.step()
            if self.enc_optimizer is not None and not encoder_frozen_this_step:
                if float(self.cfg.encoder_grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.enc_trainable_params,
                        max_norm=float(self.cfg.encoder_grad_clip),
                        foreach=use_foreach_clip,
                    )
                enc_pre = snapshot_cautious_wd_params(self.enc_optimizer) if use_cwd else None
                self.enc_optimizer.step()
                if enc_pre is not None:
                    apply_cautious_weight_decay_from_update(self.enc_optimizer, enc_pre)
                if self.enc_scheduler is not None:
                    self.enc_scheduler.step()
            if self.enc_ema is not None and self.enc_optimizer is not None and not encoder_frozen_this_step:
                self.enc_ema.update(self.audio_encoder)
            if self.taste_ema is not None and not self.cfg.freeze_tastexfmr:
                self.taste_ema.update(self.taste_model)

            if guard_deferred:
                assert finite_ok_t is not None
                ok_by_dev: dict[torch.device, torch.Tensor] = {finite_ok_t.device: finite_ok_t}
                with torch.no_grad():
                    for p, old_p in saved_params:
                        p.copy_(torch.where(finite_ok_t, p, old_p))
                    for st, sk, old_sv in saved_opt_state:
                        cur_sv = st[sk]
                        cur_sv.copy_(torch.where(finite_ok_t, cur_sv, old_sv))
                    for shadow_dict, ek, old_ev in saved_ema_shadows:
                        cur_ev = shadow_dict[ek]
                        ev_dev = cur_ev.device
                        ok_ev = ok_by_dev.get(ev_dev)
                        if ok_ev is None:
                            ok_ev = finite_ok_t.to(device=ev_dev)
                            ok_by_dev[ev_dev] = ok_ev
                        cur_ev.copy_(torch.where(ok_ev, cur_ev, old_ev))

            self.global_step += 1

        # Enqueue detached live 1D candidate embeddings into MoCo ring buffer on every step.
        # On deferred fast steps (check_finite=False, return_metrics=False), gate slot writes
        # on-device with `finite_ok_t` so zero host syncs occur and NaN steps cannot poison the queue.
        if (
            step_optimizers
            and int(self.cfg.moco_neg_k) > 0
            and cand_item_idx_cpu.ndim == 1
            and not packed.has_overflow
        ):
            self._init_or_append_moco_queue(
                z_leaf_tuple,
                packed.cand_local_idx,
                cand_item_idx_cpu,
                batch.get("cand_artist_id"),
                finite_ok_t=(finite_ok_t if not (check_finite or return_metrics) else None),
            )

        if sync_timings:
            _sync_if_needed(self.device)
        opt_ms = (time.perf_counter() - t_opt0) * 1000.0 if sync_timings else 0.0
        step_ms = (time.perf_counter() - t_step0) * 1000.0 if sync_timings else 0.0

        if not return_metrics:
            if is_xla_device(self.device):
                xla_sync(wait=False)
            out_dev: dict[str, Any] = {
                "step": int(self.global_step),
                "_loss_taste_tensor": loss_taste.detach(),
                "_loss_anchor_tensor": loss_anchor_accum.detach(),
                "_loss_aux_tensor": loss_aux_t.detach(),
                "_loss_clap2_l_cons_tensor": aux_vals["clap2_l_cons"].detach(),
                "_loss_vicreg_cov_tensor": aux_vals["vicreg_cov"].detach(),
                "_loss_vicreg_var_tensor": aux_vals["vicreg_var"].detach(),
                "_loss_cf_koleo_tensor": aux_vals["cf_koleo"].detach(),
                "_loss_cf_var_tensor": aux_vals["cf_var"].detach(),
                "_loss_head_mean_norm_tensor": aux_vals["head_mean_norm"].detach(),
                "_loss_total_tensor": (
                    loss_taste.detach() + anchor_w * loss_anchor_accum.detach() + loss_aux_t.detach()
                ),
                "_enc_grad_norm_tensor": enc_grad_norm_t.detach(),
                "_taste_grad_norm_tensor": taste_grad_norm_t.detach(),
                "n_unique_total": int(packed.n_unique_total),
                "n_unique_cached": int(packed.n_unique_cached),
                "n_overflow_tracks": int(packed.n_overflow_tracks),
                "has_overflow": bool(packed.has_overflow),
            }
            if finite_ok_t is not None:
                out_dev["_finite_ok_tensor"] = finite_ok_t.detach()
            return out_dev

        _sync_if_needed(self.device)
        lt_val = float(loss_taste.detach().item())
        la_val = float(loss_anchor_accum.item())
        laux_val = float(loss_aux_t.item())
        out_metrics: dict[str, Any] = {
            "step": int(self.global_step),
            "loss_taste": lt_val,
            "loss_anchor": la_val,
            "loss_aux": laux_val,
            "loss_clap2_l_cons": float(aux_vals["clap2_l_cons"].item()),
            "loss_vicreg_cov": float(aux_vals["vicreg_cov"].item()),
            "loss_vicreg_var": float(aux_vals["vicreg_var"].item()),
            "loss_cf_koleo": float(aux_vals["cf_koleo"].item()),
            "loss_cf_var": float(aux_vals["cf_var"].item()),
            "loss_head_mean_norm": float(aux_vals["head_mean_norm"].item()),
            "loss_total": float(lt_val + anchor_w * la_val + laux_val),
            "enc_grad_norm": float(enc_grad_norm_t.item()),
            "taste_grad_norm": float(taste_grad_norm_t.item()),
            "n_unique_total": int(packed.n_unique_total),
            "n_unique_cached": int(packed.n_unique_cached),
            "u_effective": int(u_eff),
            "subcrop_frames": int(subcrop_range[1] - subcrop_range[0]) if subcrop_range is not None else int(u_feats_cpu.shape[2]),
            "loss_causal": float(loss_causal_t.item()),
            "n_overflow_tracks": int(packed.n_overflow_tracks),
            "has_overflow": bool(packed.has_overflow),
            "global_head_order": list(self.global_head_order),
            "encoder_frozen": bool(encoder_frozen_this_step),
            "encoder_lr": (
                float(self.enc_optimizer.param_groups[0]["lr"])
                if (self.enc_optimizer is not None and not encoder_frozen_this_step)
                else 0.0
            ),
            "tastexfmr_lr": (
                float(self.taste_optimizer.param_groups[0]["lr"])
                if self.taste_optimizer is not None
                else 0.0
            ),
        }
        with torch.no_grad():
            z_leaf_det = dict(zip(self.active_fields, z_leaf_tuple, strict=True))
            det_heads: dict[str, torch.Tensor] = {}
            if "global_acoustic" in z_leaf_det and self.global_head_order:
                det_heads = split_global_acoustic_heads(
                    z_leaf_det["global_acoustic"].detach(),
                    self.global_head_order,
                    self.global_head_dims,
                )
            if "clap2_l_emb" not in det_heads and "clap2_l_emb" in z_leaf_det:
                det_heads["clap2_l_emb"] = z_leaf_det["clap2_l_emb"].detach()
            if "cf_emb" in z_leaf_det:
                det_heads["cf_emb"] = z_leaf_det["cf_emb"].detach()
            if det_heads:
                _, mu_norms_t = compute_head_mean_norm_loss(
                    det_heads, valid_mask_dev, head_names=tuple(det_heads.keys())
                )
                out_metrics["head_mu_norms"] = {k: round(float(v.item()), 5) for k, v in mu_norms_t.items()}
            else:
                out_metrics["head_mu_norms"] = {}
        if sync_timings:
            out_metrics["stage_timings_ms"] = {
                "h2d_ms": round(h2d_ms, 3),
                "pass1_ms": round(pass1_ms, 3),
                "pass2_ms": round(pass2_ms, 3),
                "pass3_ms": round(pass3_ms, 3),
                "opt_ms": round(opt_ms, 3),
                "step_ms": round(step_ms, 3),
            }
        return out_metrics


# ---------------------------------------------------------------------------
# Checkpoint Loaders for Co-Training Startup
# ---------------------------------------------------------------------------


def load_models_for_cotrain(
    *,
    encoder_ckpt: str | Path,
    tastexfmr_ckpt: str | Path,
    use_encoder_ema: bool = True,
    use_tastexfmr_ema: bool = True,
    map_location: str | torch.device = "cpu",
    wave0_aspect6: bool = False,
    n_aspects: int = 0,
    n_pos_prototypes: int = 0,
    use_v2_session_recency_emb: bool = False,
    parattt_hybrid: bool = False,
    parattt_layer_indices: tuple[int, ...] | None = None,
    final_block_branch: bool = False,
    final_branch_n: int = 0,
) -> tuple[EncoderV2Base, UserTasteTransformer, dict[str, Any]]:
    """Load `EncoderV2Base` (`stage2_best.pt`) and `UserTasteTransformer` (`sft_best.pt`) for co-training."""
    enc_ckpt = load_v2_checkpoint(
        encoder_ckpt,
        model=None,
        use_ema=bool(use_encoder_ema),
        restore_rng=False,
        map_location="cpu",
        with_teacher_heads=False,
    )
    audio_encoder = enc_ckpt["model"]
    assert isinstance(audio_encoder, EncoderV2Base)

    raw_taste_ckpt = torch.load(Path(tastexfmr_ckpt), map_location="cpu", weights_only=False)
    model_cfg_dict = raw_taste_ckpt.get("model_cfg") or raw_taste_ckpt.get("config")
    if not isinstance(model_cfg_dict, dict):
        raise ValueError(
            f"TasteXfmr checkpoint missing 'model_cfg' / 'config' dict: {tastexfmr_ckpt}"
        )
    orig_taste_cfg = TasteXfmrConfig(**model_cfg_dict)
    eff_cfg_dict = dict(model_cfg_dict)
    wave0_upgraded = False
    if (
        wave0_aspect6
        or int(n_aspects) > 0
        or int(n_pos_prototypes) > 0
        or use_v2_session_recency_emb
        or parattt_hybrid
        or final_block_branch
        or parattt_layer_indices is not None
        or int(final_branch_n) > 0
    ):
        if wave0_aspect6:
            target_n_aspects = int(n_aspects) if int(n_aspects) > 0 else 6
            target_n_pos = int(n_pos_prototypes) if int(n_pos_prototypes) > 0 else 24
            target_v2_emb = True
            eff_cfg_dict["use_max_prototype_routing"] = True
            if int(eff_cfg_dict.get("clap2_l_dim", 0)) == 0:
                enc_c2l_ok = (
                    bool(getattr(audio_encoder.cfg, "use_clap2_l_head", False))
                    and getattr(audio_encoder, "clap2_l_head", None) is not None
                )
                enc_c2l_dim = int(getattr(audio_encoder.cfg, "clap2_l_dim", 0)) if enc_c2l_ok else 0
                base_glob = (
                    int(audio_encoder.cfg.mulan_dim)
                    + int(audio_encoder.cfg.clap2_dim)
                    + int(audio_encoder.cfg.mert_dim)
                )
                if enc_c2l_dim > 0 and int(eff_cfg_dict.get("global_acoustic_dim", 0)) == base_glob + enc_c2l_dim:
                    eff_cfg_dict["global_acoustic_dim"] = base_glob
                    eff_cfg_dict["clap2_l_dim"] = enc_c2l_dim
        else:
            target_n_aspects = int(n_aspects) if int(n_aspects) > 0 else int(orig_taste_cfg.n_aspects)
            target_n_pos = int(n_pos_prototypes) if int(n_pos_prototypes) > 0 else int(orig_taste_cfg.n_pos_prototypes)
            target_v2_emb = bool(use_v2_session_recency_emb or orig_taste_cfg.use_v2_session_recency_emb)
        eff_cfg_dict["n_aspects"] = target_n_aspects
        eff_cfg_dict["n_pos_prototypes"] = target_n_pos
        eff_cfg_dict["use_v2_session_recency_emb"] = target_v2_emb
        if parattt_hybrid:
            eff_cfg_dict["use_parattt_hybrid"] = True
        if parattt_layer_indices is not None:
            eff_cfg_dict["parattt_layer_indices"] = tuple(int(i) for i in parattt_layer_indices)
        if final_block_branch:
            eff_cfg_dict["use_final_block_branch"] = True
        if int(final_branch_n) > 0:
            eff_cfg_dict["final_branch_n"] = int(final_branch_n)
        taste_cfg = TasteXfmrConfig(**eff_cfg_dict)
        wave0_upgraded = (taste_cfg.to_dict() != orig_taste_cfg.to_dict())
    else:
        taste_cfg = orig_taste_cfg

    taste_model = UserTasteTransformer(taste_cfg)
    taste_model.assert_no_item_id_tables()
    assert_no_catalog_buffer_leakage(taste_model)

    raw_model_state = raw_taste_ckpt.get("model_state")
    raw_ema_state = raw_taste_ckpt.get("ema_state")
    used_taste_ema = False
    if wave0_upgraded:
        if isinstance(raw_ema_state, dict) and use_tastexfmr_ema:
            src_state = raw_ema_state.get("shadow", raw_ema_state)
            used_taste_ema = True
        elif isinstance(raw_model_state, dict):
            src_state = raw_model_state
            used_taste_ema = str(raw_taste_ckpt.get("selected_source", "")).endswith("ema")
        elif isinstance(raw_ema_state, dict):
            src_state = raw_ema_state.get("shadow", raw_ema_state)
            used_taste_ema = True
        else:
            raise ValueError(
                f"TasteXfmr checkpoint missing both 'model_state' and 'ema_state': {tastexfmr_ckpt}"
            )
        warm_rep = taste_model.load_state_dict_warm_start(
            src_state,
            src_cfg=orig_taste_cfg,
            allow_pos_query_expand=True,
        )
        new_wave0_keys = warm_rep["missing"]
        log.info(
            "Upgraded TasteXfmr checkpoint %s -> Wave-0 config (n_aspects=%d, n_pos_prototypes=%d, "
            "v2_session_recency_emb=%s, global_acoustic_dim=%d, clap2_l_dim=%d; %d new keys initialized)",
            tastexfmr_ckpt,
            int(taste_cfg.n_aspects),
            int(taste_cfg.n_pos_prototypes),
            bool(taste_cfg.use_v2_session_recency_emb),
            int(taste_cfg.global_acoustic_dim),
            int(taste_cfg.clap2_l_dim),
            len(new_wave0_keys),
        )
    elif isinstance(raw_model_state, dict):
        taste_ema = TasteModelEMA(taste_model) if use_tastexfmr_ema else None
        load_taste_checkpoint(
            tastexfmr_ckpt,
            model=taste_model,
            ema=taste_ema,
            restore_rng=False,
            map_location="cpu",
        )
        if use_tastexfmr_ema and taste_ema is not None and raw_ema_state is not None:
            raw_state = taste_model.state_dict()
            taste_model.load_state_dict({
                k: v.to(device=raw_state[k].device, dtype=raw_state[k].dtype)
                for k, v in taste_ema.shadow.items()
                if k in raw_state
            })
            used_taste_ema = True
        elif str(raw_taste_ckpt.get("selected_source", "")).endswith("ema"):
            used_taste_ema = True
    elif isinstance(raw_ema_state, dict):
        ema_src = raw_ema_state.get("shadow", raw_ema_state)
        if not isinstance(ema_src, dict):
            raise ValueError(f"TasteXfmr checkpoint has invalid 'ema_state': {tastexfmr_ckpt}")
        taste_model.load_state_dict(ema_src)
        used_taste_ema = True
    else:
        raise ValueError(
            f"TasteXfmr checkpoint missing both 'model_state' and 'ema_state': {tastexfmr_ckpt}"
        )

    for k, v in taste_model.state_dict().items():
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(
                f"Fail-closed: non-finite tensor in TasteXfmr checkpoint {tastexfmr_ckpt} key={k!r}"
            )
    assert_no_catalog_buffer_leakage(taste_model)

    taste_step_raw = raw_taste_ckpt.get("step")
    if taste_step_raw is None:
        taste_step_raw = raw_taste_ckpt.get("selected_step", 0)
    taste_step = int(taste_step_raw or 0)

    target_dev = torch.device(map_location)
    if target_dev.type != "cpu":
        audio_encoder = audio_encoder.to(target_dev)
        taste_model = taste_model.to(target_dev)
        _device_sync(target_dev)

    meta = {
        "encoder_ckpt": str(encoder_ckpt),
        "encoder_step": int(enc_ckpt.get("step", 0)),
        "encoder_stage": str(enc_ckpt.get("stage", "")),
        "tastexfmr_ckpt": str(tastexfmr_ckpt),
        "tastexfmr_step": taste_step,
        "tastexfmr_selected_source": str(raw_taste_ckpt.get("selected_source", "")),
        "tastexfmr_used_ema": bool(used_taste_ema),
        "tastexfmr_cfg_key": "model_cfg" if isinstance(raw_taste_ckpt.get("model_cfg"), dict) else "config",
        "tastexfmr_cfg": taste_cfg.to_dict(),
    }
    return audio_encoder, taste_model, meta
