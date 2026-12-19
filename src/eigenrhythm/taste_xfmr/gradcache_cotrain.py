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

import json
import logging
import os
from collections.abc import Mapping, Sequence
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
from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA, load_v2_checkpoint, save_v2_checkpoint
from eigenrhythm.encoder_v2.model import EncoderV2Base
from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    configure_end_to_end_finetuning,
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
    load_taste_checkpoint,
    maybe_compile_taste_module,
    save_taste_checkpoint,
    validate_catalog_index_bounds,
)

log = logging.getLogger("gradcache_cotrain")

GLOBAL_ACOUSTIC_HEAD_ORDER: tuple[str, ...] = ("mulan_emb", "clap2_emb", "mert_emb")
TRACK_AUDIO_FIELDS: tuple[str, ...] = (
    "stream_compact",
    "trajectory",
    "dynamics_16",
    "stem_active",
    "global_acoustic",
    "acoustic_mrl_emb",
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
    anchor_weight: float = 0.05
    anchor_include_cf: bool = False
    encoder_ema_decay: float = 0.999
    tastexfmr_ema_decay: float = 0.999
    use_bf16: bool = True
    use_compile: bool = False
    compile_mode: str = "default"
    compile_backend: str | None = None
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
        if not (0.0 < float(self.encoder_lr_decay) <= 1.0):
            raise ValueError(f"encoder_lr_decay must be in (0, 1], got {self.encoder_lr_decay}")
        if float(self.anchor_weight) < 0.0:
            raise ValueError(f"anchor_weight must be >= 0.0, got {self.anchor_weight}")
        if self.overflow_policy not in ("fallback_frozen", "error"):
            raise ValueError(
                f"overflow_policy must be 'fallback_frozen' or 'error', got {self.overflow_policy!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_active_audio_fields(
    taste_cfg: TasteXfmrConfig,
    audio_encoder: EncoderV2Base,
) -> tuple[str, ...]:
    """Return the exact ordered `TrackAudioFeatures` fields active for `(taste_cfg, audio_encoder)`."""
    fields: list[str] = ["stream_compact", "trajectory", "dynamics_16", "stem_active"]
    if int(taste_cfg.global_acoustic_dim) > 0:
        expected_glob = (
            int(audio_encoder.cfg.mulan_dim)
            + int(audio_encoder.cfg.clap2_dim)
            + int(audio_encoder.cfg.mert_dim)
        )
        if int(taste_cfg.global_acoustic_dim) != expected_glob:
            raise ValueError(
                f"TasteXfmr global_acoustic_dim={taste_cfg.global_acoustic_dim} != "
                f"AudioEncoder global head sum={expected_glob}"
            )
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


class AlignedFrontendStore:
    """Catalog-indexed read-only frontend store returning `(feats, lo_sc, aux_stats)` for `U_static` IDs.

    Aligns one or more `DiskFrontendMmapCache` directories to the exact catalog track index
    ordering (`0..N-1`) used by `PackedTasteSequenceDataset`, failing closed on any missing
    track ID or out-of-bounds index.
    """

    def __init__(
        self,
        frontend_cache_dirs: Sequence[str | Path],
        *,
        ordered_track_ids: Sequence[str] | None = None,
        max_catalog_size: int | None = None,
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
        default_order: list[str] = []
        for r_idx, r in enumerate(self._readers):
            for k in r.keys:
                if k not in key_to_src:
                    key_to_src[k] = (r_idx, r.key_to_slot[k])
                    default_order.append(k)

        if ordered_track_ids is not None:
            keys = [str(k) for k in ordered_track_ids]
            missing = [k for k in keys if k not in key_to_src]
            if missing:
                raise KeyError(
                    f"Fail-closed frontend alignment error: {len(missing)} catalog track_ids missing "
                    f"from frontend caches (first 5: {missing[:5]})"
                )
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

        self._buf_len: int = 0
        self._feats_buf: np.ndarray | None = None
        self._scales_buf: np.ndarray | None = None
        self._aux_buf: np.ndarray | None = None

    def close(self) -> None:
        for r in self._readers:
            r.close()

    def __enter__(self) -> AlignedFrontendStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ensure_buffers(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._buf_len != n or self._feats_buf is None or self._scales_buf is None or self._aux_buf is None:
            if self.use_u8:
                self._feats_buf = np.empty((n, self.n_channels, self.n_frames), dtype=np.uint8)
                self._scales_buf = np.empty((n, self.n_channels, 2), dtype=np.float32)
            else:
                self._feats_buf = np.empty((n, self.n_channels, self.n_frames), dtype=np.float16)
                self._scales_buf = np.zeros((n, 1, 1), dtype=np.float32)
            self._aux_buf = np.empty((n, self.n_frames, self.aux_dim), dtype=np.float16)
            self._buf_len = n
        return self._feats_buf, self._scales_buf, self._aux_buf

    def read_batch(
        self,
        track_indices: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read `(feats, lo_sc, aux_stats)` CPU tensors for 1D catalog `track_indices` (fail-closed bounds)."""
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

        n = int(idx_np.shape[0])
        feats_buf, scales_buf, aux_buf = self._ensure_buffers(n)
        for row_i, cat_idx in enumerate(idx_np.tolist()):
            r_idx = int(self._idx_to_reader[cat_idx])
            slot = int(self._idx_to_slot[cat_idx])
            self._readers[r_idx].read_slot_into(slot, feats_buf, scales_buf, aux_buf, row_i)

        return (
            torch.from_numpy(feats_buf.copy()),
            torch.from_numpy(scales_buf.copy()),
            torch.from_numpy(aux_buf.copy()),
        )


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
        else torch.zeros_like(c_cpu, dtype=torch.bool)
    )

    h_np = h_cpu.numpy()
    c_np = c_cpu.numpy()
    hm_np = hm.numpy()
    cm_np = cm.numpy()
    pm_np = pm.numpy()

    active_h = h_np[hm_np]
    active_c = c_np[cm_np]
    if active_h.size == 0 and active_c.size == 0:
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

    all_active = np.concatenate([active_h, active_c], axis=0)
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
                    torch.cat([out[k].float() for k in GLOBAL_ACOUSTIC_HEAD_ORDER], dim=-1)
                )
            else:
                res.append(out[field_name].float())
        return tuple(res)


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
) -> torch.Tensor:
    """Micro-batch-invariant Stage-1 acoustic anchor loss strictly zeroed on padded slots.

    Normalizes by `total_valid_count` (count of valid unique tracks across the entire
    `U_static` buffer) so summing across micro-batches equals the exact full-batch mean
    independently of `micro_bs` and `U_static` padding.
    """
    m = valid_mask_mb.to(device=total_valid_count.device, dtype=torch.float32)
    denom = total_valid_count.to(dtype=torch.float32).clamp(min=1.0)
    per_track = torch.zeros_like(m)
    n_terms = 0

    if "stream_compact" in z_mb and "stream_compact" in z_ref_mb:
        z = F.normalize(z_mb["stream_compact"].float(), dim=-1)
        zr = F.normalize(z_ref_mb["stream_compact"].detach().float(), dim=-1)
        per_track = per_track + (1.0 - (z * zr).sum(dim=-1)).mean(dim=(-2, -1))
        n_terms += 1

    if "global_acoustic" in z_mb and "global_acoustic" in z_ref_mb:
        z = z_mb["global_acoustic"].float()
        zr = z_ref_mb["global_acoustic"].detach().float()
        per_track = per_track + (1.0 - F.cosine_similarity(z, zr, dim=-1, eps=1e-6))
        n_terms += 1

    if "acoustic_mrl_emb" in z_mb and "acoustic_mrl_emb" in z_ref_mb:
        z = F.normalize(z_mb["acoustic_mrl_emb"].float(), dim=-1)
        zr = F.normalize(z_ref_mb["acoustic_mrl_emb"].detach().float(), dim=-1)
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
    enc_ema: UnwrappedModelEMA | None = None,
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


def _maybe_compile_encoder_mb(
    mod: EncoderMicroBatchForward,
    *,
    enable_compile: bool,
    compile_mode: str,
    compile_backend: str | None,
    device: torch.device,
) -> nn.Module:
    if not enable_compile or not hasattr(torch, "compile"):
        return mod
    if is_xla_device(device):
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
    grads = [p.grad.detach().float() for p in params if p.grad is not None]
    if not grads:
        return ref_tensor.detach().new_zeros((), dtype=torch.float32)
    sq_norms = torch.stack([(g * g).sum() for g in grads])
    return torch.sqrt(sq_norms.sum())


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
        configure_unfreezing: bool = True,
        use_ema: bool = True,
    ):
        self.cfg = cfg if cfg is not None else GradCacheCoTrainConfig()
        self.device = torch.device(device)
        self.audio_encoder = audio_encoder.to(self.device)
        self.taste_model = taste_model.to(self.device)
        self.frontend_store = frontend_store
        self.frozen_catalog_store = frozen_catalog_store
        self.ref_catalog_store = ref_catalog_store
        self.ref_audio_encoder = ref_audio_encoder.to(self.device).eval() if ref_audio_encoder is not None else None
        if self.ref_audio_encoder is not None:
            for p in self.ref_audio_encoder.parameters():
                p.requires_grad = False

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

        self.encoder_mb_raw = EncoderMicroBatchForward(
            self.audio_encoder,
            active_fields=self.active_fields,
            use_u8=bool(self.frontend_store.use_u8),
            use_bf16=self.use_bf16,
            amp_dev=self.amp_dev,
        )
        self.encoder_mb_mod: nn.Module = _maybe_compile_encoder_mb(
            self.encoder_mb_raw,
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
        self.taste_step_mod: nn.Module = maybe_compile_taste_module(
            self.taste_step_raw,
            enable_compile=self.cfg.use_compile,
            compile_mode=self.cfg.compile_mode,
            backend=self.cfg.compile_backend,
            device=self.device,
        )

        # Optimizers & schedulers
        enc_groups = build_encoder_layerwise_param_groups(
            self.audio_encoder,
            base_lr=self.cfg.encoder_lr,
            lr_decay=self.cfg.encoder_lr_decay,
            weight_decay=self.cfg.encoder_weight_decay,
        )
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
        self.enc_scheduler = (
            build_cosine_warmup_scheduler(
                self.enc_optimizer,
                warmup_steps=self.cfg.warmup_steps,
                total_steps=self.cfg.total_steps,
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

        # EMAs
        self.enc_ema: UnwrappedModelEMA | None = (
            UnwrappedModelEMA(
                self.audio_encoder,
                decay=self.cfg.encoder_ema_decay,
                use_foreach=False if self.device.type in ("tpu", "xla") else None,
            ).to(self.device)
            if use_ema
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
            )
            micro_bs = int(self.cfg.micro_bs)
            n_micro = int(self.cfg.u_static) // micro_bs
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
        step_optimizers: bool = True,
        corrupt_gz_hook: Any | None = None,
        return_metrics: bool = True,
        check_finite: bool = True,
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
        n_micro = u_static // micro_bs

        if "hist_item_idx" not in batch or "cand_item_idx" not in batch:
            raise ValueError("GradCacheCoTrainer requires index-based batch with 'hist_item_idx' and 'cand_item_idx'")

        raw_h_idx = batch["hist_item_idx"].detach()
        raw_c_idx = batch["cand_item_idx"].detach()
        hist_item_idx_cpu = raw_h_idx if raw_h_idx.device.type == "cpu" else raw_h_idx.cpu()
        cand_item_idx_cpu = raw_c_idx if raw_c_idx.device.type == "cpu" else raw_c_idx.cpu()

        # 0. Static-shape unique-track packing (with fail-closed bounds validation)
        packed = pack_unique_track_batch(
            hist_item_idx_cpu,
            cand_item_idx_cpu,
            u_static=u_static,
            n_catalog_items=self.frontend_store.n_items,
            hist_mask=batch.get("hist_mask"),
            cand_valid_mask=batch.get("cand_valid_mask"),
            pos_mask=batch.get("pos_mask"),
            overflow_policy=self.cfg.overflow_policy,
        )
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

        # Read U_static frontend tensors & move batch metadata to device
        u_feats_cpu, u_scales_cpu, u_aux_cpu = self.frontend_store.read_batch(packed.unique_track_ids)
        non_blocking = self.device.type == "cuda"
        u_feats_dev = u_feats_cpu.to(device=self.device, non_blocking=non_blocking)
        u_scales_dev = u_scales_cpu.to(device=self.device, non_blocking=non_blocking)
        u_aux_dev = u_aux_cpu.to(device=self.device, non_blocking=non_blocking)
        valid_mask_dev = packed.valid_unique_mask.to(device=self.device, non_blocking=non_blocking)
        total_valid_count = valid_mask_dev.float().sum().clamp(min=1.0)

        batch_dev: dict[str, Any] = {
            "hist_engagement": batch["hist_engagement"].to(device=self.device),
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
        # ------------------------------------------------------------------
        rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] | None = (
            [] if not self.cfg.encoder_eval_mode else None
        )
        p1_chunks: list[list[torch.Tensor]] = [[] for _ in self.active_fields]
        with torch.no_grad():
            for mb_i in range(n_micro):
                s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                if rng_states is not None:
                    rng_states.append(_capture_device_rng_state(self.device))
                outs_mb = self.encoder_mb_mod(u_feats_dev[s], u_scales_dev[s], u_aux_dev[s])
                for fi, t in enumerate(outs_mb):
                    p1_chunks[fi].append(t)

        z_leaf_tuple: tuple[torch.Tensor, ...] = tuple(
            torch.cat(p1_chunks[fi], dim=0).detach().requires_grad_(True)
            for fi in range(len(self.active_fields))
        )

        # ------------------------------------------------------------------
        # PASS 2: `TasteXfmr` forward + backward on `Z_leaf` -> `G_z`
        # ------------------------------------------------------------------
        eng: ImplicitEngagement = batch_dev["hist_engagement"]
        with _amp_autocast_ctx(self.device, self.use_bf16):
            if not packed.has_overflow:
                h_local_dev = packed.hist_local_idx.to(device=self.device, non_blocking=non_blocking)
                c_local_dev = packed.cand_local_idx.to(device=self.device, non_blocking=non_blocking)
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
                )
            else:
                loss_taste = self._run_pass2_taste_with_overflow(
                    z_leaf_tuple, packed, batch_dev, hist_item_idx_cpu, cand_item_idx_cpu
                )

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

        # ------------------------------------------------------------------
        # PASS 3: Micro-batched `AudioEncoder` forward WITH grad + exact VJP
        # surrogate + light Stage-1 EMA anchor (zero `.item()` syncs inside)
        # ------------------------------------------------------------------
        anchor_w = float(self.cfg.anchor_weight)
        loss_anchor_accum = loss_taste.detach().new_zeros(())
        if self.enc_trainable_params:
            for mb_i in range(n_micro):
                s = slice(mb_i * micro_bs, (mb_i + 1) * micro_bs)
                if rng_states is not None:
                    _restore_device_rng_state(self.device, rng_states[mb_i])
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
                    )
                    surrogate = surrogate + anchor_w * anc_mb
                    loss_anchor_accum = loss_anchor_accum + anc_mb.detach()

                surrogate.backward()

        # ------------------------------------------------------------------
        # Fail-Closed NaN/Inf Guard BEFORE `clip_grad_norm_` and `opt.step()`
        # ------------------------------------------------------------------
        enc_grad_norm_t = _compute_grad_norm_no_clip(self.enc_trainable_params, loss_taste)
        taste_grad_norm_t = _compute_grad_norm_no_clip(self.taste_trainable_params, loss_taste)

        finite_ok_t: torch.Tensor | None = None
        if self.cfg.nan_guard_before_step:
            z_finite = torch.stack([torch.isfinite(z.detach()).all() for z in z_leaf_tuple]).all()
            all_ok_t = (
                torch.isfinite(loss_taste.detach())
                & torch.isfinite(loss_anchor_accum)
                & torch.isfinite(enc_grad_norm_t)
                & torch.isfinite(taste_grad_norm_t)
                & z_finite
            )
            finite_ok_t = all_ok_t
            if (check_finite or return_metrics) and not bool(all_ok_t.item()):
                self._zero_grads()
                raise GradCacheNaNError(
                    f"Fail-closed NaN/Inf guard triggered BEFORE opt.step() at step={self.global_step}: "
                    f"loss_taste={float(loss_taste.detach().item())}, "
                    f"loss_anchor={float(loss_anchor_accum.item())}, "
                    f"enc_grad_norm={float(enc_grad_norm_t.item())}, "
                    f"taste_grad_norm={float(taste_grad_norm_t.item())}, "
                    f"z_finite={bool(z_finite.item())}"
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
                all_trainable = list(self.taste_trainable_params) + list(self.enc_trainable_params)
                seen_pids: set[int] = set()
                for p in all_trainable:
                    if id(p) in seen_pids:
                        continue
                    seen_pids.add(id(p))
                    saved_params.append((p, p.detach().clone()))
                    if p.grad is not None:
                        p.grad.copy_(torch.where(finite_ok_t, p.grad, torch.zeros_like(p.grad)))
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
                                    saved_opt_state.append((st, sk, sv.detach().clone()))
                for ema in (self.enc_ema, self.taste_ema):
                    if ema is None or not hasattr(ema, "shadow"):
                        continue
                    for ek, ev in ema.shadow.items():
                        if isinstance(ev, torch.Tensor):
                            saved_ema_shadows.append((ema.shadow, ek, ev.detach().clone()))

            if self.taste_optimizer is not None and not self.cfg.freeze_tastexfmr:
                if float(self.cfg.tastexfmr_grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.taste_trainable_params, max_norm=float(self.cfg.tastexfmr_grad_clip)
                    )
                self.taste_optimizer.step()
                if self.taste_scheduler is not None:
                    self.taste_scheduler.step()
            if self.enc_optimizer is not None:
                if float(self.cfg.encoder_grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.enc_trainable_params, max_norm=float(self.cfg.encoder_grad_clip)
                    )
                self.enc_optimizer.step()
                if self.enc_scheduler is not None:
                    self.enc_scheduler.step()
            if self.enc_ema is not None and self.enc_optimizer is not None:
                self.enc_ema.update(self.audio_encoder)
            if self.taste_ema is not None and not self.cfg.freeze_tastexfmr:
                self.taste_ema.update(self.taste_model)

            if guard_deferred:
                assert finite_ok_t is not None
                with torch.no_grad():
                    for p, old_p in saved_params:
                        p.copy_(torch.where(finite_ok_t, p, old_p))
                    for st, sk, old_sv in saved_opt_state:
                        cur_sv = st[sk]
                        cur_sv.copy_(torch.where(finite_ok_t, cur_sv, old_sv))
                    for shadow_dict, ek, old_ev in saved_ema_shadows:
                        cur_ev = shadow_dict[ek]
                        cur_ev.copy_(torch.where(finite_ok_t, cur_ev, old_ev))

            self.global_step += 1

        if not return_metrics:
            if is_xla_device(self.device):
                xla_sync(wait=False)
            out_dev: dict[str, Any] = {
                "step": int(self.global_step),
                "_loss_taste_tensor": loss_taste.detach(),
                "_loss_anchor_tensor": loss_anchor_accum.detach(),
                "_loss_total_tensor": (loss_taste.detach() + anchor_w * loss_anchor_accum.detach()),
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
        out_metrics: dict[str, Any] = {
            "step": int(self.global_step),
            "loss_taste": lt_val,
            "loss_anchor": la_val,
            "loss_total": float(lt_val + anchor_w * la_val),
            "enc_grad_norm": float(enc_grad_norm_t.item()),
            "taste_grad_norm": float(taste_grad_norm_t.item()),
            "n_unique_total": int(packed.n_unique_total),
            "n_unique_cached": int(packed.n_unique_cached),
            "n_overflow_tracks": int(packed.n_overflow_tracks),
            "has_overflow": bool(packed.has_overflow),
            "encoder_lr": (
                float(self.enc_optimizer.param_groups[0]["lr"])
                if self.enc_optimizer is not None
                else 0.0
            ),
            "tastexfmr_lr": (
                float(self.taste_optimizer.param_groups[0]["lr"])
                if self.taste_optimizer is not None
                else 0.0
            ),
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
    model_cfg_dict = raw_taste_ckpt.get("model_cfg")
    if not isinstance(model_cfg_dict, dict):
        raise ValueError(f"TasteXfmr checkpoint missing 'model_cfg': {tastexfmr_ckpt}")
    taste_cfg = TasteXfmrConfig(**model_cfg_dict)
    taste_model = UserTasteTransformer(taste_cfg)
    taste_ema = TasteModelEMA(taste_model) if use_tastexfmr_ema else None
    load_taste_checkpoint(
        tastexfmr_ckpt,
        model=taste_model,
        ema=taste_ema,
        restore_rng=False,
        map_location="cpu",
    )
    if use_tastexfmr_ema and taste_ema is not None and raw_taste_ckpt.get("ema_state") is not None:
        raw_state = taste_model.state_dict()
        taste_model.load_state_dict({
            k: v.to(device=raw_state[k].device, dtype=raw_state[k].dtype)
            for k, v in taste_ema.shadow.items()
            if k in raw_state
        })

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
        "tastexfmr_step": int(raw_taste_ckpt.get("step", 0)),
        "tastexfmr_cfg": taste_cfg.to_dict(),
    }
    return audio_encoder, taste_model, meta
