#!/usr/bin/env python3
"""End-to-End `GradCache` `TasteXfmr -> AudioEncoder` Co-Training CLI (`#622`).

Trains unfrozen top blocks + readout heads of `EncoderV2Base` (`v2.3-w4-wide`) jointly
with `UserTasteTransformer` using mathematically exact 3-pass `GradCache` within `32 GiB`
`V6E1` TPU HBM (or ROCm eager / CPU).

Inputs:
  - `--frontend-cache-dir`: one or more staged `DiskFrontendMmapCache` (`s1_frontend_mmap`)
    directories containing `frontend_feats_u8.bin` + `frontend_scales_f32.bin` + `frontend_aux_fp16.bin`
    (or legacy `frontend_feats_fp16.bin`).
  - `--shard-dir`: zero-leakage packed `taste_shards` directory (`manifest.json` + `shards/`).
  - `--encoder-ckpt`: `EncoderV2Base` checkpoint (e.g. `stage2_best.pt`).
  - `--tastexfmr-ckpt`: `UserTasteTransformer` checkpoint (e.g. `sft_best.pt`).
  - `--catalog-audio-path` (optional): frozen Stage-1/Stage-2 catalog embeddings (`npy_dir` or `.npz`)
    used both for overflow fallback (`U > U_static`) and Stage-1 EMA anchor reference without
    duplicating the 230M audio encoder in HBM.

Fail-closed invariants:
  - Out-of-bounds track indices raise `ValueError` immediately.
  - Non-finite loss, embeddings, or gradients raise `GradCacheNaNError` BEFORE `opt.step()`.
  - Atomic checkpoints (`encoder_cotrain_best.pt` in `v2.3` format + `tastexfmr_cotrain_best.pt`
    with zero leaked catalog buffers).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.device import is_tpu_device, is_xla_device, resolve_torch_device
from eigenrhythm.taste_xfmr.gradcache_cotrain import (
    GRADCACHE_COTRAIN_PRESETS,
    AlignedFrontendStore,
    GradCacheCoTrainConfig,
    GradCacheCoTrainer,
    assert_no_catalog_buffer_leakage,
    count_unique_active_tracks,
    enable_cuda_tf32_if_nvidia,
    estimate_gradcache_peak_vram_gib,
    load_models_for_cotrain,
    load_ordered_track_ids_from_manifest,
    pack_unique_track_batch,
    resolve_effective_u_cap,
    resolve_pack_hist_mask,
    save_cotrain_checkpoints,
    select_clap2_l_pair_slots,
)
from eigenrhythm.taste_xfmr.model import ImplicitEngagement
from eigenrhythm.taste_xfmr.train import (
    GPU_PEAK_BF16_TFLOPS,
    CatalogAudioStore,
    TasteLossConfig,
    _resolve_accelerator_name,
    build_taste_dataloaders,
    get_gpu_peak_bf16_tflops,
    push_checkpoint_to_hf,
)

log = logging.getLogger("train_gradcache_cotrain")

_GIB = float(1024 ** 3)


def validate_unit_norm_finite_array(
    arr: np.ndarray,
    *,
    label: str,
    atol: float = 0.05,
    chunk_rows: int = 16384,
) -> tuple[float, float]:
    """Fail-closed check verifying `arr` is 2D, 100% finite, and unit-normalized (within `atol`)."""
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{label} must be non-empty 2D array, got shape {arr.shape}")
    min_n = math.inf
    max_n = 0.0
    n_rows = int(arr.shape[0])
    step = max(1, int(chunk_rows))
    for off in range(0, n_rows, step):
        ch = np.asarray(arr[off : off + step], dtype=np.float32)
        if not bool(np.isfinite(ch).all()):
            raise ValueError(f"Fail-closed: {label} contains NaN/Inf in rows [{off}:{off + ch.shape[0]})")
        norms = np.linalg.norm(ch, axis=-1)
        c_min = float(norms.min())
        c_max = float(norms.max())
        min_n = min(min_n, c_min)
        max_n = max(max_n, c_max)
        if c_min < 1.0 - float(atol) or c_max > 1.0 + float(atol):
            raise ValueError(
                f"Fail-closed: {label} failed unit-norm check (tol={atol}) in rows "
                f"[{off}:{off + ch.shape[0]}): min_norm={c_min:.6f}, max_norm={c_max:.6f}"
            )
    return min_n, max_n


def check_hf_storage_budget(
    hf_repo: str,
    *,
    max_gib: float = 90.0,
    extra_bytes: int = 0,
    api: Any | None = None,
) -> float:
    """Fail-closed read-only check keeping HF dataset repo usage strictly under `max_gib`."""
    if api is None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            return 0.0
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    used_bytes = 0
    for entry in api.list_repo_tree(repo_id=str(hf_repo), repo_type="dataset", recursive=True):
        sz = getattr(entry, "size", None)
        if sz is not None:
            used_bytes += int(sz)
    proj_gib = float(used_bytes + max(0, int(extra_bytes))) / _GIB
    if proj_gib >= float(max_gib):
        raise RuntimeError(
            f"Fail-closed HF storage guard: {hf_repo} projected usage {proj_gib:.2f} GiB "
            f">= max_hf_storage_gib={float(max_gib):.2f} GiB (aborting upload without deleting anything)"
        )
    return proj_gib


class Causal22kCSRBatchSampler:
    """Index-only `GradCache` batch sampler over `lb_causal22k_csr_v1`/`v2` shards (single source of truth).

    Reuses `Causal22kDataset` from `scripts/train_tastexfmr_causal22k.py` so leakage checks,
    artist-balanced sampling, and unseen-artist target scrubbing stay 100% shared.
    When `use_shards_v2=True`, loads strictly causal `shards_4096_v2` engagement/skip arrays
    via `build_causal_history_completion(...)` with `is_skip_proxy[:, last_valid]` strictly zeroed.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        n_catalog_items: int,
        batch_size: int,
        hist_len: int = 64,
        n_candidates: int = 64,
        min_pos: int = 3,
        seed: int = 42,
        inv_sqrt_power: float = 0.5,
        shared_cand_pool: bool = False,
        n_shared_negs: int = 128,
        k_causal: int = 1,
        hard_neg_table: Any | None = None,
        hard_neg_k: int = 0,
        item_artist_ids: np.ndarray | None = None,
        use_shards_v2: bool = False,
    ):
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from train_tastexfmr_causal22k import Causal22kDataset

        self.use_shards_v2 = bool(use_shards_v2)
        self._build_causal_history_completion = None
        if self.use_shards_v2:
            from build_shards_4096_v2 import build_causal_history_completion

            self._build_causal_history_completion = build_causal_history_completion

        self.ds = Causal22kDataset(
            Path(shard_dir),
            int(n_catalog_items),
            hist_len=int(hist_len),
            min_pos=int(min_pos),
            inv_sqrt_power=float(inv_sqrt_power),
            eval_n_neg=0,
            max_val_users=0,
            seed=int(seed),
            load_v2_signals=self.use_shards_v2,
        )
        self.manifest: dict[str, Any] = self.ds.manifest
        self.batch_size = int(batch_size)
        self.hist_len = int(hist_len)
        self.n_candidates = int(n_candidates)
        self.shared_cand_pool = bool(shared_cand_pool)
        self.n_shared_negs = max(0, int(n_shared_negs))
        self.k_causal = max(1, int(k_causal))
        self.hard_neg_table = hard_neg_table
        self.hard_neg_k = max(0, int(hard_neg_k))
        if self.hard_neg_table is not None:
            if int(self.hard_neg_table.n_tracks) != int(n_catalog_items):
                raise ValueError(
                    f"hard_neg_table.n_tracks={self.hard_neg_table.n_tracks} != "
                    f"n_catalog_items={int(n_catalog_items)}"
                )
        if not self.shared_cand_pool and self.n_candidates < 2:
            raise ValueError(f"n_candidates must be >= 2 for lb_causal22k_csr_v1, got {n_candidates}")
        if self.batch_size > len(self.ds.train_users):
            raise ValueError(
                f"batch_size={self.batch_size} > train_users={len(self.ds.train_users)} in {shard_dir}"
            )
        self.rng = np.random.default_rng(int(seed))

        # Build item -> artist_id lookup from CSR events (overlaid onto optional full catalog artist table)
        if item_artist_ids is not None:
            art_arr = np.asarray(item_artist_ids, dtype=np.int64)
            if art_arr.shape != (int(n_catalog_items),):
                raise ValueError(
                    f"item_artist_ids shape {art_arr.shape} != ({int(n_catalog_items)},)"
                )
            self._item_to_art = art_arr.copy()
        else:
            self._item_to_art = np.full((int(n_catalog_items),), -1, dtype=np.int64)
        self._item_to_art[self.ds.item_idx] = self.ds.artist_id
        self._pool = self.ds.train_catalog_pool
        self._pool_len = int(self._pool.size)
        min_pool_req = (self.batch_size + self.n_shared_negs) if self.shared_cand_pool else self.n_candidates
        if not self.shared_cand_pool and self._pool_len < min_pool_req:
            raise ValueError(
                f"train_catalog_pool size={self._pool_len} < n_candidates={self.n_candidates}"
            )

    def __len__(self) -> int:
        return int(len(self.ds.train_users))

    def next_batch(self) -> dict[str, Any]:
        raw = self.ds.sample_batch_np(
            self.rng,
            self.batch_size,
            k_causal=self.k_causal,
            balanced_users=True,
            balanced_positions=True,
            n_extra_negs=0,
        )
        B = self.batch_size
        C = self.n_candidates
        h_idx = raw["h_idx"].copy()
        h_comp = raw["h_comp"].copy()
        h_play = raw["h_play"].copy()
        h_rec = raw["h_rec"].copy()
        h_dp = raw["h_dp"].copy()
        h_sb = raw["h_sb"].copy()
        h_mask_full = raw["h_mask"].copy()
        h_mask = h_mask_full.copy()
        h_art = raw["h_art"].copy()
        h_ts = raw["h_ts"]
        e_prefix = raw["e_prefix_len"]
        e_item = raw["e_item"]
        e_art = raw["e_art"]

        # Mask out events at/after e_prefix AND scrub any track by target artist (unseen-artist parity!)
        for b in range(B):
            plen = int(e_prefix[b])
            p_it = int(e_item[b])
            p_ar = int(e_art[b])
            h_mask[b, plen:] = False
            if p_ar >= 0:
                same_art = h_art[b, :plen] == p_ar
                if same_art.any():
                    h_mask[b, :plen] &= ~same_art
            same_it = h_idx[b, :plen] == p_it
            if same_it.any():
                h_mask[b, :plen] &= ~same_it
            # Ensure padded/masked positions keep valid indices inside [0, n_catalog)
            if not h_mask[b].any():
                h_mask[b, 0] = True
                h_idx[b, 0] = int(self._pool[0])
            # P0-6: Unconditionally re-anchor h_rec to last valid index <= plen - 1 (no future timestamp leak!)
            valid_idx = np.flatnonzero(h_mask[b])
            if valid_idx.size > 0:
                last_v = int(valid_idx[-1])
                ref_ts = float(h_ts[b, last_v])
                h_rec[b, :] = np.where(
                    h_mask[b],
                    np.maximum(0.0, ref_ts - h_ts[b, :].astype(np.float32)),
                    0.0,
                )
            else:
                h_rec[b, :] = 0.0

        h_rel_age: np.ndarray | None = None
        h_prev_skip: np.ndarray | None = None
        h_is_skip: np.ndarray | None = None
        c_hist_engagement: ImplicitEngagement | None = None
        if self.use_shards_v2:
            assert self._build_causal_history_completion is not None
            h_same30 = raw["h_same30"].copy()
            h_log_dt_prev = raw["h_log_dt_prev"].copy()
            h_rel_age_full = raw["h_rel_age_days"].copy()
            h_prev_skip_full = raw["h_prev_is_skip_proxy"].copy()
            h_causal_comp_full = raw["h_causal_comp_v2"].copy()
            h_comp_v2 = raw["h_comp_v2"].copy()
            h_is_skip = raw["h_is_skip_proxy"].copy()
            h_ts = raw["h_ts"]

            # Recompute session_boundary & delta_prev_sec from v2 strictly causal arrays
            h_sb_full = np.where(h_same30 >= 0.5, 0.0, 1.0).astype(np.float32)
            h_dp_full = np.expm1(np.clip(h_log_dt_prev, 0.0, 25.0)).astype(np.float32)
            h_sb_full[:, 0] = np.where(h_mask_full[:, 0], 1.0, 0.0)

            # Build separate strictly 0-lookahead causal_hist_engagement over FULL h_mask_full
            # (NO completion_v2, NO is_skip_proxy, NO plen:/artist-scrub zeroing, recency_sec == 0.0).
            if self.k_causal > 1:
                inv_full = ~h_mask_full
                c_comp = np.where(inv_full, 0.0, h_causal_comp_full).astype(np.float32)
                c_play = np.where(inv_full, 0.0, h_play).astype(np.float32)
                c_rec = np.zeros_like(c_comp, dtype=np.float32)
                c_dp = np.where(inv_full, 0.0, h_dp_full).astype(np.float32)
                c_sb = np.where(inv_full, 0.0, h_sb_full).astype(np.float32)
                c_rel = np.where(inv_full, 0.0, h_rel_age_full).astype(np.float32)
                c_prev_sk = np.where(inv_full, 0.0, h_prev_skip_full).astype(np.float32)
                c_hist_engagement = ImplicitEngagement(
                    completion_ratio=torch.from_numpy(c_comp),
                    play_count=torch.from_numpy(c_play),
                    recency_sec=torch.from_numpy(c_rec),
                    delta_prev_sec=torch.from_numpy(c_dp),
                    session_boundary=torch.from_numpy(c_sb),
                    rel_age_days=torch.from_numpy(c_rel),
                    prev_is_skip_proxy=torch.from_numpy(c_prev_sk),
                    is_skip_proxy=None,
                    causal_completion_v2=torch.from_numpy(c_comp),
                    completion_is_proxy=True,
                )

            # Anchor hist_engagement (strictly for encode_user_state / SkipVetoHead):
            # uses causal_completion_v2 at each row's last valid index and masks is_skip_proxy[plen-1:] = 0.
            h_rel_age = h_rel_age_full.copy()
            h_prev_skip = h_prev_skip_full.copy()
            h_causal_comp = h_causal_comp_full.copy()
            h_sb = h_sb_full.copy()
            h_dp = h_dp_full.copy()
            h_comp = self._build_causal_history_completion(
                h_comp_v2, h_causal_comp_full, valid_mask=h_mask
            ).astype(np.float32)

            for b in range(B):
                plen = int(e_prefix[b])
                # Defense-in-depth: NEVER allow unshifted is_skip_proxy at/after last valid index (plen - 1)
                # or any target timestamp >= ts[plen] to leak into anchor hist_engagement.
                if plen > 0:
                    h_comp[b, plen - 1] = h_causal_comp_full[b, plen - 1]
                    h_is_skip[b, plen - 1 :] = 0.0
                    h_sb[b, 0] = 1.0
                else:
                    h_is_skip[b, :] = 0.0
                valid_idx = np.flatnonzero(h_mask[b])
                if valid_idx.size > 0:
                    last_v = int(valid_idx[-1])
                    h_is_skip[b, last_v:] = 0.0
                    ref_ts = float(h_ts[b, last_v])
                    h_rec[b, :] = np.where(
                        h_mask[b],
                        np.maximum(0.0, ref_ts - h_ts[b, :].astype(np.float32)),
                        0.0,
                    )
                else:
                    h_rec[b, :] = 0.0
                if plen < self.hist_len:
                    h_comp[b, plen:] = 0.0
                    h_causal_comp[b, plen:] = 0.0
                    h_dp[b, plen:] = 0.0
                    h_sb[b, plen:] = 0.0
                    h_rel_age[b, plen:] = 0.0
                    h_prev_skip[b, plen:] = 0.0
                # Zero non-valid scrubbed slots to eliminate residual metadata noise
                inv_m = ~h_mask[b]
                h_rel_age[b, inv_m] = 0.0
                h_prev_skip[b, inv_m] = 0.0
                h_is_skip[b, inv_m] = 0.0
                h_sb[b, inv_m] = 0.0
                h_dp[b, inv_m] = 0.0
                h_comp[b, inv_m] = 0.0
                h_causal_comp[b, inv_m] = 0.0
        elif self.k_causal > 1:
            inv_full = ~h_mask_full
            c_hist_engagement = ImplicitEngagement(
                completion_ratio=torch.from_numpy(np.where(inv_full, 0.0, raw["h_comp"]).astype(np.float32)),
                play_count=torch.from_numpy(np.where(inv_full, 0.0, raw["h_play"]).astype(np.float32)),
                recency_sec=torch.zeros((B, self.hist_len), dtype=torch.float32),
                delta_prev_sec=torch.from_numpy(np.where(inv_full, 0.0, raw["h_dp"]).astype(np.float32)),
                session_boundary=torch.from_numpy(np.where(inv_full, 0.0, raw["h_sb"]).astype(np.float32)),
                completion_is_proxy=True,
            )

        def _make_hist_engagement() -> ImplicitEngagement:
            if self.use_shards_v2:
                assert h_rel_age is not None and h_prev_skip is not None and h_is_skip is not None
                return ImplicitEngagement(
                    completion_ratio=torch.from_numpy(h_comp),
                    play_count=torch.from_numpy(h_play),
                    recency_sec=torch.from_numpy(h_rec),
                    delta_prev_sec=torch.from_numpy(h_dp),
                    session_boundary=torch.from_numpy(h_sb),
                    rel_age_days=torch.from_numpy(h_rel_age),
                    prev_is_skip_proxy=torch.from_numpy(h_prev_skip),
                    is_skip_proxy=torch.from_numpy(h_is_skip),
                    causal_completion_v2=torch.from_numpy(h_causal_comp),
                    completion_is_proxy=True,
                )
            return ImplicitEngagement(
                completion_ratio=torch.from_numpy(h_comp),
                play_count=torch.from_numpy(h_play),
                recency_sec=torch.from_numpy(h_rec),
                delta_prev_sec=torch.from_numpy(h_dp),
                session_boundary=torch.from_numpy(h_sb),
                completion_is_proxy=True,
            )

        extra_causal: dict[str, Any] = {}
        if self.k_causal > 1:
            c_pos = raw["c_pos"].copy()
            c_item = raw["c_item"].copy()
            c_art = raw["c_art"].copy()
            c_valid = raw["c_valid"].copy()
            # P0-2: Keep valid causal targets including t = L - 1 (packed via extra_item_idx into Z_leaf).
            for b in range(B):
                for k_i in range(c_valid.shape[1]):
                    if not c_valid[b, k_i]:
                        continue
                    t_prev = int(c_pos[b, k_i])
                    if t_prev < 0 or t_prev >= self.hist_len or not h_mask_full[b, t_prev]:
                        c_valid[b, k_i] = False
                        continue
                    it_k = int(c_item[b, k_i])
                    if it_k < 0 or it_k >= self.ds.n_catalog:
                        c_valid[b, k_i] = False
                        continue
            extra_causal = {
                "causal_pos": torch.from_numpy(c_pos),
                "causal_item_idx": torch.from_numpy(c_item),
                "causal_artist_id": torch.from_numpy(c_art),
                "causal_valid_mask": torch.from_numpy(c_valid),
                "causal_hist_mask": torch.from_numpy(h_mask_full),
            }
            if c_hist_engagement is not None:
                extra_causal["causal_hist_engagement"] = c_hist_engagement

        if self.shared_cand_pool:
            # 1D shared candidate pool: B anchor positives + n_shared_negs (hard negs + uniform pool).
            pos_items = [int(e_item[b]) for b in range(B)]
            seen_pool: set[int] = set(pos_items)
            neg_chosen: list[int] = []
            negs_needed = int(self.n_shared_negs)

            # Rank 5: inject acoustically hard cross-artist negatives from HardNegativeTable
            if self.hard_neg_table is not None and self.hard_neg_k > 0 and negs_needed > 0:
                target_hn = min(int(self.hard_neg_k), negs_needed)
                per_anchor_k = max(1, (target_hn + B - 1) // B + 1)
                hn_idx, hn_mask = self.hard_neg_table.sample_for_anchors(
                    np.asarray(pos_items, dtype=np.int64), per_anchor_k, rng=self.rng
                )
                for b in range(B):
                    p_ar = int(e_art[b])
                    for j in range(hn_idx.shape[1]):
                        if len(neg_chosen) >= target_hn:
                            break
                        if float(hn_mask[b, j]) <= 0.0:
                            continue
                        cand = int(hn_idx[b, j])
                        if cand < 0 or cand >= int(self._item_to_art.shape[0]) or cand in seen_pool:
                            continue
                        cand_ar = int(self._item_to_art[cand])
                        if p_ar >= 0 and (cand_ar < 0 or cand_ar == p_ar):
                            continue
                        seen_pool.add(cand)
                        neg_chosen.append(cand)
                    if len(neg_chosen) >= target_hn:
                        break

            # Fill remaining shared negative slots from clean train catalog pool
            attempts = 0
            while len(neg_chosen) < negs_needed and attempts < 16:
                attempts += 1
                rem = negs_needed - len(neg_chosen)
                picks = self._pool[self.rng.integers(0, self._pool_len, size=max(rem * 3, 32))]
                for cand in picks.tolist():
                    if cand in seen_pool:
                        continue
                    seen_pool.add(cand)
                    neg_chosen.append(cand)
                    if len(neg_chosen) == negs_needed:
                        break
            while len(neg_chosen) < negs_needed:
                neg_chosen.append(int(self._pool[self.rng.integers(0, self._pool_len)]))

            cand_idx_1d = np.asarray(pos_items + neg_chosen, dtype=np.int64)
            cand_art_1d = self._item_to_art[cand_idx_1d]
            C_pool = int(cand_idx_1d.shape[0])
            pos_mask = np.zeros((B, C_pool), dtype=bool)
            cand_valid_mask = np.ones((B, C_pool), dtype=bool)
            for b in range(B):
                p_it = int(e_item[b])
                p_ar = int(e_art[b])
                pos_mask[b, b] = True
                # Scrub duplicate target items, same-artist tracks, and user history tracks
                same_it_c = cand_idx_1d == p_it
                cand_valid_mask[b] &= ~same_it_c
                if p_ar >= 0:
                    cand_valid_mask[b] &= (cand_art_1d != p_ar)
                vis_h = h_idx[b, h_mask[b]]
                if vis_h.size > 0:
                    cand_valid_mask[b] &= ~np.isin(cand_idx_1d, vis_h)
                cand_valid_mask[b, b] = True

            out_batch: dict[str, Any] = {
                "hist_item_idx": torch.from_numpy(h_idx),
                "cand_item_idx": torch.from_numpy(cand_idx_1d),
                "cand_artist_id": torch.from_numpy(cand_art_1d),
                "target_artist_id": torch.from_numpy(e_art.astype(np.int64).copy()),
                "hist_engagement": _make_hist_engagement(),
                "hist_mask": torch.from_numpy(h_mask),
                "pos_mask": torch.from_numpy(pos_mask),
                "cand_valid_mask": torch.from_numpy(cand_valid_mask),
            }
            out_batch.update(extra_causal)
            return out_batch

        cand_idx = np.empty((B, C), dtype=np.int64)
        pos_mask = np.zeros((B, C), dtype=bool)
        pos_mask[:, 0] = True
        for b in range(B):
            p_it = int(e_item[b])
            p_ar = int(e_art[b])
            cand_idx[b, 0] = p_it
            negs_needed = C - 1
            chosen: list[int] = []
            seen: set[int] = {p_it}
            attempts = 0
            while len(chosen) < negs_needed and attempts < 16:
                attempts += 1
                picks = self._pool[self.rng.integers(0, self._pool_len, size=max(negs_needed * 3, 32))]
                for cand in picks.tolist():
                    if cand in seen:
                        continue
                    if p_ar >= 0 and int(self._item_to_art[cand]) == p_ar:
                        continue
                    seen.add(cand)
                    chosen.append(cand)
                    if len(chosen) == negs_needed:
                        break
            if len(chosen) < negs_needed:
                # Fallback if tiny synthetic catalog has too few distinct artists
                picks = self._pool[self.rng.integers(0, self._pool_len, size=negs_needed * 4)]
                for cand in picks.tolist():
                    if cand not in seen:
                        seen.add(cand)
                        chosen.append(cand)
                        if len(chosen) == negs_needed:
                            break
            cand_idx[b, 1 : 1 + len(chosen)] = chosen
            if len(chosen) < negs_needed:
                cand_idx[b, 1 + len(chosen) :] = chosen[0] if chosen else p_it

        out_batch = {
            "hist_item_idx": torch.from_numpy(h_idx),
            "cand_item_idx": torch.from_numpy(cand_idx),
            "hist_engagement": _make_hist_engagement(),
            "hist_mask": torch.from_numpy(h_mask),
            "pos_mask": torch.from_numpy(pos_mask),
            "cand_valid_mask": torch.ones((B, C), dtype=torch.bool),
        }
        out_batch.update(extra_causal)
        return out_batch


def run_mfu_preflight_gate(
    trainer: GradCacheCoTrainer,
    next_batch_fn: Any,
    *,
    batch_size: int,
    hist_len: int,
    n_candidates: int,
    warmup_steps: int,
    measure_steps: int,
    min_mfu_pct: float,
    peak_tflops_override: float | None = None,
    max_vram_gib: float | None = None,
    enforce_on_cpu: bool = False,
    prefetch_fn: Any | None = None,
) -> dict[str, Any]:
    """Run timed pre-launch MFU/throughput + per-stage breakdown + VRAM headroom gate."""
    dev = trainer.device
    accel_name = _resolve_accelerator_name(dev)
    peak_tflops = (
        float(peak_tflops_override)
        if (peak_tflops_override is not None and float(peak_tflops_override) > 0.0)
        else (
            get_gpu_peak_bf16_tflops(accel_name)
            if dev.type in ("cuda", "tpu", "xla")
            else 0.5
        )
    )
    seq_len = max(1, int(getattr(trainer.frontend_store, "n_frames", 1440)) // 6)
    flops_bd = trainer.estimate_step_flops_breakdown(
        batch_size=int(batch_size),
        hist_len=int(hist_len),
        n_candidates=int(n_candidates),
        seq_len=seq_len,
    )
    est_flops = float(flops_bd["total_hw_flops"])
    model_flops = float(flops_bd["model_flops"])
    legacy_flops = float(flops_bd["legacy_step_flops"])

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n_wu = max(0, int(warmup_steps))
    n_ms = max(1, int(measure_steps))
    n_tot = n_wu + n_ms
    timings: list[dict[str, float]] = []
    u_effs: list[int] = []
    if prefetch_fn is not None:
        pf_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gc_gate_pf")
        try:
            next_fut = pf_pool.submit(prefetch_fn, next_batch_fn())
            for gi in range(n_tot):
                b, packed_pf, uf_pf, us_pf, ua_pf, pair_pf = next_fut.result()
                if gi + 1 < n_tot:
                    next_fut = pf_pool.submit(prefetch_fn, next_batch_fn())
                m = trainer.step(
                    b,
                    prefetched_frontend=(packed_pf, uf_pf, us_pf, ua_pf),
                    prefetched_pair=pair_pf,
                    step_optimizers=False,
                    return_metrics=True,
                    check_finite=True,
                    sync_timings=True,
                    force_unfrozen_encoder=True,
                )
                if gi >= n_wu:
                    timings.append(m["stage_timings_ms"])
                    u_effs.append(int(m.get("u_effective", trainer.cfg.u_static)))
        finally:
            pf_pool.shutdown(wait=True)
    else:
        for _ in range(n_wu):
            b = next_batch_fn()
            trainer.step(
                b,
                step_optimizers=False,
                return_metrics=True,
                check_finite=True,
                sync_timings=True,
                force_unfrozen_encoder=True,
            )
        for _ in range(n_ms):
            b = next_batch_fn()
            m = trainer.step(
                b,
                step_optimizers=False,
                return_metrics=True,
                check_finite=True,
                sync_timings=True,
                force_unfrozen_encoder=True,
            )
            timings.append(m["stage_timings_ms"])
            u_effs.append(int(m.get("u_effective", trainer.cfg.u_static)))

    # P0-3: Compute preflight FLOPs & MFU against actual executed u_eff (not inflated u_static).
    u_eff_mean = max(1, int(round(sum(u_effs) / max(len(u_effs), 1))))
    flops_bd = trainer.estimate_step_flops_breakdown(
        batch_size=int(batch_size),
        hist_len=int(hist_len),
        n_candidates=int(n_candidates),
        seq_len=seq_len,
        u_static_override=u_eff_mean,
    )
    est_flops = float(flops_bd["total_hw_flops"])
    model_flops = float(flops_bd["model_flops"])
    legacy_flops = float(flops_bd["legacy_step_flops"])

    avg = {
        k: round(sum(t[k] for t in timings) / len(timings), 3)
        for k in ("h2d_ms", "pass1_ms", "pass2_ms", "pass3_ms", "opt_ms", "step_ms")
    }
    step_s = max(avg["step_ms"] / 1000.0, 1e-9)
    est_tflops = (est_flops / step_s) / 1e12
    mfu_pct = (est_tflops / max(peak_tflops, 1e-6)) * 100.0
    model_mfu_pct = ((model_flops / step_s) / 1e12 / max(peak_tflops, 1e-6)) * 100.0
    legacy_mfu_pct = ((legacy_flops / step_s) / 1e12 / max(peak_tflops, 1e-6)) * 100.0

    peak_vram_gib: float | None = None
    total_vram_gib: float | None = None
    if dev.type == "cuda" and torch.cuda.is_available():
        peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / _GIB, 3)
        total_vram_gib = round(float(torch.cuda.get_device_properties(0).total_memory) / _GIB, 3)
        if max_vram_gib is not None and peak_vram_gib > float(max_vram_gib):
            raise RuntimeError(
                f"Fail-closed VRAM gate FAILED: peak_vram_gib={peak_vram_gib:.2f} > max_vram_gib={float(max_vram_gib):.2f}"
            )

    enforce = (dev.type in ("cuda", "tpu", "xla")) or bool(enforce_on_cpu)
    if enforce and float(min_mfu_pct) > 0.0 and mfu_pct < float(min_mfu_pct):
        raise RuntimeError(
            f"Fail-closed MFU gate FAILED on {accel_name}: mfu_pct={mfu_pct:.2f}% < "
            f"min_mfu_pct={float(min_mfu_pct):.2f}% (step_ms={avg['step_ms']:.1f}, "
            f"stages={avg}, est_tflops={est_tflops:.2f}, peak_tflops={peak_tflops:.1f})"
        )

    rep = {
        "status": "PASS",
        "accelerator": accel_name,
        "peak_tflops": round(peak_tflops, 2),
        "est_step_flops": round(est_flops, 1),
        "model_step_flops": round(model_flops, 1),
        "legacy_step_flops": round(legacy_flops, 1),
        "flops_breakdown_tf": {k: round(v / 1e12, 3) for k, v in flops_bd.items()},
        "est_tflops": round(est_tflops, 3),
        "mfu_pct": round(mfu_pct, 2),
        "hw_mfu_pct": round(mfu_pct, 2),
        "model_mfu_pct": round(model_mfu_pct, 2),
        "legacy_mfu_pct": round(legacy_mfu_pct, 2),
        "attn_impl": str(getattr(trainer, "eff_attn_impl", "unknown")),
        "use_compile": bool(getattr(trainer.cfg, "use_compile", False)),
        "frozen_prefix_cached": bool(getattr(trainer, "use_frozen_prefix_cache", False)),
        "frozen_prefix_reason": str(getattr(trainer, "frozen_prefix_reason", "")),
        "min_mfu_pct": float(min_mfu_pct),
        "warmup_steps": int(warmup_steps),
        "measure_steps": len(timings),
        "stage_timings_ms": avg,
        "peak_vram_gib": peak_vram_gib,
        "total_vram_gib": total_vram_gib,
        "gpu_peak_lookup_keys": sorted(GPU_PEAK_BF16_TFLOPS.keys()),
    }
    log.info(
        "MFU gate PASS (%s): hw_mfu=%.2f%% model_mfu=%.2f%% legacy_mfu=%.2f%% "
        "(est=%.2f / peak=%.1f TFLOPS, attn=%s, compile=%s, prefix_cache=%s) | "
        "step=%.1fms (h2d=%.1f p1=%.1f p2=%.1f p3=%.1f opt=%.1f) | peak_vram=%s/%s GiB",
        accel_name,
        rep["hw_mfu_pct"],
        rep["model_mfu_pct"],
        rep["legacy_mfu_pct"],
        rep["est_tflops"],
        rep["peak_tflops"],
        rep["attn_impl"],
        rep["use_compile"],
        rep["frozen_prefix_cached"],
        avg["step_ms"],
        avg["h2d_ms"],
        avg["pass1_ms"],
        avg["pass2_ms"],
        avg["pass3_ms"],
        avg["opt_ms"],
        rep["peak_vram_gib"],
        rep["total_vram_gib"],
    )
    return rep


def restore_cotrain_resume_state(
    trainer: GradCacheCoTrainer,
    resume_dir: str | Path,
    *,
    tag: str | None = None,
) -> int:
    """Restore encoder/taste weights, optimizers, schedulers, EMAs, global_step, and MoCo queue."""
    rdir = Path(resume_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"--resume-from directory does not exist: {rdir}")
    tags = [tag] if tag is not None else ["latest", "best"]
    enc_path: Path | None = None
    taste_path: Path | None = None
    for tg in tags:
        ep = rdir / f"encoder_cotrain_{tg}.pt"
        tp = rdir / f"tastexfmr_cotrain_{tg}.pt"
        if ep.is_file() and tp.is_file():
            enc_path, taste_path = ep, tp
            break
    if enc_path is None or taste_path is None:
        raise FileNotFoundError(
            f"--resume-from {rdir} missing encoder_cotrain_{{latest,best}}.pt and tastexfmr_cotrain_{{latest,best}}.pt"
        )

    enc_ckpt = torch.load(enc_path, map_location="cpu", weights_only=False)
    taste_ckpt = torch.load(taste_path, map_location="cpu", weights_only=False)

    raw_enc = getattr(trainer.audio_encoder, "_orig_mod", trainer.audio_encoder)
    raw_taste = getattr(trainer.taste_model, "_orig_mod", trainer.taste_model)
    if isinstance(enc_ckpt.get("model_state"), dict):
        raw_enc.load_state_dict(enc_ckpt["model_state"], strict=True)
    if isinstance(taste_ckpt.get("model_state"), dict):
        raw_taste.load_state_dict(taste_ckpt["model_state"], strict=True)

    if trainer.enc_optimizer is not None and enc_ckpt.get("optimizer_state") is not None:
        trainer.enc_optimizer.load_state_dict(enc_ckpt["optimizer_state"])
    if trainer.taste_optimizer is not None and taste_ckpt.get("optimizer_state") is not None:
        trainer.taste_optimizer.load_state_dict(taste_ckpt["optimizer_state"])
    if trainer.enc_scheduler is not None and enc_ckpt.get("scheduler_state") is not None:
        trainer.enc_scheduler.load_state_dict(enc_ckpt["scheduler_state"])
    if trainer.taste_scheduler is not None and taste_ckpt.get("scheduler_state") is not None:
        trainer.taste_scheduler.load_state_dict(taste_ckpt["scheduler_state"])

    if trainer.enc_ema is not None and isinstance(enc_ckpt.get("ema_state"), dict):
        trainer.enc_ema.load_state_dict(enc_ckpt["ema_state"])
    if trainer.taste_ema is not None and isinstance(taste_ckpt.get("ema_state"), dict):
        trainer.taste_ema.load_state_dict(taste_ckpt["ema_state"])

    resumed_step = int(enc_ckpt.get("step", taste_ckpt.get("step", 0)))
    trainer.global_step = resumed_step

    enc_extra = enc_ckpt.get("extra") if isinstance(enc_ckpt.get("extra"), dict) else {}
    taste_extra = taste_ckpt.get("extra") if isinstance(taste_ckpt.get("extra"), dict) else {}
    moco_state = enc_extra.get("moco_queue_state") or taste_extra.get("moco_queue_state")
    if moco_state is not None:
        trainer.load_moco_queue_state(moco_state)
    return resumed_step


@dataclass
class _IndexOnlyCatalogShim:
    """Minimal shim supplying `n_items` to `PackedTasteSequenceDataset(index_only=True)`."""

    n_items: int


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _resolve_ordered_track_ids(
    *,
    catalog_manifest: str | None,
    catalog_audio_path: str | None,
) -> list[str] | None:
    if catalog_manifest is not None:
        return load_ordered_track_ids_from_manifest(catalog_manifest)
    if catalog_audio_path is not None:
        p = Path(catalog_audio_path)
        if p.is_dir() and (p / "manifest.json").is_file():
            return load_ordered_track_ids_from_manifest(p / "manifest.json")
        if p.is_file() and p.suffix.lower() == ".npz":
            try:
                return load_ordered_track_ids_from_manifest(p)
            except ValueError:
                return None
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mathematically exact 3-pass GradCache TasteXfmr -> AudioEncoder co-training (#622 / #622b)."
    )
    p.add_argument(
        "--preset",
        choices=tuple(sorted(GRADCACHE_COTRAIN_PRESETS.keys())),
        default=None,
        help="Optional named preset (e.g. '622b' for hist_len=128 or '622b_h256' for hist_len=256). Explicit CLI flags always override preset values.",
    )
    # Required inputs
    p.add_argument(
        "--frontend-cache-dir",
        action="append",
        required=True,
        help="Repeatable path to staged DiskFrontendMmapCache directory (s1_frontend_mmap).",
    )
    p.add_argument(
        "--pair-frontend-cache-dir",
        action="append",
        default=None,
        help="Optional repeatable 2nd-chunk DiskFrontendMmapCache dir(s) for clap2_l consistency.",
    )
    p.add_argument(
        "--clap2-l-pair-npy",
        type=str,
        default=None,
        help="Optional pre-extracted 2nd-chunk (N, 960) clap2_l .npy table (validated finite & unit-norm).",
    )
    p.add_argument("--clap2-l-pair-k", type=int, default=0, help="Static K_pair subset size for live 2nd-chunk forward (0=u_static).")
    p.add_argument("--io-workers", type=int, default=8, help="ThreadPoolExecutor workers for parallel os.pread.")
    p.add_argument(
        "--shard-dir",
        type=str,
        default=None,
        help="Path to zero-leakage packed taste_shards directory containing manifest.json (or use --shards-v2-dir).",
    )
    p.add_argument(
        "--shards-v2-dir",
        type=str,
        default=None,
        help="Opt-in path to shards_4096_v2 directory (lb_causal22k_csr_v2) enabling strictly causal v2 engagement/skip signals.",
    )
    p.add_argument(
        "--use-shards-v2",
        action="store_true",
        default=False,
        help="Opt-in flag to load strictly causal engagement/skip arrays from lb_causal22k_csr_v2 shards.",
    )
    p.add_argument(
        "--encoder-ckpt",
        type=str,
        required=True,
        help="Path to EncoderV2Base checkpoint (e.g. stage2_best.pt).",
    )
    p.add_argument(
        "--tastexfmr-ckpt",
        type=str,
        required=True,
        help="Path to UserTasteTransformer checkpoint (e.g. sft_best.pt).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for encoder_cotrain_best.pt, tastexfmr_cotrain_best.pt, and summary JSON.",
    )
    p.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional checkpoint directory containing encoder_cotrain_latest.pt + tastexfmr_cotrain_latest.pt to resume optimizer, scheduler, EMA, step, and MoCo queue.",
    )

    # Optional catalog alignment & frozen reference
    p.add_argument(
        "--catalog-manifest",
        type=str,
        default=None,
        help="Optional JSON/NPZ/txt file with ordered catalog track_ids matching taste_shards indices.",
    )
    p.add_argument(
        "--catalog-audio-path",
        type=str,
        default=None,
        help="Optional frozen catalog embedding directory (.npy dir) or .npz for Stage-1 anchor and overflow fallback.",
    )
    p.add_argument("--catalog-name", type=str, default=None, help="Catalog name for multi-catalog shards.")
    p.add_argument("--max-catalog-size", type=int, default=None, help="Optional cap on catalog track count.")

    # Device & compilation
    p.add_argument("--device", type=str, default="auto", help="Device: auto, tpu, cuda, cpu.")
    p.add_argument("--compile", dest="use_compile", action="store_true", default=False)
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--compile-backend", type=str, default=None)
    p.add_argument(
        "--attn-impl",
        choices=("auto", "sdpa", "diff_fused_math"),
        default="auto",
        help="DiffV2 attention backend ('auto' switches to Flash/cuDNN SDPA on NVIDIA CUDA, preserves ckpt elsewhere).",
    )
    p.add_argument(
        "--cache-frozen-prefix",
        choices=("auto", "on", "off"),
        default="auto",
        help="Cache deterministic frozen prefix (stem+layers[:start_idx]) from Pass 1 to skip Pass-3 recompute.",
    )
    p.add_argument("--guard-deferred-prealloc", dest="guard_deferred_prealloc", action="store_true", default=True)
    p.add_argument("--no-guard-deferred-prealloc", dest="guard_deferred_prealloc", action="store_false")
    p.add_argument("--bf16", dest="use_bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false")

    # Opt-in true-FLOPs & MFU optimizations (all backward-compatible defaults)
    p.add_argument(
        "--shared-cand-pool",
        action="store_true",
        default=False,
        help="Use 1D shared batch candidate pool (B positives + --n-shared-negs) with per-user same-artist/history scrubbing.",
    )
    p.add_argument("--n-shared-negs", type=int, default=128, help="Shared negatives added to 1D candidate pool.")
    p.add_argument("--moco-neg-k", type=int, default=0, help="Detached MoCo ring-buffer negative queue capacity (0 disables).")
    p.add_argument("--k-causal", type=int, default=1, help="Unseen-artist multi-target causal supervision count per user (default 1; e.g. 16..32).")
    p.add_argument("--causal-loss-weight", type=float, default=1.0, help="Weight on auxiliary k_causal > 1 InfoNCE loss.")
    p.add_argument("--subcrop-t", type=int, default=0, help="Deterministic center sub-crop token length (e.g. 128; 0 disables).")
    p.add_argument("--subcrop-frac", type=float, default=0.0, help="Fraction of steps using --subcrop-t before full T=240 cooldown.")
    p.add_argument(
        "--dynamic-u-bucket",
        action="store_true",
        default=False,
        help="On NVIDIA CUDA, round U up to nearest --micro-bs multiple instead of padding to --u-static (auto static fallback on XLA/TPU/ROCm).",
    )
    p.add_argument("--hard-neg-table", type=str, default=None, help="Optional pre-mined HardNegativeTable NPZ injected into shared candidate pool.")
    p.add_argument("--hard-neg-k", type=int, default=0, help="Number of acoustically hard cross-artist negatives injected from --hard-neg-table.")
    p.add_argument("--cautious-wd", action="store_true", default=False, help="Enable Cautious Weight Decay (applied strictly where update * param >= 0).")
    p.add_argument(
        "--wave0-aspect6",
        action="store_true",
        default=False,
        help="Opt-in Wave-0 TasteXfmr un-bottlenecked mode (M_a=6 aspects, M_pos=24 prototypes, max routing, v2 session/recency emb).",
    )
    p.add_argument("--n-aspects", type=int, default=0, help="Override TasteXfmr n_aspects (0 preserves ckpt; 6 for Wave-0).")
    p.add_argument("--n-pos-prototypes", type=int, default=0, help="Override TasteXfmr n_pos_prototypes (0 preserves ckpt; 24 for Wave-0).")
    p.add_argument(
        "--use-v2-session-recency-emb",
        action="store_true",
        default=False,
        help="Opt-in causal v2 session/recency/prev-skip residual embedding on TasteXfmr.",
    )
    p.add_argument(
        "--parattt-hybrid",
        action="store_true",
        default=False,
        help="Opt-in ParaTTT hybrid blocks inside UserTasteTransformer (default False).",
    )
    p.add_argument(
        "--final-block-branch",
        action="store_true",
        default=False,
        help="Opt-in Final-Block Width Branching (arXiv:2612.04683) on UserTasteTransformer (default False).",
    )

    # GradCache static packing & batching
    p.add_argument("--u-static", type=int, default=512, help="Fixed unique-track buffer size (multiple of --micro-bs).")
    p.add_argument("--micro-bs", type=int, default=32, help="AudioEncoder micro-batch size for Pass 1 & Pass 3.")
    p.add_argument("--batch-size", type=int, default=32, help="TasteXfmr user batch size.")
    p.add_argument("--hist-len", type=int, default=64, help="User history sequence length.")
    p.add_argument("--n-candidates", type=int, default=64, help="Candidate pool size per user.")
    p.add_argument("--steps", type=int, default=2000, help="Total optimizer steps.")
    p.add_argument("--warmup-steps", type=int, default=100, help="Linear warmup steps.")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    # Unfreezing, LRs & anchor controls
    p.add_argument("--encoder-unfreeze-blocks", type=int, default=2, help="Top N EncoderV2Base transformer blocks to unfreeze.")
    p.add_argument("--unfreeze-readout-heads", dest="unfreeze_readout_heads", action="store_true", default=True)
    p.add_argument("--no-unfreeze-readout-heads", dest="unfreeze_readout_heads", action="store_false")
    p.add_argument("--unfreeze-cf-branch", dest="unfreeze_cf_branch", action="store_true", default=True)
    p.add_argument("--no-unfreeze-cf-branch", dest="unfreeze_cf_branch", action="store_false")
    p.add_argument("--encoder-lr", type=float, default=1e-5, help="Base LR for unfrozen encoder readout heads.")
    p.add_argument("--encoder-lr-decay", type=float, default=0.85, help="Layer-wise LR decay per block depth.")
    p.add_argument("--encoder-weight-decay", type=float, default=0.05)
    p.add_argument("--encoder-grad-clip", type=float, default=1.0)
    p.add_argument("--tastexfmr-lr", type=float, default=1e-4, help="LR for UserTasteTransformer.")
    p.add_argument("--tastexfmr-weight-decay", type=float, default=0.05)
    p.add_argument("--tastexfmr-grad-clip", type=float, default=1.0)
    p.add_argument("--freeze-tastexfmr", action="store_true", default=False, help="Freeze TasteXfmr weights (train encoder only).")
    p.add_argument(
        "--freeze-encoder-steps",
        type=int,
        default=0,
        help="Keep audio encoder strictly frozen for the first N steps so newly initialized TasteXfmr keys warm up before unfreezing.",
    )
    p.add_argument("--anchor-weight", type=float, default=0.05, help="Stage-1 acoustic EMA anchor loss weight.")
    p.add_argument("--anchor-include-cf", action="store_true", default=False)
    p.add_argument("--clap2-l-chunk-consistency-weight", type=float, default=0.0)
    p.add_argument("--clap2-l-chunk-spread-target", type=float, default=0.15)
    p.add_argument("--cross-head-vicreg-cov-weight", type=float, default=0.0)
    p.add_argument("--cross-head-vicreg-var-weight", type=float, default=0.0)
    p.add_argument("--cross-head-vicreg-var-gamma", type=float, default=1.0)
    p.add_argument("--cf-koleo-weight", type=float, default=0.0)
    p.add_argument("--cf-koleo-eps", type=float, default=1e-4)
    p.add_argument("--cf-var-weight", type=float, default=0.0)
    p.add_argument("--cf-var-gamma", type=float, default=1.0)
    p.add_argument(
        "--head-mean-norm-weight",
        type=float,
        default=0.0,
        help="Per-head anti-cone penalty weight on ||mean(unit(z_head))||^2 across mulan/clap2/mert/clap2_l.",
    )
    p.add_argument("--encoder-ema-decay", type=float, default=0.999)
    p.add_argument("--tastexfmr-ema-decay", type=float, default=0.999)
    p.add_argument("--use-encoder-ema", dest="use_encoder_ema", action="store_true", default=True)
    p.add_argument("--no-use-encoder-ema", dest="use_encoder_ema", action="store_false")
    p.add_argument("--use-tastexfmr-ema", dest="use_tastexfmr_ema", action="store_true", default=True)
    p.add_argument("--no-use-tastexfmr-ema", dest="use_tastexfmr_ema", action="store_false")
    p.add_argument(
        "--strip-untrained-trajectory",
        dest="strip_untrained_trajectory",
        action="store_true",
        default=True,
    )
    p.add_argument(
        "--no-strip-untrained-trajectory",
        dest="strip_untrained_trajectory",
        action="store_false",
    )
    p.add_argument("--encoder-eval-mode", dest="encoder_eval_mode", action="store_true", default=True)
    p.add_argument("--no-encoder-eval-mode", dest="encoder_eval_mode", action="store_false")
    p.add_argument(
        "--overflow-policy",
        choices=("fallback_frozen", "error"),
        default="fallback_frozen",
    )

    # Logging, checkpointing, MFU gate, HF push & preflight
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--mfu-gate-steps", type=int, default=0, help="Timed MFU/stage-breakdown preflight steps (0 disables).")
    p.add_argument("--mfu-warmup-steps", type=int, default=1)
    p.add_argument("--min-mfu-pct", type=float, default=0.0, help="Fail-closed minimum MFU%% on GPU/TPU.")
    p.add_argument("--peak-tflops", type=float, default=None, help="Override GPU_PEAK_BF16_TFLOPS lookup (e.g. G4/RTX PRO 6000).")
    p.add_argument("--max-vram-gib", type=float, default=None, help="Fail-closed peak VRAM ceiling (GiB) during MFU gate.")
    p.add_argument("--enforce-mfu-on-cpu", action="store_true", default=False)
    p.add_argument("--hf-repo", type=str, default=None, help="Optional HF dataset repo for incremental checkpoint push.")
    p.add_argument("--hf-ckpt-prefix", type=str, default=None, help="Prefix inside --hf-repo for uploaded checkpoints.")
    p.add_argument("--no-hf-push", action="store_true", default=False, help="Force local-first checkpointing; never query or upload to HF.")
    p.add_argument("--max-hf-storage-gib", type=float, default=90.0, help="Fail-closed HF repo storage cap (GiB).")
    p.add_argument(
        "--preflight-only",
        action="store_true",
        default=False,
        help="Validate model loading, bounds, unfreezing, 1 exact GradCache step (no opt.step), and exit.",
    )
    # Two-pass preset resolution so explicit CLI flags always override preset defaults.
    pre_p = argparse.ArgumentParser(add_help=False)
    pre_p.add_argument("--preset", choices=tuple(sorted(GRADCACHE_COTRAIN_PRESETS.keys())), default=None)
    pre_args, _ = pre_p.parse_known_args(argv)
    if pre_args.preset is not None:
        p.set_defaults(**GRADCACHE_COTRAIN_PRESETS[str(pre_args.preset)])
    args = p.parse_args(argv)
    if not args.shard_dir and not args.shards_v2_dir:
        p.error("one of --shard-dir or --shards-v2-dir is required")
    if getattr(args, "no_hf_push", False) and (args.hf_repo or args.hf_ckpt_prefix):
        log.info("HF push disabled (--no-hf-push); ignoring --hf-repo/--hf-ckpt-prefix for local-first checkpointing.")
    return args


def run_cotrain(args: argparse.Namespace) -> dict[str, Any]:
    """Execute fail-closed `GradCache` co-training (or `--preflight-only`) and return JSON summary."""
    _seed_everything(int(args.seed))
    dev = resolve_torch_device(args.device)
    tf32_enabled = enable_cuda_tf32_if_nvidia(dev)
    eff_bf16 = bool(args.use_bf16) and dev.type in ("cuda", "tpu", "xla")
    if dev.type == "cuda" and eff_bf16 and not bool(torch.cuda.is_bf16_supported()):
        log.warning("CUDA device does not report bf16 support; falling back to fp32.")
        eff_bf16 = False
    if bool(args.use_bf16) and dev.type == "cpu":
        # Keep fp32 default on CPU unless explicitly needed for speed; avoids slow CPU bf16 emulation
        eff_bf16 = False

    ordered_track_ids = _resolve_ordered_track_ids(
        catalog_manifest=args.catalog_manifest,
        catalog_audio_path=args.catalog_audio_path,
    )
    use_pin_mem = dev.type == "cuda"
    frontend_store = AlignedFrontendStore(
        args.frontend_cache_dir,
        ordered_track_ids=ordered_track_ids,
        max_catalog_size=args.max_catalog_size,
        io_workers=int(args.io_workers),
        pin_memory=use_pin_mem,
    )
    pair_frontend_store: AlignedFrontendStore | None = None
    if args.pair_frontend_cache_dir:
        pair_frontend_store = AlignedFrontendStore(
            args.pair_frontend_cache_dir,
            ordered_track_ids=frontend_store.track_ids,
            max_catalog_size=args.max_catalog_size,
            io_workers=int(args.io_workers),
            pin_memory=use_pin_mem,
        )
    clap2_l_pair_table: np.ndarray | None = None
    if args.clap2_l_pair_npy is not None:
        raw_p = np.load(args.clap2_l_pair_npy, mmap_mode="r")
        if args.max_catalog_size is not None:
            raw_p = raw_p[: int(args.max_catalog_size)]
        validate_unit_norm_finite_array(raw_p, label=str(args.clap2_l_pair_npy), atol=0.05)
        if int(raw_p.shape[0]) != int(frontend_store.n_items):
            raise ValueError(
                f"clap2_l_pair_npy rows={raw_p.shape[0]} != frontend_store.n_items={frontend_store.n_items}"
            )
        clap2_l_pair_table = raw_p

    if float(args.clap2_l_chunk_consistency_weight) > 0.0:
        has_pair_src = (
            clap2_l_pair_table is not None
            or pair_frontend_store is not None
            or bool(frontend_store.has_multichunk)
        )
        if not has_pair_src:
            frontend_store.close()
            if pair_frontend_store is not None:
                pair_frontend_store.close()
            raise ValueError(
                "Fail-closed: --clap2-l-chunk-consistency-weight > 0 requires a real second-chunk "
                "source (--pair-frontend-cache-dir, --clap2-l-pair-npy, or multi-chunk __c0/__c1/__c2 "
                "frontend cache). Refusing silent 0.0 no-op."
            )

    try:
        audio_encoder, taste_model, ckpt_meta = load_models_for_cotrain(
            encoder_ckpt=args.encoder_ckpt,
            tastexfmr_ckpt=args.tastexfmr_ckpt,
            use_encoder_ema=bool(args.use_encoder_ema),
            use_tastexfmr_ema=bool(args.use_tastexfmr_ema),
            map_location="cpu",
            wave0_aspect6=bool(getattr(args, "wave0_aspect6", False)),
            n_aspects=int(getattr(args, "n_aspects", 0)),
            n_pos_prototypes=int(getattr(args, "n_pos_prototypes", 0)),
            use_v2_session_recency_emb=bool(getattr(args, "use_v2_session_recency_emb", False)),
            parattt_hybrid=bool(getattr(args, "parattt_hybrid", False)),
            final_block_branch=bool(getattr(args, "final_block_branch", False)),
        )
        assert_no_catalog_buffer_leakage(taste_model)

        frozen_catalog: CatalogAudioStore | None = None
        if args.catalog_audio_path is not None:
            frozen_catalog = CatalogAudioStore.from_path(
                args.catalog_audio_path,
                temporal_k=int(taste_model.cfg.temporal_k),
                include_global_heads=int(taste_model.cfg.global_acoustic_dim) > 0,
                include_acoustic_mrl=int(taste_model.cfg.acoustic_mrl_dim) > 0,
                include_cf=int(taste_model.cfg.cf_dim) > 0,
                max_catalog_size=args.max_catalog_size,
            )
            cat_p = Path(args.catalog_audio_path)
            c2l_p = cat_p / "clap2_l_emb.npy"
            if (
                int(taste_model.cfg.global_acoustic_dim) > 0
                and frozen_catalog.global_acoustic is not None
                and frozen_catalog.global_acoustic.shape[-1] < int(taste_model.cfg.global_acoustic_dim)
                and cat_p.is_dir()
                and c2l_p.is_file()
            ):
                c2l_arr = np.load(c2l_p, mmap_mode="r")
                if args.max_catalog_size is not None:
                    c2l_arr = c2l_arr[: int(args.max_catalog_size)]
                if c2l_arr.shape[0] != frozen_catalog.global_acoustic.shape[0]:
                    raise ValueError(
                        f"clap2_l_emb.npy rows={c2l_arr.shape[0]} != global_acoustic rows={frozen_catalog.global_acoustic.shape[0]}"
                    )
                validate_unit_norm_finite_array(c2l_arr, label=str(c2l_p), atol=0.05)
                combined_glob = np.concatenate(
                    [np.asarray(frozen_catalog.global_acoustic), np.asarray(c2l_arr)],
                    axis=-1,
                )
                if combined_glob.shape[-1] != int(taste_model.cfg.global_acoustic_dim):
                    raise ValueError(
                        f"Concatenated global_acoustic+clap2_l_emb dim={combined_glob.shape[-1]} "
                        f"!= TasteXfmr global_acoustic_dim={taste_model.cfg.global_acoustic_dim}"
                    )
                frozen_catalog = CatalogAudioStore(
                    stream_compact=frozen_catalog.stream_compact,
                    trajectory=frozen_catalog.trajectory,
                    dynamics_16=frozen_catalog.dynamics_16,
                    stem_active=frozen_catalog.stem_active,
                    global_acoustic=combined_glob,
                    acoustic_mrl_emb=frozen_catalog.acoustic_mrl_emb,
                    cf_emb=frozen_catalog.cf_emb,
                )
            if frozen_catalog.n_items != frontend_store.n_items:
                raise ValueError(
                    f"Catalog size mismatch: frozen_catalog.n_items={frozen_catalog.n_items} != "
                    f"frontend_store.n_items={frontend_store.n_items}"
                )

        ref_encoder = None
        if float(args.anchor_weight) > 0.0 and frozen_catalog is None:
            # No pre-extracted catalog provided: freeze an initial CPU->device snapshot for Stage-1 anchor
            ref_encoder = copy.deepcopy(audio_encoder).eval()
            if hasattr(ref_encoder, "exit_stage2_frozen_trunk"):
                ref_encoder.exit_stage2_frozen_trunk()
            if hasattr(ref_encoder, "set_drop_ratio"):
                ref_encoder.set_drop_ratio(0.0)
            if bool(args.strip_untrained_trajectory) and ref_encoder.is_trajectory_delta_untrained():
                ref_encoder.set_trajectory_delta_enabled(False)
            for p in ref_encoder.parameters():
                p.requires_grad = False

        eff_shard_dir = str(args.shards_v2_dir) if getattr(args, "shards_v2_dir", None) else str(args.shard_dir)
        want_shards_v2 = bool(getattr(args, "use_shards_v2", False) or getattr(args, "shards_v2_dir", None))
        shard_manifest_path = Path(eff_shard_dir) / "manifest.json"
        shard_schema = ""
        if shard_manifest_path.is_file():
            shard_schema = str(json.loads(shard_manifest_path.read_text(encoding="utf-8")).get("schema_version", ""))

        if want_shards_v2 and shard_schema != "lb_causal22k_csr_v2":
            raise ValueError(
                f"Fail-closed: --use-shards-v2/--shards-v2-dir requires schema_version='lb_causal22k_csr_v2', "
                f"got {shard_schema!r} at {eff_shard_dir}"
            )

        csr_sampler: Causal22kCSRBatchSampler | None = None
        train_loader: Any = None
        if shard_schema in ("lb_causal22k_csr_v1", "lb_causal22k_csr_v2"):
            hn_table = None
            if args.hard_neg_table is not None:
                from eigenrhythm.encoder_v2.hard_neg_miner import HardNegativeTable

                hn_table = HardNegativeTable.load_npz(args.hard_neg_table)
            csr_sampler = Causal22kCSRBatchSampler(
                eff_shard_dir,
                n_catalog_items=int(frontend_store.n_items),
                batch_size=int(args.batch_size),
                hist_len=int(args.hist_len),
                n_candidates=int(args.n_candidates),
                seed=int(args.seed),
                shared_cand_pool=bool(args.shared_cand_pool),
                n_shared_negs=int(args.n_shared_negs),
                k_causal=int(args.k_causal),
                hard_neg_table=hn_table,
                hard_neg_k=int(args.hard_neg_k),
                use_shards_v2=want_shards_v2,
            )
            shard_manifest = csr_sampler.manifest
            shard_users_train = len(csr_sampler)
            log.info(
                "Loaded %s shards from %s (use_shards_v2=%s, train_users=%d, hist_len=%d, n_candidates=%d)",
                shard_schema,
                eff_shard_dir,
                want_shards_v2,
                shard_users_train,
                int(args.hist_len),
                int(args.n_candidates),
            )
        else:
            cat_for_loader: Any = (
                frozen_catalog if frozen_catalog is not None else _IndexOnlyCatalogShim(n_items=frontend_store.n_items)
            )
            train_loader, _val_loader, _pop_prior, shard_manifest = build_taste_dataloaders(
                eff_shard_dir,
                cat_for_loader,
                batch_size=int(args.batch_size),
                hist_len=int(args.hist_len),
                n_candidates=int(args.n_candidates),
                skip_threshold=float(taste_model.cfg.skip_threshold),
                catalog_name=args.catalog_name,
                num_workers=int(args.num_workers),
                seed=int(args.seed),
                drop_last_train=bool(is_tpu_device(dev) or is_xla_device(dev) or args.use_compile),
                index_only=True,
            )
            shard_users_train = len(train_loader.dataset)

        cotrain_cfg = GradCacheCoTrainConfig(
            u_static=int(args.u_static),
            micro_bs=int(args.micro_bs),
            encoder_unfreeze_blocks=int(args.encoder_unfreeze_blocks),
            unfreeze_readout_heads=bool(args.unfreeze_readout_heads),
            unfreeze_cf_branch=bool(args.unfreeze_cf_branch),
            encoder_lr=float(args.encoder_lr),
            encoder_lr_decay=float(args.encoder_lr_decay),
            encoder_weight_decay=float(args.encoder_weight_decay),
            encoder_grad_clip=float(args.encoder_grad_clip),
            tastexfmr_lr=float(args.tastexfmr_lr),
            tastexfmr_weight_decay=float(args.tastexfmr_weight_decay),
            tastexfmr_grad_clip=float(args.tastexfmr_grad_clip),
            freeze_tastexfmr=bool(args.freeze_tastexfmr),
            freeze_encoder_steps=int(args.freeze_encoder_steps),
            anchor_weight=float(args.anchor_weight),
            anchor_include_cf=bool(args.anchor_include_cf),
            clap2_l_chunk_consistency_weight=float(args.clap2_l_chunk_consistency_weight),
            clap2_l_chunk_spread_target=float(args.clap2_l_chunk_spread_target),
            clap2_l_pair_k=int(args.clap2_l_pair_k),
            cross_head_vicreg_cov_weight=float(args.cross_head_vicreg_cov_weight),
            cross_head_vicreg_var_weight=float(args.cross_head_vicreg_var_weight),
            cross_head_vicreg_var_gamma=float(args.cross_head_vicreg_var_gamma),
            cf_koleo_weight=float(args.cf_koleo_weight),
            cf_koleo_eps=float(args.cf_koleo_eps),
            cf_var_weight=float(args.cf_var_weight),
            cf_var_gamma=float(args.cf_var_gamma),
            head_mean_norm_weight=float(args.head_mean_norm_weight),
            encoder_ema_decay=float(args.encoder_ema_decay),
            tastexfmr_ema_decay=float(args.tastexfmr_ema_decay),
            use_bf16=eff_bf16,
            use_compile=bool(args.use_compile),
            compile_mode=str(args.compile_mode),
            compile_backend=args.compile_backend,
            attn_impl=str(args.attn_impl),
            cache_frozen_prefix=str(args.cache_frozen_prefix),
            guard_deferred_prealloc=bool(args.guard_deferred_prealloc),
            shared_cand_pool=bool(args.shared_cand_pool),
            k_causal=int(args.k_causal),
            causal_loss_weight=float(args.causal_loss_weight),
            moco_neg_k=int(args.moco_neg_k),
            subcrop_t=int(args.subcrop_t),
            subcrop_frac=float(args.subcrop_frac),
            dynamic_u_bucket=bool(args.dynamic_u_bucket),
            cautious_wd=bool(args.cautious_wd),
            strip_untrained_trajectory=bool(args.strip_untrained_trajectory),
            encoder_eval_mode=bool(args.encoder_eval_mode),
            overflow_policy=str(args.overflow_policy),
            nan_guard_before_step=True,
            warmup_steps=int(args.warmup_steps),
            total_steps=max(1, int(args.steps)),
            min_lr_ratio=float(args.min_lr_ratio),
        )

        trainer = GradCacheCoTrainer(
            audio_encoder,
            taste_model,
            frontend_store,
            cotrain_cfg,
            loss_cfg=TasteLossConfig(),
            device=dev,
            frozen_catalog_store=frozen_catalog,
            ref_audio_encoder=ref_encoder,
            ref_catalog_store=frozen_catalog,
            pair_frontend_store=pair_frontend_store,
            clap2_l_pair_table=clap2_l_pair_table,
            configure_unfreezing=True,
            use_ema=True,
            est_batch_size=int(args.batch_size),
            est_hist_len=int(args.hist_len),
            est_n_candidates=int(args.n_candidates),
        )

        n_f_est = int(frontend_store.n_frames)
        vram_est = estimate_gradcache_peak_vram_gib(
            trainer.audio_encoder,
            trainer.taste_model,
            u_static=int(cotrain_cfg.u_static),
            micro_bs=int(cotrain_cfg.micro_bs),
            batch_size=int(args.batch_size),
            hist_len=int(args.hist_len),
            n_candidates=int(args.n_candidates),
            unfreeze_blocks=int(cotrain_cfg.encoder_unfreeze_blocks),
            use_bf16=bool(eff_bf16),
            has_ref_encoder=(ref_encoder is not None),
            n_channels=int(frontend_store.n_channels),
            n_frames=n_f_est,
            aux_dim=int(frontend_store.aux_dim),
            use_u8_frontend=bool(frontend_store.use_u8),
            cache_frozen_prefix=bool(trainer.use_frozen_prefix_cache),
            guard_deferred_prealloc=bool(cotrain_cfg.guard_deferred_prealloc),
            seq_len=(max(1, n_f_est // 6) if n_f_est > 512 else max(1, n_f_est)),
        )
        hf_push_enabled = (not bool(args.no_hf_push)) and bool(args.hf_repo and args.hf_ckpt_prefix)
        log.info(
            "GradCache startup | preset=%s | device=%s bf16=%s tf32=%s attn=%s compile=%s prefix_cache=%s (%s) | "
            "hist_len=%d B=%d C=%d u_static=%d micro_bs=%d | "
            "steps=%d warmup=%d enc_lr=%.2e taste_lr=%.2e | anchor_w=%.3f (include_cf=%s) | "
            "c2l=%.2f vic_cov=%.2f vic_var=%.2f cf_kol=%.2f cf_var=%.2f mu_w=%.2f | hf_push=%s | est_peak_vram=%.2f GiB",
            str(args.preset or "custom"),
            str(dev),
            eff_bf16,
            tf32_enabled,
            trainer.eff_attn_impl,
            bool(args.use_compile),
            bool(trainer.use_frozen_prefix_cache),
            trainer.frozen_prefix_reason,
            int(args.hist_len),
            int(args.batch_size),
            int(args.n_candidates),
            int(cotrain_cfg.u_static),
            int(cotrain_cfg.micro_bs),
            int(args.steps),
            int(args.warmup_steps),
            float(cotrain_cfg.encoder_lr),
            float(cotrain_cfg.tastexfmr_lr),
            float(cotrain_cfg.anchor_weight),
            bool(cotrain_cfg.anchor_include_cf),
            float(cotrain_cfg.clap2_l_chunk_consistency_weight),
            float(cotrain_cfg.cross_head_vicreg_cov_weight),
            float(cotrain_cfg.cross_head_vicreg_var_weight),
            float(cotrain_cfg.cf_koleo_weight),
            float(cotrain_cfg.cf_var_weight),
            float(cotrain_cfg.head_mean_norm_weight),
            "enabled" if hf_push_enabled else "disabled",
            float(vram_est["est_peak_vram_gib"]),
        )
        if args.max_vram_gib is not None and float(vram_est["est_peak_vram_gib"]) > float(args.max_vram_gib):
            raise RuntimeError(
                f"Fail-closed analytical VRAM guard: estimated peak {vram_est['est_peak_vram_gib']:.2f} GiB "
                f"> --max-vram-gib={float(args.max_vram_gib):.2f} GiB "
                f"(lower --micro-bs, --batch-size, or --hist-len). Breakdown={vram_est}"
            )

        train_iter = iter(train_loader) if train_loader is not None else None
        epoch = 0

        def _next_batch() -> dict[str, Any]:
            nonlocal train_iter, epoch
            if csr_sampler is not None:
                return csr_sampler.next_batch()
            assert train_iter is not None and train_loader is not None
            try:
                return next(train_iter)
            except StopIteration:
                epoch += 1
                if hasattr(train_loader.dataset, "set_epoch"):
                    train_loader.dataset.set_epoch(epoch)
                train_iter = iter(train_loader)
                return next(train_iter)

        need_live_pair_pf = (
            float(cotrain_cfg.clap2_l_chunk_consistency_weight) > 0.0
            and clap2_l_pair_table is None
            and (pair_frontend_store is not None or bool(frontend_store.has_multichunk))
        )

        def _prefetch_one(
            b: dict[str, Any], pair_step: int = 0
        ) -> tuple[
            Any,
            Any,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor] | None,
        ]:
            pack_hist_mask_pf = resolve_pack_hist_mask(b)
            u_eff_pf = int(cotrain_cfg.u_static)
            if bool(cotrain_cfg.dynamic_u_bucket):
                n_uniq_pf = count_unique_active_tracks(
                    b["hist_item_idx"],
                    b["cand_item_idx"],
                    hist_mask=pack_hist_mask_pf,
                    cand_valid_mask=b.get("cand_valid_mask"),
                    extra_item_idx=b.get("causal_item_idx"),
                    extra_valid_mask=b.get("causal_valid_mask"),
                )
                u_eff_pf = resolve_effective_u_cap(
                    n_uniq_pf,
                    u_static=int(cotrain_cfg.u_static),
                    micro_bs=int(cotrain_cfg.micro_bs),
                    dynamic_u_bucket=True,
                    device=dev,
                )
            packed = pack_unique_track_batch(
                b["hist_item_idx"].detach().cpu(),
                b["cand_item_idx"].detach().cpu(),
                u_static=u_eff_pf,
                n_catalog_items=frontend_store.n_items,
                hist_mask=pack_hist_mask_pf,
                cand_valid_mask=b.get("cand_valid_mask"),
                pos_mask=b.get("pos_mask"),
                extra_item_idx=b.get("causal_item_idx"),
                extra_valid_mask=b.get("causal_valid_mask"),
                overflow_policy=cotrain_cfg.overflow_policy,
            )
            fut = frontend_store.submit_read_batch(packed.unique_track_ids)
            pair_pf: tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor] | None = None
            if need_live_pair_pf:
                raw_kp = int(cotrain_cfg.clap2_l_pair_k) if int(cotrain_cfg.clap2_l_pair_k) > 0 else u_eff_pf
                k_pair = min(raw_kp, u_eff_pf)
                mb = int(cotrain_cfg.micro_bs)
                k_pair = max(mb, (k_pair // mb) * mb) if u_eff_pf >= mb else u_eff_pf
                sel_slots, sel_track_ids, sel_active = select_clap2_l_pair_slots(
                    packed, k_pair=k_pair, global_step=int(pair_step)
                )
                if pair_frontend_store is not None:
                    pf_cpu, ps_cpu, pa_cpu = pair_frontend_store.read_batch(sel_track_ids)
                    pv_pair_cpu = torch.from_numpy(sel_active)
                else:
                    pf_cpu, ps_cpu, pa_cpu, raw_pv = frontend_store.read_pair_batch(
                        sel_track_ids, seed=int(pair_step)
                    )
                    pv_pair_cpu = raw_pv & torch.from_numpy(sel_active)
                pair_pf = (pf_cpu, ps_cpu, pa_cpu, sel_slots, pv_pair_cpu)
            return b, packed, *fut.result(), pair_pf

        mfu_report: dict[str, Any] | None = None
        if int(args.mfu_gate_steps) > 0:
            mfu_report = run_mfu_preflight_gate(
                trainer,
                _next_batch,
                batch_size=int(args.batch_size),
                hist_len=int(args.hist_len),
                n_candidates=int(args.n_candidates),
                warmup_steps=int(args.mfu_warmup_steps),
                measure_steps=int(args.mfu_gate_steps),
                min_mfu_pct=float(args.min_mfu_pct),
                peak_tflops_override=args.peak_tflops,
                max_vram_gib=args.max_vram_gib,
                enforce_on_cpu=bool(args.enforce_mfu_on_cpu),
                prefetch_fn=_prefetch_one,
            )

        if bool(args.preflight_only):
            t0 = time.perf_counter()
            batch0 = _next_batch()
            metrics0 = trainer.step(batch0, step_optimizers=False, sync_timings=True)
            wall_s = time.perf_counter() - t0
            assert_no_catalog_buffer_leakage(trainer.taste_model)
            summary: dict[str, Any] = {
                "mode": "preflight_only",
                "status": "PASS",
                "device": str(dev),
                "shard_schema": shard_schema or "legacy_taste_shards",
                "use_bf16": eff_bf16,
                "use_compile": bool(args.use_compile),
                "active_fields": list(trainer.active_fields),
                "global_head_order": list(trainer.global_head_order),
                "frontend_n_items": int(frontend_store.n_items),
                "frontend_use_u8": bool(frontend_store.use_u8),
                "frontend_has_multichunk": bool(frontend_store.has_multichunk),
                "unfreeze_report": trainer.unfreeze_report,
                "ckpt_meta": ckpt_meta,
                "shard_users_train": shard_users_train,
                "leakage_audit_verified": bool(
                    (
                        shard_manifest.get("leakage_audit")
                        or shard_manifest.get("v1_leakage_audit_ref")
                        or {}
                    ).get("zero_overlap_verified", False)
                ),
                "mfu_gate": mfu_report,
                "vram_estimate": vram_est,
                "hf_push_enabled": hf_push_enabled,
                "preset": args.preset,
                "preflight_step": metrics0,
                "preflight_wall_s": round(wall_s, 3),
            }
            return summary

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        total_steps = int(args.steps)
        if total_steps <= 0:
            raise ValueError(f"--steps must be > 0 when not running --preflight-only, got {total_steps}")

        start_step = 0
        if getattr(args, "resume_from", None):
            start_step = restore_cotrain_resume_state(trainer, Path(args.resume_from))
            log.info("Resumed co-training state from %s at global_step=%d", args.resume_from, start_step)

        c_live_est = (
            int(args.batch_size) + int(args.n_shared_negs)
            if bool(args.shared_cand_pool)
            else max(1, int(args.n_candidates))
        )
        moco_fill_steps = (
            math.ceil(int(cotrain_cfg.moco_neg_k) / max(1, c_live_est))
            if int(cotrain_cfg.moco_neg_k) > 0
            else 0
        )
        best_min_step = max(int(cotrain_cfg.freeze_encoder_steps), moco_fill_steps)

        best_loss = math.inf
        best_step = -1
        best_pushed_step = -1
        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        best_paths: tuple[Path, Path] | None = None
        log_every = max(0, int(args.log_every))
        ckpt_every = max(0, int(args.ckpt_every))
        nan_check_every = max(1, min(50, log_every if log_every > 0 else 50))
        finite_ok_accum: torch.Tensor | None = None
        finite_accum_steps = 0
        hf_pushed: list[str] = []

        def _maybe_push_hf(paths: tuple[Path, Path]) -> None:
            if bool(args.no_hf_push) or not (args.hf_repo and args.hf_ckpt_prefix):
                return
            extra_bytes = sum(p.stat().st_size for p in paths if p.is_file())
            check_hf_storage_budget(
                str(args.hf_repo),
                max_gib=float(args.max_hf_storage_gib),
                extra_bytes=extra_bytes,
            )
            for p in paths:
                remote = push_checkpoint_to_hf(
                    p,
                    hf_repo=str(args.hf_repo),
                    hf_ckpt_prefix=str(args.hf_ckpt_prefix),
                )
                if remote:
                    hf_pushed.append(remote)
                    log.info("HF pushed checkpoint -> %s/%s", args.hf_repo, remote)

        prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gc_prefetch")
        try:
            if start_step < total_steps:
                next_fut: Future[Any] = prefetch_pool.submit(
                    _prefetch_one, _next_batch(), start_step
                )
            for step_idx in range(start_step + 1, total_steps + 1):
                batch, packed_pf, uf_pf, us_pf, ua_pf, pair_pf = next_fut.result()
                if step_idx < total_steps:
                    next_fut = prefetch_pool.submit(_prefetch_one, _next_batch(), step_idx)

                is_log = (
                    step_idx == start_step + 1
                    or (log_every > 0 and step_idx % log_every == 0)
                    or step_idx == total_steps
                )
                is_ckpt = ckpt_every > 0 and step_idx % ckpt_every == 0
                need_host_check = is_log or is_ckpt or (finite_accum_steps + 1 >= nan_check_every)
                m = trainer.step(
                    batch,
                    prefetched_frontend=(packed_pf, uf_pf, us_pf, ua_pf),
                    prefetched_pair=pair_pf,
                    step_optimizers=True,
                    return_metrics=(is_log or is_ckpt),
                    check_finite=need_host_check,
                )
                if not (is_log or is_ckpt):
                    ok_t = m.get("_finite_ok_tensor")
                    if isinstance(ok_t, torch.Tensor):
                        finite_ok_accum = ok_t if finite_ok_accum is None else (finite_ok_accum & ok_t)
                        finite_accum_steps += 1
                    if need_host_check and finite_ok_accum is not None:
                        if not bool(finite_ok_accum.item()):
                            raise RuntimeError(
                                f"Fail-closed NaN/Inf guard triggered in deferred GradCache window ending at step={step_idx}"
                            )
                        finite_ok_accum = None
                        finite_accum_steps = 0
                    continue

                if finite_ok_accum is not None:
                    if not bool(finite_ok_accum.item()):
                        raise RuntimeError(
                            f"Fail-closed NaN/Inf guard triggered in deferred GradCache window before step={step_idx}"
                        )
                    finite_ok_accum = None
                    finite_accum_steps = 0
                history.append(m)

                # P0-4: Never lock `best` onto step_idx=1 before encoder unfreezes and MoCo queue fills!
                can_update_best = (step_idx > best_min_step) or (step_idx == total_steps and best_step < 0)
                if can_update_best and m["loss_total"] < best_loss:
                    best_loss = float(m["loss_total"])
                    best_step = step_idx
                    ckpt_extra = {
                        "cotrain_cfg": cotrain_cfg.to_dict(),
                        "last_metrics": m,
                        "moco_queue_state": trainer.get_moco_queue_state(),
                    }
                    best_paths = save_cotrain_checkpoints(
                        out_dir,
                        audio_encoder=trainer.audio_encoder,
                        taste_model=trainer.taste_model,
                        enc_optimizer=trainer.enc_optimizer,
                        taste_optimizer=trainer.taste_optimizer,
                        enc_scheduler=trainer.enc_scheduler,
                        taste_scheduler=trainer.taste_scheduler,
                        enc_ema=trainer.enc_ema,
                        taste_ema=trainer.taste_ema,
                        step=step_idx,
                        tag="best",
                        extra=ckpt_extra,
                    )
                    if is_ckpt or step_idx == total_steps:
                        _maybe_push_hf(best_paths)
                        best_pushed_step = step_idx

                if is_ckpt:
                    ckpt_extra = {
                        "cotrain_cfg": cotrain_cfg.to_dict(),
                        "last_metrics": m,
                        "moco_queue_state": trainer.get_moco_queue_state(),
                    }
                    latest_paths = save_cotrain_checkpoints(
                        out_dir,
                        audio_encoder=trainer.audio_encoder,
                        taste_model=trainer.taste_model,
                        enc_optimizer=trainer.enc_optimizer,
                        taste_optimizer=trainer.taste_optimizer,
                        enc_scheduler=trainer.enc_scheduler,
                        taste_scheduler=trainer.taste_scheduler,
                        enc_ema=trainer.enc_ema,
                        taste_ema=trainer.taste_ema,
                        step=step_idx,
                        tag="latest",
                        extra=ckpt_extra,
                    )
                    _maybe_push_hf(latest_paths)

                if is_log:
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    mu_map = m.get("head_mu_norms") or {}
                    mu_str = (
                        " | ||mu||=("
                        + " ".join(f"{k.replace('_emb', '')}={float(v):.4f}" for k, v in mu_map.items())
                        + ")"
                        if mu_map
                        else ""
                    )
                    log.info(
                        "step=%d/%d | loss_total=%.4f (taste=%.4f, anc=%.4f, c2l=%.4f, vic_cov=%.4f, "
                        "vic_var=%.4f, cf_kol=%.4f, cf_var=%.4f, mu=%.4f) | "
                        "lr=(enc=%.2e, taste=%.2e) | gnorm=(enc=%.3f, taste=%.3f) | U=%d/%d (ovf=%d)%s | %.2f steps/s",
                        step_idx,
                        total_steps,
                        m["loss_total"],
                        m["loss_taste"],
                        m["loss_anchor"],
                        m["loss_clap2_l_cons"],
                        m["loss_vicreg_cov"],
                        m["loss_vicreg_var"],
                        m["loss_cf_koleo"],
                        m["loss_cf_var"],
                        m.get("loss_head_mean_norm", 0.0),
                        m.get("encoder_lr", 0.0),
                        m.get("tastexfmr_lr", 0.0),
                        m["enc_grad_norm"],
                        m["taste_grad_norm"],
                        m["n_unique_cached"],
                        cotrain_cfg.u_static,
                        m["n_overflow_tracks"],
                        mu_str,
                        step_idx / elapsed,
                    )
        finally:
            prefetch_pool.shutdown(wait=True)

        assert best_paths is not None
        if best_pushed_step != best_step:
            _maybe_push_hf(best_paths)
            best_pushed_step = best_step
        if ckpt_every == 0 or (total_steps % ckpt_every != 0):
            latest_paths = save_cotrain_checkpoints(
                out_dir,
                audio_encoder=trainer.audio_encoder,
                taste_model=trainer.taste_model,
                enc_optimizer=trainer.enc_optimizer,
                taste_optimizer=trainer.taste_optimizer,
                enc_scheduler=trainer.enc_scheduler,
                taste_scheduler=trainer.taste_scheduler,
                enc_ema=trainer.enc_ema,
                taste_ema=trainer.taste_ema,
                step=total_steps,
                tag="latest",
                extra={
                    "cotrain_cfg": cotrain_cfg.to_dict(),
                    "last_metrics": history[-1] if history else {},
                    "moco_queue_state": trainer.get_moco_queue_state(),
                },
            )
            _maybe_push_hf(latest_paths)
        wall_s = max(time.perf_counter() - t_start, 1e-6)
        summary = {
            "mode": "train",
            "status": "PASS",
            "device": str(dev),
            "shard_schema": shard_schema or "legacy_taste_shards",
            "use_bf16": eff_bf16,
            "use_compile": bool(args.use_compile),
            "tf32_enabled": bool(tf32_enabled),
            "attn_impl": str(trainer.eff_attn_impl),
            "frozen_prefix_cached": bool(trainer.use_frozen_prefix_cache),
            "frozen_prefix_reason": str(trainer.frozen_prefix_reason),
            "guard_deferred_prealloc": bool(cotrain_cfg.guard_deferred_prealloc),
            "steps_completed": total_steps,
            "wall_s": round(wall_s, 3),
            "steps_per_sec": round(total_steps / wall_s, 3),
            "best_loss_total": round(best_loss, 6),
            "last_metrics": history[-1],
            "mfu_gate": mfu_report,
            "vram_estimate": vram_est,
            "hf_push_enabled": hf_push_enabled,
            "preset": args.preset,
            "hf_pushed_files": hf_pushed,
            "n_overflow_steps": int(trainer.n_overflow_steps),
            "n_overflow_tracks_total": int(trainer.n_overflow_tracks_total),
            "active_fields": list(trainer.active_fields),
            "global_head_order": list(trainer.global_head_order),
            "unfreeze_report": trainer.unfreeze_report,
            "encoder_best_ckpt": str(best_paths[0]),
            "tastexfmr_best_ckpt": str(best_paths[1]),
            "ckpt_meta": ckpt_meta,
        }
        summary_path = out_dir / "cotrain_summary.json"
        tmp_s = out_dir / "cotrain_summary.json.tmp"
        tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_s.replace(summary_path)
        return summary
    finally:
        frontend_store.close()
        if pair_frontend_store is not None:
            pair_frontend_store.close()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    args = parse_args(argv)
    summary = run_cotrain(args)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
