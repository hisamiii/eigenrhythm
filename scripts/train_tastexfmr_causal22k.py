#!/usr/bin/env python3
"""Local flowz13 Radeon 8060S (gfx1151, $0 compute) TasteXfmr causal22k trainer (`#654` Step 1).

Trains `UserTasteTransformer` (`hist_len=256`) over the zero-leakage `outputs/step1_causal22k/shards/`
ListenBrainz corpus (~20k+ unique train artists, ~70k+ tracks) using:
  1. Causal all-position next-track InfoNCE (`K=16..64` cross-artist/non-repeat positions per sequence)
     computed in a SINGLE causal `encode_history_causal` pass (`hist_ctx[:, t-1]` strictly sees `0..t-1`).
  2. Exact eval-path `pos_cross_blocks` + `maxsim_head` + `query_diversity` InfoNCE reusing the exact
     same causal `hist_ctx` with a prefix validity mask (mathematically identical to truncating input,
     zero second transformer pass).
  3. Inverse-sqrt artist-balanced sampling (both user sampling and within-sequence target position
     selection) so the top 1,000 artists cannot dominate gradient updates.
  4. Cosine LR decay + linear warmup + WD=0.05 + dropout=0.15 + cf_dropout=0.25 + ModelEMA(0.995).

Safety invariants (`gfx1151` ROCm):
  - Eager ROCm ONLY (`--no-compile`, `ROCFFT_RTC_PROCESS=0`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`).
  - Never `torch.compile`, never `expandable_segments:True`, never `rocprofv3`, zero Colab CLI calls.
  - Peak RSS + VRAM <= 18 GiB fail-closed guard.
  - Never touches sealed `final_test` (`6,054` users, `755` unseen artists).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from run_phase3_local_sweep import (  # noqa: E402
    _load_v231_catalog,
    _mem_snapshot,
    _rss_gib,
    _seed_all,
    _to_engagement,
)
from run_phase3_v2_local import ModelEMA  # noqa: E402

from eigenrhythm.taste_xfmr.model import (  # noqa: E402
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
    pool_track_section_vectors,
)
from eigenrhythm.taste_xfmr.stage1_contract import score_user_candidates_fp32  # noqa: E402
from eigenrhythm.taste_xfmr.multiplier_search import (  # noqa: E402
    _atomic_write_json,
    _is_no_decay_param,
)

INV_LN2 = 1.0 / math.log(2.0)


def _gather_audio_device(
    catalog: TrackAudioFeatures,
    idx: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> TrackAudioFeatures:
    """Fast GPU gather from fp16 catalog tables onto target device cast cleanly to `dtype`."""
    return TrackAudioFeatures(
        stream_compact=catalog.stream_compact[idx].to(dtype=dtype),
        trajectory=catalog.trajectory[idx].to(dtype=dtype),
        dynamics_16=catalog.dynamics_16[idx].to(dtype=dtype),
        stem_active=catalog.stem_active[idx].to(dtype=dtype),
        global_acoustic=(
            catalog.global_acoustic[idx].to(dtype=dtype) if catalog.global_acoustic is not None else None
        ),
        acoustic_mrl_emb=(
            catalog.acoustic_mrl_emb[idx].to(dtype=dtype) if catalog.acoustic_mrl_emb is not None else None
        ),
        cf_emb=(catalog.cf_emb[idx].to(dtype=dtype) if catalog.cf_emb is not None else None),
    )


class Causal22kDataset:
    """In-memory CSR dataset over `outputs/step1_causal22k/shards/` with artist-balanced sampling."""

    def __init__(
        self,
        shards_dir: Path,
        n_catalog: int,
        *,
        hist_len: int = 256,
        min_pos: int = 3,
        inv_sqrt_power: float = 0.5,
        weight_cap: float = 20.0,
        eval_n_neg: int = 255,
        max_val_users: int = 2048,
        seed: int = 2026,
        load_v2_signals: bool = False,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.n_catalog = int(n_catalog)
        self.hist_len = int(hist_len)
        self.min_pos = int(min_pos)
        self.inv_sqrt_power = float(inv_sqrt_power)
        self.weight_cap = float(weight_cap)
        self.eval_n_neg = int(eval_n_neg)
        self.seed = int(seed)
        self.load_v2_signals = bool(load_v2_signals)

        self.manifest = json.loads((self.shards_dir / "manifest.json").read_text(encoding="utf-8"))
        schema = str(self.manifest.get("schema_version", ""))
        audit = self.manifest.get("leakage_audit")
        if isinstance(audit, dict) and audit:
            if not bool(audit.get("zero_overlap_verified", False)):
                raise RuntimeError("causal22k manifest leakage_audit.zero_overlap_verified != True")
            if int(audit.get("final_test_user_overlap_train", -1)) != 0:
                raise RuntimeError("final_test user overlap in train != 0")
            if int(audit.get("final_test_unseen_artist_overlap_all_kept", -1)) != 0:
                raise RuntimeError("final_test unseen artist overlap != 0")
            if int(audit.get("blocked_track_overlap_all_kept", -1)) != 0:
                raise RuntimeError("blocked track overlap != 0")
        elif schema == "lb_causal22k_csr_v2":
            v1_ref = self.manifest.get("v1_leakage_audit_ref") or {}
            checks = self.manifest.get("checks") or {}
            if not bool(v1_ref.get("zero_overlap_verified", False)):
                raise RuntimeError("causal22k v2 manifest v1_leakage_audit_ref.zero_overlap_verified != True")
            if int(v1_ref.get("final_test_user_overlap_train", -1)) != 0:
                raise RuntimeError("causal22k v2 manifest final_test_user_overlap_train != 0")
            if int(v1_ref.get("final_test_user_overlap_val", -1)) != 0:
                raise RuntimeError("causal22k v2 manifest final_test_user_overlap_val != 0")
            if checks.get("final_test_touched", True) is not False:
                raise RuntimeError("causal22k v2 manifest checks.final_test_touched must be False")
            chk_splits = checks.get("unique_user_splits")
            if not isinstance(chk_splits, list) or not set(int(x) for x in chk_splits).issubset({0, 1}):
                raise RuntimeError(f"causal22k v2 manifest has invalid unique_user_splits={chk_splits!r}")
        else:
            raise RuntimeError("causal22k manifest leakage_audit.zero_overlap_verified != True")

        self.u_ptr = np.load(self.shards_dir / "user_ptr.npy", mmap_mode="r")
        self.u_split = np.load(self.shards_dir / "user_split.npy", mmap_mode="r")
        uniq_splits = set(np.unique(self.u_split).tolist())
        if not uniq_splits.issubset({0, 1}):
            raise RuntimeError(f"causal22k user_split contains forbidden split IDs: {sorted(uniq_splits)}")
        self.item_idx = np.load(self.shards_dir / "item_idx.npy", mmap_mode="r")
        self.completion = np.load(self.shards_dir / "completion.npy", mmap_mode="r")
        self.delta_prev = np.load(self.shards_dir / "delta_prev_sec.npy", mmap_mode="r")
        self.session_boundary = np.load(self.shards_dir / "session_boundary.npy", mmap_mode="r")
        self.artist_id = np.load(self.shards_dir / "artist_id.npy", mmap_mode="r")
        self.timestamp = np.load(self.shards_dir / "timestamp.npy", mmap_mode="r")
        plays_path = self.shards_dir / "plays_so_far_track.npy"
        if plays_path.is_file():
            self.plays_so_far_track: np.ndarray | None = np.load(plays_path, mmap_mode="r")
            if self.plays_so_far_track.shape != self.item_idx.shape:
                raise ValueError(
                    f"plays_so_far_track.npy shape {self.plays_so_far_track.shape} != {self.item_idx.shape}"
                )
        else:
            self.plays_so_far_track = None

        if self.load_v2_signals:
            if schema != "lb_causal22k_csr_v2":
                raise RuntimeError(
                    f"load_v2_signals=True requires schema_version='lb_causal22k_csr_v2', got {schema!r}"
                )
            n_ev = int(self.item_idx.shape[0])
            req_v2 = {
                "same_session_30m": "same_session_30m",
                "log_dt_prev": "log_dt_prev",
                "rel_age_days": "rel_age_days",
                "prev_is_skip_proxy": "prev_is_skip_proxy",
                "causal_completion_v2": "causal_completion_v2",
                "completion_v2": "completion_v2",
                "is_skip_proxy": "is_skip_proxy",
            }
            for attr, fname in req_v2.items():
                p = self.shards_dir / f"{fname}.npy"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing required shards_4096_v2 array: {p}")
                arr = np.load(p, mmap_mode="r")
                if arr.shape != (n_ev,):
                    raise ValueError(f"shards_4096_v2 array {fname}.npy shape {arr.shape} != ({n_ev},)")
                setattr(self, attr, arr)
        else:
            self.same_session_30m = None
            self.log_dt_prev = None
            self.rel_age_days = None
            self.prev_is_skip_proxy = None
            self.causal_completion_v2 = None
            self.completion_v2 = None
            self.is_skip_proxy = None

        if int(self.item_idx.min()) < 0 or int(self.item_idx.max()) >= self.n_catalog:
            raise ValueError("item_idx out of catalog bounds")

        self.train_users = np.flatnonzero(self.u_split == 0).astype(np.int64)
        self.val_users_all = np.flatnonzero(self.u_split == 1).astype(np.int64)

        # Compute train artist frequencies across eligible causal positions (>= min_pos)
        max_aid = int(self.artist_id.max()) + 1
        self.art_counts = np.zeros(max(max_aid, 1), dtype=np.int64)
        train_tracks_mask = np.zeros(self.n_catalog, dtype=bool)
        for u in self.train_users.tolist():
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            train_tracks_mask[self.item_idx[s:e]] = True
            if e - s > self.min_pos:
                a_sub = self.artist_id[s + self.min_pos : e]
                a_pos = a_sub[a_sub >= 0]
                if len(a_pos) > 0:
                    np.add.at(self.art_counts, a_pos, 1)

        # Per-artist inverse-sqrt weight lookup (clipped so extreme singletons stay well-behaved)
        self.art_weights = np.zeros(len(self.art_counts), dtype=np.float32)
        nz = self.art_counts > 0
        raw_w = np.power(self.art_counts[nz].astype(np.float64), -self.inv_sqrt_power)
        med_w = float(np.median(raw_w)) if len(raw_w) > 0 else 1.0
        self.art_weights[nz] = np.clip(raw_w / max(med_w, 1e-12), 1.0 / self.weight_cap, self.weight_cap).astype(np.float32)

        # Per-user sampling probability proportional to mean inverse-sqrt artist weight of distinct artists
        u_w = np.zeros(len(self.train_users), dtype=np.float64)
        for i, u in enumerate(self.train_users.tolist()):
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            if e - s <= self.min_pos:
                u_w[i] = 1e-6
                continue
            a_sub = self.artist_id[s + self.min_pos : e]
            a_uniq = np.unique(a_sub[a_sub >= 0])
            if len(a_uniq) == 0:
                u_w[i] = 1.0
            else:
                u_w[i] = float(self.art_weights[a_uniq].mean()) * math.sqrt(float(min(len(a_uniq), 32)))
        self.train_user_probs = u_w / np.maximum(u_w.sum(), 1e-12)
        self.train_catalog_pool = np.flatnonzero(train_tracks_mask).astype(np.int64)
        # O(1) epoch-shuffled slicing buffers (avoids O(N_users) rng.choice per step & guarantees 100% epoch coverage)
        self._epoch_order_weighted: np.ndarray | None = None
        self._epoch_cursor_weighted: int = 0
        self._epoch_order_uniform: np.ndarray | None = None
        self._epoch_cursor_uniform: int = 0

        # Build deterministic UNSEEN-ARTIST micro_val pack (matching bench_p6 / ug1k 1:1!):
        # scrub ALL tracks by the target artist from the user's history so repeat-item
        # copying gets AUC ~ 0.50 on Gaussian noise!
        rng = np.random.default_rng(self.seed + 101)
        val_clean_entries: list[tuple[int, int, int, np.ndarray]] = []  # (u, pos_item, pos_art, keep_indices)
        if max_val_users != 0:
            for u in self.val_users_all.tolist():
                s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1]) - 1
                pos_it = int(self.item_idx[e])
                pos_ar = int(self.artist_id[e])
                h_slice_i = self.item_idx[s:e]
                h_slice_a = self.artist_id[s:e]
                keep = (h_slice_a != pos_ar) & (h_slice_i != pos_it)
                keep_pos = np.flatnonzero(keep) + s
                if len(keep_pos) >= 3:
                    if len(keep_pos) > self.hist_len:
                        keep_pos = keep_pos[-self.hist_len :]
                    val_clean_entries.append((u, pos_it, pos_ar, keep_pos))

            if max_val_users > 0 and len(val_clean_entries) > max_val_users:
                picks_idx = np.sort(rng.choice(len(val_clean_entries), size=max_val_users, replace=False))
                val_clean_entries = [val_clean_entries[i] for i in picks_idx.tolist()]

        self.val_users = np.array([x[0] for x in val_clean_entries], dtype=np.int64)
        self.val_keep_pos: list[np.ndarray] = [x[3] for x in val_clean_entries]
        val_last_items = np.array([x[1] for x in val_clean_entries], dtype=np.int64)
        val_last_arts = np.array([x[2] for x in val_clean_entries], dtype=np.int64)
        tr_art_set = set(np.flatnonzero(self.art_counts > 0).tolist())
        val_art_set = set(val_last_arts.tolist())
        if tr_art_set & val_art_set:
            raise RuntimeError(f"train/val unseen artist overlap={len(tr_art_set & val_art_set)}")
        c_eval = 1 + self.eval_n_neg
        if len(val_clean_entries) > 0:
            self.val_neg_pool = np.array(
                sorted({int(self.item_idx[self.u_ptr[u + 1] - 1]) for u in self.val_users_all.tolist()}),
                dtype=np.int64,
            )
            # Also precompute item->artist lookup for val neg pool so negatives exclude same-artist
            val_item_to_art = {
                int(self.item_idx[self.u_ptr[u + 1] - 1]): int(self.artist_id[self.u_ptr[u + 1] - 1])
                for u in self.val_users_all.tolist()
            }
            self.val_cands = np.empty((len(self.val_users), c_eval), dtype=np.int64)
            pool_n = len(self.val_neg_pool)
            for i, (_u, pos, pos_a, _kp) in enumerate(val_clean_entries):
                self.val_cands[i, 0] = pos
                negs: list[int] = []
                seen: set[int] = {pos}
                while len(negs) < self.eval_n_neg:
                    picks = self.val_neg_pool[rng.integers(0, pool_n, size=self.eval_n_neg * 2)]
                    for p in picks.tolist():
                        if p not in seen and val_item_to_art.get(p, -2) != pos_a:
                            seen.add(p)
                            negs.append(p)
                            if len(negs) == self.eval_n_neg:
                                break
                self.val_cands[i, 1:] = negs
        else:
            self.val_neg_pool = np.empty((0,), dtype=np.int64)
            self.val_cands = np.empty((0, c_eval), dtype=np.int64)
        _ = val_last_items

        # Track stats for logging
        self.summary = {
            "n_train_users": int(len(self.train_users)),
            "n_val_users_all": int(len(self.val_users_all)),
            "n_val_users_eval": int(len(self.val_users)),
            "n_train_unique_tracks": int(len(self.train_catalog_pool)),
            "n_train_unique_artists": int((self.art_counts > 0).sum()),
            "n_val_neg_pool": int(len(self.val_neg_pool)),
            "inv_sqrt_power": self.inv_sqrt_power,
            "weight_cap": self.weight_cap,
            "hist_len": self.hist_len,
        }

    def _next_epoch_users(self, rng: np.random.Generator, batch_size: int, *, balanced_users: bool) -> np.ndarray:
        """O(1) per-step epoch-shuffled user batch slicing with 100% epoch coverage."""
        n = int(len(self.train_users))
        B = int(batch_size)
        if B > n:
            if balanced_users:
                return rng.choice(self.train_users, size=B, replace=True, p=self.train_user_probs)
            return rng.choice(self.train_users, size=B, replace=True)
        if balanced_users:
            if self._epoch_order_weighted is None or self._epoch_cursor_weighted + B > n:
                # Weighted reservoir / exponential race order: O(N) once per epoch, O(1) per step
                keys = rng.exponential(1.0, size=n) / np.maximum(self.train_user_probs, 1e-12)
                self._epoch_order_weighted = self.train_users[np.argsort(keys)]
                self._epoch_cursor_weighted = 0
            start = self._epoch_cursor_weighted
            self._epoch_cursor_weighted = start + B
            return self._epoch_order_weighted[start : start + B]
        if self._epoch_order_uniform is None or self._epoch_cursor_uniform + B > n:
            self._epoch_order_uniform = rng.permutation(self.train_users)
            self._epoch_cursor_uniform = 0
        start = self._epoch_cursor_uniform
        self._epoch_cursor_uniform = start + B
        return self._epoch_order_uniform[start : start + B]

    def sample_batch_np(
        self,
        rng: np.random.Generator,
        batch_size: int,
        *,
        k_causal: int = 32,
        balanced_users: bool = True,
        balanced_positions: bool = True,
        n_extra_negs: int = 64,
    ) -> dict[str, np.ndarray]:
        """Sample a causal `hist_len=256` batch with up to `K` cross-artist non-repeat targets/user."""
        B = int(batch_size)
        T = self.hist_len
        K = int(k_causal)

        users = self._next_epoch_users(rng, B, balanced_users=balanced_users)

        h_idx = np.zeros((B, T), dtype=np.int64)
        h_comp = np.zeros((B, T), dtype=np.float32)
        h_play = np.ones((B, T), dtype=np.float32)
        h_rec = np.zeros((B, T), dtype=np.float32)
        h_dp = np.zeros((B, T), dtype=np.float32)
        h_sb = np.zeros((B, T), dtype=np.float32)
        h_mask = np.zeros((B, T), dtype=bool)
        h_art = np.full((B, T), -1, dtype=np.int64)
        h_ts = np.zeros((B, T), dtype=np.int64)

        if self.load_v2_signals:
            h_same30 = np.zeros((B, T), dtype=np.float32)
            h_log_dt_prev = np.zeros((B, T), dtype=np.float32)
            h_rel_age_days = np.zeros((B, T), dtype=np.float32)
            h_prev_is_skip = np.zeros((B, T), dtype=np.float32)
            h_causal_comp_v2 = np.zeros((B, T), dtype=np.float32)
            h_comp_v2 = np.zeros((B, T), dtype=np.float32)
            h_is_skip = np.zeros((B, T), dtype=np.float32)
        else:
            h_same30 = None
            h_log_dt_prev = None
            h_rel_age_days = None
            h_prev_is_skip = None
            h_causal_comp_v2 = None
            h_comp_v2 = None
            h_is_skip = None

        # Causal targets: (B, K) positions t in [min_pos, L-1] predicted from hist_ctx[b, t-1]
        c_pos = np.zeros((B, K), dtype=np.int64)
        c_item = np.zeros((B, K), dtype=np.int64)
        c_art = np.full((B, K), -1, dtype=np.int64)
        c_valid = np.zeros((B, K), dtype=bool)

        # Eval-head anchor target per user (predicts seq[t_star] using hist_ctx[b, :t_star])
        e_prefix_len = np.zeros((B,), dtype=np.int64)
        e_item = np.zeros((B,), dtype=np.int64)
        e_art = np.full((B,), -1, dtype=np.int64)

        for i, u_np in enumerate(users):
            u = int(u_np)
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            seq_i = self.item_idx[s:e]
            seq_c = self.completion[s:e]
            seq_d = self.delta_prev[s:e]
            seq_sb = self.session_boundary[s:e]
            seq_a = self.artist_id[s:e]
            seq_ts = self.timestamp[s:e]

            # Fit at most T+1 events (so hist=seq[:L-1] <= T, targets in 1..L-1)
            max_ev = T + 1
            off = 0
            if len(seq_i) > max_ev:
                # 50% most recent window (recency parity), 50% random window across full history (unlocks all 20k+ artists!)
                if rng.random() < 0.50:
                    off = len(seq_i) - max_ev
                else:
                    off = int(rng.integers(0, len(seq_i) - max_ev + 1))
                seq_i = seq_i[off : off + max_ev]
                seq_c = seq_c[off : off + max_ev]
                seq_d = seq_d[off : off + max_ev]
                seq_sb = seq_sb[off : off + max_ev]
                seq_a = seq_a[off : off + max_ev]
                seq_ts = seq_ts[off : off + max_ev]

            L = len(seq_i)
            hist_l = L - 1  # <= T
            h_idx[i, :hist_l] = seq_i[:hist_l]
            h_comp[i, :hist_l] = np.asarray(seq_c[:hist_l], dtype=np.float32)
            h_dp[i, :hist_l] = np.asarray(seq_d[:hist_l], dtype=np.float32)
            h_sb[i, :hist_l] = np.asarray(seq_sb[:hist_l], dtype=np.float32)
            h_art[i, :hist_l] = seq_a[:hist_l]
            h_ts[i, :hist_l] = np.asarray(seq_ts[:hist_l], dtype=np.int64)
            if self.plays_so_far_track is not None:
                v_s_p = s + off
                h_play[i, :hist_l] = np.maximum(
                    1.0, np.asarray(self.plays_so_far_track[v_s_p : v_s_p + hist_l], dtype=np.float32)
                )
            # Recency relative to last history timestamp
            h_rec[i, :hist_l] = np.maximum(0.0, (seq_ts[hist_l - 1] - seq_ts[:hist_l]).astype(np.float32))
            h_mask[i, :hist_l] = True
            if self.load_v2_signals:
                v_s = s + off
                v_e = v_s + hist_l
                h_same30[i, :hist_l] = np.asarray(self.same_session_30m[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_log_dt_prev[i, :hist_l] = np.asarray(self.log_dt_prev[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_rel_age_days[i, :hist_l] = np.asarray(self.rel_age_days[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_prev_is_skip[i, :hist_l] = np.asarray(self.prev_is_skip_proxy[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_causal_comp_v2[i, :hist_l] = np.asarray(self.causal_completion_v2[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_comp_v2[i, :hist_l] = np.asarray(self.completion_v2[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                h_is_skip[i, :hist_l] = np.asarray(self.is_skip_proxy[v_s:v_e], dtype=np.float32)  # type: ignore[index]
                if hist_l > 0:
                    # Strictly forbid lookahead across window boundary at hist_l - 1.
                    h_is_skip[i, hist_l - 1 :] = 0.0  # type: ignore[index]
                    h_comp_v2[i, hist_l - 1] = h_causal_comp_v2[i, hist_l - 1]  # type: ignore[index]

            # Eligible causal target positions: STRICT UNSEEN-ARTIST discovery!
            # t in [min_pos, L-1] where artist[t] NOT in seq_a[0:t] AND item[t] NOT in seq_i[0:t].
            # Matches bench_p6 (cap=2 unseen artists) and ug1k (unseen artists) 1:1!
            cand_ts: list[int] = []
            cand_ws: list[float] = []
            seen_items: set[int] = {int(x) for x in seq_i[: self.min_pos].tolist()}
            seen_arts: set[int] = {int(x) for x in seq_a[: self.min_pos].tolist() if int(x) >= 0}
            for t in range(self.min_pos, L):
                it = int(seq_i[t])
                aid = int(seq_a[t])
                is_new_item = it not in seen_items
                is_new_art = (aid >= 0) and (aid not in seen_arts)
                if is_new_item and is_new_art:
                    cand_ts.append(t)
                    if balanced_positions and 0 <= aid < len(self.art_weights):
                        cand_ws.append(float(self.art_weights[aid]))
                    else:
                        cand_ws.append(1.0)
                seen_items.add(it)
                if aid >= 0:
                    seen_arts.add(aid)

            # Fallback only if user had zero unseen-artist plays: require strictly unseen item
            if not cand_ts:
                seen_f: set[int] = {int(x) for x in seq_i[: max(1, min(self.min_pos, L - 1))].tolist()}
                for t in range(max(1, min(self.min_pos, L - 1)), L):
                    it = int(seq_i[t])
                    if it not in seen_f:
                        seen_f.add(it)
                        cand_ts.append(t)
                        aid = int(seq_a[t])
                        cand_ws.append(float(self.art_weights[aid]) if (balanced_positions and 0 <= aid < len(self.art_weights)) else 1.0)

            if cand_ts:
                ts_arr = np.asarray(cand_ts, dtype=np.int64)
                ws_arr = np.asarray(cand_ws, dtype=np.float64)
                ws_p = ws_arr / np.maximum(ws_arr.sum(), 1e-12)
                if len(ts_arr) > K:
                    picked_t = rng.choice(ts_arr, size=K, replace=False, p=ws_p)
                else:
                    picked_t = ts_arr
                k_act = len(picked_t)
                # hist_ctx index predicting seq[t] is ALWAYS t-1!
                c_pos[i, :k_act] = picked_t - 1
                c_item[i, :k_act] = seq_i[picked_t]
                c_art[i, :k_act] = seq_a[picked_t]
                c_valid[i, :k_act] = True

                # Eval-head anchor: pick strictly unseen-artist target in upper half (or latest)
                hi_mask = ts_arr >= max(self.min_pos, L // 2)
                if hi_mask.any():
                    hi_t = ts_arr[hi_mask]
                    hi_w = ws_arr[hi_mask]
                    t_star = int(rng.choice(hi_t, p=hi_w / np.maximum(hi_w.sum(), 1e-12)))
                else:
                    t_star = int(ts_arr[-1])
            else:
                t_star = L - 1

            e_prefix_len[i] = max(1, min(t_star, hist_l))
            e_item[i] = int(seq_i[t_star])
            e_art[i] = int(seq_a[t_star])

        # Sample extra random negatives from clean train catalog
        extra_negs = rng.choice(self.train_catalog_pool, size=max(0, int(n_extra_negs)), replace=False)

        out = {
            "h_idx": h_idx,
            "h_comp": h_comp,
            "h_play": h_play,
            "h_rec": h_rec,
            "h_dp": h_dp,
            "h_sb": h_sb,
            "h_mask": h_mask,
            "h_art": h_art,
            "c_pos": c_pos,
            "c_item": c_item,
            "c_art": c_art,
            "c_valid": c_valid,
            "e_prefix_len": e_prefix_len,
            "e_item": e_item,
            "e_art": e_art,
            "extra_negs": extra_negs,
            "h_ts": h_ts,
        }
        if self.load_v2_signals:
            out["h_same30"] = h_same30  # type: ignore[assignment]
            out["h_log_dt_prev"] = h_log_dt_prev  # type: ignore[assignment]
            out["h_rel_age_days"] = h_rel_age_days  # type: ignore[assignment]
            out["h_prev_is_skip_proxy"] = h_prev_is_skip  # type: ignore[assignment]
            out["h_causal_comp_v2"] = h_causal_comp_v2  # type: ignore[assignment]
            out["h_comp_v2"] = h_comp_v2  # type: ignore[assignment]
            out["h_is_skip_proxy"] = h_is_skip  # type: ignore[assignment]
        return out


def _to_causal_engagement(batch: dict[str, np.ndarray], device: torch.device) -> ImplicitEngagement:
    """Build strictly 0-lookahead `ImplicitEngagement` for `encode_history_causal` (always zeroes `recency_sec`)."""
    if "h_causal_comp_v2" in batch:
        c_comp = torch.from_numpy(batch["h_causal_comp_v2"]).to(device=device)
        return ImplicitEngagement(
            completion_ratio=c_comp,
            play_count=torch.from_numpy(batch["h_play"]).to(device=device),
            recency_sec=torch.zeros_like(c_comp),
            delta_prev_sec=torch.from_numpy(batch["h_dp"]).to(device=device),
            session_boundary=torch.from_numpy(batch["h_sb"]).to(device=device),
            rel_age_days=(
                torch.from_numpy(batch["h_rel_age_days"]).to(device=device)
                if "h_rel_age_days" in batch
                else None
            ),
            prev_is_skip_proxy=(
                torch.from_numpy(batch["h_prev_is_skip_proxy"]).to(device=device)
                if "h_prev_is_skip_proxy" in batch
                else None
            ),
            is_skip_proxy=None,
            causal_completion_v2=c_comp,
            completion_is_proxy=True,
        )
    base = _to_engagement(batch, device)
    return ImplicitEngagement(
        completion_ratio=base.completion_ratio,
        play_count=base.play_count,
        recency_sec=torch.zeros_like(base.recency_sec),
        delta_prev_sec=base.delta_prev_sec,
        session_boundary=base.session_boundary,
        completion_is_proxy=True,
    )


def compute_dual_causal_loss(
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    batch: dict[str, np.ndarray],
    track_artist_t: torch.Tensor,
    device: torch.device,
    *,
    w_causal: float = 1.0,
    w_eval: float = 1.0,
    w_query_diversity: float = 0.05,
    cf_dropout_prob: float = 0.25,
    use_bf16: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-pass causal all-position InfoNCE + exact eval-head `pos_cross_blocks` InfoNCE."""
    h_idx = torch.from_numpy(batch["h_idx"]).to(device=device)
    h_mask = torch.from_numpy(batch["h_mask"]).to(device=device)
    h_eng = _to_causal_engagement(batch, device)
    c_pos = torch.from_numpy(batch["c_pos"]).to(device=device)
    c_item = torch.from_numpy(batch["c_item"]).to(device=device)
    c_art = torch.from_numpy(batch["c_art"]).to(device=device)
    c_valid = torch.from_numpy(batch["c_valid"]).to(device=device)
    e_prefix = torch.from_numpy(batch["e_prefix_len"]).to(device=device)
    e_item = torch.from_numpy(batch["e_item"]).to(device=device)
    e_art = torch.from_numpy(batch["e_art"]).to(device=device)
    extra_negs = torch.from_numpy(batch["extra_negs"]).to(device=device)

    B, T = h_idx.shape
    if cf_dropout_prob > 0.0:
        cf_keep = torch.rand((B,), device=device) >= float(cf_dropout_prob)
    else:
        cf_keep = torch.ones((B,), device=device, dtype=torch.bool)

    hist_audio = _gather_audio_device(catalog, h_idx, dtype=torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32)

    # Deduplicate all candidate target tracks needed across causal + eval + extra negatives
    # so `encode_candidates` runs cleanly once per unique track!
    flat_c_valid = c_valid.reshape(-1)
    flat_c_item = c_item.reshape(-1)[flat_c_valid]
    flat_c_art = c_art.reshape(-1)[flat_c_valid]
    flat_b_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(c_pos).reshape(-1)[flat_c_valid]
    flat_t_pos = c_pos.reshape(-1)[flat_c_valid]

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        # 1. Single causal transformer pass over (B, T=256)
        enc = model.encode_history_causal(hist_audio, h_eng, h_mask, cf_keep_mask=cf_keep)
        hist_ctx = enc["hist_ctx"]  # (B, T, D)

        # Learned temperature (clamped safely to match MaxSimScoringHead [1.0, 50.0])
        logit_scale = model.maxsim_head.log_logit_scale.exp().clamp(1.0, 50.0).float()

        loss_causal = hist_ctx.new_zeros((), dtype=torch.float32)
        n_causal_pos = int(flat_c_item.numel())
        if w_causal > 0.0 and n_causal_pos > 0:
            # Causal queries from strictly past hidden states hist_ctx[b, t-1]
            h_prev = hist_ctx[flat_b_idx, flat_t_pos]  # (M, D)
            q_causal = F.normalize(
                model.maxsim_head.query_proj(model.pos_out_norm(h_prev)).float(),
                dim=-1,
                eps=1e-6,
            )  # (M, d_sec)

            # Encode causal target tracks cleanly with matching per-user CF mask
            # Note: compute CF-enabled & CF-dropped views for unique items only (fast!)
            all_u_items, inv_c = torch.unique(flat_c_item, sorted=False, return_inverse=True)
            cand_audio_on = _gather_audio_device(catalog, all_u_items, dtype=torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32)
            m_u = all_u_items.shape[0]
            has_cf_off = bool((~cf_keep).any().item())
            has_cf_on = bool(cf_keep.any().item())

            if has_cf_on:
                sec_on = model.encode_candidates(
                    cand_audio_on, cf_keep_mask=torch.ones((m_u,), device=device, dtype=torch.bool)
                )
                vec_on = pool_track_section_vectors(sec_on, section_valid_mask=None).float()
            else:
                vec_on = None
            if has_cf_off:
                sec_off = model.encode_candidates(
                    cand_audio_on, cf_keep_mask=torch.zeros((m_u,), device=device, dtype=torch.bool)
                )
                vec_off = pool_track_section_vectors(sec_off, section_valid_mask=None).float()
            else:
                vec_off = None

            # Use pure-audio pool for 0%-CF queries, CF-enabled pool for s1_cf queries
            u_arts = track_artist_t[all_u_items]  # (M_u,)
            is_on_q = cf_keep[flat_b_idx]
            target_idx = inv_c  # (M,)
            same_art = (flat_c_art.unsqueeze(1) >= 0) & (flat_c_art.unsqueeze(1) == u_arts.unsqueeze(0))
            same_trk = flat_c_item.unsqueeze(1) == all_u_items.unsqueeze(0)
            fn_mask = (same_art | same_trk)
            fn_mask.scatter_(1, target_idx.unsqueeze(1), False)

            loss_sum = q_causal.new_zeros(())
            cnt_sum = 0
            if vec_on is not None and is_on_q.any():
                logits_on = (q_causal[is_on_q] @ vec_on.T) * logit_scale
                logits_on = logits_on.masked_fill(fn_mask[is_on_q], -1e4)
                loss_sum = loss_sum + F.cross_entropy(logits_on, target_idx[is_on_q], reduction="sum")
                cnt_sum += int(is_on_q.sum().item())
            if vec_off is not None and (~is_on_q).any():
                logits_off = (q_causal[~is_on_q] @ vec_off.T) * logit_scale
                logits_off = logits_off.masked_fill(fn_mask[~is_on_q], -1e4)
                loss_sum = loss_sum + F.cross_entropy(logits_off, target_idx[~is_on_q], reduction="sum")
                cnt_sum += int((~is_on_q).sum().item())
            if cnt_sum > 0:
                loss_causal = loss_sum / float(cnt_sum)

        # 2. Exact eval-head `pos_cross_blocks` + `maxsim_head` InfoNCE (reusing causal hist_ctx!)
        loss_eval = hist_ctx.new_zeros((), dtype=torch.float32)
        loss_qdiv = hist_ctx.new_zeros((), dtype=torch.float32)
        if w_eval > 0.0:
            t_idx_grid = torch.arange(T, device=device).unsqueeze(0)
            h_art_t = torch.from_numpy(batch["h_art"]).to(device=device)
            kv_mask = h_mask & (t_idx_grid < e_prefix.unsqueeze(1)) & (h_art_t != e_art.unsqueeze(1))
            # Guard against all-False row in rare fallback users
            empty_kv = ~kv_mask.any(dim=1)
            if empty_kv.any():
                kv_mask[empty_kv, 0] = True
            comp = h_eng.completion_ratio.clamp(0.0, 1.0)
            plays = torch.log1p(h_eng.play_count.clamp(min=0.0))
            eng_sig = (comp - float(model.cfg.skip_threshold)) + 0.15 * plays
            pos_bias = (model.pos_eng_bias_scale * eng_sig)[:, None, None, :]

            q_pos = model.pos_queries.to(dtype=hist_ctx.dtype).unsqueeze(0).expand(
                B, model.cfg.n_pos_queries, model.cfg.d_model
            )
            for blk in model.pos_cross_blocks:
                q_pos = blk(q_pos, hist_ctx, kv_valid_mask=kv_mask, kv_bias=pos_bias)
            q_pos = model.pos_out_norm(q_pos)
            pos_sec_q, pos_w = model.maxsim_head.project_queries(q_pos)  # (B, M_pos, d_sec)

            # Query diversity regularizer (prevents multi-query collapse on eclectic Q4 users!)
            qf = pos_sec_q.float()
            gram = qf @ qf.transpose(-1, -2)
            m_pos = gram.shape[-1]
            if m_pos > 1:
                eye = torch.eye(m_pos, device=device, dtype=torch.bool).unsqueeze(0)
                loss_qdiv = gram.masked_fill(eye, 0.0).pow(2).sum(dim=(-2, -1)).mean() / float(m_pos * (m_pos - 1))

            # Shared candidate pool: B positives + extra random clean negatives
            eval_pool_ids = torch.cat([e_item, extra_negs], dim=0)
            eval_pool_arts = track_artist_t[eval_pool_ids]
            eval_cand_audio = _gather_audio_device(catalog, eval_pool_ids, dtype=torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32)
            n_pool = eval_pool_ids.shape[0]
            pos_targets = torch.arange(B, device=device, dtype=torch.long)

            same_art_e = (e_art.unsqueeze(1) >= 0) & (e_art.unsqueeze(1) == eval_pool_arts.unsqueeze(0))
            same_trk_e = e_item.unsqueeze(1) == eval_pool_ids.unsqueeze(0)
            fn_e = same_art_e | same_trk_e
            fn_e.scatter_(1, pos_targets.unsqueeze(1), False)

            # Killer #11: use the exact same shared fp32 Stage-1 scorer (`score_user_candidates_fp32`)
            # as `eval_bridge.py` (including aspect_head + SkipVeto + crucible + temperature) so
            # train and eval have 0.00 scoring drift!
            has_aspects = getattr(model, "aspect_head", None) is not None
            user_state_eval = model.encode_user_state(hist_audio, h_eng, kv_mask, cf_keep_mask=cf_keep)

            loss_e_sum = qf.new_zeros(())
            cnt_e = 0
            if cf_keep.any():
                us_on = {
                    k: (v[cf_keep] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == B else v)
                    for k, v in user_state_eval.items()
                }
                if has_aspects:
                    c_sec_on, c_asp_on = model.encode_candidates(
                        eval_cand_audio,
                        cf_keep_mask=torch.ones((n_pool,), device=device, dtype=torch.bool),
                        return_aspects=True,
                    )
                else:
                    c_sec_on = model.encode_candidates(
                        eval_cand_audio,
                        cf_keep_mask=torch.ones((n_pool,), device=device, dtype=torch.bool),
                    )
                    c_asp_on = None
                scored_on = score_user_candidates_fp32(
                    model,
                    us_on,
                    c_sec_on,
                    cand_aspects=c_asp_on,
                    apply_temperature=True,
                )
                logits_e_on = scored_on["logits"].float()
                logits_e_on = logits_e_on.masked_fill(fn_e[cf_keep], -1e4)
                loss_e_sum = loss_e_sum + F.cross_entropy(logits_e_on, pos_targets[cf_keep], reduction="sum")
                cnt_e += int(cf_keep.sum().item())
            if (~cf_keep).any():
                us_off = {
                    k: (v[~cf_keep] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == B else v)
                    for k, v in user_state_eval.items()
                }
                if has_aspects:
                    c_sec_off, c_asp_off = model.encode_candidates(
                        eval_cand_audio,
                        cf_keep_mask=torch.zeros((n_pool,), device=device, dtype=torch.bool),
                        return_aspects=True,
                    )
                else:
                    c_sec_off = model.encode_candidates(
                        eval_cand_audio,
                        cf_keep_mask=torch.zeros((n_pool,), device=device, dtype=torch.bool),
                    )
                    c_asp_off = None
                scored_off = score_user_candidates_fp32(
                    model,
                    us_off,
                    c_sec_off,
                    cand_aspects=c_asp_off,
                    apply_temperature=True,
                )
                logits_e_off = scored_off["logits"].float()
                logits_e_off = logits_e_off.masked_fill(fn_e[~cf_keep], -1e4)
                loss_e_sum = loss_e_sum + F.cross_entropy(logits_e_off, pos_targets[~cf_keep], reduction="sum")
                cnt_e += int((~cf_keep).sum().item())
            if cnt_e > 0:
                loss_eval = loss_e_sum / float(cnt_e)

    total = float(w_causal) * loss_causal + float(w_eval) * loss_eval + float(w_query_diversity) * loss_qdiv
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_causal": float(loss_causal.detach().item()),
        "loss_eval": float(loss_eval.detach().item()),
        "loss_qdiv": float(loss_qdiv.detach().item()),
        "n_causal_pos": float(n_causal_pos),
        "n_unique_causal_items": float(all_u_items.numel()) if (w_causal > 0.0 and n_causal_pos > 0) else 0.0,
        "logit_scale": float(logit_scale.detach().item()),
    }


@torch.no_grad()
def evaluate_micro_val(
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    ds: Causal22kDataset,
    device: torch.device,
    *,
    batch_size: int = 64,
    zero_cf: bool = False,
    noise_mutant: bool = False,
    seed: int = 1337,
) -> dict[str, float]:
    """Exact eval-path scoring on artist-disjoint `micro_val` (1 pos + 255 fixed negs, `hist_len=256`)."""
    was_training = model.training
    model.eval()
    try:
        n_u = len(ds.val_users)
        T = ds.hist_len
        c_eval = ds.val_cands.shape[1]
        scores_all = np.empty((n_u, c_eval), dtype=np.float32)

        cat_eval = catalog
        if noise_mutant:
            rng_m = np.random.default_rng(seed)
            g = torch.Generator(device=device).manual_seed(seed)

            def _rnd(t: torch.Tensor | None, unit: bool) -> torch.Tensor | None:
                if t is None:
                    return None
                x = torch.randn(t.shape, generator=g, device=device, dtype=torch.float32)
                if unit:
                    x = F.normalize(x, dim=-1)
                return x.to(dtype=t.dtype)

            cat_eval = TrackAudioFeatures(
                stream_compact=_rnd(catalog.stream_compact, True),  # type: ignore[arg-type]
                trajectory=_rnd(catalog.trajectory, False),  # type: ignore[arg-type]
                dynamics_16=_rnd(catalog.dynamics_16, False),  # type: ignore[arg-type]
                stem_active=torch.from_numpy(
                    rng_m.uniform(0.0, 1.0, catalog.stem_active.shape).astype(np.float16)
                ).to(device=device),
                global_acoustic=_rnd(catalog.global_acoustic, True),
                acoustic_mrl_emb=_rnd(catalog.acoustic_mrl_emb, True),
                cf_emb=_rnd(catalog.cf_emb, True),
            )

        for start in range(0, n_u, batch_size):
            end = min(n_u, start + batch_size)
            bu = ds.val_users[start:end]
            B = len(bu)
            h_idx = np.zeros((B, T), dtype=np.int64)
            h_comp = np.zeros((B, T), dtype=np.float32)
            h_play = np.ones((B, T), dtype=np.float32)
            h_rec = np.zeros((B, T), dtype=np.float32)
            h_dp = np.zeros((B, T), dtype=np.float32)
            h_sb = np.zeros((B, T), dtype=np.float32)
            h_mask = np.zeros((B, T), dtype=bool)
            for i, gi in enumerate(range(start, end)):
                kp = ds.val_keep_pos[gi]
                hl = len(kp)
                h_idx[i, :hl] = ds.item_idx[kp]
                h_comp[i, :hl] = np.asarray(ds.completion[kp], dtype=np.float32)
                if ds.plays_so_far_track is not None:
                    h_play[i, :hl] = np.maximum(1.0, np.asarray(ds.plays_so_far_track[kp], dtype=np.float32))
                h_dp[i, :hl] = np.asarray(ds.delta_prev[kp], dtype=np.float32)
                h_sb[i, :hl] = np.asarray(ds.session_boundary[kp], dtype=np.float32)
                h_rec[i, :hl] = np.maximum(0.0, (ds.timestamp[kp[-1]] - ds.timestamp[kp]).astype(np.float32))
                h_mask[i, :hl] = True

            h_idx_t = torch.from_numpy(h_idx).to(device=device)
            h_mask_t = torch.from_numpy(h_mask).to(device=device)
            c_idx_t = torch.from_numpy(ds.val_cands[start:end]).to(device=device)
            h_eng = ImplicitEngagement(
                completion_ratio=torch.from_numpy(h_comp).to(device=device),
                play_count=torch.from_numpy(h_play).to(device=device),
                # er6_a180: match training (_to_causal_engagement zeroes recency_sec)
                recency_sec=torch.zeros_like(torch.from_numpy(h_rec)).to(device=device),
                delta_prev_sec=torch.from_numpy(h_dp).to(device=device),
                session_boundary=torch.from_numpy(h_sb).to(device=device),
                completion_is_proxy=True,
            )
            ha = _gather_audio_device(cat_eval, h_idx_t, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            ca = _gather_audio_device(cat_eval, c_idx_t, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            if zero_cf and ha.cf_emb is not None and ca.cf_emb is not None:
                ha = TrackAudioFeatures(
                    stream_compact=ha.stream_compact,
                    trajectory=ha.trajectory,
                    dynamics_16=ha.dynamics_16,
                    stem_active=ha.stem_active,
                    global_acoustic=ha.global_acoustic,
                    acoustic_mrl_emb=ha.acoustic_mrl_emb,
                    cf_emb=torch.zeros_like(ha.cf_emb),
                )
                ca = TrackAudioFeatures(
                    stream_compact=ca.stream_compact,
                    trajectory=ca.trajectory,
                    dynamics_16=ca.dynamics_16,
                    stem_active=ca.stem_active,
                    global_acoustic=ca.global_acoustic,
                    acoustic_mrl_emb=ca.acoustic_mrl_emb,
                    cf_emb=torch.zeros_like(ca.cf_emb),
                )
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ha, h_eng, h_mask_t, cand_audio=ca)
            scores_all[start:end] = out["logits"].float().cpu().numpy()

        if not np.isfinite(scores_all).all():
            raise RuntimeError("Non-finite micro_val scores")

        # Metrics: slot 0 is positive
        pos_s = scores_all[:, 0:1]
        neg_s = scores_all[:, 1:]
        # Tie-safe rank of positive (1-indexed)
        gt = (neg_s > pos_s).sum(axis=1)
        eq = (neg_s == pos_s).sum(axis=1)
        ranks = gt + 0.5 * eq + 1.0
        ndcg10 = float(np.where(ranks <= 10.0, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
        r10 = float((ranks <= 10.0).mean())
        r1 = float((ranks <= 1.0).mean())
        mrr = float((1.0 / ranks).mean())
        auc = float(((pos_s > neg_s).astype(np.float32) + 0.5 * (pos_s == neg_s).astype(np.float32)).mean())
        # Cross-entropy bpp over 256 candidates
        mx = scores_all.max(axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(scores_all - mx).sum(axis=1))
        bpp = float((lse - scores_all[:, 0]).mean() * INV_LN2)
        return {
            "ndcg_at_10": round(ndcg10, 5),
            "r_at_10": round(r10, 5),
            "r_at_1": round(r1, 5),
            "mrr": round(mrr, 5),
            "roc_auc": round(auc, 5),
            "bits_per_play": round(bpp, 4),
        }
    finally:
        model.train(was_training)


def _check_causal_prefix_leakage(
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    ds: Causal22kDataset,
    device: torch.device,
) -> float:
    """Mutant check: corrupting future tokens & timestamps `t >= 32` must change `hist_ctx[:, :32]` by `0.0`."""
    was_training = model.training
    model.eval()
    try:
        rng = np.random.default_rng(77)
        b = ds.sample_batch_np(rng, 4, k_causal=8, balanced_users=False, balanced_positions=False, n_extra_negs=0)
        h_idx = torch.from_numpy(b["h_idx"]).to(device=device)
        h_mask = torch.from_numpy(b["h_mask"]).to(device=device)
        h_eng1 = _to_causal_engagement(b, device)
        ha1 = _gather_audio_device(catalog, h_idx)

        b_mut = dict(b)
        h_ts_mut = b["h_ts"].copy()
        h_ts_mut[:, 32:] = h_ts_mut[:, 32:] + 86400 * 30
        h_rec_mut = b["h_rec"].copy()
        for row_i in range(h_rec_mut.shape[0]):
            valid_idx = np.flatnonzero(b["h_mask"][row_i])
            if valid_idx.size > 0:
                last_v = int(valid_idx[-1])
                h_rec_mut[row_i, valid_idx] = np.maximum(
                    0.0, (h_ts_mut[row_i, last_v] - h_ts_mut[row_i, valid_idx]).astype(np.float32)
                )
        b_mut["h_ts"] = h_ts_mut
        b_mut["h_rec"] = h_rec_mut
        h_eng2 = _to_causal_engagement(b_mut, device)

        h_idx_mut = h_idx.clone()
        h_idx_mut[:, 32:] = (h_idx_mut[:, 32:] + 12345) % ds.n_catalog
        ha2 = _gather_audio_device(catalog, h_idx_mut)
        with torch.no_grad():
            ctx1 = model.encode_history_causal(ha1, h_eng1, h_mask)["hist_ctx"][:, :32]
            ctx2 = model.encode_history_causal(ha2, h_eng2, h_mask)["hist_ctx"][:, :32]
        diff = float((ctx1 - ctx2).abs().max().item())
        if diff > 1e-5:
            raise RuntimeError(f"CAUSAL LEAKAGE DETECTED! max_diff={diff}")
        return diff
    finally:
        model.train(was_training)


def _build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_no_decay_param(name, p):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )


def _save_ckpt(
    path: Path,
    model: UserTasteTransformer,
    mcfg: TasteXfmrConfig,
    state_dict: dict[str, torch.Tensor],
    *,
    selected_source: str,
    selected_step: int,
    total_steps: int,
    val_metrics: dict[str, float],
    run_meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_cfg": mcfg.to_dict(),
            "config": mcfg.to_dict(),
            "model_state": state_dict,
            "selected_source": selected_source,
            "selected_step": int(selected_step),
            "total_steps": int(total_steps),
            "val_metrics": val_metrics,
            "run_meta": run_meta,
        },
        tmp,
    )
    tmp.replace(path)


def build_causal22k_model_config(
    *,
    preset: str,
    wave0_aspect6: bool,
    cf_dim: int,
    cf_dropout_prob: float,
    global_acoustic_dim: int,
    acoustic_mrl_dim: int,
    dropout: float,
    use_parattt_hybrid: bool,
    use_final_block_branch: bool,
    use_crucible_head: bool = False,
) -> TasteXfmrConfig:
    """Build TasteXfmrConfig for causal22k training (both Wave-0 aspect6 and v22 paths)."""
    common = dict(
        include_cf=True,
        cf_dim=int(cf_dim),
        cf_dropout_prob=float(cf_dropout_prob),
        global_acoustic_dim=int(global_acoustic_dim),
        acoustic_mrl_dim=int(acoustic_mrl_dim),
        dropout=float(dropout),
        use_parattt_hybrid=bool(use_parattt_hybrid),
        use_final_block_branch=bool(use_final_block_branch),
        use_crucible_head=bool(use_crucible_head),
    )
    if bool(wave0_aspect6):
        if int(global_acoustic_dim) == 2496:
            common["clap2_l_dim"] = 0
        return TasteXfmrConfig.wave0_aspect6(preset, **common)
    return TasteXfmrConfig.with_v22_heads(preset, **common)


def fit_and_sync_catalog_mean(
    model: UserTasteTransformer,
    ema: ModelEMA,
    fit_cat_audio: TrackAudioFeatures,
    *,
    best_state: dict[str, torch.Tensor] | None = None,
    batch_size: int = 512,
) -> torch.Tensor | None:
    """Fit catalog_mean on EMA-applied model and sync it into ema.shadow and best_state."""
    if not getattr(model.cfg, "use_catalog_mean_center", False) or model.catalog_mean is None:
        return None
    fitted = model.fit_catalog_mean(fit_cat_audio, batch_size=int(batch_size))
    if "catalog_mean" in ema.shadow:
        ema.shadow["catalog_mean"].copy_(model.catalog_mean.detach().to(dtype=ema.shadow["catalog_mean"].dtype, device=ema.shadow["catalog_mean"].device))
    if best_state is not None and "catalog_mean" in best_state:
        best_state["catalog_mean"] = model.catalog_mean.detach().to(dtype=best_state["catalog_mean"].dtype).cpu().clone()
    return fitted


def main() -> int:
    ap = argparse.ArgumentParser(description="Train TasteXfmr causal22k (hist_len=256) on local 8060S.")
    ap.add_argument("--shards-dir", default="outputs/step1_causal22k/shards")
    ap.add_argument("--emb-dir", default="data/wave4_v231_polish_embeddings")
    ap.add_argument("--out-dir", default="outputs/step1_causal22k/train")
    ap.add_argument("--preset", default="base", choices=("tiny", "small", "base", "medium"))
    ap.add_argument("--hist-len", type=int, default=256)
    ap.add_argument("--k-causal", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-extra-negs", type=int, default=64)
    ap.add_argument("--wall-clock-s", type=float, default=900.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every-s", type=float, default=90.0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--cf-dropout", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--w-causal", type=float, default=1.0)
    ap.add_argument("--w-eval", type=float, default=1.0)
    ap.add_argument("--w-query-diversity", type=float, default=0.05)
    ap.add_argument("--inv-sqrt-power", type=float, default=0.5)
    ap.add_argument("--max-val-users", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mode", choices=("pilot", "train"), default="train")
    ap.add_argument("--no-compile", action="store_true", default=True)
    ap.add_argument(
        "--parattt-hybrid",
        action="store_true",
        default=False,
        help="Opt-in ParaTTT hybrid blocks inside UserTasteTransformer (default False).",
    )
    ap.add_argument(
        "--final-block-branch",
        action="store_true",
        default=False,
        help="Opt-in Final-Block Width Branching (arXiv:2612.04683) on UserTasteTransformer (default False).",
    )
    ap.add_argument(
        "--wave0-aspect6",
        action="store_true",
        default=False,
        help="Enable Wave-0 M_a=6 multi-aspect subspace projections (TasteXfmrConfig.wave0_aspect6).",
    )
    ap.add_argument(
        "--load-v2-signals",
        action="store_true",
        default=False,
        help="Load shards_4096_v2 causal session/recency/skip signals into Causal22kDataset.",
    )
    args = ap.parse_args()

    # Safety guards
    if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        raise RuntimeError("Refusing expandable_segments on gfx1151")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    _seed_all(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[causal22k] device={device} mode={args.mode} mem={_mem_snapshot(device)}", flush=True)

    # 1. Load fp16 catalog (2.9023 GiB) directly to device
    catalog, _track_ids, cat_info = _load_v231_catalog(Path(args.emb_dir), device, include_clap2_l=True)
    print(f"[causal22k] catalog loaded: {cat_info} mem={_mem_snapshot(device)}", flush=True)

    # Load artist IDs per catalog track for same-artist false-negative masking
    w34 = json.loads(Path("outputs/lb_user_scale/stage2_wide_pairs/wave34_train_manifest.json").read_text())
    track_artist_np = np.full(cat_info["n_tracks"], -1, dtype=np.int64)
    for r in w34:
        track_artist_np[int(r["orig_idx"])] = int(r["artist_id"])
    track_artist_t = torch.from_numpy(track_artist_np).to(device=device)

    # 2. Load zero-leakage causal22k CSR dataset
    ds = Causal22kDataset(
        Path(args.shards_dir),
        cat_info["n_tracks"],
        hist_len=int(args.hist_len),
        inv_sqrt_power=float(args.inv_sqrt_power),
        max_val_users=int(args.max_val_users),
        seed=int(args.seed),
        load_v2_signals=bool(args.load_v2_signals),
    )
    print(f"[causal22k] dataset ready: {ds.summary}", flush=True)

    # 3. Build model + EMA + optimizer
    mcfg = build_causal22k_model_config(
        preset=args.preset,
        wave0_aspect6=bool(args.wave0_aspect6),
        cf_dim=int(cat_info["cf_dim"]),
        cf_dropout_prob=float(args.cf_dropout),
        global_acoustic_dim=int(cat_info["global_acoustic_dim"]),
        acoustic_mrl_dim=int(cat_info["acoustic_mrl_dim"]),
        dropout=float(args.dropout),
        use_parattt_hybrid=bool(args.parattt_hybrid),
        use_final_block_branch=bool(args.final_block_branch),
        use_crucible_head=False,
    )
    model = UserTasteTransformer(mcfg).to(device=device)
    model.assert_no_item_id_tables()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[causal22k] model={args.preset} params={n_params:,}", flush=True)

    # Mandatory causal prefix leakage check before step 1
    leak_diff = _check_causal_prefix_leakage(model, catalog, ds, device)
    print(f"[causal22k] causal prefix leakage check PASS (max_diff={leak_diff:.2e})", flush=True)

    opt = _build_adamw(model, lr=float(args.lr), weight_decay=float(args.weight_decay))
    ema = ModelEMA(model, decay=float(args.ema_decay))
    rng = np.random.default_rng(int(args.seed) + 7)

    # Warmup / pilot timing
    use_bf16 = device.type == "cuda"
    t_pilot = time.perf_counter()
    pilot_steps = 5 if args.mode == "pilot" else 2
    last_m: dict[str, float] = {}
    for ps in range(pilot_steps):
        batch = ds.sample_batch_np(
            rng,
            int(args.batch_size),
            k_causal=int(args.k_causal),
            n_extra_negs=int(args.n_extra_negs),
        )
        opt.zero_grad(set_to_none=True)
        loss, last_m = compute_dual_causal_loss(
            model,
            catalog,
            batch,
            track_artist_t,
            device,
            w_causal=float(args.w_causal),
            w_eval=float(args.w_eval),
            w_query_diversity=float(args.w_query_diversity),
            cf_dropout_prob=float(args.cf_dropout),
            use_bf16=use_bf16,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite pilot loss: {last_m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model, ps + 1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pilot_s = time.perf_counter() - t_pilot
    ms_per_step = (pilot_s / pilot_steps) * 1000.0
    mem = _mem_snapshot(device)
    total_mem_gib = mem.get("rss_gib", 0.0) + mem.get("vram_alloc_gib", 0.0)
    print(f"[causal22k] pilot {pilot_steps} steps: {ms_per_step:.1f} ms/step | {last_m} | mem={mem}", flush=True)
    if total_mem_gib > 18.0:
        raise RuntimeError(f"Peak RSS+VRAM {total_mem_gib:.2f} GiB > 18.0 GiB safety ceiling!")

    if args.mode == "pilot":
        vm = evaluate_micro_val(model, catalog, ds, device, batch_size=64)
        mut = evaluate_micro_val(model, catalog, ds, device, batch_size=64, noise_mutant=True)
        print(f"[causal22k] pilot micro_val={vm} | mutant={mut}", flush=True)
        assert 0.45 <= mut["roc_auc"] <= 0.55 and mut["ndcg_at_10"] < 0.05, f"Noise mutant failed: {mut}"
        return 0

    # Reset cleanly for full timed training
    _seed_all(int(args.seed))
    model = UserTasteTransformer(mcfg).to(device=device)
    opt = _build_adamw(model, lr=float(args.lr), weight_decay=float(args.weight_decay))
    ema = ModelEMA(model, decay=float(args.ema_decay))
    rng = np.random.default_rng(int(args.seed) + 7)

    wall_budget = float(args.wall_clock_s)
    max_steps = int(args.max_steps)
    eval_every_s = float(args.eval_every_s)
    warmup = int(args.warmup_steps)
    min_lr_ratio = float(args.min_lr_ratio)

    t_start = time.perf_counter()
    next_eval_s = eval_every_s
    step = 0
    best_ndcg = -1.0
    best_step = 0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    curve: list[dict[str, Any]] = []
    seen_artists_set: set[int] = set()
    total_causal_pos_seen = 0
    losses_win: list[dict[str, float]] = []

    def _lr_at(elapsed_s: float, st: int) -> float:
        if st <= warmup:
            return float(args.lr) * float(st) / max(1, warmup)
        if max_steps > 0:
            prog = min(1.0, max(0.0, float(st - warmup) / max(1, max_steps - warmup)))
        else:
            prog = min(1.0, max(0.0, elapsed_s / max(1.0, wall_budget)))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(args.lr) * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_v)

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= wall_budget and step >= 10:
            break
        if max_steps > 0 and step >= max_steps:
            break
        step += 1
        cur_lr = _lr_at(elapsed, step)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch = ds.sample_batch_np(
            rng,
            int(args.batch_size),
            k_causal=int(args.k_causal),
            n_extra_negs=int(args.n_extra_negs),
        )
        # Track unique train target artists seen
        cv = batch["c_valid"]
        ca_arr = batch["c_art"][cv]
        for a in ca_arr[ca_arr >= 0].tolist():
            seen_artists_set.add(int(a))
        total_causal_pos_seen += int(cv.sum())

        opt.zero_grad(set_to_none=True)
        loss, m = compute_dual_causal_loss(
            model,
            catalog,
            batch,
            track_artist_t,
            device,
            w_causal=float(args.w_causal),
            w_eval=float(args.w_eval),
            w_query_diversity=float(args.w_query_diversity),
            cf_dropout_prob=float(args.cf_dropout),
            use_bf16=use_bf16,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step={step}: {m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model, step)
        losses_win.append(m)

        if step % 25 == 0 and (_rss_gib() > 17.5):
            raise RuntimeError(f"RSS safety ceiling exceeded: {_rss_gib():.2f} GiB")

        elapsed_now = time.perf_counter() - t_start
        if elapsed_now >= next_eval_s or (max_steps > 0 and step == max_steps):
            avg_l = {
                k: round(float(np.mean([x[k] for x in losses_win])), 4)
                for k in ("loss_total", "loss_causal", "loss_eval", "loss_qdiv", "logit_scale")
            }
            losses_win.clear()
            ema.apply_to(model)
            vm_s1 = evaluate_micro_val(model, catalog, ds, device, batch_size=64, zero_cf=False)
            vm_pa = evaluate_micro_val(model, catalog, ds, device, batch_size=64, zero_cf=True)
            ema.restore(model)
            entry = {
                "step": step,
                "elapsed_s": round(elapsed_now, 1),
                "lr": round(cur_lr, 7),
                "unique_artists_seen": len(seen_artists_set),
                "causal_pos_seen": total_causal_pos_seen,
                "train_loss": avg_l,
                "val_ema_s1_cf": vm_s1,
                "val_ema_0pct_cf": vm_pa,
                "mem": _mem_snapshot(device),
            }
            curve.append(entry)
            print(
                f"[eval] step={step:4d} t={elapsed_now:5.1f}s lr={cur_lr:.2e} arts={len(seen_artists_set):5d} "
                f"loss={avg_l['loss_total']:.3f}(c={avg_l['loss_causal']:.3f},e={avg_l['loss_eval']:.3f}) | "
                f"s1_ndcg10={vm_s1['ndcg_at_10']:.5f} auc={vm_s1['roc_auc']:.5f} bpp={vm_s1['bits_per_play']:.4f} | "
                f"pa_ndcg10={vm_pa['ndcg_at_10']:.5f} auc={vm_pa['roc_auc']:.5f}",
                flush=True,
            )
            if vm_s1["ndcg_at_10"] > best_ndcg:
                best_ndcg = float(vm_s1["ndcg_at_10"])
                best_step = step
                best_metrics = {"s1_cf": vm_s1, "0pct_cf": vm_pa}
                best_state = ema.cpu_state_dict(model)
            next_eval_s = elapsed_now + eval_every_s

    # Final eval (EMA) + fit catalog_mean (anti-hubness) + noise mutant check
    total_wall_s = time.perf_counter() - t_start
    ema.apply_to(model)
    if getattr(model.cfg, "use_catalog_mean_center", False) and model.catalog_mean is not None:
        # P1-3: Fit catalog_mean strictly on train catalog tracks and sync into EMA shadow & best_state!
        n_fit_cat = min(int(cat_info["n_tracks"]), 8192)
        fit_ids = torch.arange(n_fit_cat, device=device, dtype=torch.long)
        fit_cat_audio = _gather_audio_device(catalog, fit_ids, dtype=torch.float32)
        fit_and_sync_catalog_mean(model, ema, fit_cat_audio, best_state=best_state, batch_size=512)
    final_s1 = evaluate_micro_val(model, catalog, ds, device, batch_size=64, zero_cf=False)
    final_pa = evaluate_micro_val(model, catalog, ds, device, batch_size=64, zero_cf=True)
    mut = evaluate_micro_val(model, catalog, ds, device, batch_size=64, zero_cf=False, noise_mutant=True)
    final_state = ema.cpu_state_dict(model)
    ema.restore(model)

    if final_s1["ndcg_at_10"] > best_ndcg or best_state is None:
        best_ndcg = float(final_s1["ndcg_at_10"])
        best_step = step
        best_metrics = {"s1_cf": final_s1, "0pct_cf": final_pa}
        best_state = final_state

    run_meta = {
        "args": vars(args),
        "cat_info": cat_info,
        "dataset_summary": ds.summary,
        "n_params": n_params,
        "total_steps": step,
        "wall_s": round(total_wall_s, 2),
        "steps_per_sec": round(step / max(total_wall_s, 1e-6), 3),
        "unique_train_artists_seen": len(seen_artists_set),
        "total_causal_pos_seen": total_causal_pos_seen,
        "causal_prefix_leak_max_diff": leak_diff,
        "noise_mutant": mut,
        "best_step": best_step,
        "best_val_ema": best_metrics,
        "final_val_ema": {"s1_cf": final_s1, "0pct_cf": final_pa},
        "mem_final": _mem_snapshot(device),
        "final_test_touched": False,
    }

    best_ckpt = out_dir / f"causal22k_{args.preset}_best_ema.pt"
    final_ckpt = out_dir / f"causal22k_{args.preset}_final_ema.pt"
    _save_ckpt(
        best_ckpt,
        model,
        mcfg,
        best_state,
        selected_source="best_ema",
        selected_step=best_step,
        total_steps=step,
        val_metrics=best_metrics["s1_cf"],
        run_meta=run_meta,
    )
    _save_ckpt(
        final_ckpt,
        model,
        mcfg,
        final_state,
        selected_source="final_ema",
        selected_step=step,
        total_steps=step,
        val_metrics=final_s1,
        run_meta=run_meta,
    )
    _atomic_write_json(out_dir / "train_summary.json", {**run_meta, "curve": curve})

    # Verify noise mutant fails gracefully (AUC ~ 0.50) AFTER saving checkpoints
    assert 0.45 <= mut["roc_auc"] <= 0.55 and mut["ndcg_at_10"] < 0.05, f"Noise mutant failed: {mut}"
    print(
        f"\n[causal22k] DONE steps={step} wall={total_wall_s:.1f}s artists_seen={len(seen_artists_set):,} "
        f"causal_pos={total_causal_pos_seen:,} | best_ema@{best_step}={best_metrics['s1_cf']} | "
        f"final_ema={final_s1} | mutant={mut}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
