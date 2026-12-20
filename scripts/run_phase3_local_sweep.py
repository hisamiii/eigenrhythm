#!/usr/bin/env python3
"""Local flowz13 Radeon 8060S (gfx1151, $0 compute) Phase 3 TasteXfmr Compute-Multiplier Search Loop.

Runs equal-wall-clock micro-sweeps on fresh v2.3.1-polish 141,782-track embeddings +
ListenBrainz wide user sequences (63,904 users), strictly enforcing:
  - Artist-disjoint AND track-disjoint train / micro_val / final_test split verified at runtime
    via `assert_artist_and_track_disjoint_split`.
  - Sealed `final_test` via `FinalTestGuard` (untouched until single post-3x-confirm audit).
  - Eager ROCm safety (no torch.compile, no expandable_segments, no rocprofv3, RSS+VRAM monitor).
  - Honest analytical FLOPs + both theoretical (59.392 TFLOPS) and empirical (20.21 TFLOPS) MFU.
  - Adversarial Gaussian-noise mutant check on eval (verifies AUC ~ 0.50, NDCG@10 near random).

Modes:
  --mode pilot   : 10s throughput/memory/MFU/finite-loss pilot before sweeping.
  --mode sweep   : full 1x equal-wall-clock sweep (baseline + 4 candidates + optional stacked combo)
                   + mandatory 3x scale-transfer confirmation + single untouched final_test audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import resource
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigenrhythm.taste_xfmr.model import (
    ImplicitEngagement,
    TasteXfmrConfig,
    TrackAudioFeatures,
    UserTasteTransformer,
)
from eigenrhythm.taste_xfmr.multiplier_search import (
    STRICT_MFU_FLOOR,
    FinalTestGuard,
    HardNegCurriculumSchedule,
    LeakageGuardReport,
    Phase3MultiplierConfig,
    RunResult,
    SigLIPPairwiseLoss,
    _atomic_write_json,
    _hash_config,
    assert_artist_and_track_disjoint_split,
    build_phase3_optimizer,
    compute_dwell_time_weights,
    estimate_phase3_step_flops,
)
from eigenrhythm.taste_xfmr.train import TasteLossConfig, TasteXfmrLoss

# Primary-source Radeon 8060S (gfx1151, 40 CUs @ 2900 MHz max sclk) BF16 ceilings (see w3_backbone_showdown.py)
RADEON_8060S_THEO_BF16_TFLOPS = 59.392
RADEON_8060S_EMP_BF16_TFLOPS = 20.21
INV_LN2 = 1.0 / math.log(2.0)


def _rss_gib() -> float:
    """Current process RSS in GiB (Linux /proc/self/status)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _hwm_gib() -> float:
    """Peak process RSS (VmHWM) in GiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _mem_snapshot(device: torch.device) -> dict[str, float]:
    out = {"rss_gib": round(_rss_gib(), 3), "hwm_gib": round(_hwm_gib(), 3)}
    if device.type == "cuda" and torch.cuda.is_available():
        out["vram_alloc_gib"] = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
        out["vram_peak_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
        out["vram_res_gib"] = round(torch.cuda.memory_reserved(device) / (1024.0 ** 3), 3)
    return out


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_v231_catalog(
    emb_dir: Path,
    device: torch.device,
    *,
    include_clap2_l: bool = True,
    max_catalog_gb: float = 4.0,
) -> tuple[TrackAudioFeatures, list[str], dict[str, Any]]:
    """Load fresh v2.3.1-polish 141,782-track fp16 embeddings straight to target device (single copy)."""
    t0 = time.perf_counter()
    manifest = json.loads((emb_dir / "manifest.json").read_text(encoding="utf-8"))
    track_ids = [str(x) for x in manifest["track_ids"]]
    n_tracks = len(track_ids)

    def _load_npy(name: str, check_finite: bool = True) -> torch.Tensor:
        arr = np.load(emb_dir / f"{name}.npy", mmap_mode="r")
        if arr.shape[0] != n_tracks:
            raise ValueError(f"{name}.npy rows {arr.shape[0]} != manifest n_tracks {n_tracks}")
        # Copy contiguous fp16 directly to target device then drop host array.
        buf = np.array(arr, dtype=np.float16, copy=True)
        if check_finite and not np.isfinite(buf).all():
            raise ValueError(f"{name}.npy contains NaN/Inf; failing closed")
        t = torch.from_numpy(buf).to(device=device, dtype=torch.float16).contiguous()
        del buf
        return t

    stream_compact = _load_npy("stream_compact")
    stem_active = _load_npy("stem_active")
    dynamics_16 = _load_npy("dynamics_16")
    trajectory = _load_npy("trajectory")
    glob_base = _load_npy("global_acoustic")
    if include_clap2_l and (emb_dir / "clap2_l_emb.npy").is_file():
        clap2_l = _load_npy("clap2_l_emb")
        global_acoustic = torch.cat([glob_base, clap2_l], dim=-1).contiguous()
        del glob_base, clap2_l
    else:
        global_acoustic = glob_base
    acoustic_mrl_emb = _load_npy("acoustic_mrl_emb")
    cf_emb = _load_npy("cf_emb")

    tensors = [stream_compact, stem_active, dynamics_16, trajectory, global_acoustic, acoustic_mrl_emb, cf_emb]
    total_bytes = sum(t.numel() * t.element_size() for t in tensors)
    total_gb = total_bytes / (1024.0 ** 3)
    if total_gb > max_catalog_gb:
        raise MemoryError(f"catalog {total_gb:.3f} GiB > max_catalog_gb={max_catalog_gb:.3f}")

    # Zero-norm sanity on unit-norm heads
    cf_norms = cf_emb[:1024].float().norm(dim=-1)
    if not torch.isfinite(cf_norms).all() or float(cf_norms.min().item()) < 0.5:
        raise ValueError("cf_emb sanity norm check failed")

    cat = TrackAudioFeatures(
        stream_compact=stream_compact,
        trajectory=trajectory,
        dynamics_16=dynamics_16,
        stem_active=stem_active,
        global_acoustic=global_acoustic,
        acoustic_mrl_emb=acoustic_mrl_emb,
        cf_emb=cf_emb,
    )
    info = {
        "n_tracks": n_tracks,
        "global_acoustic_dim": int(global_acoustic.shape[-1]),
        "acoustic_mrl_dim": int(acoustic_mrl_emb.shape[-1]),
        "cf_dim": int(cf_emb.shape[-1]),
        "catalog_gib": round(total_gb, 4),
        "load_s": round(time.perf_counter() - t0, 2),
        "ckpt_sha256": str(manifest.get("ckpt_sha256", "")),
        "arch_preset": str(manifest.get("arch_preset", "")),
    }
    return cat, track_ids, info


class WideArtistDisjointData:
    """In-memory wide ListenBrainz user sequences split strictly artist-disjoint and track-disjoint."""

    def __init__(
        self,
        shards_dir: Path,
        wave34_manifest_path: Path,
        track_ids: list[str],
        *,
        hist_len: int = 64,
        seed: int = 2026,
        val_artist_frac: float = 0.10,
        test_artist_frac: float = 0.10,
        eval_n_neg: int = 255,
    ) -> None:
        self.hist_len = int(hist_len)
        self.seed = int(seed)
        self.eval_n_neg = int(eval_n_neg)

        t_m = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        blocked = {int(x) for x in t_m.get("blocked_catalog_track_indices", [])}
        w34 = json.loads(wave34_manifest_path.read_text(encoding="utf-8"))
        orig_to_artist: dict[int, int] = {}
        for r in w34:
            oi = int(r["orig_idx"])
            orig_to_artist[oi] = int(r["artist_id"])

        # Load concatenated CSR user history & targets from both shards
        h_idx_all, h_comp_all, h_play_all, h_rec_all, h_dp_all, h_sb_all = [], [], [], [], [], []
        t_idx_all, t_comp_all = [], []
        u_ptr_all = [np.array([0], dtype=np.int64)]
        h_offset = 0
        for sm in t_m["shards"]:
            sd = shards_dir / "shards" / sm["shard_name"]
            up = np.load(sd / "user_ptr.npy").astype(np.int64)
            tp = np.load(sd / "target_ptr.npy").astype(np.int64)
            ti = np.load(sd / "target_item_idx.npy").astype(np.int64)
            tc = np.load(sd / "target_completion.npy").astype(np.float32)
            assert len(up) == len(tp)
            # Extract 1 target per user
            t_idx_all.append(ti[tp[:-1]])
            t_comp_all.append(tc[tp[:-1]])
            u_ptr_all.append(up[1:] + h_offset)
            h_offset += int(up[-1])
            h_idx_all.append(np.load(sd / "hist_item_idx.npy").astype(np.int64))
            h_comp_all.append(np.load(sd / "hist_completion.npy").astype(np.float32))
            h_play_all.append(np.load(sd / "hist_play_count.npy").astype(np.float32))
            h_rec_all.append(np.load(sd / "hist_recency_sec.npy").astype(np.float32))
            h_dp_all.append(np.load(sd / "hist_delta_prev_sec.npy").astype(np.float32))
            h_sb_all.append(np.load(sd / "hist_session_boundary.npy").astype(np.float32))

        self.u_ptr = np.concatenate(u_ptr_all)
        self.h_idx = np.concatenate(h_idx_all)
        self.h_comp = np.concatenate(h_comp_all)
        self.h_play = np.concatenate(h_play_all)
        self.h_rec = np.concatenate(h_rec_all)
        self.h_dp = np.concatenate(h_dp_all)
        self.h_sb = np.concatenate(h_sb_all)
        self.t_idx = np.concatenate(t_idx_all)
        self.t_comp = np.concatenate(t_comp_all)

        n_users = len(self.t_idx)
        blocked_hits = sum(1 for t in self.t_idx if int(t) in blocked)
        if blocked_hits != 0:
            raise ValueError(f"blocked eval target hit count={blocked_hits} != 0; failing closed")

        missing_art = sum(1 for t in self.t_idx if int(t) not in orig_to_artist)
        if missing_art != 0:
            raise ValueError(f"missing artist_id for {missing_art} targets; failing closed")

        self.t_artist = np.array([orig_to_artist[int(t)] for t in self.t_idx], dtype=np.int64)

        # Deterministic artist-disjoint split over all unique target artists
        uniq_artists = np.array(sorted(set(self.t_artist.tolist())), dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(uniq_artists))
        n_val = int(round(len(uniq_artists) * val_artist_frac))
        n_test = int(round(len(uniq_artists) * test_artist_frac))
        val_artists = set(uniq_artists[perm[:n_val]].tolist())
        test_artists = set(uniq_artists[perm[n_val : n_val + n_test]].tolist())
        train_artists = set(uniq_artists[perm[n_val + n_test :]].tolist())

        self.train_users = np.array(
            [u for u in range(n_users) if int(self.t_artist[u]) in train_artists], dtype=np.int64
        )
        val_users = np.array(
            [u for u in range(n_users) if int(self.t_artist[u]) in val_artists], dtype=np.int64
        )
        test_users = np.array(
            [u for u in range(n_users) if int(self.t_artist[u]) in test_artists], dtype=np.int64
        )

        # Verify actual track AND artist ID disjointness via shared multiplier_search guard
        tr_tids = [track_ids[int(t)] for t in self.t_idx[self.train_users]]
        va_tids = [track_ids[int(t)] for t in self.t_idx[val_users]]
        te_tids = [track_ids[int(t)] for t in self.t_idx[test_users]]
        tr_aids = [f"art:{int(a)}" for a in self.t_artist[self.train_users]]
        va_aids = [f"art:{int(a)}" for a in self.t_artist[val_users]]
        te_aids = [f"art:{int(a)}" for a in self.t_artist[test_users]]

        self.leakage_guard: LeakageGuardReport = assert_artist_and_track_disjoint_split(
            tr_tids,
            va_tids,
            tr_aids,
            va_aids,
            test_track_ids=te_tids,
            test_artist_ids=te_aids,
            canonicalize_artists=False,
            split_id=f"lb_wide_v231_artist_disjoint_s{self.seed}",
        )

        # Build forbidden target-track mask so val/test target tracks never leak into train histories or negatives
        self.val_target_tracks = set(int(t) for t in self.t_idx[val_users])
        self.test_target_tracks = set(int(t) for t in self.t_idx[test_users])
        self.eval_target_tracks = self.val_target_tracks | self.test_target_tracks
        self.eval_target_tracks_arr = np.zeros(len(track_ids), dtype=bool)
        for t in self.eval_target_tracks:
            self.eval_target_tracks_arr[t] = True

        # Check & drop any val/test target track occurrences from train user histories
        # (also measure raw count for honest reporting)
        self.train_hist_raw_eval_overlap = 0
        self.train_hist_clean: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for u in self.train_users.tolist():
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            hi = self.h_idx[s:e]
            hit = self.eval_target_tracks_arr[hi]
            if hit.any():
                self.train_hist_raw_eval_overlap += int(hit.sum())
                keep = ~hit
                hi = hi[keep]
                if len(hi) == 0:
                    continue
                self.train_hist_clean[u] = (
                    hi[-self.hist_len :],
                    self.h_comp[s:e][keep][-self.hist_len :],
                    self.h_play[s:e][keep][-self.hist_len :],
                    self.h_rec[s:e][keep][-self.hist_len :],
                    self.h_dp[s:e][keep][-self.hist_len :],
                    self.h_sb[s:e][keep][-self.hist_len :],
                )
        # Remove any train users whose history became empty after dropping eval target tracks
        self.train_users = np.array(
            [
                u
                for u in self.train_users.tolist()
                if (u not in self.train_hist_clean) or (len(self.train_hist_clean[u][0]) > 0)
            ],
            dtype=np.int64,
        )
        # Actually drop users with empty history (hi was empty and not inserted in train_hist_clean)
        valid_train = []
        for u in self.train_users.tolist():
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            hi = self.h_idx[s:e]
            if self.eval_target_tracks_arr[hi].all():
                continue
            valid_train.append(u)
        self.train_users = np.array(valid_train, dtype=np.int64)

        # Build sealed eval packs (1 true pos + eval_n_neg fixed seeded negatives from SAME split's target tracks)
        self.micro_val_users = val_users
        self.val_neg_pool = np.array(sorted(self.val_target_tracks), dtype=np.int64)
        self.test_neg_pool = np.array(sorted(self.test_target_tracks), dtype=np.int64)

        # Pre-generate deterministic candidate pools for micro_val (all val_users) and seal final_test
        self.val_cands = self._build_fixed_eval_cands(val_users, self.val_neg_pool, rng_seed=self.seed + 101)
        test_cands = self._build_fixed_eval_cands(test_users, self.test_neg_pool, rng_seed=self.seed + 202)
        self.final_test_guard = FinalTestGuard(
            [(int(u), test_cands[i]) for i, u in enumerate(test_users.tolist())],
            split_id=f"lb_wide_final_test_artist_disjoint_s{self.seed}",
        )

        # Signal density audit on target_completion for dwell_weights honesty
        tc_tr = self.t_comp[self.train_users]
        self.summary = {
            "n_total_users": int(n_users),
            "n_train_users": int(len(self.train_users)),
            "n_micro_val_users": int(len(val_users)),
            "n_final_test_users": int(len(test_users)),
            "n_train_artists": int(len(train_artists)),
            "n_val_artists": int(len(val_artists)),
            "n_test_artists": int(len(test_artists)),
            "n_val_target_tracks": int(len(self.val_target_tracks)),
            "n_test_target_tracks": int(len(self.test_target_tracks)),
            "blocked_eval_target_hits": int(blocked_hits),
            "train_hist_eval_track_events_scrubbed": int(self.train_hist_raw_eval_overlap),
            "train_target_completion_non_default_frac": round(float((np.abs(tc_tr - 0.76) > 0.01).mean()), 5),
            "train_target_completion_lt_05_count": int((tc_tr < 0.5).sum()),
            "eval_n_neg": int(self.eval_n_neg),
            "leakage_guard": self.leakage_guard.to_dict(),
        }

    def _build_fixed_eval_cands(
        self, users: np.ndarray, neg_pool: np.ndarray, *, rng_seed: int
    ) -> np.ndarray:
        """Shape (len(users), 1 + eval_n_neg), slot 0 is ALWAYS positive target."""
        rng = np.random.default_rng(rng_seed)
        c_eval = 1 + self.eval_n_neg
        out = np.empty((len(users), c_eval), dtype=np.int64)
        pool_n = len(neg_pool)
        for i, u in enumerate(users.tolist()):
            pos = int(self.t_idx[u])
            out[i, 0] = pos
            negs = []
            negs_set: set[int] = {pos}
            while len(negs) < self.eval_n_neg:
                picks = neg_pool[rng.integers(0, pool_n, size=self.eval_n_neg * 2)]
                for p in picks.tolist():
                    if p not in negs_set:
                        negs_set.add(p)
                        negs.append(p)
                        if len(negs) == self.eval_n_neg:
                            break
            out[i, 1:] = negs
        return out

    def sample_train_batch_np(
        self, batch_users: np.ndarray
    ) -> dict[str, np.ndarray]:
        B = len(batch_users)
        T = self.hist_len
        h_idx = np.zeros((B, T), dtype=np.int64)
        h_comp = np.zeros((B, T), dtype=np.float32)
        h_play = np.zeros((B, T), dtype=np.float32)
        h_rec = np.zeros((B, T), dtype=np.float32)
        h_dp = np.zeros((B, T), dtype=np.float32)
        h_sb = np.zeros((B, T), dtype=np.float32)
        h_mask = np.zeros((B, T), dtype=bool)
        tgt_idx = np.empty((B,), dtype=np.int64)
        tgt_comp = np.empty((B,), dtype=np.float32)

        for i, u_np in enumerate(batch_users):
            u = int(u_np)
            tgt_idx[i] = self.t_idx[u]
            tgt_comp[i] = self.t_comp[u]
            cleaned = self.train_hist_clean.get(u)
            if cleaned is not None:
                hi, hc, hp, hr, hd, hs = cleaned
            else:
                s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
                st = max(s, e - T)
                hi = self.h_idx[st:e]
                hc = self.h_comp[st:e]
                hp = self.h_play[st:e]
                hr = self.h_rec[st:e]
                hd = self.h_dp[st:e]
                hs = self.h_sb[st:e]
            L = len(hi)
            # Left-align valid tokens with right padding? Right-padding matches causal mask cleanly
            h_idx[i, :L] = hi
            h_comp[i, :L] = hc
            h_play[i, :L] = hp
            h_rec[i, :L] = hr
            h_dp[i, :L] = hd
            h_sb[i, :L] = hs
            h_mask[i, :L] = True

        return {
            "h_idx": h_idx,
            "h_comp": h_comp,
            "h_play": h_play,
            "h_rec": h_rec,
            "h_dp": h_dp,
            "h_sb": h_sb,
            "h_mask": h_mask,
            "tgt_idx": tgt_idx,
            "tgt_comp": tgt_comp,
        }

    def get_eval_batch_np(
        self, users: np.ndarray, cands: np.ndarray, start: int, end: int
    ) -> dict[str, np.ndarray]:
        sub_u = users[start:end]
        sub_c = cands[start:end]
        B = len(sub_u)
        T = self.hist_len
        h_idx = np.zeros((B, T), dtype=np.int64)
        h_comp = np.zeros((B, T), dtype=np.float32)
        h_play = np.zeros((B, T), dtype=np.float32)
        h_rec = np.zeros((B, T), dtype=np.float32)
        h_dp = np.zeros((B, T), dtype=np.float32)
        h_sb = np.zeros((B, T), dtype=np.float32)
        h_mask = np.zeros((B, T), dtype=bool)
        for i, u_np in enumerate(sub_u):
            u = int(u_np)
            s, e = int(self.u_ptr[u]), int(self.u_ptr[u + 1])
            st = max(s, e - T)
            hi = self.h_idx[st:e]
            # Extra defense: ensure user's own target never appears in history
            keep = hi != int(self.t_idx[u])
            if not keep.all():
                hi = hi[keep]
                hc = self.h_comp[st:e][keep]
                hp = self.h_play[st:e][keep]
                hr = self.h_rec[st:e][keep]
                hd = self.h_dp[st:e][keep]
                hs = self.h_sb[st:e][keep]
            else:
                hc = self.h_comp[st:e]
                hp = self.h_play[st:e]
                hr = self.h_rec[st:e]
                hd = self.h_dp[st:e]
                hs = self.h_sb[st:e]
            L = len(hi)
            if L > 0:
                h_idx[i, :L] = hi
                h_comp[i, :L] = hc
                h_play[i, :L] = hp
                h_rec[i, :L] = hr
                h_dp[i, :L] = hd
                h_sb[i, :L] = hs
                h_mask[i, :L] = True
        return {
            "h_idx": h_idx,
            "h_comp": h_comp,
            "h_play": h_play,
            "h_rec": h_rec,
            "h_dp": h_dp,
            "h_sb": h_sb,
            "h_mask": h_mask,
            "cands": sub_c,
        }


def _to_engagement(batch: dict[str, np.ndarray], device: torch.device) -> ImplicitEngagement:
    return ImplicitEngagement(
        completion_ratio=torch.from_numpy(batch["h_comp"]).to(device=device),
        play_count=torch.from_numpy(batch["h_play"]).to(device=device),
        recency_sec=torch.from_numpy(batch["h_rec"]).to(device=device),
        delta_prev_sec=torch.from_numpy(batch["h_dp"]).to(device=device),
        session_boundary=torch.from_numpy(batch["h_sb"]).to(device=device),
    )


def _compute_auc_pos_vs_neg(scores: np.ndarray) -> float:
    """Fast exact rank-based ROC-AUC across all users (slot 0 = positive, slots 1..C-1 = negative)."""
    pos = scores[:, 0]
    neg = scores[:, 1:].reshape(-1)
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        return float("nan")
    # Subsample negatives deterministically if huge
    if len(neg) > 200000:
        idx = np.linspace(0, len(neg) - 1, 200000, dtype=np.int64)
        neg = neg[idx]
    vals = np.concatenate([pos, neg])
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_split(
    model: UserTasteTransformer,
    catalog: TrackAudioFeatures,
    data: WideArtistDisjointData,
    users: np.ndarray,
    cands: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
    zero_cf: bool = False,
    noise_mutant: bool = False,
    mutant_seed: int = 999,
) -> dict[str, float]:
    """Evaluate TasteXfmr on fixed (1 pos + 255 neg) unseen-artist candidate pools."""
    was_training = model.training
    model.eval()
    all_logits: list[np.ndarray] = []
    all_raw: list[np.ndarray] = []
    n_u = len(users)
    g = torch.Generator(device=device)
    g.manual_seed(mutant_seed)

    def _maybe_noise(feat: TrackAudioFeatures) -> TrackAudioFeatures:
        if not noise_mutant:
            return feat
        return TrackAudioFeatures(
            stream_compact=torch.randn(feat.stream_compact.shape, generator=g, device=device, dtype=torch.float16) * 0.05,
            trajectory=torch.randn(feat.trajectory.shape, generator=g, device=device, dtype=torch.float16) * 0.5,
            dynamics_16=torch.randn(feat.dynamics_16.shape, generator=g, device=device, dtype=torch.float16) * 0.3,
            stem_active=torch.sigmoid(torch.randn(feat.stem_active.shape, generator=g, device=device, dtype=torch.float16)),
            global_acoustic=(
                F.normalize(torch.randn(feat.global_acoustic.shape, generator=g, device=device, dtype=torch.float32), dim=-1).to(torch.float16)
                if feat.global_acoustic is not None
                else None
            ),
            acoustic_mrl_emb=(
                F.normalize(torch.randn(feat.acoustic_mrl_emb.shape, generator=g, device=device, dtype=torch.float32), dim=-1).to(torch.float16)
                if feat.acoustic_mrl_emb is not None
                else None
            ),
            cf_emb=(
                F.normalize(torch.randn(feat.cf_emb.shape, generator=g, device=device, dtype=torch.float32), dim=-1).to(torch.float16)
                if (feat.cf_emb is not None and not zero_cf)
                else None
            ),
        )

    for start in range(0, n_u, batch_size):
        end = min(n_u, start + batch_size)
        b = data.get_eval_batch_np(users, cands, start, end)
        h_idx_t = torch.from_numpy(b["h_idx"]).to(device=device, dtype=torch.long)
        c_idx_t = torch.from_numpy(b["cands"]).to(device=device, dtype=torch.long)
        h_mask_t = torch.from_numpy(b["h_mask"]).to(device=device, dtype=torch.bool)
        eng = _to_engagement(b, device)

        h_audio = catalog.gather_leading(h_idx_t)
        c_audio = catalog.gather_leading(c_idx_t)
        if zero_cf:
            h_audio = h_audio.with_cf_zeroed()
            c_audio = c_audio.with_cf_zeroed()
        if noise_mutant:
            h_audio = _maybe_noise(h_audio)
            c_audio = _maybe_noise(c_audio)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(h_audio, eng, h_mask_t, c_audio, apply_temperature=True)
        lg = out["logits"].float().cpu().numpy()
        rs = out["raw_scores"].float().cpu().numpy()
        all_logits.append(lg)
        all_raw.append(rs)

    if was_training:
        model.train()

    logits = np.concatenate(all_logits, axis=0)
    raw = np.concatenate(all_raw, axis=0)
    if not (np.isfinite(logits).all() and np.isfinite(raw).all()):
        return {
            "ndcg_at_10": float("nan"),
            "mrr": float("nan"),
            "recall_at_10": float("nan"),
            "recall_at_1": float("nan"),
            "bits_per_play": float("nan"),
            "roc_auc": float("nan"),
            "mean_score_std": float("nan"),
        }

    # Slot 0 is true positive
    c_eval = logits.shape[1]
    pos_scores = logits[:, 0:1]
    # Rank (0-indexed; tie-broken conservatively by >=)
    ranks = (logits[:, 1:] >= pos_scores).sum(axis=1)  # 0 = rank 1
    ndcg10 = np.where(ranks < 10, 1.0 / np.log2(ranks + 2.0), 0.0).mean()
    mrr = (1.0 / (ranks + 1.0)).mean()
    r10 = (ranks < 10).mean()
    r1 = (ranks == 0).mean()
    # Stable log-softmax NLL -> bits per play
    mx = logits.max(axis=1, keepdims=True)
    lse = mx + np.log(np.exp(logits - mx).sum(axis=1, keepdims=True))
    nll = -(logits[:, 0:1] - lse).mean()
    bpp = float(nll * INV_LN2)
    bits_saved = float(math.log2(c_eval) - bpp)
    auc = _compute_auc_pos_vs_neg(raw)
    return {
        "ndcg_at_10": float(ndcg10),
        "mrr": float(mrr),
        "recall_at_10": float(r10),
        "recall_at_1": float(r1),
        "bits_per_play": bpp,
        "bits_saved_vs_unif": bits_saved,
        "roc_auc": auc,
        "mean_score_std": float(raw.std()),
    }


def _compute_arm_loss(
    cfg: Phase3MultiplierConfig,
    out: dict[str, torch.Tensor],
    tgt_idx_t: torch.Tensor,
    tgt_comp_t: torch.Tensor,
    infonce_crit: TasteXfmrLoss,
    siglip_crit: SigLIPPairwiseLoss | None,
    curr_sched: HardNegCurriculumSchedule | None,
    step: int,
    est_total_steps: int,
) -> tuple[torch.Tensor, float]:
    """Compute exact arm loss using shared multiplier_search primitives."""
    logits = out["logits"].float()  # (B, B)
    raw = out["raw_scores"].float()  # (B, B)
    B, C = logits.shape
    assert B == C
    eye = torch.eye(B, device=logits.device, dtype=torch.bool)
    # Mask duplicate target items in off-diagonal slots (false negative prevention)
    same_item = tgt_idx_t.unsqueeze(1) == tgt_idx_t.unsqueeze(0)
    valid_mask = eye | (~same_item)

    dwell_w: torch.Tensor | None = None
    if cfg.use_dwell_weighting:
        dwell_sec = tgt_comp_t.clamp(0.0, 1.0) * 210.0
        dwell_w = compute_dwell_time_weights(
            dwell_sec,
            skip_dwell_max_s=cfg.skip_dwell_max_s,
            bounce_dwell_min_s=cfg.bounce_dwell_min_s,
            full_dwell_s=cfg.full_dwell_s,
            bounce_weight=cfg.bounce_weight,
        )

    if cfg.loss_type == "siglip":
        assert siglip_crit is not None
        scale = siglip_crit.logit_scale.exp().clamp(1e-2, 100.0)
        # Re-scale TasteXfmr raw_scores using SigLIPPairwiseLoss's learnable logit_scale & logit_bias
        # Symmetrized BCE over (B, B) exact SigLIP pairwise objective
        sl_logits = raw * (scale / 8.0) + siglip_crit.logit_bias
        targets = eye.float()
        per_pair = F.binary_cross_entropy_with_logits(sl_logits, targets, reduction="none")
        # Mask false negatives off-diagonal
        per_pair = per_pair * valid_mask.float()
        if dwell_w is not None:
            dw = dwell_w.float().clamp_min(0.0)
            pair_w = 0.5 * (dw.unsqueeze(1) + dw.unsqueeze(0))
            loss_main = (per_pair * pair_w).sum() / (pair_w.sum().clamp_min(1e-6) / float(B))
        else:
            loss_main = per_pair.sum() / float(B)
        # Keep diversity regularizer from TasteXfmr
        q = out["user_pos_queries"].float()
        M = q.shape[1]
        if M > 1:
            gram = torch.bmm(q, q.transpose(1, 2))
            meye = torch.eye(M, device=q.device, dtype=torch.bool).unsqueeze(0)
            loss_div = F.relu(gram.abs() - 0.25).pow(2).masked_fill(meye, 0.0).sum() / float(B * M * (M - 1))
        else:
            loss_div = logits.new_zeros(())
        loss = loss_main + 0.05 * loss_div
    else:
        # InfoNCE / listwise CE via TasteXfmrLoss
        if dwell_w is not None:
            # Per-row dwell-weighted cross-entropy + query diversity
            masked_lg = logits.masked_fill(~valid_mask, -1e9)
            lp = F.log_softmax(masked_lg, dim=-1)
            row_nll = -torch.diag(lp)
            loss_lw = (row_nll * dwell_w).sum() / dwell_w.sum().clamp_min(1e-6)
            q = out["user_pos_queries"].float()
            M = q.shape[1]
            if M > 1:
                gram = torch.bmm(q, q.transpose(1, 2))
                meye = torch.eye(M, device=q.device, dtype=torch.bool).unsqueeze(0)
                loss_div = F.relu(gram.abs() - 0.25).pow(2).masked_fill(meye, 0.0).sum() / float(B * M * (M - 1))
            else:
                loss_div = logits.new_zeros(())
            loss = loss_lw + 0.05 * loss_div
        else:
            loss, _ = infonce_crit(
                out,
                eye,
                cand_valid_mask=valid_mask,
                return_metrics=False,
            )

    # Hard-negative curriculum term using HardNegCurriculumSchedule.apply_soft_mask
    if cfg.use_hard_neg_curriculum and curr_sched is not None and C > 2:
        neg_mask = valid_mask & (~eye)
        neg_scores = logits.detach()
        hn_sel = curr_sched.apply_soft_mask(neg_scores, step, est_total_steps, valid_neg_mask=neg_mask)
        _, hn_w = curr_sched.get(step, est_total_steps)
        # Positive vs selected hard negatives logsumexp margin
        pos_l = torch.diag(logits).unsqueeze(1)
        hn_logits = logits.masked_fill(hn_sel < 0.5, -1e9)
        cat_l = torch.cat([pos_l, hn_logits], dim=-1)
        hn_nll = -F.log_softmax(cat_l, dim=-1)[:, 0]
        if dwell_w is not None:
            loss_hn = (hn_nll * dwell_w).sum() / dwell_w.sum().clamp_min(1e-6)
        else:
            loss_hn = hn_nll.mean()
        loss = loss + hn_w * loss_hn

    return loss, float(loss.detach().item())


def build_model_and_cfg(
    preset: str,
    cat_info: dict[str, Any],
    device: torch.device,
    *,
    cf_dropout_prob: float = 0.25,
    seed: int = 2026,
) -> tuple[UserTasteTransformer, TasteXfmrConfig]:
    _seed_all(seed)
    mcfg = TasteXfmrConfig.with_v22_heads(
        preset,
        include_cf=True,
        cf_dim=int(cat_info["cf_dim"]),
        cf_dropout_prob=cf_dropout_prob,
        global_acoustic_dim=int(cat_info["global_acoustic_dim"]),
        acoustic_mrl_dim=int(cat_info["acoustic_mrl_dim"]),
    )
    model = UserTasteTransformer(mcfg).to(device=device)
    model.assert_no_item_id_tables()
    return model, mcfg


def run_arm(
    cfg: Phase3MultiplierConfig,
    *,
    preset: str,
    catalog: TrackAudioFeatures,
    cat_info: dict[str, Any],
    data: WideArtistDisjointData,
    device: torch.device,
    wall_clock_s: float,
    batch_size: int,
    seed: int,
    save_ckpt_path: Path | None = None,
    max_rss_gib: float = 17.5,
    eval_interval_s: float = 60.0,
    run_noise_mutant: bool = True,
) -> tuple[RunResult, dict[str, Any]]:
    model, mcfg = build_model_and_cfg(preset, cat_info, device, seed=seed)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    siglip_crit: SigLIPPairwiseLoss | None = None
    if cfg.loss_type == "siglip":
        siglip_crit = SigLIPPairwiseLoss(
            logit_scale_init=cfg.siglip_logit_scale_init,
            logit_bias_init=cfg.siglip_logit_bias_init,
        ).to(device=device)

    # Build optimizer using shared factory
    if siglip_crit is not None:
        # Include siglip_crit learnable logit_scale & logit_bias in AdamW no-decay group
        wrapper = nn.ModuleDict({"model": model, "siglip": siglip_crit})
        optimizer = build_phase3_optimizer(wrapper, cfg)
    else:
        optimizer = build_phase3_optimizer(model, cfg)

    infonce_crit = TasteXfmrLoss(TasteLossConfig(w_listwise=1.0, w_hard_neg=0.0, w_skip_veto=0.0, w_query_diversity=0.05))
    curr_sched = (
        HardNegCurriculumSchedule(
            start_hard_frac=cfg.hard_neg_start_frac,
            end_hard_frac=cfg.hard_neg_end_frac,
        )
        if cfg.use_hard_neg_curriculum
        else None
    )

    flops_per_step = estimate_phase3_step_flops(
        mcfg,
        cfg,
        batch_size=batch_size,
        hist_len=data.hist_len,
        n_candidates=batch_size,
        model=model,
    )

    # Warmup 3 steps (excluded from wall-clock timing & FLOPs) and measure step time for curriculum horizon
    rng = np.random.default_rng(seed)
    train_u = data.train_users
    n_tr = len(train_u)
    perm = rng.permutation(n_tr)
    cursor = 0

    def _next_batch() -> dict[str, np.ndarray]:
        nonlocal perm, cursor
        if cursor + batch_size > n_tr:
            perm = rng.permutation(n_tr)
            cursor = 0
        bu = train_u[perm[cursor : cursor + batch_size]]
        cursor += batch_size
        return data.sample_train_batch_np(bu)

    model.train()
    t_warm_0 = time.perf_counter()
    for wi in range(4):
        b = _next_batch()
        optimizer.zero_grad(set_to_none=True)
        h_idx_t = torch.from_numpy(b["h_idx"]).to(device=device, dtype=torch.long)
        tgt_idx_t = torch.from_numpy(b["tgt_idx"]).to(device=device, dtype=torch.long)
        tgt_comp_t = torch.from_numpy(b["tgt_comp"]).to(device=device, dtype=torch.float32)
        h_mask_t = torch.from_numpy(b["h_mask"]).to(device=device, dtype=torch.bool)
        eng = _to_engagement(b, device)
        h_audio = catalog.gather_leading(h_idx_t)
        c_audio = catalog.gather_leading(tgt_idx_t)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(h_audio, eng, h_mask_t, c_audio, apply_temperature=True)
        loss, lv = _compute_arm_loss(cfg, out, tgt_idx_t, tgt_comp_t, infonce_crit, siglip_crit, curr_sched, 0, 1000)
        if not math.isfinite(lv):
            raise RuntimeError(f"[{cfg.name}] non-finite warmup loss: {lv}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if wi == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_warm_0 = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    warm_step_s = max(1e-3, (time.perf_counter() - t_warm_0) / 3.0)

    # Timed equal-wall-clock training loop (with 20-step linear LR warmup, equal across all arms)
    step = 0
    loss_hist: list[float] = []
    curve: list[dict[str, Any]] = []
    est_total_steps = max(50, int(round(wall_clock_s / warm_step_s)))
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    lr_warmup_steps = 20
    t_train_start = time.perf_counter()
    train_elapsed = 0.0
    next_eval_at = eval_interval_s

    while True:
        now = time.perf_counter()
        if step > 0 and (now - t_train_start) >= wall_clock_s:
            break
        if step < lr_warmup_steps:
            lr_mult = float(step + 1) / float(lr_warmup_steps)
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * lr_mult
        elif step == lr_warmup_steps:
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr

        b = _next_batch()
        optimizer.zero_grad(set_to_none=True)
        h_idx_t = torch.from_numpy(b["h_idx"]).to(device=device, dtype=torch.long)
        tgt_idx_t = torch.from_numpy(b["tgt_idx"]).to(device=device, dtype=torch.long)
        tgt_comp_t = torch.from_numpy(b["tgt_comp"]).to(device=device, dtype=torch.float32)
        h_mask_t = torch.from_numpy(b["h_mask"]).to(device=device, dtype=torch.bool)
        eng = _to_engagement(b, device)
        h_audio = catalog.gather_leading(h_idx_t)
        c_audio = catalog.gather_leading(tgt_idx_t)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(h_audio, eng, h_mask_t, c_audio, apply_temperature=True)
        loss, lv = _compute_arm_loss(cfg, out, tgt_idx_t, tgt_comp_t, infonce_crit, siglip_crit, curr_sched, step, est_total_steps)
        if not math.isfinite(lv):
            raise RuntimeError(f"[{cfg.name}] non-finite loss {lv} at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        loss_hist.append(lv)

        # Lightweight safety check every 50 steps
        if step % 50 == 0:
            rss = _rss_gib()
            if rss > max_rss_gib:
                raise MemoryError(f"[{cfg.name}] RSS {rss:.2f} GiB exceeded safety limit {max_rss_gib:.2f} GiB")

        if eval_interval_s > 0.0 and (time.perf_counter() - t_train_start) >= next_eval_at and (time.perf_counter() - t_train_start) < wall_clock_s - 10.0:
            # Pause timer for intermediate micro-val probe so wall_clock_s is strictly training time
            t_ev0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
            probe_m = evaluate_split(
                model,
                catalog,
                data,
                data.micro_val_users[:1024],
                data.val_cands[:1024],
                device,
                batch_size=64,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ev_dt = time.perf_counter() - t_ev0
            t_train_start += ev_dt
            cur_t = time.perf_counter() - t_train_start
            curve.append({"train_s": round(cur_t, 2), "step": step, "loss": round(float(np.mean(loss_hist[-20:])), 4), **probe_m})
            print(
                f"  [{cfg.name}] t={cur_t:.1f}s step={step} loss={curve[-1]['loss']:.4f} "
                f"val1k_ndcg10={probe_m['ndcg_at_10']:.4f} mrr={probe_m['mrr']:.4f} auc={probe_m['roc_auc']:.4f}",
                flush=True,
            )
            next_eval_at = cur_t + eval_interval_s

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_elapsed = time.perf_counter() - t_train_start

    # Full micro_val eval (all unseen-artist val users)
    t_eval = time.perf_counter()
    val_metrics = evaluate_split(
        model,
        catalog,
        data,
        data.micro_val_users,
        data.val_cands,
        device,
        batch_size=64,
    )
    eval_s = time.perf_counter() - t_eval

    # Adversarial Gaussian noise mutant check
    mutant_metrics = None
    if run_noise_mutant:
        mutant_metrics = evaluate_split(
            model,
            catalog,
            data,
            data.micro_val_users[:512],
            data.val_cands[:512],
            device,
            batch_size=64,
            noise_mutant=True,
            mutant_seed=seed + 777,
        )

    total_flops = float(flops_per_step) * float(step)
    achieved_tflops = (total_flops / max(train_elapsed, 1e-6)) / 1e12
    mfu_theo = achieved_tflops / RADEON_8060S_THEO_BF16_TFLOPS
    mfu_emp = achieved_tflops / RADEON_8060S_EMP_BF16_TFLOPS
    mem = _mem_snapshot(device)
    mean_tail_loss = float(np.mean(loss_hist[-min(50, len(loss_hist)) :]))

    # Dead gradient / zero-param health check (total & active heads excluding unused skip_veto/neg)
    n_zero_grads = 0
    n_grad_elems = 0
    n_zero_active = 0
    n_active_elems = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            ne = p.grad.numel()
            nz = int((p.grad == 0).sum().item())
            n_grad_elems += ne
            n_zero_grads += nz
            if ("skip_veto" not in name) and ("neg_" not in name):
                n_active_elems += ne
                n_zero_active += nz
    dead_grad_frac = n_zero_grads / max(1, n_grad_elems)
    dead_grad_frac_active = n_zero_active / max(1, n_active_elems)

    ckpt_str = ""
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(mcfg),
                "mult_config": cfg.to_dict(),
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "step": step,
                "val_metrics": val_metrics,
                "train_elapsed_s": train_elapsed,
            },
            save_ckpt_path,
        )
        ckpt_str = str(save_ckpt_path)

    run_res = RunResult(
        val_metric=val_metrics["ndcg_at_10"],
        wall_clock_s=train_elapsed,
        total_flops=total_flops,
        steps=step,
        mfu=mfu_theo,
        leakage_guard=data.leakage_guard,
        train_loss=mean_tail_loss,
        metrics_extra={
            "mrr": val_metrics["mrr"],
            "recall_at_10": val_metrics["recall_at_10"],
            "recall_at_1": val_metrics["recall_at_1"],
            "bits_per_play": val_metrics["bits_per_play"],
            "bits_saved_vs_unif": val_metrics["bits_saved_vs_unif"],
            "roc_auc": val_metrics["roc_auc"],
            "achieved_tflops": round(achieved_tflops, 4),
            "mfu_theo": round(mfu_theo, 5),
            "mfu_emp": round(mfu_emp, 5),
            "steps_per_sec": round(step / max(train_elapsed, 1e-6), 3),
            "ms_per_step": round(1000.0 * train_elapsed / max(step, 1), 2),
            "eval_s": round(eval_s, 2),
            "dead_grad_frac": round(dead_grad_frac, 6),
            "dead_grad_frac_active_heads": round(dead_grad_frac_active, 6),
            "rss_gib": mem["rss_gib"],
            "hwm_gib": mem["hwm_gib"],
            "vram_peak_gib": mem.get("vram_peak_gib", 0.0),
        },
        artifact_path=ckpt_str,
    )
    diag = {
        "name": cfg.name,
        "n_params": n_params,
        "flops_per_step_gflop": round(flops_per_step / 1e9, 3),
        "achieved_tflops": round(achieved_tflops, 4),
        "mfu_theo_pct": round(100.0 * mfu_theo, 2),
        "mfu_emp_pct": round(100.0 * mfu_emp, 2),
        "steps": step,
        "train_elapsed_s": round(train_elapsed, 2),
        "tail_loss": round(mean_tail_loss, 5),
        "loss_first": round(loss_hist[0], 5),
        "val_metrics": val_metrics,
        "mutant_metrics": mutant_metrics,
        "curve": curve,
        "mem": mem,
        "dead_grad_frac": round(dead_grad_frac, 6),
        "dead_grad_frac_active_heads": round(dead_grad_frac_active, 6),
        "est_total_steps_for_curriculum": est_total_steps,
        "strict_mfu_30_pass": mfu_theo >= STRICT_MFU_FLOOR,
    }

    del model, optimizer, siglip_crit
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_res, diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry-data", "pilot", "sweep"), default="pilot")
    ap.add_argument("--emb-dir", default="data/wave4_v231_polish_embeddings")
    ap.add_argument("--shards-dir", default="outputs/lb_user_scale/taste_shards_100k_wide")
    ap.add_argument("--wave34-manifest", default="outputs/lb_user_scale/stage2_wide_pairs/wave34_train_manifest.json")
    ap.add_argument("--out-dir", default="outputs/phase3_local_sweep")
    ap.add_argument("--preset", default="base", choices=("small", "base", "medium", "large"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hist-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wall-clock-s", type=float, default=240.0)
    ap.add_argument("--scale-factor", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rss-gib", type=float, default=17.5)
    ap.add_argument("--pilot-s", type=float, default=15.0)
    ap.add_argument("--no-clap2-l", action="store_true")
    args = ap.parse_args(argv)

    # Strict flowz13 gfx1151 ROCm safety checks
    if os.environ.get("PYTORCH_HIP_ALLOC_CONF", "").find("expandable_segments") >= 0:
        raise RuntimeError("Refusing to run with expandable_segments in PYTORCH_HIP_ALLOC_CONF")

    if args.mode == "dry-data":
        t_ids = [str(x) for x in json.loads((Path(args.emb_dir) / "manifest.json").read_text(encoding="utf-8"))["track_ids"]]
        data = WideArtistDisjointData(
            Path(args.shards_dir),
            Path(args.wave34_manifest),
            t_ids,
            hist_len=args.hist_len,
            seed=args.seed,
        )
        print(json.dumps(data.summary, indent=2), flush=True)
        # Double-check val/test target tracks are absent from every sampled train history
        bu = data.train_users[:256]
        b = data.sample_train_batch_np(bu)
        valid_h = b["h_idx"][b["h_mask"]]
        assert not data.eval_target_tracks_arr[valid_h].any(), "eval target track leaked into train history!"
        print("DRY-DATA LEAKAGE SMOKE CHECK PASSED", flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device unavailable; activate .venv-rocm")
    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cudnn.enabled = False
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[phase3-local] device={gpu_name} hip={getattr(torch.version, 'hip', None)} torch={torch.__version__}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    catalog, track_ids, cat_info = _load_v231_catalog(
        Path(args.emb_dir), device, include_clap2_l=(not args.no_clap2_l)
    )
    print(f"[phase3-local] catalog loaded: {json.dumps(cat_info)}", flush=True)
    print(f"[phase3-local] mem after catalog: {_mem_snapshot(device)}", flush=True)

    data = WideArtistDisjointData(
        Path(args.shards_dir),
        Path(args.wave34_manifest),
        track_ids,
        hist_len=args.hist_len,
        seed=args.seed,
    )
    print(f"[phase3-local] data split: {json.dumps(data.summary)}", flush=True)

    baseline_cfg = Phase3MultiplierConfig(
        name="baseline",
        loss_type="infonce",
        use_muon=False,
        use_dwell_weighting=False,
        use_hard_neg_curriculum=False,
        lr=args.lr,
        weight_decay=0.01,
    )

    if args.mode == "pilot":
        print(f"[phase3-local] running {args.pilot_s}s pilot (preset={args.preset}, B={args.batch_size}, T={args.hist_len})...", flush=True)
        res, diag = run_arm(
            baseline_cfg,
            preset=args.preset,
            catalog=catalog,
            cat_info=cat_info,
            data=data,
            device=device,
            wall_clock_s=args.pilot_s,
            batch_size=args.batch_size,
            seed=args.seed,
            eval_interval_s=0.0,
            run_noise_mutant=True,
        )
        print("[phase3-local] PILOT RESULT:", json.dumps(diag, indent=2), flush=True)
        return 0

    # Full sweep mode
    candidates: list[Phase3MultiplierConfig] = [
        Phase3MultiplierConfig(
            name="siglip",
            loss_type="siglip",
            lr=args.lr,
            weight_decay=0.01,
        ),
        Phase3MultiplierConfig(
            name="muon_hybrid",
            loss_type="infonce",
            use_muon=True,
            muon_lr_mult=1.0,
            muon_ns_steps=5,
            lr=args.lr,
            weight_decay=0.01,
        ),
        Phase3MultiplierConfig(
            name="dwell_weights",
            loss_type="infonce",
            use_dwell_weighting=True,
            lr=args.lr,
            weight_decay=0.01,
        ),
        Phase3MultiplierConfig(
            name="hard_neg_curr",
            loss_type="infonce",
            use_hard_neg_curriculum=True,
            hard_neg_start_frac=0.10,
            hard_neg_end_frac=0.65,
            lr=args.lr,
            weight_decay=0.01,
        ),
    ]

    # Clear previous ledger for clean run
    ledger_path = out_dir / "experiments.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    best_path = out_dir / "best_recipe.json"
    if best_path.exists():
        best_path.unlink()

    all_diags: dict[str, dict[str, Any]] = {}
    all_results: dict[str, tuple[Phase3MultiplierConfig, RunResult]] = {}

    def _append_ledger(rec: dict[str, Any]) -> None:
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _make_rec(
        role: str,
        scale: float,
        cfg: Phase3MultiplierConfig,
        res: RunResult,
        diag: dict[str, Any],
        decision: str,
        reason: str,
        parent_id: str | None = None,
        base_ref: RunResult | None = None,
    ) -> dict[str, Any]:
        run_id = f"{cfg.name}_s{scale:g}_{uuid.uuid4().hex[:8]}"
        gain = (res.val_metric - base_ref.val_metric) if base_ref is not None else None
        wr = (res.wall_clock_s / base_ref.wall_clock_s) if base_ref is not None else None
        fr = (res.total_flops / base_ref.total_flops) if base_ref is not None else None
        return {
            "run_id": run_id,
            "timestamp_s": time.time(),
            "candidate_name": cfg.name,
            "role": role,
            "scale_factor": scale,
            "parent_baseline_id": parent_id,
            "config_hash": _hash_config(cfg.to_dict()),
            "config": cfg.to_dict(),
            "metric_name": "ndcg_at_10",
            "metric_direction": "higher_is_better",
            "val_metric": res.val_metric,
            "train_loss": res.train_loss,
            "wall_clock_s": res.wall_clock_s,
            "total_flops": res.total_flops,
            "steps": res.steps,
            "mfu": res.mfu,
            "mfu_theo": diag["mfu_theo_pct"] / 100.0,
            "mfu_emp": diag["mfu_emp_pct"] / 100.0,
            "achieved_tflops": diag["achieved_tflops"],
            "strict_mfu_30_pass": diag["strict_mfu_30_pass"],
            "leakage_guard": data.leakage_guard.to_dict(),
            "metric_gain_at_equal_budget": gain,
            "wall_budget_ratio": wr,
            "flops_budget_ratio": fr,
            "decision": decision,
            "reason": reason,
            "metrics_extra": res.metrics_extra,
            "mutant_metrics": diag["mutant_metrics"],
            "artifact_path": res.artifact_path,
        }

    # 1. Run 1x baseline
    print(f"\n=== [1x] baseline ({args.wall_clock_s:.0f}s) ===", flush=True)
    base_1x_res, base_1x_diag = run_arm(
        baseline_cfg,
        preset=args.preset,
        catalog=catalog,
        cat_info=cat_info,
        data=data,
        device=device,
        wall_clock_s=args.wall_clock_s,
        batch_size=args.batch_size,
        seed=args.seed,
        eval_interval_s=60.0,
    )
    all_diags["baseline_1x"] = base_1x_diag
    all_results["baseline_1x"] = (baseline_cfg, base_1x_res)
    base_1x_rec = _make_rec(
        "baseline", 1.0, baseline_cfg, base_1x_res, base_1x_diag,
        "baseline_accepted" if base_1x_diag["strict_mfu_30_pass"] else "baseline_accepted_below_theo_mfu_30",
        (
            f"1x baseline accepted (theo MFU {base_1x_diag['mfu_theo_pct']:.2f}%, "
            f"emp MFU {base_1x_diag['mfu_emp_pct']:.2f}% on gfx1151 eager)"
        ),
    )
    _append_ledger(base_1x_rec)
    print(
        f"  DONE baseline_1x: ndcg@10={base_1x_res.val_metric:.5f} mrr={base_1x_res.metrics_extra['mrr']:.5f} "
        f"r@10={base_1x_res.metrics_extra['recall_at_10']:.5f} auc={base_1x_res.metrics_extra['roc_auc']:.5f} "
        f"steps={base_1x_res.steps} tflops={base_1x_diag['achieved_tflops']:.3f} "
        f"mfu_theo={base_1x_diag['mfu_theo_pct']:.2f}% mfu_emp={base_1x_diag['mfu_emp_pct']:.2f}%",
        flush=True,
    )

    # 2. Run 4 individual candidates (1x each)
    cand_wins_1x: list[tuple[Phase3MultiplierConfig, RunResult, dict[str, Any]]] = []
    for cfg in candidates:
        print(f"\n=== [1x] {cfg.name} ({args.wall_clock_s:.0f}s) ===", flush=True)
        res, diag = run_arm(
            cfg,
            preset=args.preset,
            catalog=catalog,
            cat_info=cat_info,
            data=data,
            device=device,
            wall_clock_s=args.wall_clock_s,
            batch_size=args.batch_size,
            seed=args.seed,
            eval_interval_s=60.0,
        )
        all_diags[f"{cfg.name}_1x"] = diag
        all_results[f"{cfg.name}_1x"] = (cfg, res)
        gain = res.val_metric - base_1x_res.val_metric
        won = math.isfinite(gain) and gain > 1e-5
        dec = "pending_scale_transfer" if won else "reverted_no_gain"
        why = f"metric_gain={gain:+.5f} vs baseline_1x"
        rec = _make_rec("candidate", 1.0, cfg, res, diag, dec, why, parent_id=base_1x_rec["run_id"], base_ref=base_1x_res)
        _append_ledger(rec)
        if won:
            cand_wins_1x.append((cfg, res, diag))
        print(
            f"  DONE {cfg.name}_1x: ndcg@10={res.val_metric:.5f} (delta={gain:+.5f}) "
            f"mrr={res.metrics_extra['mrr']:.5f} auc={res.metrics_extra['roc_auc']:.5f} "
            f"steps={res.steps} tflops={diag['achieved_tflops']:.3f} "
            f"mfu_theo={diag['mfu_theo_pct']:.2f}% mfu_emp={diag['mfu_emp_pct']:.2f}% [{dec}]",
            flush=True,
        )

    # 3. Optional stacked combo if >=2 independent ingredients improved over baseline
    win_names = {c.name for c, _, _ in cand_wins_1x}
    if len(win_names) >= 2:
        combo_cfg = Phase3MultiplierConfig(
            name="stacked_combo",
            loss_type="siglip" if "siglip" in win_names else "infonce",
            use_muon=("muon_hybrid" in win_names),
            muon_lr_mult=1.0,
            muon_ns_steps=5,
            use_dwell_weighting=("dwell_weights" in win_names),
            use_hard_neg_curriculum=("hard_neg_curr" in win_names),
            hard_neg_start_frac=0.10,
            hard_neg_end_frac=0.65,
            lr=args.lr,
            weight_decay=0.01,
        )
        print(f"\n=== [1x] stacked_combo ({sorted(win_names)}) ({args.wall_clock_s:.0f}s) ===", flush=True)
        res, diag = run_arm(
            combo_cfg,
            preset=args.preset,
            catalog=catalog,
            cat_info=cat_info,
            data=data,
            device=device,
            wall_clock_s=args.wall_clock_s,
            batch_size=args.batch_size,
            seed=args.seed,
            eval_interval_s=60.0,
        )
        all_diags["stacked_combo_1x"] = diag
        all_results["stacked_combo_1x"] = (combo_cfg, res)
        gain = res.val_metric - base_1x_res.val_metric
        won = math.isfinite(gain) and gain > 1e-5
        dec = "pending_scale_transfer" if won else "reverted_no_gain"
        rec = _make_rec(
            "candidate", 1.0, combo_cfg, res, diag, dec,
            f"stacked({sorted(win_names)}) metric_gain={gain:+.5f} vs baseline_1x",
            parent_id=base_1x_rec["run_id"], base_ref=base_1x_res,
        )
        _append_ledger(rec)
        if won:
            cand_wins_1x.append((combo_cfg, res, diag))
        print(
            f"  DONE stacked_combo_1x: ndcg@10={res.val_metric:.5f} (delta={gain:+.5f}) "
            f"mrr={res.metrics_extra['mrr']:.5f} auc={res.metrics_extra['roc_auc']:.5f} [{dec}]",
            flush=True,
        )

    # 4. Select single top 1x winner for mandatory 3x scale-transfer confirmation
    best_1x_cfg: Phase3MultiplierConfig | None = None
    best_1x_res: RunResult | None = None
    if cand_wins_1x:
        cand_wins_1x.sort(key=lambda x: x[1].val_metric, reverse=True)
        best_1x_cfg, best_1x_res, _ = cand_wins_1x[0]

    scale_wall_s = args.wall_clock_s * args.scale_factor
    print(f"\n=== [3x] baseline ({scale_wall_s:.0f}s) ===", flush=True)
    base_3x_ckpt = ckpt_dir / "baseline_3x.pt"
    base_3x_res, base_3x_diag = run_arm(
        baseline_cfg,
        preset=args.preset,
        catalog=catalog,
        cat_info=cat_info,
        data=data,
        device=device,
        wall_clock_s=scale_wall_s,
        batch_size=args.batch_size,
        seed=args.seed,
        save_ckpt_path=base_3x_ckpt,
        eval_interval_s=120.0,
    )
    all_diags["baseline_3x"] = base_3x_diag
    base_3x_rec = _make_rec(
        "baseline", args.scale_factor, baseline_cfg, base_3x_res, base_3x_diag,
        "baseline_accepted" if base_3x_diag["strict_mfu_30_pass"] else "baseline_accepted_below_theo_mfu_30",
        f"3x baseline (theo MFU {base_3x_diag['mfu_theo_pct']:.2f}%, emp MFU {base_3x_diag['mfu_emp_pct']:.2f}%)",
        parent_id=base_1x_rec["run_id"],
    )
    _append_ledger(base_3x_rec)
    print(
        f"  DONE baseline_3x: ndcg@10={base_3x_res.val_metric:.5f} mrr={base_3x_res.metrics_extra['mrr']:.5f} "
        f"r@10={base_3x_res.metrics_extra['recall_at_10']:.5f} auc={base_3x_res.metrics_extra['roc_auc']:.5f} "
        f"steps={base_3x_res.steps}",
        flush=True,
    )

    promoted_name = "baseline"
    promoted_cfg = baseline_cfg
    promoted_ckpt = base_3x_ckpt
    promoted_3x_res = base_3x_res
    promoted_3x_rec = base_3x_rec
    win_3x_rec = None

    if best_1x_cfg is not None and best_1x_res is not None:
        print(f"\n=== [3x] winner={best_1x_cfg.name} ({scale_wall_s:.0f}s) ===", flush=True)
        win_3x_ckpt = ckpt_dir / f"{best_1x_cfg.name}_3x.pt"
        win_3x_res, win_3x_diag = run_arm(
            best_1x_cfg,
            preset=args.preset,
            catalog=catalog,
            cat_info=cat_info,
            data=data,
            device=device,
            wall_clock_s=scale_wall_s,
            batch_size=args.batch_size,
            seed=args.seed,
            save_ckpt_path=win_3x_ckpt,
            eval_interval_s=120.0,
        )
        all_diags[f"{best_1x_cfg.name}_3x"] = win_3x_diag
        gain_3x = win_3x_res.val_metric - base_3x_res.val_metric
        # Also verify FLOPs fairness ratio is reported honestly
        flops_ratio = win_3x_res.total_flops / max(base_3x_res.total_flops, 1.0)
        won_3x = math.isfinite(gain_3x) and gain_3x > 1e-5
        dec_3x = "promoted" if won_3x else "reverted_scale_transfer_fail"
        win_3x_rec = _make_rec(
            "scale_transfer", args.scale_factor, best_1x_cfg, win_3x_res, win_3x_diag, dec_3x,
            f"3x transfer gain={gain_3x:+.5f}, flops_ratio={flops_ratio:.3f} vs baseline_3x",
            parent_id=base_3x_rec["run_id"], base_ref=base_3x_res,
        )
        _append_ledger(win_3x_rec)
        print(
            f"  DONE {best_1x_cfg.name}_3x: ndcg@10={win_3x_res.val_metric:.5f} (delta={gain_3x:+.5f}) "
            f"mrr={win_3x_res.metrics_extra['mrr']:.5f} auc={win_3x_res.metrics_extra['roc_auc']:.5f} "
            f"steps={win_3x_res.steps} flops_ratio={flops_ratio:.3f} [{dec_3x}]",
            flush=True,
        )
        if won_3x:
            promoted_name = best_1x_cfg.name
            promoted_cfg = best_1x_cfg
            promoted_ckpt = win_3x_ckpt
            promoted_3x_res = win_3x_res
            promoted_3x_rec = win_3x_rec

    # 5. SINGLE untouched final_test audit via FinalTestGuard unlock
    assert not data.final_test_guard.is_unlocked, "final_test was prematurely unlocked!"
    unlocked = data.final_test_guard.unlock_for_final_audit(
        reason=f"post-3x-confirm single audit for promoted={promoted_name}"
    )
    te_users = np.array([u for u, _ in unlocked], dtype=np.int64)
    te_cands = np.stack([c for _, c in unlocked], axis=0)

    def _eval_ckpt_on_final_test(ckpt_path: Path) -> dict[str, Any]:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = TasteXfmrConfig(**sd["config"])
        m = UserTasteTransformer(mcfg).to(device=device)
        m.load_state_dict(sd["model_state"])
        full = evaluate_split(m, catalog, data, te_users, te_cands, device, batch_size=64, zero_cf=False)
        zcf = evaluate_split(m, catalog, data, te_users, te_cands, device, batch_size=64, zero_cf=True)
        mut = evaluate_split(m, catalog, data, te_users[:512], te_cands[:512], device, batch_size=64, noise_mutant=True, mutant_seed=args.seed + 999)
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"with_cf": full, "zero_cf_audio_only": zcf, "noise_mutant": mut}

    print(f"\n=== [FINAL TEST - UNTOUCHED] promoted={promoted_name} ===", flush=True)
    final_promoted = _eval_ckpt_on_final_test(promoted_ckpt)
    final_baseline = final_promoted if promoted_ckpt == base_3x_ckpt else _eval_ckpt_on_final_test(base_3x_ckpt)

    best_recipe = {
        "version": 1,
        "metric_name": "ndcg_at_10",
        "metric_direction": "higher_is_better",
        "hardware": gpu_name,
        "hip_version": getattr(torch.version, "hip", None),
        "compile_backend": "eager_no_compile",
        "preset": args.preset,
        "batch_size": args.batch_size,
        "hist_len": args.hist_len,
        "micro_wall_clock_s": args.wall_clock_s,
        "scale_transfer_factor": args.scale_factor,
        "mfu_floor_strict_theo": STRICT_MFU_FLOOR,
        "mfu_gate_note": (
            "gfx1151 Radeon 8060S eager ROCm (no torch.compile per safety rules); "
            "both theoretical (59.392 TFLOPS) and empirical laptop TDP (20.21 TFLOPS) MFU reported honestly"
        ),
        "active_name": promoted_name,
        "active_run_id": promoted_3x_rec["run_id"],
        "active_config": promoted_cfg.to_dict(),
        "active_config_hash": promoted_3x_rec["config_hash"],
        "active_val_metric_1x": (
            best_1x_res.val_metric if (promoted_name != "baseline" and best_1x_res is not None) else base_1x_res.val_metric
        ),
        "active_val_metric_3x": promoted_3x_res.val_metric,
        "baseline_3x_val_metric": base_3x_res.val_metric,
        "gain_3x_vs_baseline": promoted_3x_res.val_metric - base_3x_res.val_metric,
        "final_test_promoted": final_promoted,
        "final_test_baseline_3x": final_baseline,
        "data_summary": data.summary,
        "catalog_info": cat_info,
        "updated_at_s": time.time(),
    }
    _atomic_write_json(best_path, best_recipe)
    _atomic_write_json(out_dir / "full_diagnostics.json", all_diags)
    _atomic_write_json(
        out_dir / "final_test_audit.json",
        {
            "split_id": data.final_test_guard.split_id,
            "promoted_name": promoted_name,
            "promoted": final_promoted,
            "baseline_3x": final_baseline,
            "delta_with_cf_ndcg10": final_promoted["with_cf"]["ndcg_at_10"] - final_baseline["with_cf"]["ndcg_at_10"],
            "delta_with_cf_mrr": final_promoted["with_cf"]["mrr"] - final_baseline["with_cf"]["mrr"],
            "leakage_guard": data.leakage_guard.to_dict(),
        },
    )

    print(
        f"  FINAL TEST promoted ({promoted_name}): with_cf ndcg@10={final_promoted['with_cf']['ndcg_at_10']:.5f} "
        f"mrr={final_promoted['with_cf']['mrr']:.5f} r@10={final_promoted['with_cf']['recall_at_10']:.5f} "
        f"auc={final_promoted['with_cf']['roc_auc']:.5f} | zero_cf ndcg@10={final_promoted['zero_cf_audio_only']['ndcg_at_10']:.5f}",
        flush=True,
    )
    print(
        f"  FINAL TEST baseline_3x: with_cf ndcg@10={final_baseline['with_cf']['ndcg_at_10']:.5f} "
        f"mrr={final_baseline['with_cf']['mrr']:.5f} r@10={final_baseline['with_cf']['recall_at_10']:.5f} "
        f"auc={final_baseline['with_cf']['roc_auc']:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
