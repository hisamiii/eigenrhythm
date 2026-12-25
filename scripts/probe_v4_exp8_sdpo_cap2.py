#!/usr/bin/env python3
"""$0 CU CPU Offline Falsification Probe for V4 Experiment 8 (`S-DPO` + `DRPO` + `Soft-Cap2`).

Evaluates on existing on-disk `bench_p6` and `ug1k` Stage-1/Stage-2 candidate pools
(100% CPU-only, `?mode=ro` SQLite via `eval_harness`, ZERO access to `final_test`):
  1. Inference `Soft-Cap2` artist-repeat decay (`pen=0.35` and val-tuned `pen`) vs greedy `cap=2`
     on both Stage-1 and Stage-2 score matrices.
  2. Post-training fine-tuning (`S-DPO + DRPO + Soft-Cap2`, `S-DPO only`, `DRPO only`,
     `S-DPO + DRPO uncapped`) on lightweight Linear (44 params) and MLP (~4.2k params)
     post-ranker heads initialized from a converged `fast_cap_feasible_lambdarank_loss` reference
     (`pi_ref`), plus matched-compute LambdaRank continuation and from-scratch controls.
  3. Full `eval_harness.py` evaluation + all 4 mandatory `run_hard_gates` (`zero_leakage`,
     `depth_variance_flat`, `beats_placebo_and_null`, `neural_health`) + exact FM-3 / FM-9
     sticky-hit eviction counts.

Ruthless falsification rule: any component that fails to beat greedy `cap=2` or
`fast_cap_feasible_lambdarank_loss` (or fails Gate 2/3/4) is explicitly flagged `KILL`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys
import time
from typing import Any

# Enforce CPU-only and avoid OpenMP spin-wait contention under shared-host load
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

from eigenrhythm.bench.bench_1k_p6 import load_catalog_meta_and_genres, sample_stratified_1k_users
from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    HardGateViolation,
    Stage2RankerPlugin,
    _cap_feasible_ndcg20,
    _remap_cand_arts,
    _resolve_full_scores,
    _unseen_pools,
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_neural_health,
    assert_zero_leakage,
    eval_bench_p6,
    eval_bench_ug1k,
    measure_latency_ms,
    verify_p6_cache_alignment,
)
from eigenrhythm.bench.eval_suite import bootstrap_ci, fast_roc_auc, make_cold_artist_split
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids,
    compute_top_k_diversity,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_apis import make_zero_play_holdout
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
from eigenrhythm.model.phase8_wave1 import WAVE1_CF_FEATURE_INDICES
from eigenrhythm.model.phase8_wave2 import (
    _eval_val_ndcg20_fast,
    build_phase8_wave2_param_groups,
    fast_cap_feasible_lambdarank_loss,
    predict_stage2_ranker,
    resolve_data_dir,
    train_stage2_ranker,
)
from eigenrhythm.v4.sdpo_drpo import (
    V4SDPODRPOConfig,
    V4SDPODRPOLoss,
    V4SDPODRPOTrainerStep,
    count_cap_evicted_hits,
    relevance_to_engagement_tiers,
    select_top_k_soft_cap,
)


# ---------------------------------------------------------------------------
# Lightweight Post-Ranker Heads (Linear + Residual MLP)
# ---------------------------------------------------------------------------


class LightweightLinearRanker(nn.Module):
    """Lightweight residual linear post-ranker (`stage1_z + w^T x`, 44 trainable params)."""

    def __init__(self, in_dim: int, *, stage1_col_idx: int = 0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.stage1_col_idx = int(stage1_col_idx)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage1_skip * x[:, :, self.stage1_col_idx] + self.lin(x).squeeze(-1)


class LightweightMLPRanker(nn.Module):
    """Lightweight residual MLP post-ranker (`GloP`-style, ~4.2k params, fast CPU)."""

    def __init__(self, in_dim: int, *, hidden_dim: int = 64, dropout: float = 0.20, stage1_col_idx: int = 0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.stage1_col_idx = int(stage1_col_idx)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + self.mlp(x).squeeze(-1)
        )


# ---------------------------------------------------------------------------
# Helpers: Cache Splits, On-Policy Top-K Selection, S-DPO/DRPO Fine-Tuning
# ---------------------------------------------------------------------------


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _load_p6_context_lean(dd: Path) -> dict[str, Any]:
    """Memory-lean read-only `bench_p6` context (exact parity with `load_p6_context`, reads only needed NPZ keys)."""
    bdir, w1, w2 = dd / "bench_p6", dd / "phase8_wave1", dd / "phase8_wave2"
    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bdir)
    if len(cat_meta) == len(pack.track_artist_id):
        arts = canonicalize_entity_artist_ids(
            np.asarray(pack.track_artist_id, dtype=np.int64),
            artist_mbids=[m.get("artist_mbid") for m in cat_meta],
            deezer_track_ids=[m.get("deezer_track_id") for m in cat_meta],
        )
    else:
        arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz",
        pack.held_r6_indices,
        seed=2026,
        track_artist_id_override=arts,
    )
    with np.load(bdir / "bench_1k_cache" / "ext_lb_train_40k.npz", allow_pickle=False) as d:
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
        ext_40k_eval_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64) if "eval_orig_ids" in d.files else None
        ext_40k_train_ids = np.asarray(d["train_orig_ids"], dtype=np.int64) if "train_orig_ids" in d.files else None
    with np.load(w1 / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
        neutral /= np.linalg.norm(neutral, axis=1, keepdims=True) + 1e-8
    with np.load(w2 / "p6_s1_cache.npz", allow_pickle=False) as s1_f:
        s1_keys = [k for k in ("base_s1_eval", "base_s1_r6", "eval_orig_ids") if k in s1_f.files]
        s1 = {k: np.asarray(s1_f[k]) for k in s1_keys}
    with np.load(w2 / "p6_s2_cache.npz", allow_pickle=False) as s2_f:
        s2_keys = [k for k in ("C_te", "A_te", "X_te", "C_r6", "A_r6", "X_r6", "h_te_idx", "h_te_mask", "eval_orig_ids") if k in s2_f.files]
        s2 = {k: np.asarray(s2_f[k]) for k in s2_keys}
    verify_p6_cache_alignment(
        eval_users,
        eval_orig_ids,
        s1,
        s2,
        ext_40k_eval_orig_ids=ext_40k_eval_ids,
        ext_40k_train_orig_ids=ext_40k_train_ids,
    )
    cand_arts_te = _remap_cand_arts(s2["C_te"], s2["A_te"], arts)
    cand_arts_r6 = _remap_cand_arts(s2["C_r6"], s2["A_r6"], arts)
    return {
        "arts": arts,
        "eval_users": eval_users,
        "eval_orig_ids": eval_orig_ids,
        "plays_p6": plays_p6,
        "lt_mask": pop_p6 <= float(np.median(pop_p6[pop_p6 > 0])),
        "neutral_emb": neutral,
        "track_dom_genre": track_dom_genre,
        "held_r6": pack.held_r6_indices,
        "base_scores": s1["base_s1_eval"],
        "cand_indices": s2["C_te"],
        "X": s2["X_te"],
        "cand_arts": cand_arts_te,
        "r6_eval_ctx": {"base_scores": s1["base_s1_r6"], "cand_indices": s2["C_r6"], "X": s2["X_r6"], "cand_arts": cand_arts_r6},
    }


def _verify_ug1k_cache_alignment(
    c_splits: list[Any],
    arts: np.ndarray,
    C_c: np.ndarray,
    h_c_idx: np.ndarray | None = None,
    h_c_mask: np.ndarray | None = None,
) -> dict[str, int]:
    """Fail closed if `ug1k_s1_cache` / `ug1k_s2_cache` candidate pools leak train items or seen artists."""
    tr_in_c = 0
    seen_art_in_c = 0
    h_mis = 0
    for ui, csp in enumerate(c_splits):
        # ColdArtistSplit.train_events entries are `(timestamp, track_idx)` tuples
        tr_items = {int(idx) for _, idx in csp.train_events}
        c_row = {int(x) for x in C_c[ui].tolist() if int(x) >= 0}
        if tr_items & c_row:
            tr_in_c += 1
        row_arts = {int(arts[x]) for x in c_row if 0 <= x < len(arts)}
        if row_arts & set(int(a) for a in csp.seen_artists):
            seen_art_in_c += 1
        if h_c_idx is not None and h_c_mask is not None:
            h_items = {int(x) for x in h_c_idx[ui][h_c_mask[ui]].tolist()}
            if not h_items.issubset(tr_items):
                h_mis += 1
    if tr_in_c > 0 or seen_art_in_c > 0 or h_mis > 0:
        raise ValueError(
            f"ug1k cache misalignment (fail-closed): train_in_C={tr_in_c}/1000, "
            f"seen_art_in_C={seen_art_in_c}/1000, h_c_mismatch={h_mis}/1000"
        )
    return {"train_in_C": tr_in_c, "seen_art_in_C": seen_art_in_c, "h_c_mismatch": h_mis}


def _load_ug1k_context_lean(dd: Path, *, seed: int = 7) -> dict[str, Any]:
    """Memory-lean read-only `ug1k` context strictly aligned with Dec-13 `ug1k_s1_cache` / `ug1k_s2_cache`.

    `ug1k_s1_cache.npz` / `ug1k_s2_cache.npz` were generated prior to Audit #5 P1-6 artist alias
    canonicalization; using raw SQLite `norm_artist` IDs restores 0/1000 train/seen-artist leakage
    (verified fail-closed via `_verify_ug1k_cache_alignment`).
    """
    bdir = dd / "bench_underground_1k"
    corpus = load_ug1k_corpus(bdir, r6_seed=seed)

    # Reconstruct exact raw SQLite `norm_artist` IDs (`?mode=ro`) matching `ug1k_s1_cache.npz`
    keys = json.loads((bdir / "embeddings_v2" / "keys.json").read_text(encoding="utf-8"))
    tid_to_idx = {int(k.split(":")[1]): i for i, k in enumerate(keys)}
    con = sqlite3.connect(f"file:{(bdir / 'corpus.sqlite').resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    norm_arts = [""] * len(keys)
    try:
        for r in con.execute("SELECT track_id, norm_artist FROM catalog_tracks WHERE chunk_status = 'ok'"):
            i = tid_to_idx.get(int(r["track_id"]))
            if i is not None:
                norm_arts[i] = str(r["norm_artist"])
    finally:
        con.close()
    uniq_artists = sorted(set(norm_arts))
    art_to_id = {a: i for i, a in enumerate(uniq_artists)}
    raw_arts = np.array([art_to_id[a] for a in norm_arts], dtype=np.int64)
    raw_c_splits = [make_cold_artist_split(u.listens, raw_arts, holdout_frac=0.20, seed=42 + ui) for ui, u in enumerate(corpus["users"])]
    held_r6_set = make_zero_play_holdout(len(raw_arts), holdout_frac=0.20, seed=seed, track_artist_id=raw_arts)
    held_r6_artists = {int(raw_arts[i]) for i in held_r6_set if 0 <= i < len(raw_arts)}
    r6_test_tracks = []
    r6_seen_artists = []
    for u in corpus["users"]:
        tr_e = [(ts, idx) for ts, idx in u.listens if int(raw_arts[idx]) not in held_r6_artists]
        te_s = {idx for _, idx in u.listens if int(idx) in held_r6_set}
        r6_test_tracks.append(te_s)
        r6_seen_artists.append({int(raw_arts[idx]) for _, idx in tr_e})

    corpus = dict(corpus)
    corpus["track_artist_id"] = raw_arts
    corpus["c_splits"] = raw_c_splits
    corpus["held_r6_set"] = held_r6_set
    corpus["held_r6_arr"] = np.array(sorted(held_r6_set), dtype=np.int64)
    corpus["r6_test_tracks"] = r6_test_tracks
    corpus["r6_seen_artists"] = r6_seen_artists

    with np.load(dd / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)
    with np.load(dd / "phase8_wave2" / "ug1k_s1_cache.npz", allow_pickle=False) as s1_f:
        s1_t = np.asarray(s1_f["s1_t"], dtype=np.float32)
        s1_c = np.asarray(s1_f["s1_c"], dtype=np.float32)
        s1_r = np.asarray(s1_f["s1_r"], dtype=np.float32)
    with np.load(dd / "phase8_wave2" / "ug1k_s2_cache.npz", allow_pickle=False) as s2_f:
        C_c = np.asarray(s2_f["C_ug_c"])
        h_c_idx = np.asarray(s2_f["h_c_idx"]) if "h_c_idx" in s2_f.files else None
        h_c_mask = np.asarray(s2_f["h_c_mask"], dtype=bool) if "h_c_mask" in s2_f.files else None
        align = _verify_ug1k_cache_alignment(raw_c_splits, raw_arts, C_c, h_c_idx, h_c_mask)
        temporal_ctx = {
            "base_scores": s1_t,
            "cand_indices": np.asarray(s2_f["C_ug_t"]),
            "X": np.asarray(s2_f["X_ug_t"], dtype=np.float32),
            "cand_arts": np.asarray(s2_f["A_ug_t"]),
        }
        cold_ctx = {
            "base_scores": s1_c,
            "cand_indices": C_c,
            "X": np.asarray(s2_f["X_ug_c"], dtype=np.float32),
            "cand_arts": np.asarray(s2_f["A_ug_c"]),
        }
        r6_ctx = {
            "base_scores": s1_r,
            "cand_indices": np.asarray(s2_f["C_ug_r"]),
            "X": np.asarray(s2_f["X_ug_r"], dtype=np.float32),
            "cand_arts": np.asarray(s2_f["A_ug_r"]),
        }
    return {
        "corpus": corpus,
        "arts": raw_arts,
        "neutral_emb": neutral,
        "alignment_audit": align,
        "temporal_ctx": temporal_ctx,
        "cold_ctx": cold_ctx,
        "r6_ctx": r6_ctx,
    }


def _load_p6_s2_train_val(data_dir: Path, *, seed: int = 7) -> dict[str, np.ndarray]:
    """Load disjoint train (50/50 main + OOF) and internal val splits from `p6_s2_cache.npz` (RAM-lean)."""
    with np.load(data_dir / "phase8_wave2" / "p6_s2_cache.npz", allow_pickle=False) as d:
        X_m = np.asarray(d["X_tr_main"], dtype=np.float16)
        Y_m = np.asarray(d["Y_tr_main"], dtype=np.float32)
        A_m = np.asarray(d["A_tr_main"], dtype=np.int32)
        PA_m = np.asarray(d["PA_tr_main"], dtype=np.float32)
        IPS_m = np.asarray(d["IPS_tr_main"], dtype=np.float32)

        X_o = np.asarray(d["X_tr_oof"], dtype=np.float16)
        Y_o = np.asarray(d["Y_tr_oof"], dtype=np.float32)
        A_o = np.asarray(d["A_tr_oof"], dtype=np.int32)
        PA_o = np.asarray(d["PA_tr_oof"], dtype=np.float32)
        IPS_o = np.asarray(d["IPS_tr_oof"], dtype=np.float32)

        X_val = np.asarray(d["X_val"], dtype=np.float32)
        Y_val = np.asarray(d["Y_val"], dtype=np.float32)
        A_val = np.asarray(d["A_val"], dtype=np.int64)

    rng = np.random.default_rng(seed)
    n_half = min(len(X_m), len(X_o))
    idx_m = rng.choice(len(X_m), size=n_half, replace=False)
    idx_o = rng.choice(len(X_o), size=n_half, replace=False)
    out = {
        "X_tr": np.concatenate([X_m[idx_m], X_o[idx_o]], axis=0),
        "y_tr": np.concatenate([Y_m[idx_m], Y_o[idx_o]], axis=0),
        "cand_arts_tr": np.concatenate([A_m[idx_m], A_o[idx_o]], axis=0).astype(np.int64),
        "pure_aud_tr": np.concatenate([PA_m[idx_m], PA_o[idx_o]], axis=0),
        "ips_weights_tr": np.concatenate([IPS_m[idx_m], IPS_o[idx_o]], axis=0),
        "X_val": X_val,
        "y_val": Y_val,
        "cand_arts_val": A_val,
    }
    del X_m, X_o, Y_m, Y_o, A_m, A_o, PA_m, PA_o, IPS_m, IPS_o
    gc.collect()
    return out


def _load_ug1k_s2_train_val(data_dir: Path, *, seed: int = 7) -> dict[str, np.ndarray]:
    """Load disjoint train (50/50 main + OOF) and internal val splits from `ug1k_s2_cache.npz` (RAM-lean)."""
    with np.load(data_dir / "phase8_wave2" / "ug1k_s2_cache.npz", allow_pickle=False) as d:
        X_m = np.asarray(d["X_u_main"], dtype=np.float16)
        Y_m = np.asarray(d["Y_u_main"], dtype=np.float32)
        A_m = np.asarray(d["A_u_main"], dtype=np.int32)
        PA_m = np.asarray(d["PA_u_main"], dtype=np.float32)
        IPS_m = np.asarray(d["IPS_u_main"], dtype=np.float32)

        X_o = np.asarray(d["X_u_oof"], dtype=np.float16)
        Y_o = np.asarray(d["Y_u_oof"], dtype=np.float32)
        A_o = np.asarray(d["A_u_oof"], dtype=np.int32)
        PA_o = np.asarray(d["PA_u_oof"], dtype=np.float32)
        IPS_o = np.asarray(d["IPS_u_oof"], dtype=np.float32)

        X_val = np.asarray(d["X_u_val"], dtype=np.float32)
        Y_val = np.asarray(d["Y_u_val"], dtype=np.float32)
        A_val = np.asarray(d["A_u_val"], dtype=np.int64)

    rng = np.random.default_rng(seed)
    n_half = min(len(X_m), len(X_o))
    idx_m = rng.choice(len(X_m), size=n_half, replace=False)
    idx_o = rng.choice(len(X_o), size=n_half, replace=False)
    out = {
        "X_tr": np.concatenate([X_m[idx_m], X_o[idx_o]], axis=0),
        "y_tr": np.concatenate([Y_m[idx_m], Y_o[idx_o]], axis=0),
        "cand_arts_tr": np.concatenate([A_m[idx_m], A_o[idx_o]], axis=0).astype(np.int64),
        "pure_aud_tr": np.concatenate([PA_m[idx_m], PA_o[idx_o]], axis=0),
        "ips_weights_tr": np.concatenate([IPS_m[idx_m], IPS_o[idx_o]], axis=0),
        "X_val": X_val,
        "y_val": Y_val,
        "cand_arts_val": A_val,
    }
    del X_m, X_o, Y_m, Y_o, A_m, A_o, PA_m, PA_o, IPS_m, IPS_o
    gc.collect()
    return out


def _apply_cf_dropout_batch(
    xb: torch.Tensor,
    pab: torch.Tensor | None,
    *,
    cf_dropout_prob: float,
    valid_cf_idx: list[int],
) -> torch.Tensor:
    if cf_dropout_prob <= 0.0 or not valid_cf_idx:
        return xb
    F_dim = xb.shape[-1]
    drop_u = torch.rand(xb.shape[0], device=xb.device) < float(cf_dropout_prob)
    if not drop_u.any():
        return xb
    xb = xb.clone()
    cf_idx_t = torch.tensor(valid_cf_idx, dtype=torch.long, device=xb.device)
    keep_u = (~drop_u).view(-1, 1, 1).to(xb.dtype)
    xb[:, :, cf_idx_t] = xb[:, :, cf_idx_t] * keep_u
    if pab is not None:
        pa_d = pab[drop_u]
        xb[drop_u, :, 0] = pa_d
        xb[drop_u, :, 1] = pa_d
        if F_dim > 2:
            xb[drop_u, :, 2] = pa_d - pa_d.max(dim=1, keepdim=True).values
        if F_dim > 26:
            xb[drop_u, :, 26] = pa_d
    return xb


def _slice_on_policy_topk(
    ref_logits: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    arts: np.ndarray,
    pure_aud: np.ndarray | None,
    ips: np.ndarray | None,
    *,
    k_onpolicy: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Select each user's on-policy Top-K candidates by `ref_logits` descending (exact Exp 8 setup)."""
    U, K_tot = ref_logits.shape
    k_eff = min(int(k_onpolicy), K_tot)
    if k_eff == K_tot:
        return X, y, arts, pure_aud, ips, ref_logits
    top_idx = np.argpartition(-ref_logits, k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(U)[:, None]
    sub_sc = ref_logits[rows, top_idx]
    ord_local = np.argsort(-sub_sc, axis=1, kind="mergesort")
    idx = top_idx[rows, ord_local]
    X_s = X[rows, idx]
    y_s = y[rows, idx]
    a_s = arts[rows, idx]
    pa_s = pure_aud[rows, idx] if pure_aud is not None else None
    ips_s = ips[rows, idx] if ips is not None else None
    ref_s = ref_logits[rows, idx]
    return X_s, y_s, a_s, pa_s, ips_s, ref_s


def train_sdpo_drpo_postranker(
    init_model: nn.Module,
    train_ctx: dict[str, np.ndarray],
    *,
    cfg: V4SDPODRPOConfig,
    ref_model: nn.Module | None = None,
    k_onpolicy: int = 200,
    cf_dropout_prob: float = 0.35,
    cf_feature_indices: tuple[int, ...] = WAVE1_CF_FEATURE_INDICES,
    mult_ips_target: float = 0.35,
    audio_corr_penalty: float = 0.10,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 0.02,
    patience: int = 3,
    val_cap: int = 2,
    seed: int = 7,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fine-tune (or train from scratch) a lightweight post-ranker with `V4SDPODRPOTrainerStep`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    policy = copy.deepcopy(init_model).cpu()
    if ref_model is None:
        # From-scratch mode: anchor to Stage-1 score `x[:, :, 0]` as frozen identity reference!
        ref = LightweightLinearRanker(int(train_ctx["X_tr"].shape[-1]), stage1_col_idx=0).cpu()
    else:
        ref = copy.deepcopy(ref_model).cpu()
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    X_tr = train_ctx["X_tr"]
    y_tr = train_ctx["y_tr"]
    A_tr = train_ctx["cand_arts_tr"]
    PA_tr = train_ctx.get("pure_aud_tr")
    IPS_tr = train_ctx.get("ips_weights_tr")
    X_val = train_ctx["X_val"]
    y_val = train_ctx["y_val"]
    A_val = train_ctx["cand_arts_val"]

    has_pos = y_tr.sum(axis=1) > 0.0
    X_ok = np.asarray(X_tr[has_pos], dtype=np.float16)
    Y_ok = np.asarray(y_tr[has_pos], dtype=np.float32)
    A_ok = np.asarray(A_tr[has_pos], dtype=np.int64)
    PA_ok = np.asarray(PA_tr[has_pos], dtype=np.float32) if PA_tr is not None else None
    IPS_ok = np.asarray(IPS_tr[has_pos], dtype=np.float32) if IPS_tr is not None else None

    # Precompute frozen reference scores for on-policy Top-200 selection
    ref_logits_full = predict_stage2_ranker(ref, X_ok, cand_arts=A_ok, device="cpu")
    X_sub, Y_sub, A_sub, PA_sub, IPS_sub, _ = _slice_on_policy_topk(
        ref_logits_full, X_ok, Y_ok, A_ok, PA_ok, IPS_ok, k_onpolicy=k_onpolicy,
    )
    X_sub = np.asarray(X_sub, dtype=np.float32)
    del X_ok, ref_logits_full
    U_ok, K_sub, F_dim = X_sub.shape
    valid_cf_idx = [i for i in cf_feature_indices if 0 <= i < F_dim]

    crit = V4SDPODRPOLoss(cfg)
    step_mod = V4SDPODRPOTrainerStep(policy, ref, crit, match_eval_stochasticity=True)

    # Step-0 sanity check: verify exact KL == 0.0 when policy == ref under `.train()`!
    step_mod.train()
    step0_kl = None
    if ref_model is not None and U_ok >= 4:
        xb0 = torch.from_numpy(X_sub[:4])
        yb0 = torch.from_numpy(Y_sub[:4])
        ab0 = torch.from_numpy(A_sub[:4])
        with torch.no_grad():
            _, m0 = step_mod(
                xb0,
                tiers=relevance_to_engagement_tiers(yb0),
                gains=yb0,
                cand_arts=ab0,
                valid_mask=(ab0 >= 0),
                return_metrics=True,
            )
        step0_kl = float(m0["loss_kl"])
        if step0_kl >= 1e-7:
            raise RuntimeError(f"Step-0 KL invariant failed: expected <1e-7, got {step0_kl}")

    # Baseline val objective BEFORE step 1 (so fine-tuning NEVER silently keeps a worse epoch 1!)
    init_preds_val = predict_stage2_ranker(policy, X_val, cand_arts=A_val, device="cpu")
    v_unc0 = _eval_val_ndcg20_fast(init_preds_val, y_val)
    v_c20 = _eval_val_ndcg20_fast(init_preds_val, y_val, A_val, max_per_artist=val_cap)
    best_obj = 0.5 * v_unc0 + 0.5 * v_c20 if ref_model is not None else -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    val_init_obj = 0.5 * v_unc0 + 0.5 * v_c20

    opt = torch.optim.AdamW(build_phase8_wave2_param_groups(policy, weight_decay=weight_decay), lr=lr)
    steps_per_ep = max(1, (U_ok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)

    t0 = time.perf_counter()
    no_imp = 0
    last_metrics: dict[str, float] = {}
    neural_health_report: dict[str, Any] | None = None
    total_users_processed = 0

    for ep in range(1, epochs + 1):
        step_mod.train()
        perm = rng.permutation(U_ok)
        ips_alpha = float(mult_ips_target) * (float(ep - 1) / max(float(epochs - 1), 1.0))

        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = torch.from_numpy(X_sub[idx].copy())
            yb = torch.from_numpy(Y_sub[idx])
            ab = torch.from_numpy(A_sub[idx])
            vm = ab >= 0
            pab = torch.from_numpy(PA_sub[idx]) if PA_sub is not None else None
            xb = _apply_cf_dropout_batch(xb, pab, cf_dropout_prob=cf_dropout_prob, valid_cf_idx=valid_cf_idx)

            ips_b = None
            if IPS_sub is not None and ips_alpha > 0.0:
                ips_b = (1.0 - ips_alpha) + ips_alpha * torch.from_numpy(IPS_sub[idx])

            tiers_b = relevance_to_engagement_tiers(yb)
            loss, met = step_mod(
                xb,
                tiers=tiers_b,
                gains=yb,
                cand_arts=ab,
                valid_mask=vm,
                ips_weights=ips_b,
                return_metrics=True,
            )

            if audio_corr_penalty > 0.0 and pab is not None:
                logits_p = policy(xb)
                l_c = logits_p - logits_p.mean(dim=1, keepdim=True)
                a_c = pab - pab.mean(dim=1, keepdim=True)
                denom = torch.sqrt((l_c * l_c).sum(dim=1) * (a_c * a_c).sum(dim=1) + 1e-5)
                corr_b = (l_c * a_c).sum(dim=1) / denom
                loss = loss + float(audio_corr_penalty) * torch.relu(0.05 - corr_b).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if neural_health_report is None:
                neural_health_report = assert_neural_health(policy, max_dead_grad_frac=0.05)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            last_metrics = met
            total_users_processed += len(idx)

        preds_val = predict_stage2_ranker(policy, X_val, cand_arts=A_val, device="cpu")
        v_unc = _eval_val_ndcg20_fast(preds_val, y_val)
        v_c2 = _eval_val_ndcg20_fast(preds_val, y_val, A_val, max_per_artist=val_cap)
        obj = 0.5 * v_unc + 0.5 * v_c2
        if obj > best_obj + 1e-5:
            best_obj = obj
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    wall_s = time.perf_counter() - t0
    policy.load_state_dict(best_state)
    policy.eval()

    # Check final drift vs ref on val
    final_val = predict_stage2_ranker(policy, X_val, cand_arts=A_val, device="cpu")
    ref_val = predict_stage2_ranker(ref, X_val, cand_arts=A_val, device="cpu")
    max_val_diff = float(np.max(np.abs(final_val - ref_val)))

    return policy, {
        "n_train_users": int(U_ok),
        "k_onpolicy": int(K_sub),
        "n_params": int(sum(p.numel() for p in policy.parameters() if p.requires_grad)),
        "val_init_obj": round(float(val_init_obj), 5),
        "best_val_obj": round(float(best_obj), 5),
        "best_epoch": int(best_ep),
        "step0_kl": step0_kl,
        "max_val_logit_drift": round(max_val_diff, 5),
        "wall_s": round(wall_s, 2),
        "train_users_per_s": round(total_users_processed / max(wall_s, 1e-6), 1),
        "train_tracks_per_s": round((total_users_processed * K_sub) / max(wall_s, 1e-6), 1),
        "last_loss_metrics": {k: round(float(v), 5) for k, v in last_metrics.items()},
        "neural_health": neural_health_report,
    }


def _train_lambdarank_continue(
    init_model: nn.Module,
    train_ctx: dict[str, np.ndarray],
    *,
    cap: int = 2,
    cf_dropout_prob: float = 0.35,
    audio_corr_penalty: float = 0.10,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 0.02,
    patience: int = 3,
    seed: int = 7,
) -> tuple[nn.Module, dict[str, Any]]:
    """Matched-compute continuation control using `fast_cap_feasible_lambdarank_loss`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(init_model).cpu()
    X_tr, y_tr, A_tr = train_ctx["X_tr"], train_ctx["y_tr"], train_ctx["cand_arts_tr"]
    PA_tr, IPS_tr = train_ctx.get("pure_aud_tr"), train_ctx.get("ips_weights_tr")
    X_val, y_val, A_val = train_ctx["X_val"], train_ctx["y_val"], train_ctx["cand_arts_val"]

    has_pos = y_tr.sum(axis=1) > 0.0
    X_ok = np.asarray(X_tr[has_pos], dtype=np.float32)
    Y_ok = np.asarray(y_tr[has_pos], dtype=np.float32)
    A_ok = np.asarray(A_tr[has_pos], dtype=np.int64)
    PA_ok = np.asarray(PA_tr[has_pos], dtype=np.float32) if PA_tr is not None else None
    IPS_ok = np.asarray(IPS_tr[has_pos], dtype=np.float32) if IPS_tr is not None else None
    U_ok, K_sub, F_dim = X_ok.shape
    valid_cf_idx = [i for i in WAVE1_CF_FEATURE_INDICES if 0 <= i < F_dim]

    init_preds = predict_stage2_ranker(model, X_val, cand_arts=A_val, device="cpu")
    best_obj = 0.5 * _eval_val_ndcg20_fast(init_preds, y_val) + 0.5 * _eval_val_ndcg20_fast(init_preds, y_val, A_val, max_per_artist=cap)
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    opt = torch.optim.AdamW(build_phase8_wave2_param_groups(model, weight_decay=weight_decay), lr=lr)
    steps_per_ep = max(1, (U_ok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)
    t0 = time.perf_counter()
    no_imp = 0
    nh = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(U_ok)
        ips_alpha = 0.35 * (float(ep - 1) / max(float(epochs - 1), 1.0))
        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = torch.from_numpy(X_ok[idx].copy())
            yb = torch.from_numpy(Y_ok[idx])
            ab = torch.from_numpy(A_ok[idx])
            vm = ab >= 0
            pab = torch.from_numpy(PA_ok[idx]) if PA_ok is not None else None
            xb = _apply_cf_dropout_batch(xb, pab, cf_dropout_prob=cf_dropout_prob, valid_cf_idx=valid_cf_idx)
            logits = model(xb)
            ips_b = (1.0 - ips_alpha) + ips_alpha * torch.from_numpy(IPS_ok[idx]) if (IPS_ok is not None and ips_alpha > 0) else None
            loss = fast_cap_feasible_lambdarank_loss(logits, yb, ab, valid_mask=vm, ips_weights=ips_b, cap=cap)
            if audio_corr_penalty > 0.0 and pab is not None:
                l_c = logits - logits.mean(dim=1, keepdim=True)
                a_c = pab - pab.mean(dim=1, keepdim=True)
                denom = torch.sqrt((l_c * l_c).sum(dim=1) * (a_c * a_c).sum(dim=1) + 1e-5)
                loss = loss + float(audio_corr_penalty) * torch.relu(0.05 - (l_c * a_c).sum(dim=1) / denom).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if nh is None:
                nh = assert_neural_health(model, max_dead_grad_frac=0.05)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        preds_val = predict_stage2_ranker(model, X_val, cand_arts=A_val, device="cpu")
        obj = 0.5 * _eval_val_ndcg20_fast(preds_val, y_val) + 0.5 * _eval_val_ndcg20_fast(preds_val, y_val, A_val, max_per_artist=cap)
        if obj > best_obj + 1e-5:
            best_obj, best_ep = obj, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_obj": round(float(best_obj), 5), "best_epoch": int(best_ep), "wall_s": round(time.perf_counter() - t0, 2), "neural_health": nh}


# ---------------------------------------------------------------------------
# Soft-Cap2 Inference Evaluation (Disjoint Val Tuning + Exact Eval Parity)
# ---------------------------------------------------------------------------


def _eval_val_soft_cap2_ndcg20(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    cand_arts_val: np.ndarray,
    *,
    decay_penalty: float,
    cap: int = 2,
) -> float:
    """Evaluate Soft-Cap2 NDCG@20 on disjoint `(U, K)` validation pool."""
    U, K = scores_val.shape
    inv_log2 = 1.0 / np.log2(np.arange(20, dtype=np.float64) + 2.0)
    cands = np.arange(K, dtype=np.int64)
    nds: list[float] = []
    for u in range(U):
        yu = y_val[u]
        if not np.any(yu > 0.0):
            continue
        au = cand_arts_val[u]
        valid = au >= 0
        c_u = cands[valid]
        top20 = select_top_k_soft_cap(
            scores_val[u], c_u, au, top_k=20, max_per_artist=cap, decay_penalty=decay_penalty, scale_by_std=True, seed=u,
        )
        # Unconstrained IDCG@20 (matching bench_p6 headline NDCG@20)
        y_s = np.sort(yu[valid])[::-1][:20]
        idcg = float(np.sum(y_s * inv_log2[: len(y_s)]))
        if idcg <= 1e-8 or len(top20) == 0:
            continue
        dcg = float(np.sum(yu[top20] * inv_log2[: len(top20)]))
        nds.append(dcg / idcg)
    return float(np.mean(nds)) if nds else 0.0


def _tune_soft_cap2_decay_on_val(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    cand_arts_val: np.ndarray,
    *,
    grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50),
    cap: int = 2,
) -> tuple[float, dict[str, float]]:
    table: dict[str, float] = {}
    best_pen = 0.0
    best_sc = -1.0
    for pen in grid:
        sc = _eval_val_soft_cap2_ndcg20(scores_val, y_val, cand_arts_val, decay_penalty=pen, cap=cap)
        table[f"{pen:.2f}"] = round(sc, 5)
        if sc > best_sc + 1e-6:
            best_sc = sc
            best_pen = float(pen)
    return best_pen, table


def _eval_p6_soft_cap2_metrics(
    sc_cold: np.ndarray,
    ctx: dict[str, Any],
    *,
    decay_penalty: float,
    cap: int = 2,
    n_boot: int = 200,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate `select_top_k_soft_cap` on `bench_p6` with exact parity to `eval_bench_p6`."""
    arts, eval_users, plays, neutral_emb = ctx["arts"], ctx["eval_users"], ctx["plays_p6"], ctx["neutral_emb"]
    unseen_pools = _unseen_pools([u["c_seen_artists"] for u in eval_users], arts)
    nd_l, cf_l, st_l, ips_l, ua_l, ild_l = [], [], [], [], [], []
    exposure = np.zeros(sc_cold.shape[1], dtype=np.int64)
    for ui, u in enumerate(eval_users):
        cand, tgts = unseen_pools[ui], u["c_test_tracks"]
        top20 = select_top_k_soft_cap(
            sc_cold[ui], cand, arts, top_k=20, max_per_artist=cap, decay_penalty=decay_penalty, scale_by_std=True, seed=ui,
        )
        np.add.at(exposure, top20[:20], 1)
        rm = extended_rank_metrics(top20, tgts)
        ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)
        nd_l.append(rm["ndcg@20"])
        cf_l.append(_cap_feasible_ndcg20(top20, tgts, arts, cap))
        ips_l.append(ips_debiased_ndcg_at_k(top20, tgts, plays, k=20))
        ua_l.append(ua)
        ild_l.append(ild)
        if u.get("c_sticky_test_tracks"):
            st_l.append(extended_rank_metrics(top20, u["c_sticky_test_tracks"])["ndcg@20"])

    evict = count_cap_evicted_hits(
        sc_cold,
        unseen_pools,
        [u["c_test_tracks"] for u in eval_users],
        [u.get("c_sticky_test_tracks") for u in eval_users],
        arts,
        top_k=20,
        max_per_artist=cap,
        decay_penalty=decay_penalty,
        scale_by_std=True,
    )
    out = {
        "decay_penalty": float(decay_penalty),
        "cold_ndcg@20": bootstrap_ci(nd_l, n_boot=n_boot),
        "cap_feasible_ndcg@20": round(float(np.mean(cf_l)), 5),
        "sticky_ndcg@20": round(float(np.mean(st_l)), 5) if st_l else None,
        "ips_cold_ndcg@20": round(float(np.mean(ips_l)), 5),
        "unique_artists@20": round(float(np.mean(ua_l)), 3),
        "ild@20": round(float(np.mean(ild_l)), 5),
        "coverage@20": round(float(np.mean(exposure > 0)), 5),
        "eviction_diag": evict,
    }
    return out, np.asarray(nd_l, dtype=np.float64)


def _eval_ug1k_soft_cap2_metrics(
    sc_cold: np.ndarray,
    ctx: dict[str, Any],
    *,
    decay_penalty: float,
    cap: int = 2,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate `select_top_k_soft_cap` on `ug1k` cold_unseen_artist + track-level ultra/indie tiers."""
    corpus, arts = ctx["corpus"], ctx["arts"]
    c_splits = corpus["c_splits"]
    is_ultra = np.asarray(corpus["is_ultra_ug"], dtype=bool)
    unseen_pools = _unseen_pools([csp.seen_artists for csp in c_splits], arts)
    nd_all, nd_uug, nd_ind, ua_l = [], [], [], []
    exposure = np.zeros(sc_cold.shape[1], dtype=np.int64)
    for ui, csp in enumerate(c_splits):
        cand = unseen_pools[ui]
        tgts = csp.test_tracks
        top20 = select_top_k_soft_cap(
            sc_cold[ui], cand, arts, top_k=20, max_per_artist=cap, decay_penalty=decay_penalty, scale_by_std=True, seed=ui,
        )
        np.add.at(exposure, top20[:20], 1)
        nd_all.append(extended_rank_metrics(top20, tgts)["ndcg@20"])
        ua_l.append(float(len({int(arts[int(x)]) for x in top20[:20]})))

        # Exact track-level ultra_underground / indie_underground slicing matching `evaluate_ug1k_model`
        for tier_mask, acc_list in ((is_ultra, nd_uug), (~is_ultra, nd_ind)):
            t_tgts = {ti for ti in tgts if tier_mask[ti]}
            if not t_tgts:
                continue
            cand_t = cand[tier_mask[cand]]
            if len(cand_t) <= len(t_tgts):
                continue
            top_t = select_top_k_soft_cap(
                sc_cold[ui], cand_t, arts, top_k=20, max_per_artist=cap, decay_penalty=decay_penalty, scale_by_std=True, seed=ui,
            )
            acc_list.append(extended_rank_metrics(top_t, t_tgts)["ndcg@20"])

    out = {
        "decay_penalty": float(decay_penalty),
        "cold_ndcg@20": round(float(np.mean(nd_all)), 5),
        "ultra_underground_ndcg@20": round(float(np.mean(nd_uug)), 5) if nd_uug else None,
        "indie_underground_ndcg@20": round(float(np.mean(nd_ind)), 5) if nd_ind else None,
        "unique_artists@20": round(float(np.mean(ua_l)), 3),
        "coverage@20": round(float(np.mean(exposure > 0)), 5),
    }
    return out, np.asarray(nd_all, dtype=np.float64)


def _paired_comparison(cand_per_user: np.ndarray, base_per_user: np.ndarray, *, seed: int = 7) -> dict[str, float]:
    diff = np.asarray(cand_per_user, dtype=np.float64) - np.asarray(base_per_user, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = [float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(400)]
    non_tie = np.abs(diff) > 1e-12
    win_rate = float(np.mean(diff[non_tie] > 0.0)) if np.any(non_tie) else 0.5
    return {
        "delta_mean": round(float(np.mean(diff)), 5),
        "delta_bps": round(10000.0 * float(np.mean(diff)), 1),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
        "non_tie_win_rate": round(win_rate, 4),
        "n_non_tie": int(np.sum(non_tie)),
    }


def _eval_p6_with_gate2(plugin: Any, ctx: dict[str, Any], *, cap: int = 2, n_boot: int = 200) -> dict[str, Any]:
    """Run `eval_bench_p6` enforcing Gate 2; on violation, record exact failing ratio and mark `gate2_passed=False`."""
    try:
        ev = eval_bench_p6(plugin, ctx, cap=cap, n_boot=n_boot, enforce_depth_gate=True)
        ev["gate2_passed"] = True
        return ev
    except HardGateViolation as exc:
        ev = eval_bench_p6(plugin, ctx, cap=cap, n_boot=n_boot, enforce_depth_gate=False)
        sc_cold = _resolve_full_scores(plugin.score(ctx), ctx, alpha=0.85)
        unseen_pools = _unseen_pools([u["c_seen_artists"] for u in ctx["eval_users"]], ctx["arts"])
        diag = assert_depth_variance_flat(sc_cold, ctx["arts"], unseen_masks=unseen_pools, max_ratio=100.0, max_mean_shift=100.0)
        diag["passed"] = False
        diag["error"] = str(exc)
        ev["depth_gate"] = diag
        ev["gate2_passed"] = False
        return ev


def _eval_ug1k_with_gate2(plugin: Any, ctx: dict[str, Any], *, cap: int | None = 2, n_boot: int = 100) -> dict[str, Any]:
    """Run `eval_bench_ug1k` enforcing Gate 2; on violation, record exact failing ratio and mark `gate2_passed=False`."""
    try:
        ev = eval_bench_ug1k(plugin, ctx, cap=cap, n_boot=n_boot, enforce_depth_gate=True)
        ev["gate2_passed"] = True
        return ev
    except HardGateViolation as exc:
        ev = eval_bench_ug1k(plugin, ctx, cap=cap, n_boot=n_boot, enforce_depth_gate=False)
        sc = _resolve_full_scores(plugin.score(ctx["cold_ctx"]), ctx["cold_ctx"], alpha=0.85)
        unseen_pools = _unseen_pools([csp.seen_artists for csp in ctx["corpus"]["c_splits"]], ctx["arts"])
        diag = assert_depth_variance_flat(
            sc, ctx["arts"], unseen_masks=unseen_pools, max_ratio=100.0, max_mean_shift=100.0, fallback_to_max_depth=True,
        )
        diag["passed"] = False
        diag["error"] = str(exc)
        ev["depth_gate"] = diag
        ev["gate2_passed"] = False
        return ev


def _check_gate3(candidate: float, baseline: float, placebo: float, null_val: float, *, min_delta: float = 1e-4) -> dict[str, Any]:
    try:
        res = assert_beats_placebo_and_null(
            candidate_score=candidate,
            baseline_score=baseline,
            placebo_score=placebo,
            null_scores=null_val,
            min_delta=min_delta,
        )
        return {"passed": True, **res}
    except HardGateViolation as exc:
        return {"passed": False, "reason": str(exc), "delta_bps": round(10000.0 * (candidate - baseline), 1)}


def _run_zero_leakage_gate_on_trainer() -> dict[str, Any]:
    """Run Gate 1 (`assert_zero_leakage`) verifying held-out user perturbation changes trained weights by 0.0."""
    rng = np.random.default_rng(123)
    n_tot, K, F_dim = 24, 32, 12
    held_mask = np.zeros(n_tot, dtype=bool)
    held_mask[16:] = True
    clean_data = {
        "X": rng.normal(size=(n_tot, K, F_dim)).astype(np.float32),
        "y": np.where(rng.random((n_tot, K)) < 0.15, 1.0, 0.0).astype(np.float32),
        "arts": rng.integers(0, 12, size=(n_tot, K), dtype=np.int64),
    }
    clean_data["y"][:, 0] = 3.0
    train_mask = ~held_mask

    def _fit_only_train(d: dict[str, Any]) -> dict[str, np.ndarray]:
        tr_ctx = {
            "X_tr": d["X"][train_mask],
            "y_tr": d["y"][train_mask],
            "cand_arts_tr": d["arts"][train_mask],
            "X_val": d["X"][train_mask][:4],
            "y_val": d["y"][train_mask][:4],
            "cand_arts_val": d["arts"][train_mask][:4],
        }
        base = LightweightLinearRanker(F_dim)
        cfg = V4SDPODRPOConfig(artist_cap=2, kl_anchor_weight=0.10)
        m, _ = train_sdpo_drpo_postranker(
            base, tr_ctx, cfg=cfg, ref_model=base, k_onpolicy=K, cf_dropout_prob=0.0,
            audio_corr_penalty=0.0, epochs=2, batch_size=8, lr=1e-2, patience=5, seed=7,
        )
        return {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}

    return assert_zero_leakage(_fit_only_train, clean_data, held_mask, atol=1e-6, seed=7)


# ---------------------------------------------------------------------------
# Main Offline Falsification Driver
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU offline falsification probe for V4 Experiment 8 (S-DPO + DRPO + Soft-Cap2).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data/ directory (read-only).")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path under data/v4_exp8_probe/.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--k-onpolicy", type=int, default=200)
    parser.add_argument("--base-epochs", type=int, default=10)
    parser.add_argument("--ft-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(int(args.threads), os.cpu_count() or 4)))
    t_start = time.perf_counter()

    dd = resolve_data_dir(args.data_dir)
    out_path = args.out_json or (dd / "v4_exp8_probe" / "results_exp8_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[exp8-probe] data_dir={dd} (read-only) threads={torch.get_num_threads()} k_onpolicy={args.k_onpolicy}")

    # Gate 1: Zero-leakage check on V4 S-DPO/DRPO trainer
    gate1 = _run_zero_leakage_gate_on_trainer()
    print(f"[exp8-probe] Gate 1 (zero_leakage): PASS (max_abs_diff={gate1['max_abs_diff']:.2e})", flush=True)

    report: dict[str, Any] = {
        "config": vars(args) | {"data_dir": str(dd), "out_json": str(out_path)},
        "gate1_zero_leakage": gate1,
        "null_gaussian_control": {},
        "bench_p6": {},
        "ug1k": {},
        "verdicts": {},
    }

    cfg_full = V4SDPODRPOConfig(
        beta=0.15, kl_anchor_weight=0.10, sdpo_weight=1.0, drpo_weight=0.50,
        artist_cap=2, soft_decay_penalty=0.35, apply_soft_decay_in_loss=True,
    )
    cfg_sdpo_only = V4SDPODRPOConfig(
        beta=0.15, kl_anchor_weight=0.10, sdpo_weight=1.0, drpo_weight=0.0,
        use_drpo_dcg_weights_in_sdpo=False, artist_cap=2, soft_decay_penalty=0.35,
    )
    cfg_drpo_only = V4SDPODRPOConfig(
        beta=0.15, kl_anchor_weight=0.10, sdpo_weight=0.0, drpo_weight=1.0,
        artist_cap=2, soft_decay_penalty=0.35, apply_soft_decay_in_loss=True,
    )
    cfg_uncapped = V4SDPODRPOConfig(
        beta=0.15, kl_anchor_weight=0.10, sdpo_weight=1.0, drpo_weight=0.50,
        artist_cap=0, soft_decay_penalty=0.0, apply_soft_decay_in_loss=False,
    )

    # -----------------------------------------------------------------------
    # Part A: bench_p6 Evaluation (Stage-1, Linear, MLP, S-DPO/DRPO/Soft-Cap2)
    # -----------------------------------------------------------------------
    print("\n=== PART A: bench_p6 (1,000 held-out users, cap=2) ===", flush=True)
    p6_ctx = _load_p6_context_lean(dd)
    p6_tr = _load_p6_s2_train_val(dd, seed=args.seed)
    F_dim = int(p6_tr["X_tr"].shape[-1])
    print(f"[exp8-probe] loaded p6 (train={len(p6_tr['X_tr'])}, val={len(p6_tr['X_val'])}, eval=1000) RSS={_peak_rss_mib():.1f} MiB", flush=True)

    rng_null = np.random.default_rng(args.seed + 999)
    p6_null_sc = rng_null.normal(size=p6_ctx["base_scores"].shape).astype(np.float32)
    p6_null_res, _ = _eval_p6_soft_cap2_metrics(p6_null_sc, p6_ctx, decay_penalty=0.0, cap=2, n_boot=50)
    p6_unseen = _unseen_pools([u["c_seen_artists"] for u in p6_ctx["eval_users"]], p6_ctx["arts"])
    p6_null_auc = float(np.mean([
        fast_roc_auc(p6_null_sc[i, p6_unseen[i]], np.isin(p6_unseen[i], list(p6_ctx["eval_users"][i]["c_test_tracks"])))
        for i in range(len(p6_ctx["eval_users"]))
    ]))
    del p6_null_sc
    report["null_gaussian_control"]["p6_cap2_ndcg20"] = p6_null_res["cold_ndcg@20"]["mean"]
    report["null_gaussian_control"]["p6_roc_auc"] = round(p6_null_auc, 5)
    print(f"[exp8-probe] Null Gaussian control p6: cap2={p6_null_res['cold_ndcg@20']['mean']:.5f} (AUC={p6_null_auc:.4f})", flush=True)

    p6_s1_plugin = CallableRankerPlugin("stage1_base", lambda ctx: ctx["base_scores"])
    p6_s1_ev = _eval_p6_with_gate2(p6_s1_plugin, p6_ctx, cap=2, n_boot=args.n_boot)
    p6_s1_greedy, p6_s1_user_nd = _eval_p6_soft_cap2_metrics(p6_ctx["base_scores"], p6_ctx, decay_penalty=0.0, cap=2, n_boot=args.n_boot)
    p6_s1_pen_val, p6_s1_val_grid = _tune_soft_cap2_decay_on_val(p6_tr["X_val"][:, :, 0], p6_tr["y_val"], p6_tr["cand_arts_val"], cap=2)
    p6_s1_soft035, p6_s1_soft035_u = _eval_p6_soft_cap2_metrics(p6_ctx["base_scores"], p6_ctx, decay_penalty=0.35, cap=2, n_boot=args.n_boot)
    p6_s1_softval, p6_s1_softval_u = _eval_p6_soft_cap2_metrics(p6_ctx["base_scores"], p6_ctx, decay_penalty=p6_s1_pen_val, cap=2, n_boot=args.n_boot)

    # Train Baseline Linear & MLP post-rankers with `fast_cap_feasible_lambdarank_loss`
    print("[p6] training baseline linear + mlp (fast_cap_feasible_lambdarank_loss)...", flush=True)
    p6_lin_base, p6_lin_base_info = train_stage2_ranker(
        LightweightLinearRanker(F_dim),
        p6_tr["X_tr"], p6_tr["y_tr"], p6_tr["cand_arts_tr"],
        pure_aud_tr=p6_tr["pure_aud_tr"], ips_weights_tr=p6_tr["ips_weights_tr"],
        X_val=p6_tr["X_val"], y_val=p6_tr["y_val"], cand_arts_val=p6_tr["cand_arts_val"],
        cf_dropout_prob=0.35, cap=2, audio_corr_penalty=0.10,
        epochs=args.base_epochs, batch_size=args.batch_size, lr=2e-3, weight_decay=0.02, patience=4, seed=args.seed, device="cpu",
    )
    print(f"[p6] done linear_lambdarank_cap2 val={p6_lin_base_info['best_val_obj']} RSS={_peak_rss_mib():.1f} MiB", flush=True)
    p6_mlp_base, p6_mlp_base_info = train_stage2_ranker(
        LightweightMLPRanker(F_dim, hidden_dim=64, dropout=0.20),
        p6_tr["X_tr"], p6_tr["y_tr"], p6_tr["cand_arts_tr"],
        pure_aud_tr=p6_tr["pure_aud_tr"], ips_weights_tr=p6_tr["ips_weights_tr"],
        X_val=p6_tr["X_val"], y_val=p6_tr["y_val"], cand_arts_val=p6_tr["cand_arts_val"],
        cf_dropout_prob=0.35, cap=2, audio_corr_penalty=0.10,
        epochs=args.base_epochs, batch_size=args.batch_size, lr=1.5e-3, weight_decay=0.04, patience=4, seed=args.seed, device="cpu",
    )
    print(f"[p6] done mlp_lambdarank_cap2 val={p6_mlp_base_info['best_val_obj']} RSS={_peak_rss_mib():.1f} MiB", flush=True)

    # Train all Exp 8 arms on p6
    p6_arms_models: dict[str, tuple[nn.Module, dict[str, Any]]] = {
        "linear_lambdarank_cap2": (p6_lin_base, p6_lin_base_info),
        "mlp_lambdarank_cap2": (p6_mlp_base, p6_mlp_base_info),
    }

    p6_arms_models["mlp_lambdarank_continue_ft"] = _train_lambdarank_continue(
        p6_mlp_base, p6_tr, cap=2, epochs=args.ft_epochs, batch_size=args.batch_size, lr=4e-4, seed=args.seed + 1,
    )
    print(f"[p6] done mlp_lambdarank_continue_ft val={p6_arms_models['mlp_lambdarank_continue_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["linear_sdpo_drpo_softcap2_ft"] = train_sdpo_drpo_postranker(
        p6_lin_base, p6_tr, cfg=cfg_full, ref_model=p6_lin_base,
        k_onpolicy=args.k_onpolicy, epochs=args.ft_epochs, batch_size=args.batch_size, lr=5e-4, seed=args.seed + 2,
    )
    print(f"[p6] done linear_sdpo_drpo_softcap2_ft wall={p6_arms_models['linear_sdpo_drpo_softcap2_ft'][1]['wall_s']}s val={p6_arms_models['linear_sdpo_drpo_softcap2_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["mlp_sdpo_drpo_softcap2_ft"] = train_sdpo_drpo_postranker(
        p6_mlp_base, p6_tr, cfg=cfg_full, ref_model=p6_mlp_base,
        k_onpolicy=args.k_onpolicy, epochs=args.ft_epochs, batch_size=args.batch_size, lr=4e-4, seed=args.seed + 3,
    )
    print(f"[p6] done mlp_sdpo_drpo_softcap2_ft wall={p6_arms_models['mlp_sdpo_drpo_softcap2_ft'][1]['wall_s']}s val={p6_arms_models['mlp_sdpo_drpo_softcap2_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["mlp_sdpo_only_softcap2_ft"] = train_sdpo_drpo_postranker(
        p6_mlp_base, p6_tr, cfg=cfg_sdpo_only, ref_model=p6_mlp_base,
        k_onpolicy=args.k_onpolicy, epochs=args.ft_epochs, batch_size=args.batch_size, lr=4e-4, seed=args.seed + 4,
    )
    print(f"[p6] done mlp_sdpo_only_softcap2_ft wall={p6_arms_models['mlp_sdpo_only_softcap2_ft'][1]['wall_s']}s val={p6_arms_models['mlp_sdpo_only_softcap2_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["mlp_drpo_only_softcap2_ft"] = train_sdpo_drpo_postranker(
        p6_mlp_base, p6_tr, cfg=cfg_drpo_only, ref_model=p6_mlp_base,
        k_onpolicy=args.k_onpolicy, epochs=args.ft_epochs, batch_size=args.batch_size, lr=4e-4, seed=args.seed + 5,
    )
    print(f"[p6] done mlp_drpo_only_softcap2_ft wall={p6_arms_models['mlp_drpo_only_softcap2_ft'][1]['wall_s']}s val={p6_arms_models['mlp_drpo_only_softcap2_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["mlp_sdpo_drpo_uncapped_ft"] = train_sdpo_drpo_postranker(
        p6_mlp_base, p6_tr, cfg=cfg_uncapped, ref_model=p6_mlp_base,
        k_onpolicy=args.k_onpolicy, epochs=args.ft_epochs, batch_size=args.batch_size, lr=4e-4, seed=args.seed + 6,
    )
    print(f"[p6] done mlp_sdpo_drpo_uncapped_ft wall={p6_arms_models['mlp_sdpo_drpo_uncapped_ft'][1]['wall_s']}s val={p6_arms_models['mlp_sdpo_drpo_uncapped_ft'][1]['best_val_obj']}", flush=True)

    p6_arms_models["mlp_sdpo_drpo_softcap2_scratch"] = train_sdpo_drpo_postranker(
        LightweightMLPRanker(F_dim, hidden_dim=64, dropout=0.20),
        p6_tr, cfg=cfg_full, ref_model=None,
        k_onpolicy=args.k_onpolicy, epochs=args.base_epochs, batch_size=args.batch_size, lr=1.5e-3, seed=args.seed + 7,
    )
    print(f"[p6] done mlp_sdpo_drpo_softcap2_scratch wall={p6_arms_models['mlp_sdpo_drpo_softcap2_scratch'][1]['wall_s']}s val={p6_arms_models['mlp_sdpo_drpo_softcap2_scratch'][1]['best_val_obj']}", flush=True)

    # Evaluate every p6 arm through frozen eval_harness + eviction diagnostics
    p6_results: dict[str, Any] = {
        "stage1_greedy_cap2": {
            "eval_harness": p6_s1_ev,
            "eviction_diag": p6_s1_greedy["eviction_diag"],
        },
        "stage1_soft_cap2_pen035": {
            "metrics": p6_s1_soft035,
            "paired_vs_s1_greedy": _paired_comparison(p6_s1_soft035_u, p6_s1_user_nd, seed=args.seed),
            "gate3_vs_greedy": _check_gate3(
                p6_s1_soft035["cold_ndcg@20"]["mean"],
                p6_s1_greedy["cold_ndcg@20"]["mean"],
                p6_s1_greedy["cold_ndcg@20"]["mean"],
                p6_null_res["cold_ndcg@20"]["mean"],
            ),
        },
        "stage1_soft_cap2_val_tuned": {
            "val_pen": p6_s1_pen_val,
            "val_grid": p6_s1_val_grid,
            "metrics": p6_s1_softval,
            "paired_vs_s1_greedy": _paired_comparison(p6_s1_softval_u, p6_s1_user_nd, seed=args.seed),
        },
    }

    p6_user_nd_map: dict[str, np.ndarray] = {"stage1_greedy_cap2": p6_s1_user_nd}
    p6_sc_keep: dict[str, np.ndarray] = {}

    for name, (mod, info) in p6_arms_models.items():
        plugin = Stage2RankerPlugin(name, mod, device="cpu")
        ev = _eval_p6_with_gate2(plugin, p6_ctx, cap=2, n_boot=args.n_boot)
        sc_full = _resolve_full_scores(plugin.score(p6_ctx), p6_ctx, alpha=0.85)
        soft0, u_nd = _eval_p6_soft_cap2_metrics(sc_full, p6_ctx, decay_penalty=0.0, cap=2, n_boot=args.n_boot)
        p6_user_nd_map[name] = u_nd
        if name in ("mlp_lambdarank_cap2", "mlp_sdpo_drpo_softcap2_ft"):
            p6_sc_keep[name] = sc_full
        else:
            del sc_full
        p6_results[name] = {
            "train_info": info,
            "eval_harness": ev,
            "eviction_diag": soft0["eviction_diag"],
            "paired_vs_s1_greedy": _paired_comparison(u_nd, p6_s1_user_nd, seed=args.seed),
        }

    p6_mlp_base_nd = p6_results["mlp_lambdarank_cap2"]["eval_harness"]["cold_ndcg@20"]["mean"]
    p6_lin_base_nd = p6_results["linear_lambdarank_cap2"]["eval_harness"]["cold_ndcg@20"]["mean"]
    for name in p6_arms_models:
        if name.startswith("mlp_") and name != "mlp_lambdarank_cap2":
            cand_nd = p6_results[name]["eval_harness"]["cold_ndcg@20"]["mean"]
            p6_results[name]["paired_vs_mlp_lambdarank"] = _paired_comparison(
                p6_user_nd_map[name], p6_user_nd_map["mlp_lambdarank_cap2"], seed=args.seed,
            )
            p6_results[name]["gate3_vs_mlp_lambdarank"] = _check_gate3(
                cand_nd, p6_mlp_base_nd, p6_mlp_base_nd, p6_null_res["cold_ndcg@20"]["mean"],
            )
        elif name == "linear_sdpo_drpo_softcap2_ft":
            cand_nd = p6_results[name]["eval_harness"]["cold_ndcg@20"]["mean"]
            p6_results[name]["paired_vs_linear_lambdarank"] = _paired_comparison(
                p6_user_nd_map[name], p6_user_nd_map["linear_lambdarank_cap2"], seed=args.seed,
            )
            p6_results[name]["gate3_vs_linear_lambdarank"] = _check_gate3(
                cand_nd, p6_lin_base_nd, p6_lin_base_nd, p6_null_res["cold_ndcg@20"]["mean"],
            )

    for base_name in ("mlp_lambdarank_cap2", "mlp_sdpo_drpo_softcap2_ft"):
        mod = p6_arms_models[base_name][0]
        val_sc = predict_stage2_ranker(mod, p6_tr["X_val"], cand_arts=p6_tr["cand_arts_val"], device="cpu")
        best_pen, val_grid = _tune_soft_cap2_decay_on_val(val_sc, p6_tr["y_val"], p6_tr["cand_arts_val"], cap=2)
        m035, u035 = _eval_p6_soft_cap2_metrics(p6_sc_keep[base_name], p6_ctx, decay_penalty=0.35, cap=2, n_boot=args.n_boot)
        mval, uval = _eval_p6_soft_cap2_metrics(p6_sc_keep[base_name], p6_ctx, decay_penalty=best_pen, cap=2, n_boot=args.n_boot)
        base_mean = p6_results[base_name]["eval_harness"]["cold_ndcg@20"]["mean"]
        p6_results[f"{base_name}_infer_softcap2"] = {
            "val_tuned_pen": best_pen,
            "val_grid": val_grid,
            "pen035": m035,
            "pen035_paired_vs_greedy": _paired_comparison(u035, p6_user_nd_map[base_name], seed=args.seed),
            "pen035_gate3_vs_greedy": _check_gate3(m035["cold_ndcg@20"]["mean"], base_mean, base_mean, p6_null_res["cold_ndcg@20"]["mean"]),
            "val_tuned": mval,
            "val_tuned_paired_vs_greedy": _paired_comparison(uval, p6_user_nd_map[base_name], seed=args.seed),
        }

    mlp_ft_mod = p6_arms_models["mlp_sdpo_drpo_softcap2_ft"][0]
    mlp_p6_infer_ms = measure_latency_ms(
        lambda c, m=mlp_ft_mod: predict_stage2_ranker(m, c["X"], device="cpu"),
        p6_ctx,
    )
    report["bench_p6"] = p6_results

    print(
        f"[p6] S1 greedy cap2={p6_s1_ev['cold_ndcg@20']['mean']:.5f} sticky={p6_s1_ev['sticky_ndcg@20']:.5f} "
        f"evicted={p6_s1_greedy['eviction_diag']['evicted_hits']}/{p6_s1_greedy['eviction_diag']['evicted_sticky_hits']} "
        f"(rank3+={p6_s1_greedy['eviction_diag']['wasted_rank3plus_hits_pct']}%)",
        flush=True,
    )
    for name in p6_arms_models:
        ev = p6_results[name]["eval_harness"]
        ed = p6_results[name]["eviction_diag"]
        g2_tag = "PASS" if ev.get("gate2_passed", False) else "FAIL"
        print(
            f"[p6] {name:32s} cap2={ev['cold_ndcg@20']['mean']:.5f} sticky={ev['sticky_ndcg@20']:.5f} "
            f"cap_feas={ev['cap_feasible_ndcg@20']:.5f} ua={ev['unique_artists@20']:.2f} "
            f"evict={ed['evicted_hits']}/{ed['evicted_sticky_hits']} cap_hits={ed['capped_hits']}/{ed['capped_sticky_hits']} "
            f"g2={g2_tag}({ev['depth_gate']['ratio']:.4f}) lat={ev['latency_ms']:.3f}ms",
            flush=True,
        )
    s2_sc_inf = p6_results["mlp_lambdarank_cap2_infer_softcap2"]
    print(
        f"[p6] mlp_lambdarank + Soft-Cap2(0.35): cap2={s2_sc_inf['pen035']['cold_ndcg@20']['mean']:.5f} "
        f"sticky={s2_sc_inf['pen035']['sticky_ndcg@20']:.5f} ua={s2_sc_inf['pen035']['unique_artists@20']:.2f} "
        f"evict={s2_sc_inf['pen035']['eviction_diag']['evicted_hits']}/{s2_sc_inf['pen035']['eviction_diag']['evicted_sticky_hits']} "
        f"(val_tuned_pen={s2_sc_inf['val_tuned_pen']:.2f})",
        flush=True,
    )

    # Checkpoint Part A and release ALL bench_p6 memory before loading ug1k!
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    del p6_ctx, p6_tr, p6_arms_models, p6_sc_keep, p6_lin_base, p6_mlp_base, p6_user_nd_map, p6_unseen
    gc.collect()
    print(f"[exp8-probe] freed p6 caches before ug1k, peak RSS so far={_peak_rss_mib():.1f} MiB", flush=True)

    # -----------------------------------------------------------------------
    # Part B: ug1k Evaluation (cold_ndcg@20 & uug_ndcg@20 under cap=2 and cap=None)
    # -----------------------------------------------------------------------
    print("\n=== PART B: ug1k (1,000 underground held-out users) ===", flush=True)
    ug_ctx = _load_ug1k_context_lean(dd, seed=args.seed)
    ug_tr = _load_ug1k_s2_train_val(dd, seed=args.seed)
    print(f"[exp8-probe] loaded ug1k (train={len(ug_tr['X_tr'])}, val={len(ug_tr['X_val'])}, eval=1000) RSS={_peak_rss_mib():.1f} MiB", flush=True)

    ug_null_sc = rng_null.normal(size=ug_ctx["cold_ctx"]["base_scores"].shape).astype(np.float32)
    ug_null_res, _ = _eval_ug1k_soft_cap2_metrics(ug_null_sc, ug_ctx, decay_penalty=0.0, cap=2)
    del ug_null_sc
    report["null_gaussian_control"]["ug1k_cap2_ndcg20"] = ug_null_res["cold_ndcg@20"]
    print(f"[exp8-probe] Null Gaussian control ug1k: cap2={ug_null_res['cold_ndcg@20']:.5f}", flush=True)

    ug_s1_plugin = CallableRankerPlugin("stage1_base", lambda ctx: ctx["base_scores"])
    ug_s1_ev_cap2 = _eval_ug1k_with_gate2(ug_s1_plugin, ug_ctx, cap=2, n_boot=100)
    ug_s1_ev_unc = _eval_ug1k_with_gate2(ug_s1_plugin, ug_ctx, cap=None, n_boot=100)
    _, ug_s1_u_cap2 = _eval_ug1k_soft_cap2_metrics(ug_ctx["cold_ctx"]["base_scores"], ug_ctx, decay_penalty=0.0, cap=2)
    ug_s1_soft035, ug_s1_soft035_u = _eval_ug1k_soft_cap2_metrics(ug_ctx["cold_ctx"]["base_scores"], ug_ctx, decay_penalty=0.35, cap=2)

    print("[ug1k] training baseline + exp8 arms...", flush=True)
    ug_lin_base, ug_lin_base_info = train_stage2_ranker(
        LightweightLinearRanker(F_dim),
        ug_tr["X_tr"], ug_tr["y_tr"], ug_tr["cand_arts_tr"],
        pure_aud_tr=ug_tr["pure_aud_tr"], ips_weights_tr=ug_tr["ips_weights_tr"],
        X_val=ug_tr["X_val"], y_val=ug_tr["y_val"], cand_arts_val=ug_tr["cand_arts_val"],
        cf_dropout_prob=0.35, cap=2, audio_corr_penalty=0.20,
        epochs=args.base_epochs, batch_size=args.batch_size, lr=2e-3, weight_decay=0.02, patience=4, seed=args.seed, device="cpu",
    )
    ug_mlp_base, ug_mlp_base_info = train_stage2_ranker(
        LightweightMLPRanker(F_dim, hidden_dim=64, dropout=0.20),
        ug_tr["X_tr"], ug_tr["y_tr"], ug_tr["cand_arts_tr"],
        pure_aud_tr=ug_tr["pure_aud_tr"], ips_weights_tr=ug_tr["ips_weights_tr"],
        X_val=ug_tr["X_val"], y_val=ug_tr["y_val"], cand_arts_val=ug_tr["cand_arts_val"],
        cf_dropout_prob=0.35, cap=2, audio_corr_penalty=0.20,
        epochs=args.base_epochs, batch_size=args.batch_size, lr=1.5e-3, weight_decay=0.04, patience=4, seed=args.seed, device="cpu",
    )
    print(f"[ug1k] done linear ({ug_lin_base_info['best_val_obj']}) + mlp ({ug_mlp_base_info['best_val_obj']}) baselines", flush=True)

    ug_arms_models: dict[str, tuple[nn.Module, dict[str, Any]]] = {
        "linear_lambdarank_cap2": (ug_lin_base, ug_lin_base_info),
        "mlp_lambdarank_cap2": (ug_mlp_base, ug_mlp_base_info),
        "mlp_lambdarank_continue_ft": _train_lambdarank_continue(
            ug_mlp_base, ug_tr, cap=2, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=1.5e-4, seed=args.seed + 11,
        ),
        "linear_sdpo_drpo_softcap2_ft": train_sdpo_drpo_postranker(
            ug_lin_base, ug_tr, cfg=cfg_full, ref_model=ug_lin_base,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=2e-4, seed=args.seed + 12,
        ),
        "mlp_sdpo_drpo_softcap2_ft": train_sdpo_drpo_postranker(
            ug_mlp_base, ug_tr, cfg=cfg_full, ref_model=ug_mlp_base,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=1.5e-4, seed=args.seed + 13,
        ),
        "mlp_sdpo_only_softcap2_ft": train_sdpo_drpo_postranker(
            ug_mlp_base, ug_tr, cfg=cfg_sdpo_only, ref_model=ug_mlp_base,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=1.5e-4, seed=args.seed + 14,
        ),
        "mlp_drpo_only_softcap2_ft": train_sdpo_drpo_postranker(
            ug_mlp_base, ug_tr, cfg=cfg_drpo_only, ref_model=ug_mlp_base,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=1.5e-4, seed=args.seed + 15,
        ),
        "mlp_sdpo_drpo_uncapped_ft": train_sdpo_drpo_postranker(
            ug_mlp_base, ug_tr, cfg=cfg_uncapped, ref_model=ug_mlp_base,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.ft_epochs, batch_size=args.batch_size, lr=1.5e-4, seed=args.seed + 16,
        ),
        "mlp_sdpo_drpo_softcap2_scratch": train_sdpo_drpo_postranker(
            LightweightMLPRanker(F_dim, hidden_dim=64, dropout=0.20),
            ug_tr, cfg=cfg_full, ref_model=None,
            k_onpolicy=args.k_onpolicy, audio_corr_penalty=0.20, epochs=args.base_epochs, batch_size=args.batch_size, lr=1.0e-3, seed=args.seed + 17,
        ),
    }

    ug_results: dict[str, Any] = {
        "stage1_greedy_cap2": ug_s1_ev_cap2,
        "stage1_unconstrained": ug_s1_ev_unc,
        "stage1_soft_cap2_pen035": {
            "metrics": ug_s1_soft035,
            "paired_vs_s1_cap2": _paired_comparison(ug_s1_soft035_u, ug_s1_u_cap2, seed=args.seed),
            "gate3_vs_greedy": _check_gate3(
                ug_s1_soft035["cold_ndcg@20"], ug_s1_ev_cap2["cold_ndcg@20"], ug_s1_ev_cap2["cold_ndcg@20"], ug_null_res["cold_ndcg@20"],
            ),
        },
    }
    ug_u_cap2_map: dict[str, np.ndarray] = {"stage1_greedy_cap2": ug_s1_u_cap2}
    ug_sc_keep: dict[str, np.ndarray] = {}

    for name, (mod, info) in ug_arms_models.items():
        plugin = Stage2RankerPlugin(name, mod, device="cpu")
        ev_c2 = _eval_ug1k_with_gate2(plugin, ug_ctx, cap=2, n_boot=100)
        ev_unc = _eval_ug1k_with_gate2(plugin, ug_ctx, cap=None, n_boot=100)
        sc_cold = _resolve_full_scores(plugin.score(ug_ctx["cold_ctx"]), ug_ctx["cold_ctx"], alpha=0.85)
        _, u_c2 = _eval_ug1k_soft_cap2_metrics(sc_cold, ug_ctx, decay_penalty=0.0, cap=2)
        ug_u_cap2_map[name] = u_c2
        if name in ("mlp_lambdarank_cap2", "mlp_sdpo_drpo_softcap2_ft"):
            ug_sc_keep[name] = sc_cold
        else:
            del sc_cold
        ug_results[name] = {
            "train_info": info,
            "eval_harness_cap2": ev_c2,
            "eval_harness_unc": ev_unc,
            "paired_vs_s1_cap2": _paired_comparison(u_c2, ug_s1_u_cap2, seed=args.seed),
        }

    ug_mlp_base_c2 = ug_results["mlp_lambdarank_cap2"]["eval_harness_cap2"]["cold_ndcg@20"]
    ug_lin_base_c2 = ug_results["linear_lambdarank_cap2"]["eval_harness_cap2"]["cold_ndcg@20"]
    for name in ug_arms_models:
        if name.startswith("mlp_") and name != "mlp_lambdarank_cap2":
            cand_c2 = ug_results[name]["eval_harness_cap2"]["cold_ndcg@20"]
            ug_results[name]["paired_vs_mlp_lambdarank"] = _paired_comparison(
                ug_u_cap2_map[name], ug_u_cap2_map["mlp_lambdarank_cap2"], seed=args.seed,
            )
            ug_results[name]["gate3_vs_mlp_lambdarank"] = _check_gate3(
                cand_c2, ug_mlp_base_c2, ug_mlp_base_c2, ug_null_res["cold_ndcg@20"],
            )
        elif name == "linear_sdpo_drpo_softcap2_ft":
            cand_c2 = ug_results[name]["eval_harness_cap2"]["cold_ndcg@20"]
            ug_results[name]["paired_vs_linear_lambdarank"] = _paired_comparison(
                ug_u_cap2_map[name], ug_u_cap2_map["linear_lambdarank_cap2"], seed=args.seed,
            )
            ug_results[name]["gate3_vs_linear_lambdarank"] = _check_gate3(
                cand_c2, ug_lin_base_c2, ug_lin_base_c2, ug_null_res["cold_ndcg@20"],
            )

    for base_name in ("mlp_lambdarank_cap2", "mlp_sdpo_drpo_softcap2_ft"):
        mod = ug_arms_models[base_name][0]
        val_sc = predict_stage2_ranker(mod, ug_tr["X_val"], cand_arts=ug_tr["cand_arts_val"], device="cpu")
        best_pen, val_grid = _tune_soft_cap2_decay_on_val(val_sc, ug_tr["y_val"], ug_tr["cand_arts_val"], cap=2)
        m035, u035 = _eval_ug1k_soft_cap2_metrics(ug_sc_keep[base_name], ug_ctx, decay_penalty=0.35, cap=2)
        mval, uval = _eval_ug1k_soft_cap2_metrics(ug_sc_keep[base_name], ug_ctx, decay_penalty=best_pen, cap=2)
        base_c2 = ug_results[base_name]["eval_harness_cap2"]["cold_ndcg@20"]
        ug_results[f"{base_name}_infer_softcap2"] = {
            "val_tuned_pen": best_pen,
            "val_grid": val_grid,
            "pen035": m035,
            "pen035_paired_vs_greedy": _paired_comparison(u035, ug_u_cap2_map[base_name], seed=args.seed),
            "pen035_gate3_vs_greedy": _check_gate3(m035["cold_ndcg@20"], base_c2, base_c2, ug_null_res["cold_ndcg@20"]),
            "val_tuned": mval,
            "val_tuned_paired_vs_greedy": _paired_comparison(uval, ug_u_cap2_map[base_name], seed=args.seed),
        }

    report["ug1k"] = ug_results

    print(
        f"[ug1k] S1 cap2={ug_s1_ev_cap2['cold_ndcg@20']:.5f} uug={ug_s1_ev_cap2['ultra_underground_ndcg@20']:.5f} | "
        f"unc={ug_s1_ev_unc['cold_ndcg@20']:.5f} uug_unc={ug_s1_ev_unc['ultra_underground_ndcg@20']:.5f}",
        flush=True,
    )
    for name in ug_arms_models:
        ec2 = ug_results[name]["eval_harness_cap2"]
        eun = ug_results[name]["eval_harness_unc"]
        g2_tag = "PASS" if ec2.get("gate2_passed", False) else "FAIL"
        print(
            f"[ug1k] {name:32s} cap2={ec2['cold_ndcg@20']:.5f} uug2={ec2['ultra_underground_ndcg@20']:.5f} | "
            f"unc={eun['cold_ndcg@20']:.5f} uug_u={eun['ultra_underground_ndcg@20']:.5f} "
            f"cov2={ec2['coverage@20']:.4f} g2={g2_tag}({ec2['depth_gate']['ratio']:.4f})",
            flush=True,
        )
    ug_inf = ug_results["mlp_lambdarank_cap2_infer_softcap2"]
    print(
        f"[ug1k] mlp_lambdarank + Soft-Cap2(0.35): cap2={ug_inf['pen035']['cold_ndcg@20']:.5f} "
        f"uug={ug_inf['pen035']['ultra_underground_ndcg@20']:.5f} ua={ug_inf['pen035']['unique_artists@20']:.2f} "
        f"(val_tuned_pen={ug_inf['val_tuned_pen']:.2f})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Part C: Ruthless Component-by-Component Verdict Ledger + Physics Telemetry
    # -----------------------------------------------------------------------
    p6_inf_pass = bool(p6_results["mlp_lambdarank_cap2_infer_softcap2"]["pen035_gate3_vs_greedy"]["passed"])
    ug_inf_pass = bool(ug_results["mlp_lambdarank_cap2_infer_softcap2"]["pen035_gate3_vs_greedy"]["passed"])

    verdicts: dict[str, Any] = {
        "soft_cap2_inference_pen035": {
            "verdict": "PROMOTE" if (p6_inf_pass and ug_inf_pass) else "KILL_FOR_NDCG_KEEP_ONLY_AS_DIVERSITY_SLIDER",
            "p6_delta_bps_vs_greedy": p6_results["mlp_lambdarank_cap2_infer_softcap2"]["pen035_paired_vs_greedy"]["delta_bps"],
            "ug1k_delta_bps_vs_greedy": ug_results["mlp_lambdarank_cap2_infer_softcap2"]["pen035_paired_vs_greedy"]["delta_bps"],
            "p6_val_tuned_pen": p6_results["mlp_lambdarank_cap2_infer_softcap2"]["val_tuned_pen"],
            "ug1k_val_tuned_pen": ug_results["mlp_lambdarank_cap2_infer_softcap2"]["val_tuned_pen"],
        },
    }
    for arm in (
        "linear_sdpo_drpo_softcap2_ft",
        "mlp_sdpo_drpo_softcap2_ft",
        "mlp_sdpo_only_softcap2_ft",
        "mlp_drpo_only_softcap2_ft",
        "mlp_sdpo_drpo_uncapped_ft",
        "mlp_sdpo_drpo_softcap2_scratch",
    ):
        g3_key = "gate3_vs_linear_lambdarank" if arm.startswith("linear_") else "gate3_vs_mlp_lambdarank"
        pair_key = "paired_vs_linear_lambdarank" if arm.startswith("linear_") else "paired_vs_mlp_lambdarank"
        p6_g2 = bool(p6_results[arm]["eval_harness"].get("gate2_passed", False))
        ug_g2 = bool(ug_results[arm]["eval_harness_cap2"].get("gate2_passed", False))
        p6_g3 = bool(p6_results[arm][g3_key]["passed"])
        ug_g3 = bool(ug_results[arm][g3_key]["passed"])
        if not (p6_g2 and ug_g2):
            v_str = "KILL_GATE2_DEPTH_INFLATION"
        elif p6_g3 and ug_g3:
            v_str = "PROMOTE"
        elif p6_g3 or ug_g3:
            v_str = "MIXED_PARTIAL"
        else:
            v_str = "KILL"
        verdicts[arm] = {
            "verdict": v_str,
            "p6_gate2": p6_g2,
            "ug1k_gate2": ug_g2,
            "p6_gate3": p6_g3,
            "ug1k_gate3": ug_g3,
            "p6_delta_bps": p6_results[arm][pair_key]["delta_bps"],
            "ug1k_delta_bps": ug_results[arm][pair_key]["delta_bps"],
        }

    wall_total = time.perf_counter() - t_start
    rss_mib = _peak_rss_mib()
    report["verdicts"] = verdicts
    report["physics"] = {
        "wall_seconds": round(wall_total, 2),
        "peak_rss_mib": round(rss_mib, 1),
        "peak_rss_within_12gib_budget": bool(rss_mib <= 12288.0),
        "cpu_only_verified": bool(not torch.cuda.is_available()),
        "mlp_p6_infer_ms_per_user": mlp_p6_infer_ms,
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== VERDICTS (wall={wall_total:.1f}s, peak_rss={rss_mib:.1f} MiB) ===")
    for k, v in verdicts.items():
        print(f"  {k:34s}: {v}")
    print(f"[exp8-probe] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
