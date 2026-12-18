"""100% Audio-Inductive Zero-Retraining Eval Pipeline for `encoder_v2` (`v2.1` / `v2.2`).

Implements apples-to-apples parity with 4-teacher `W2A` (`results_unified_wave2a.json`) and
Wave-3 scaled taste (`results_wave3_scaled_taste.json`) with strictly ZERO transductive `Z_tgt`
lookup at evaluation time:
  - Multi-chunk temporal stats (`mu_st`, `clap2_st`, `mert_std`), `K=6` sub-tokens (`stream_mix_k`,
    `stream_stems_k_std`, `stem_active_k`), `dynamics`, `stem_active`, `trajectory`, and 3-chunk MaxSim.
  - 100% audio-inductive `512-d` `AttentiveStatsCFProjector` (inference consumes ONLY audio views).
  - Clean 5-fold artist-disjoint OOF inductive CF split for Stage-2 training (50/50 OOF+main for
    Cold, strictly 100% OOF for `r6` Stage-2, NEVER in-sample `allow_r6`).
  - `W2A` multi-model Stage-2 ensembles (`STRM + MiniWHALE + MiniTastePFN` on `bench_p6`,
    `STRM + MiniWHALE + DealRank16x32` on `ug1k`) with disjoint-val weight/alpha tuning and all 4
    hard gates enforced.
  - Separate Wave-2 LB vs Wave-3 LB evaluation so CF matrix size is never confounded with encoder skill.
  - Random-noise-audio mutant test proving replacing audio with Gaussian noise drops Stage-1
    inductive `bench_p6` NDCG@20 to `~0.005` (zero transductive `Z_tgt` shortcut).
"""

from __future__ import annotations

import gc
import json
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from eigenrhythm.bench.bench_1k_p6 import (
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_harness import (
    CallableRankerPlugin,
    eval_bench_p6,
    eval_bench_ug1k,
    eval_strict_5fold,
    run_hard_gates,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
    fit_external_taste_precision,
)
from eigenrhythm.bench.fast_eval import (
    canonicalize_entity_artist_ids,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    load_fast_pack,
)
from eigenrhythm.bench.phase6g import (
    _tune_splice_alpha_internal,
    make_p6g_stage1_specs,
    make_p6g_v3_config,
    sample_disjoint_external_users,
)
from eigenrhythm.bench.phase7_eval import (
    _l2_norm,
    audit_catalog_mbid_and_nfkd_overlap,
)
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics, load_ug1k_corpus
from eigenrhythm.bench.v2_suite import (
    _load_catalog_records_ro,
    compute_disjoint_bits_per_play,
)
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.phase8_wave1 import (
    WAVE1_CF_FEATURE_INDICES,
    build_wave1_stage2_features,
    compute_whitened_atypicality,
)
from eigenrhythm.model.phase8_wave2 import (
    DealRank16x32Ranker,
    MiniTastePFNRanker,
    MiniWHALERanker,
    STRMStage2Ranker,
    build_pair_sims_coord_free,
    predict_stage2_ranker,
    train_stage2_ranker,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.unified_v3 import (
    AttentiveStatsCFProjector,
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    build_temporal_stats_embedding,
    combine_track_and_artist_coherence,
    make_loo_artist_embeddings,
    solve_eb_ridge_weights_fast,
    train_attentive_stats_cf_projector,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Allow-Only Whitening & Rich Multi-Chunk / K=6 / Dynamics View Builder
# ---------------------------------------------------------------------------


def fit_whiten_allow_only(
    emb: np.ndarray,
    *,
    allow_mask: np.ndarray | None = None,
    k: int = 384,
    eps_ratio: float = 0.005,
    power: float = 0.50,
    drop_pc1: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener]:
    """Fit `PCAWhitener` strictly on `allow_mask` rows (zero R6 / fold whitening leakage)."""
    arr = np.asarray(emb, dtype=np.float32)
    fit_rows = arr if allow_mask is None else arr[np.asarray(allow_mask, dtype=bool)]
    n_fit, d = fit_rows.shape
    k_eff = min(int(k), d - (1 if drop_pc1 else 0), max(n_fit - 2, 1))
    k_eff = max(1, k_eff)
    w = PCAWhitener.fit(
        fit_rows,
        k=k_eff,
        lam=max(float(eps_ratio), 1e-4),
        power=float(power),
        drop_pc1=bool(drop_pc1),
        seed=int(seed),
    )
    return w.transform(arr, l2_norm=True).astype(np.float32), w


def _whiten_with_health_guard(
    emb: np.ndarray,
    *,
    raw_loudness: np.ndarray | None,
    k: int,
    eps_ratio: float,
    power: float = 0.50,
    drop_pc1: bool = False,
    allow_drop_pc1_fallback: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, PCAWhitener, dict[str, Any]]:
    """PCA-whiten an audio view; optionally retry with `drop_pc1=True` for loudness-heavy heads (OMAR/stems)."""
    arr, w = fit_whiten_allow_only(emb, k=k, eps_ratio=eps_ratio, power=power, drop_pc1=drop_pc1, seed=seed)
    rep = check_embedding_health(arr, raw_loudness=raw_loudness, seed=seed)
    if allow_drop_pc1_fallback and not rep["ok"] and not drop_pc1:
        arr2, w2 = fit_whiten_allow_only(
            emb, k=min(k, emb.shape[1] - 1), eps_ratio=max(eps_ratio, 0.02), power=power, drop_pc1=True, seed=seed
        )
        rep2 = check_embedding_health(arr2, raw_loudness=raw_loudness, seed=seed)
        if rep2["ok"] or rep2["max_loudness_pc_corr"] < rep["max_loudness_pc_corr"]:
            arr, w, rep = arr2, w2, rep2
    return arr, w, rep


def _whiten_3chunk_with_fitted(seq3: np.ndarray, whitener: PCAWhitener) -> np.ndarray:
    """Apply a fitted `PCAWhitener` independently to each chunk `(N, C, D)` -> `(N, C, K)` unit vectors."""
    n, c, d = seq3.shape
    flat = np.asarray(seq3, dtype=np.float32).reshape(n * c, d)
    flat_n = _l2_norm(flat, axis=-1)
    out = whitener.transform(flat_n, l2_norm=True).reshape(n, c, -1)
    return out.astype(np.float32)


def build_rich_encoder_views(
    emb_npz: str | Path,
    raw_loudness: np.ndarray | None = None,
    *,
    include_cf_enc: bool = False,
    mrl_dim: int | None = None,
    use_trajectory: bool = True,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, PCAWhitener]]:
    """Build full W2A-parity audio views (3-chunk stats, K=6 sub-tokens, dynamics, stem_active, MaxSim)."""
    with np.load(Path(emb_npz), allow_pickle=False) as d:
        c23 = np.asarray(d["clap2_emb"], dtype=np.float32)  # (N, 3, 512)
        mu3 = np.asarray(d["mulan_emb"], dtype=np.float32)  # (N, 3, 512)
        mx3 = np.asarray(d["stream_mix"], dtype=np.float32)  # (N, 3, 256)
        st3 = np.asarray(d["stream_stems"], dtype=np.float32)  # (N, 3, 4, 256)
        sa3 = np.asarray(d["stem_active"], dtype=np.float32)  # (N, 3, 4)
        dyn3 = np.asarray(d["dynamics"], dtype=np.float32)  # (N, 3, 16)
        trj3 = np.asarray(d["trajectory"], dtype=np.float32) if "trajectory" in d.files else None
        me3 = np.asarray(d["mert_emb"], dtype=np.float32) if "mert_emb" in d.files else None
        c2l3 = np.asarray(d["clap2_l_emb"], dtype=np.float32) if "clap2_l_emb" in d.files else None
        ac_mrl3 = np.asarray(d["acoustic_mrl_emb"], dtype=np.float32) if "acoustic_mrl_emb" in d.files else None
        mx_k = np.asarray(d["stream_mix_k"], dtype=np.float32) if "stream_mix_k" in d.files else None
        st_k_std = np.asarray(d["stream_stems_k_std"], dtype=np.float32) if "stream_stems_k_std" in d.files else None
        sa_k = np.asarray(d["stem_active_k"], dtype=np.float32) if "stem_active_k" in d.files else None
        if include_cf_enc and "cf_emb" in d.files:
            cf_raw = np.asarray(d["cf_emb"], dtype=np.float32)
            eff_mrl_dim = int(cf_raw.shape[-1]) if mrl_dim is None else min(int(mrl_dim), int(cf_raw.shape[-1]))
            cf3: np.ndarray | None = cf_raw[:, :, :eff_mrl_dim]
        else:
            eff_mrl_dim = 0
            cf3 = None

    n_tracks = int(mu3.shape[0])
    loud = raw_loudness if raw_loudness is not None else dyn3.mean(axis=1)[:, 8]

    # Raw encoder head health (before whitening)
    mu_mean = _l2_norm(mu3.mean(axis=1), axis=-1)
    c2_mean = _l2_norm(c23.mean(axis=1), axis=-1)
    mx_mean = _l2_norm(mx3.mean(axis=1), axis=-1)
    me_mean = _l2_norm(me3.mean(axis=1), axis=-1) if me3 is not None else None

    raw_health: dict[str, Any] = {
        "mulan_emb_raw": check_embedding_health(mu_mean, raw_loudness=loud, seed=seed),
        "clap2_emb_raw": check_embedding_health(c2_mean, raw_loudness=loud, seed=seed),
        "stream_mix_raw": check_embedding_health(mx_mean, raw_loudness=loud, seed=seed),
    }
    if me_mean is not None:
        raw_health["mert_emb_raw"] = check_embedding_health(me_mean, raw_loudness=loud, seed=seed)
    c2l_mean = _l2_norm(c2l3.mean(axis=1), axis=-1) if c2l3 is not None else None
    if c2l_mean is not None:
        raw_health["clap2_l_emb_raw"] = check_embedding_health(c2l_mean, raw_loudness=loud, seed=seed)

    # Whitened multi-scale audio views + health-guarded loudness removal
    whiteners: dict[str, PCAWhitener] = {}
    whitened_health: dict[str, Any] = {}

    mu_s, w_mu_s, whitened_health["mu_s"] = _whiten_with_health_guard(
        mu_mean, raw_loudness=loud, k=min(384, mu_mean.shape[1]), eps_ratio=0.005, seed=seed
    )
    mu_m, w_mu_m, whitened_health["mu_m"] = _whiten_with_health_guard(
        mu_mean, raw_loudness=loud, k=min(384, mu_mean.shape[1]), eps_ratio=0.05, seed=seed + 1
    )
    mu_st = build_temporal_stats_embedding(mu3, k=min(512, 4 * mu3.shape[-1]), eps_ratio=0.005, seed=seed + 2)
    whiteners["mu_s"] = w_mu_s
    whiteners["mu_m"] = w_mu_m

    clap2_s, w_c2_s, whitened_health["clap2_s"] = _whiten_with_health_guard(
        c2_mean, raw_loudness=loud, k=min(384, c2_mean.shape[1]), eps_ratio=0.005, seed=seed + 3
    )
    clap2_m, w_c2_m, whitened_health["clap2_m"] = _whiten_with_health_guard(
        c2_mean, raw_loudness=loud, k=min(384, c2_mean.shape[1]), eps_ratio=0.05, seed=seed + 4
    )
    clap2_st = build_temporal_stats_embedding(c23, k=min(384, 4 * c23.shape[-1]), eps_ratio=0.01, seed=seed + 5)
    whiteners["clap2_s"] = w_c2_s
    whiteners["clap2_m"] = w_c2_m

    omar_w, w_om, whitened_health["omar_w"] = _whiten_with_health_guard(
        mx_mean, raw_loudness=loud, k=min(256, mx_mean.shape[1]), eps_ratio=0.01, allow_drop_pc1_fallback=True, seed=seed + 6
    )
    whiteners["omar_w"] = w_om

    # Active-masked 4-stem fusion + K=6 sub-token temporal stats
    sa_w = np.clip(sa3, 0.0, 1.0)[..., None]  # (N, 3, 4, 1)
    st_num = (st3 * sa_w).sum(axis=1)
    st_den = np.maximum(sa_w.sum(axis=1), 1e-3)
    st_active_mean = (st_num / st_den).reshape(n_tracks, -1)
    if st_k_std is not None:
        st_std_flat = st_k_std.mean(axis=1).reshape(n_tracks, -1)
        st_in = np.concatenate([st_active_mean, 0.35 * st_std_flat], axis=1)
    else:
        st_in = st_active_mean
    stems_w, w_st, whitened_health["stems_w"] = _whiten_with_health_guard(
        st_in, raw_loudness=loud, k=min(256, st_in.shape[1]), eps_ratio=0.01, allow_drop_pc1_fallback=True, seed=seed + 7
    )
    whiteners["stems_w"] = w_st

    if mx_k is not None:
        # Preserve K=6 sub-tokens across all 3 chunks: (N, 3*K, 256)
        mx_k_flat = mx_k.reshape(n_tracks, -1, mx_k.shape[-1])
        omar_k_st = build_temporal_stats_embedding(mx_k_flat, k=min(256, 4 * mx_k.shape[-1]), eps_ratio=0.01, seed=seed + 8)
    else:
        omar_k_st = build_temporal_stats_embedding(mx3, k=min(256, 4 * mx3.shape[-1]), eps_ratio=0.01, seed=seed + 8)

    if me3 is not None and me_mean is not None:
        mert_s, w_me_s, whitened_health["mert_s"] = _whiten_with_health_guard(
            me_mean, raw_loudness=loud, k=min(384, me_mean.shape[1]), eps_ratio=0.01, seed=seed + 9
        )
        mert_m, w_me_m, whitened_health["mert_m"] = _whiten_with_health_guard(
            me_mean, raw_loudness=loud, k=min(384, me_mean.shape[1]), eps_ratio=0.05, seed=seed + 10
        )
        mert_std = build_temporal_stats_embedding(me3, k=min(256, 4 * me3.shape[-1]), eps_ratio=0.02, seed=seed + 11)
        whiteners["mert_s"] = w_me_s
        whiteners["mert_m"] = w_me_m
    else:
        mert_cat = _l2_norm(np.concatenate([0.65 * omar_w, 0.55 * stems_w], axis=1), axis=-1)
        mert_s, w_me_s, whitened_health["mert_s"] = _whiten_with_health_guard(
            mert_cat, raw_loudness=loud, k=min(256, mert_cat.shape[1]), eps_ratio=0.01, seed=seed + 9
        )
        mert_m = mert_s
        mert_std = omar_k_st
        whiteners["mert_s"] = w_me_s

    # Dynamics + stem_active (+ K=6 stem breathing) + trajectory standardized vector
    dyn_parts: list[np.ndarray] = [
        dyn3.mean(axis=1),
        dyn3.std(axis=1),
        dyn3.max(axis=1),
        sa3.mean(axis=1),
        sa3.std(axis=1),
    ]
    if sa_k is not None:
        dyn_parts.append(sa_k.std(axis=2).mean(axis=1))  # per-stem within-chunk K=6 breathing (N, 4)
    if use_trajectory and trj3 is not None:
        dyn_parts.append(trj3.mean(axis=1))
        dyn_parts.append(trj3.std(axis=1))
    dst_raw = np.concatenate(dyn_parts, axis=1).astype(np.float32)
    dst_mu = dst_raw.mean(axis=0, keepdims=True)
    dst_sd = np.maximum(dst_raw.std(axis=0, keepdims=True), 1e-4)
    dst_z = np.clip((dst_raw - dst_mu) / dst_sd, -5.0, 5.0)
    dyn_stem_traj_w = _l2_norm(dst_z, axis=-1).astype(np.float32)

    # Whitened 3-chunk tensors for fast 3-chunk MaxSim scoring (100% pure audio)
    mu3_w = _whiten_3chunk_with_fitted(mu3, w_mu_s)
    c23_w = _whiten_3chunk_with_fitted(c23, w_c2_s)
    me3_w = _whiten_3chunk_with_fitted(me3, w_me_s) if me3 is not None else _whiten_3chunk_with_fitted(mx3, w_om)

    # K=6 sub-tokens (mean-pooled across chunks or full 3*K) for sub-token MaxSim
    if mx_k is not None:
        # (N, 3, K, 256) -> (N, 3*K, 256) unit vectors
        omar_k_tokens = _l2_norm(mx_k.reshape(n_tracks, -1, mx_k.shape[-1]), axis=-1)
    else:
        omar_k_tokens = _l2_norm(mx3, axis=-1)

    # Pre-L2 whitened atypicality (A04, matching W2A build_wave1_stage2_features)
    atyp_c2, _ = compute_whitened_atypicality(c2_mean, eps_ratio=0.01, seed=seed + 20)
    atyp_mu, _ = compute_whitened_atypicality(mu_mean, eps_ratio=0.01, seed=seed + 21)

    views: dict[str, np.ndarray] = {
        "mu_s": mu_s,
        "r_mu_s": compute_csls_hubness(mu_s, 20),
        "mu_m": mu_m,
        "r_mu_m": compute_csls_hubness(mu_m, 20),
        "mu_st": mu_st,
        "r_mu_st": compute_csls_hubness(mu_st, 20),
        "clap2_s": clap2_s,
        "r_clap2_s": compute_csls_hubness(clap2_s, 20),
        "clap2_m": clap2_m,
        "r_clap2_m": compute_csls_hubness(clap2_m, 20),
        "clap2_st": clap2_st,
        "r_clap2_st": compute_csls_hubness(clap2_st, 20),
        "mert_s": mert_s,
        "r_mert_s": compute_csls_hubness(mert_s, 20),
        "mert_m": mert_m,
        "r_mert_m": compute_csls_hubness(mert_m, 20),
        "mert_std": mert_std,
        "r_mert_std": compute_csls_hubness(mert_std, 20),
        "omar_w": omar_w,
        "r_omar_w": compute_csls_hubness(omar_w, 20),
        "omar_k_st": omar_k_st,
        "r_omar_k_st": compute_csls_hubness(omar_k_st, 20),
        "stems_w": stems_w,
        "r_stems_w": compute_csls_hubness(stems_w, 20),
        "dyn_stem_traj_w": dyn_stem_traj_w,
        "mu3_w": mu3_w,
        "c23_w": c23_w,
        "me3_w": me3_w,
        "omar_k_tokens": omar_k_tokens,
        "atyp_clap2": np.asarray(atyp_c2, dtype=np.float32),
        "atyp_mulan": np.asarray(atyp_mu, dtype=np.float32),
    }

    if ac_mrl3 is not None:
        ac_mean = _l2_norm(ac_mrl3.mean(axis=1), axis=-1)
        ac_w, _, whitened_health["acoustic_mrl_w"] = _whiten_with_health_guard(
            ac_mean, raw_loudness=loud, k=min(256, ac_mean.shape[1]), eps_ratio=0.01, seed=seed + 25
        )
        views["acoustic_mrl_w"] = ac_w
        views["r_acoustic_mrl_w"] = compute_csls_hubness(ac_w, 20)

    if c2l3 is not None and c2l_mean is not None:
        c2l_s, w_c2l_s, whitened_health["clap2_l_s"] = _whiten_with_health_guard(
            c2l_mean, raw_loudness=loud, k=min(512, c2l_mean.shape[1]), eps_ratio=0.005, seed=seed + 27
        )
        whiteners["clap2_l_s"] = w_c2l_s
        views["clap2_l_s"] = c2l_s
        views["r_clap2_l_s"] = compute_csls_hubness(c2l_s, 20)
        views["clap2_l3_w"] = _whiten_3chunk_with_fitted(c2l3, w_c2l_s)

    if cf3 is not None:
        cf3_n = _l2_norm(cf3, axis=-1)
        cf_mean = _l2_norm(cf3_n.mean(axis=1), axis=-1)
        cf_enc_s, _, whitened_health["cf_enc_s"] = _whiten_with_health_guard(
            cf_mean, raw_loudness=loud, k=min(eff_mrl_dim, cf_mean.shape[1]), eps_ratio=0.01, seed=seed + 30
        )
        views["cf_enc_s"] = cf_enc_s
        views["r_cf_enc_s"] = compute_csls_hubness(cf_enc_s, 20)
        raw_health[f"cf_emb_d{eff_mrl_dim}_raw"] = check_embedding_health(cf_mean, raw_loudness=loud, seed=seed)

    health = {"raw": raw_health, "whitened": whitened_health, "has_k_subtokens": bool(mx_k is not None)}
    return views, health, whiteners


def get_cf_projector_audio_inputs(
    views: dict[str, np.ndarray],
) -> tuple[list[np.ndarray], list[str], tuple[int, ...]]:
    """Canonical 100% pure-audio view list for `AttentiveStatsCFProjector` (W2A parity)."""
    names = [
        "mu_s", "mu_m", "mu_st",
        "mert_s", "mert_m", "mert_std",
        "clap2_s", "clap2_m", "clap2_st",
        "omar_w", "omar_k_st", "stems_w",
        "dyn_stem_traj_w",
    ]
    if "acoustic_mrl_w" in views:
        names.append("acoustic_mrl_w")
    mats = [views[k] for k in names]
    # Anchor residually to primary acoustic heads (mu_s, mu_m, mert_s, clap2_s) matching W2A (0, 1, 3, 6)
    return mats, names, (0, 1, 3, 6)


# ---------------------------------------------------------------------------
# 2. Fast Vectorized 3-Chunk MaxSim & K=6 Sub-Token MaxSim (100% Pure Audio)
# ---------------------------------------------------------------------------


def score_3chunk_maxsim_stage1(
    views: dict[str, np.ndarray],
    user_items: list[tuple[np.ndarray, np.ndarray]],
    arts: np.ndarray,
    *,
    precs: dict[str, np.ndarray] | None = None,
    bg_grams: dict[str, np.ndarray] | None = None,
    v3_cfg: UnifiedV3Config | None = None,
) -> np.ndarray:
    """Fast vectorized `(U, N)` 3-chunk MaxSim ridge score across `mu3_w`, `c23_w`, `me3_w`."""
    pm = precs or {}
    bgm = bg_grams or {}
    specs = [
        ("mu_s", "mu3_w", 0.40),
        ("clap2_s", "c23_w", 0.35),
        ("mert_s", "me3_w", 0.25),
    ]
    total: np.ndarray | None = None
    for mean_k, ch_k, weight in specs:
        W = solve_eb_ridge_weights_fast(
            views[mean_k],
            user_items,
            arts,
            prec_mat=pm.get(mean_k),
            bg_gram=bgm.get(mean_k),
            v3_cfg=v3_cfg,
        )  # (U, D)
        ch = views[ch_k]  # (N, C, D)
        n_tracks, n_chunks, dim = ch.shape
        # (U, D) @ (D, N*C) -> (U, N, C) -> max over chunks
        sc_ch = (W @ ch.reshape(n_tracks * n_chunks, dim).T).reshape(len(user_items), n_tracks, n_chunks)
        sc_max = zscore_rows(sc_ch.max(axis=2).astype(np.float32))
        total = (weight * sc_max) if total is None else (total + weight * sc_max)
    assert total is not None
    return zscore_rows(total.astype(np.float32))


@torch.no_grad()
def compute_stage2_multichunk_extra_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices: np.ndarray,
    views: dict[str, np.ndarray],
    *,
    max_hist: int = 24,
    device: str = "cpu",
) -> np.ndarray:
    """Compute 5 pure-audio Stage-2 extra features `(U, K, 5)`: 3-chunk MaxSim (mu/c2/mert), K=6 MaxSim, dyn/stem/traj."""
    u_cnt, k_cnt = cand_indices.shape
    out = np.zeros((u_cnt, k_cnt, 5), dtype=np.float32)
    if u_cnt == 0 or k_cnt == 0:
        return out

    dev = torch.device(device)
    mu3_t = torch.from_numpy(views["mu3_w"]).to(dev)  # (N, 3, D)
    c23_t = torch.from_numpy(views["c23_w"]).to(dev)
    me3_t = torch.from_numpy(views["me3_w"]).to(dev)
    omk_t = torch.from_numpy(views["omar_k_tokens"]).to(dev)  # (N, T_k, 256)
    dst_t = torch.from_numpy(views["dyn_stem_traj_w"]).to(dev)  # (N, D_dst)

    def _chunk_maxsim_user(E_ch: torch.Tensor, h_idx: torch.Tensor, h_w: torch.Tensor, c_idx: torch.Tensor) -> torch.Tensor:
        # E_ch[c_idx]: (K, C, D), E_ch[h_idx]: (L, C, D)
        ec = E_ch[c_idx]
        eh = E_ch[h_idx]
        # Pairwise max over history chunks & candidate chunks: (K, C_c, L, C_h) -> max over C_c, C_h -> (K, L)
        sim = torch.einsum("kcd,lhd->kclh", ec, eh).amax(dim=(1, 3))
        # Top-k weighted history alignment (focus on closest history tracks)
        if sim.shape[1] > 5:
            top_v, top_i = torch.topk(sim, k=5, dim=1)
            tw = h_w[top_i]
            return (top_v * tw).sum(dim=1) / tw.sum(dim=1).clamp(min=1e-6)
        return (sim * h_w.unsqueeze(0)).sum(dim=1) / h_w.sum().clamp(min=1e-6)

    for ui in range(u_cnt):
        tr_idx, tr_w = user_items[ui]
        if len(tr_idx) == 0:
            continue
        if len(tr_idx) > max_hist:
            ord_h = np.argsort(-tr_w)[:max_hist]
            tr_idx = tr_idx[ord_h]
            tr_w = tr_w[ord_h]
        h_idx_t = torch.from_numpy(np.asarray(tr_idx, dtype=np.int64)).to(dev)
        h_w_t = torch.from_numpy(np.asarray(tr_w, dtype=np.float32)).to(dev)
        h_w_t = h_w_t / h_w_t.sum().clamp(min=1e-6)
        c_idx_t = torch.from_numpy(np.asarray(cand_indices[ui], dtype=np.int64)).to(dev)

        f0 = _chunk_maxsim_user(mu3_t, h_idx_t, h_w_t, c_idx_t)
        f1 = _chunk_maxsim_user(c23_t, h_idx_t, h_w_t, c_idx_t)
        f2 = _chunk_maxsim_user(me3_t, h_idx_t, h_w_t, c_idx_t)
        f3 = _chunk_maxsim_user(omk_t, h_idx_t, h_w_t, c_idx_t)
        u_dst = F.normalize((dst_t[h_idx_t] * h_w_t.unsqueeze(1)).sum(dim=0, keepdim=True), dim=-1)
        f4 = (dst_t[c_idx_t] * u_dst).sum(dim=-1)

        row = torch.stack([f0, f1, f2, f3, f4], dim=-1)  # (K, 5)
        row = (row - row.mean(dim=0, keepdim=True)) / (row.std(dim=0, keepdim=True) + 1e-6)
        out[ui] = row.cpu().numpy().astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# 3. Source-Balanced Wave-3 LB RDLAE Helper (Zero Transductive Z_tgt!)
# ---------------------------------------------------------------------------


def build_lb_rdlae_pairs_and_svd(
    ext_npz_path: str | Path,
    *,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    ease_l2: float = 25.0,
    prop_alpha: float = 0.65,
    rdlae_xi: float = 0.45,
    top_k_per_track: int = 35,
    svd_dim: int = 384,
    woodbury_rank: int = 0,
    hist_total_ratio: float = 0.15,
    use_artist_graph: bool = True,
    artist_graph_weight: float = 0.35,
    seed: int = 7,
) -> dict[str, Any]:
    """Build strictly leak-free RDLAE pairs + SVD targets for either Wave-2 LB or Wave-3 multi-source LB.

    For single-source Wave-2 LB `.npz` (no `t_source_id`), delegates directly to
    `build_external_rdlae_fease_cf_pairs_and_svd`.
    For multi-source Wave-3 LB `.npz` (has `t_source_id`), applies zero-leakage inverse-volume
    source balancing (`source_id=0` LB 2026 weight `1.0`, historical sources `1..4` scaled so their
    combined Gram budget equals `hist_total_ratio` of LB 2026) and strictly excludes held-out
    tracks/artists BEFORE forming any Gram matrix, Cholesky/Woodbury inversion, or SVD.
    """
    ext_p = Path(ext_npz_path)
    with np.load(ext_p, allow_pickle=False) as d:
        has_sources = "t_source_id" in d.files

    if not has_sources:
        return build_external_rdlae_fease_cf_pairs_and_svd(
            ext_p,
            exclude_track_ids=exclude_track_ids,
            exclude_artist_ids=exclude_artist_ids,
            ease_l2=ease_l2,
            prop_alpha=prop_alpha,
            rdlae_xi=rdlae_xi,
            woodbury_rank=woodbury_rank,
            top_k_per_track=top_k_per_track,
            svd_dim=svd_dim,
            seed=seed,
        )

    # Wave-3 multi-source inverse-volume balanced RDLAE + artist graph
    with np.load(ext_p, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        t_src = np.asarray(d["t_source_id"], dtype=np.int16)
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        has_a = ("a_ptr" in d.files) and ("a_idx" in d.files) and ("a_cnt" in d.files)
        if use_artist_graph and has_a:
            a_ptr = np.asarray(d["a_ptr"], dtype=np.int64)
            a_idx = np.asarray(d["a_idx"], dtype=np.int32)
            a_cnt = np.asarray(d["a_cnt"], dtype=np.int32)
            a_src = np.asarray(d["a_source_id"], dtype=np.int16) if "a_source_id" in d.files else np.zeros(len(a_ptr) - 1, dtype=np.int16)
        else:
            a_ptr = a_idx = a_cnt = a_src = None

    n_tracks = len(arts)
    excl_t = {int(x) for x in (exclude_track_ids or ())}
    excl_a = {int(x) for x in (exclude_artist_ids or ())}
    allow = np.ones(n_tracks, dtype=bool)
    if excl_t:
        allow[list(excl_t)] = False
    if excl_a:
        allow &= ~np.isin(arts, list(excl_a))

    def _build_balanced_csr(
        ptr: np.ndarray,
        idx: np.ndarray,
        cnt: np.ndarray,
        src: np.ndarray,
        n_cols: int,
        col_allow: np.ndarray,
    ) -> tuple[sparse.csr_matrix, np.ndarray, dict[int, float]]:
        u_tot = len(ptr) - 1
        keep = (idx >= 0) & (idx < n_cols) & col_allow[np.clip(idx, 0, max(n_cols - 1, 0))]
        row = np.repeat(np.arange(u_tot, dtype=np.int32), np.diff(ptr))[keep]
        col = idx[keep]
        val = np.log1p(cnt[keep].astype(np.float32))
        X = sparse.csr_matrix((val, (row, col)), shape=(u_tot, n_cols), dtype=np.float32)
        nnz = np.diff(X.indptr)
        valid_u = (nnz >= 2) & (nnz <= 1500)
        X = X[valid_u]
        src_v = src[valid_u]
        u_sc = 1.0 / np.sqrt(np.maximum(np.diff(X.indptr), 1).astype(np.float32))
        X_n = sparse.diags(u_sc) @ X

        # Inverse-volume source balancing: source_id=0 weight=1.0; historical sources share hist_total_ratio budget
        s0_mask = src_v == 0
        e0 = float(X_n[s0_mask].power(2).sum()) if np.any(s0_mask) else 1.0
        hist_ids = sorted(int(s) for s in np.unique(src_v) if int(s) != 0)
        per_hist_budget = (float(hist_total_ratio) * e0) / max(len(hist_ids), 1)
        src_w = {0: 1.0}
        u_mult = np.ones(X_n.shape[0], dtype=np.float32)
        for sid in hist_ids:
            sm = src_v == sid
            es = float(X_n[sm].power(2).sum())
            w_s = min(1.0, per_hist_budget / max(es, 1e-6))
            src_w[sid] = float(w_s)
            u_mult[sm] = math.sqrt(w_s)
        X_bal = sparse.diags(u_mult) @ X_n
        item_pop = np.asarray(X[s0_mask].getnnz(axis=0), dtype=np.float64) if np.any(s0_mask) else np.asarray(X.getnnz(axis=0), dtype=np.float64)
        return X_bal, item_pop, src_w

    X_t, item_pop, t_src_w = _build_balanced_csr(t_ptr, t_idx, t_cnt, t_src, n_tracks, allow)
    if prop_alpha > 0.0:
        log_c = np.log1p(item_pop)
        pos_m = (item_pop > 0) & allow
        beta = float(-prop_alpha * np.median(log_c[pos_m])) if pos_m.any() else 0.0
        p_j = np.clip(1.0 / (1.0 + np.exp(-np.clip(prop_alpha * log_c + beta, -10.0, 10.0))), 0.12, 0.98)
        col_sc = (1.0 / np.sqrt(p_j)).astype(np.float32)
        col_sc[~allow] = 0.0
        if pos_m.any():
            col_sc /= float(np.median(col_sc[pos_m]))
        X_use = X_t @ sparse.diags(col_sc)
    else:
        X_use = X_t

    G_dense = (X_use.T @ X_use).toarray().astype(np.float32)
    del X_t, X_use
    if a_ptr is not None and a_idx is not None and a_cnt is not None and a_src is not None and artist_graph_weight > 0.0:
        n_arts = int(arts.max()) + 1
        a_allow = np.ones(n_arts, dtype=bool)
        if excl_a:
            for ea in excl_a:
                if 0 <= ea < n_arts:
                    a_allow[ea] = False
        if excl_t:
            # Strict zero-leakage (matching external_lb_cf.py): exclude every artist owning an excluded track.
            for et in excl_t:
                a_et = int(arts[et])
                if 0 <= a_et < n_arts:
                    a_allow[a_et] = False
        X_a, _, a_src_w = _build_balanced_csr(a_ptr, a_idx, a_cnt, a_src, n_arts, a_allow)
        G_a = (X_a.T @ X_a).toarray().astype(np.float32)
        del X_a
        # Map artist Gram to track Gram normalized by median diagonal
        tr_diag = float(np.median(np.diag(G_dense)[np.diag(G_dense) > 0])) if np.any(np.diag(G_dense) > 0) else 1.0
        ar_diag = float(np.median(np.diag(G_a)[np.diag(G_a) > 0])) if np.any(np.diag(G_a) > 0) else 1.0
        scale_a = float(artist_graph_weight) * (tr_diag / max(ar_diag, 1e-6))
        a_map = arts.astype(np.int64)
        G_art_tr = G_a[np.ix_(a_map, a_map)] * scale_a
        G_art_tr[~allow, :] = 0.0
        G_art_tr[:, ~allow] = 0.0
        G_dense += G_art_tr
        del G_a, G_art_tr
    else:
        a_src_w = {}

    G_dense[~allow, :] = 0.0
    G_dense[:, ~allow] = 0.0

    # Solve dual-feasible RDLAE: P = (G + lam I)^(-1), s_j = max(lam, (1 - xi) / P_jj), B = -P * diag(s), diag(B) = 0
    lam = float(ease_l2)
    G_t = torch.from_numpy(G_dense)
    del G_dense
    G_t.diagonal().add_(lam)
    L_chol = torch.linalg.cholesky(G_t)
    P_t = torch.cholesky_inverse(L_chol)
    del G_t, L_chol
    p_diag = P_t.diagonal().clamp(min=1e-6)
    if rdlae_xi > 0.0:
        s_diag = torch.clamp((1.0 - float(rdlae_xi)) / p_diag, min=lam)
        B_t = -P_t * s_diag.unsqueeze(0)
    else:
        B_t = -P_t / p_diag.unsqueeze(0)
    B_t.diagonal().zero_()
    B_mat = B_t.numpy().astype(np.float32)
    del P_t, B_t

    B_sym = np.maximum(0.5 * (B_mat + B_mat.T), 0.0).astype(np.float32)
    del B_mat
    B_sym[arts[:, None] == arts[None, :]] = 0.0
    B_sym[~allow, :] = 0.0
    B_sym[:, ~allow] = 0.0
    np.fill_diagonal(B_sym, 0.0)

    edge_w: dict[tuple[int, int], float] = {}
    for i in range(n_tracks):
        if not allow[i]:
            continue
        row = B_sym[i]
        nz = np.where(row > 1e-4)[0]
        if len(nz) == 0:
            continue
        k = min(int(top_k_per_track), len(nz))
        top_k = nz[np.argpartition(-row[nz], k - 1)[:k]] if len(nz) > k else nz
        for j in top_k:
            jj = int(j)
            if i == jj:
                continue
            a, b = (i, jj) if i < jj else (jj, i)
            w_ij = float(row[jj])
            if w_ij > edge_w.get((a, b), 0.0):
                edge_w[(a, b)] = w_ij

    if edge_w:
        se = sorted(edge_w.items())
        pairs = np.array([e[0] for e in se], dtype=np.int64)
        weights = np.array([e[1] for e in se], dtype=np.float32)
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
        weights = np.zeros(0, dtype=np.float32)

    if len(pairs) > 0:
        flat_p = pairs.ravel()
        if excl_t:
            assert set(int(x) for x in flat_p).isdisjoint(excl_t), "LEAKAGE: excluded track in W3 RDLAE pairs!"
        if excl_a:
            assert set(int(arts[x]) for x in flat_p).isdisjoint(excl_a), "LEAKAGE: excluded artist in W3 RDLAE pairs!"
        assert np.all(arts[pairs[:, 0]] != arts[pairs[:, 1]]), "same-artist pair found!"

    row_sum = B_sym.sum(axis=1)
    svd_mask = (row_sum > 1e-3) & allow
    svd_target = np.zeros((n_tracks, svd_dim), dtype=np.float32)
    if svd_mask.sum() > 8:
        k_eff = min(int(svd_dim), int(svd_mask.sum()) - 2)
        torch.manual_seed(seed)
        U_s, S_s, _ = torch.svd_lowrank(torch.from_numpy(B_sym), q=k_eff, niter=3)
        emb_s = (U_s * torch.sqrt(S_s.clamp(min=0.0)).unsqueeze(0)).numpy().astype(np.float32)
        emb_s[~svd_mask] = 0.0
        norms = np.linalg.norm(emb_s, axis=1, keepdims=True)
        emb_s = np.where(norms > 1e-6, emb_s / np.maximum(norms, 1e-8), 0.0)
        svd_target[:, :k_eff] = emb_s.astype(np.float32)
        if excl_t:
            assert np.all(svd_target[list(excl_t)] == 0.0), "LEAKAGE: excluded track has non-zero SVD target!"
    del B_sym

    return {
        "pairs": pairs,
        "weights": weights,
        "svd_target": svd_target,
        "svd_mask": svd_mask,
        "n_pairs": int(len(pairs)),
        "n_svd_covered_tracks": int(svd_mask.sum()),
        "meta": meta,
        "source_weights": {"track": t_src_w, "artist": a_src_w},
    }


# ---------------------------------------------------------------------------
# 4. 100% Audio-Inductive CF Projector Bundle (Main + R6 + 5-Fold OOF)
# ---------------------------------------------------------------------------


def train_inductive_cf_bundle(
    cf_inputs: list[np.ndarray],
    anchor_indices: tuple[int, ...],
    arts: np.ndarray,
    ext_npz: Path,
    held_r6_set: set[int],
    *,
    proj_dim: int = 512,
    steps: int = 1400,
    oof_steps: int = 900,
    svd_dim: int = 384,
    woodbury_rank: int = 0,
    n_oof_folds: int = 5,
    train_oof: bool = True,
    device: str = "cpu",
    seed: int = 7,
    cache_path: Path | None = None,
    reuse_cache: bool = True,
    need_main_model: bool = True,
    need_fold_embs: bool = False,
) -> dict[str, Any]:
    """Train 100% audio-inductive `AttentiveStatsCFProjector` models for Main, R6, and 5-fold OOF.

    ZERO transductive `Z_tgt` lookup anywhere! Every returned CF embedding is produced strictly by
    `model(audio_views)` + allow-only PCA whitening. Also returns the live trained `model_main`
    and its whiteners so the random-noise-audio mutant test can directly run inference on noise.
    """
    n_tracks = len(arts)
    allow_r6 = np.ones(n_tracks, dtype=bool)
    if held_r6_set:
        allow_r6[list(held_r6_set)] = False

    # Fast-path: reuse cached R6/OOF inductive CF arrays when available and fold_embs are not needed
    if (
        cache_path is not None
        and cache_path.exists()
        and reuse_cache
        and not need_fold_embs
    ):
        with np.load(cache_path, allow_pickle=False) as cached:
            req_keys = ("cf_main_s", "cf_main_m", "r_cf_main_s", "r_cf_main_m", "cf_r6_s", "cf_r6_m", "r_cf_r6_s", "r_cf_r6_m")
            if train_oof:
                req_keys = req_keys + ("cf_oof_s", "cf_oof_m", "r_cf_oof_s", "r_cf_oof_m")
            cache_ok = all(k in cached.files for k in req_keys) and cached["cf_r6_s"].shape == (n_tracks, proj_dim)
            if cache_ok:
                log.info("Reusing cached inductive CF embeddings from %s (need_main_model=%s)", cache_path, need_main_model)
                cf_r6_s = _l2_norm(cached["cf_r6_s"].astype(np.float32), axis=-1)
                cf_r6_m = _l2_norm(cached["cf_r6_m"].astype(np.float32), axis=-1)
                r_cf_r6_s = cached["r_cf_r6_s"].astype(np.float32)
                r_cf_r6_m = cached["r_cf_r6_m"].astype(np.float32)
                if train_oof:
                    cf_oof_s = _l2_norm(cached["cf_oof_s"].astype(np.float32), axis=-1)
                    cf_oof_m = _l2_norm(cached["cf_oof_m"].astype(np.float32), axis=-1)
                    r_cf_oof_s = cached["r_cf_oof_s"].astype(np.float32)
                    r_cf_oof_m = cached["r_cf_oof_m"].astype(np.float32)
                else:
                    cf_oof_s = np.zeros((n_tracks, proj_dim), dtype=np.float32)
                    cf_oof_m = np.zeros((n_tracks, proj_dim), dtype=np.float32)
                    r_cf_oof_s = np.zeros(n_tracks, dtype=np.float32)
                    r_cf_oof_m = np.zeros(n_tracks, dtype=np.float32)

                if need_main_model:
                    ext_main = build_lb_rdlae_pairs_and_svd(
                        ext_npz,
                        ease_l2=25.0,
                        prop_alpha=0.65,
                        rdlae_xi=0.45,
                        top_k_per_track=35,
                        svd_dim=svd_dim,
                        woodbury_rank=woodbury_rank,
                        seed=seed,
                    )
                    model_main, cf_main_raw = train_attentive_stats_cf_projector(
                        cf_inputs,
                        ext_main["pairs"],
                        ext_main["weights"],
                        arts,
                        anchor_indices=anchor_indices,
                        svd_target=ext_main["svd_target"],
                        svd_mask=ext_main["svd_mask"],
                        proj_dim=proj_dim,
                        steps=steps,
                        batch_size=384,
                        lr=1.5e-3,
                        geo_weight=0.25,
                        svd_weight=0.40,
                        noise_std=0.12,
                        device=device,
                        seed=seed,
                    )
                    cf_main_s, w_main_s = fit_whiten_allow_only(cf_main_raw, k=proj_dim, eps_ratio=0.005, power=0.50, seed=seed)
                    cf_main_m, w_main_m = fit_whiten_allow_only(cf_main_raw, k=proj_dim, eps_ratio=0.04, power=0.50, seed=seed + 1)
                    r_cf_main_s = compute_csls_hubness(cf_main_s, 20)
                    r_cf_main_m = compute_csls_hubness(cf_main_m, 20)
                    n_pairs_main = ext_main["n_pairs"]
                    n_svd_main = ext_main["n_svd_covered_tracks"]
                else:
                    model_main = None
                    w_main_s = None
                    w_main_m = None
                    cf_main_s = _l2_norm(cached["cf_main_s"].astype(np.float32), axis=-1)
                    cf_main_m = _l2_norm(cached["cf_main_m"].astype(np.float32), axis=-1)
                    r_cf_main_s = cached["r_cf_main_s"].astype(np.float32)
                    r_cf_main_m = cached["r_cf_main_m"].astype(np.float32)
                    n_pairs_main = int(cached["n_pairs_main"]) if "n_pairs_main" in cached.files else -1
                    n_svd_main = int(cached["n_svd_main"]) if "n_svd_main" in cached.files else -1

                return {
                    "model_main": model_main,
                    "w_main_s": w_main_s,
                    "w_main_m": w_main_m,
                    "cf_main_s": cf_main_s,
                    "cf_main_m": cf_main_m,
                    "r_cf_main_s": r_cf_main_s,
                    "r_cf_main_m": r_cf_main_m,
                    "cf_r6_s": cf_r6_s,
                    "cf_r6_m": cf_r6_m,
                    "r_cf_r6_s": r_cf_r6_s,
                    "r_cf_r6_m": r_cf_r6_m,
                    "cf_oof_s": cf_oof_s,
                    "cf_oof_m": cf_oof_m,
                    "r_cf_oof_s": r_cf_oof_s,
                    "r_cf_oof_m": r_cf_oof_m,
                    "fold_embs": [],
                    "art_fold": {},
                    "n_pairs_main": n_pairs_main,
                    "n_svd_main": n_svd_main,
                    "n_pairs_r6": int(cached["n_pairs_r6"]) if "n_pairs_r6" in cached.files else -1,
                    "n_svd_r6": int(cached["n_svd_r6"]) if "n_svd_r6" in cached.files else -1,
                }

    # 1. Main inductive projector (100% audio-only inference, zero Z_tgt!)
    ext_main = build_lb_rdlae_pairs_and_svd(
        ext_npz,
        ease_l2=25.0,
        prop_alpha=0.65,
        rdlae_xi=0.45,
        top_k_per_track=35,
        svd_dim=svd_dim,
        woodbury_rank=woodbury_rank,
        seed=seed,
    )
    model_main, cf_main_raw = train_attentive_stats_cf_projector(
        cf_inputs,
        ext_main["pairs"],
        ext_main["weights"],
        arts,
        anchor_indices=anchor_indices,
        svd_target=ext_main["svd_target"],
        svd_mask=ext_main["svd_mask"],
        proj_dim=proj_dim,
        steps=steps,
        batch_size=384,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        device=device,
        seed=seed,
    )
    cf_main_s, w_main_s = fit_whiten_allow_only(cf_main_raw, k=proj_dim, eps_ratio=0.005, power=0.50, seed=seed)
    cf_main_m, w_main_m = fit_whiten_allow_only(cf_main_raw, k=proj_dim, eps_ratio=0.04, power=0.50, seed=seed + 1)
    r_cf_main_s = compute_csls_hubness(cf_main_s, 20)
    r_cf_main_m = compute_csls_hubness(cf_main_m, 20)

    # 2. Strict R6 inductive projector (held_r6 excluded from RDLAE, SVD, projector, AND whitening!)
    ext_r6 = build_lb_rdlae_pairs_and_svd(
        ext_npz,
        exclude_track_ids=held_r6_set,
        ease_l2=25.0,
        prop_alpha=0.65,
        rdlae_xi=0.45,
        top_k_per_track=35,
        svd_dim=svd_dim,
        woodbury_rank=woodbury_rank,
        seed=seed + 10,
    )
    _, cf_r6_raw = train_attentive_stats_cf_projector(
        cf_inputs,
        ext_r6["pairs"],
        ext_r6["weights"],
        arts,
        anchor_indices=anchor_indices,
        svd_target=ext_r6["svd_target"],
        svd_mask=ext_r6["svd_mask"],
        proj_dim=proj_dim,
        steps=steps,
        batch_size=384,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        device=device,
        seed=seed + 10,
    )
    cf_r6_s, _ = fit_whiten_allow_only(cf_r6_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=0.005, power=0.50, seed=seed + 10)
    cf_r6_m, _ = fit_whiten_allow_only(cf_r6_raw, allow_mask=allow_r6, k=proj_dim, eps_ratio=0.04, power=0.50, seed=seed + 11)
    r_cf_r6_s = compute_csls_hubness(cf_r6_s, 20)
    r_cf_r6_m = compute_csls_hubness(cf_r6_m, 20)

    # 3. Strictly artist-disjoint 5-fold OOF inductive CF embeddings (for clean OOF Stage-2 & OOF R6!)
    uniq_arts = np.unique(arts)
    perm_arts = np.random.default_rng(2026).permutation(uniq_arts)
    art_fold = {int(a): int(i % n_oof_folds) for i, a in enumerate(perm_arts)}
    track_fold = np.array([art_fold[int(a)] for a in arts], dtype=np.int64)

    cf_oof_s = np.zeros((n_tracks, proj_dim), dtype=np.float32)
    cf_oof_m = np.zeros((n_tracks, proj_dim), dtype=np.float32)
    fold_embs: list[dict[str, np.ndarray]] = []
    if train_oof:
        for fi in range(n_oof_folds):
            held_a = {a for a, ff in art_fold.items() if ff == fi}
            f_mask = track_fold == fi
            f_allow = (~f_mask) & allow_r6
            ext_f = build_lb_rdlae_pairs_and_svd(
                ext_npz,
                exclude_track_ids=held_r6_set,
                exclude_artist_ids=held_a,
                ease_l2=25.0,
                prop_alpha=0.65,
                rdlae_xi=0.45,
                top_k_per_track=35,
                svd_dim=svd_dim,
                woodbury_rank=woodbury_rank,
                seed=seed + 100 + fi,
            )
            _, cf_f_raw = train_attentive_stats_cf_projector(
                cf_inputs,
                ext_f["pairs"],
                ext_f["weights"],
                arts,
                anchor_indices=anchor_indices,
                svd_target=ext_f["svd_target"],
                svd_mask=ext_f["svd_mask"],
                proj_dim=proj_dim,
                steps=oof_steps,
                batch_size=384,
                lr=1.5e-3,
                geo_weight=0.25,
                svd_weight=0.40,
                noise_std=0.12,
                device=device,
                seed=seed + 100 + fi,
            )
            cf_fs, _ = fit_whiten_allow_only(cf_f_raw, allow_mask=f_allow, k=proj_dim, eps_ratio=0.005, power=0.50, seed=seed + 100 + fi)
            cf_fm, _ = fit_whiten_allow_only(cf_f_raw, allow_mask=f_allow, k=proj_dim, eps_ratio=0.04, power=0.50, seed=seed + 200 + fi)
            cf_oof_s[f_mask] = cf_fs[f_mask]
            cf_oof_m[f_mask] = cf_fm[f_mask]
            fold_embs.append({
                "cf_s": cf_fs,
                "cf_m": cf_fm,
                "r_cf_s": compute_csls_hubness(cf_fs, 20),
                "r_cf_m": compute_csls_hubness(cf_fm, 20),
            })
            del ext_f, cf_f_raw
            gc.collect()

    r_cf_oof_s = compute_csls_hubness(cf_oof_s, 20) if train_oof else np.zeros(n_tracks, dtype=np.float32)
    r_cf_oof_m = compute_csls_hubness(cf_oof_m, 20) if train_oof else np.zeros(n_tracks, dtype=np.float32)

    bundle = {
        "model_main": model_main,
        "w_main_s": w_main_s,
        "w_main_m": w_main_m,
        "cf_main_s": cf_main_s,
        "cf_main_m": cf_main_m,
        "r_cf_main_s": r_cf_main_s,
        "r_cf_main_m": r_cf_main_m,
        "cf_r6_s": cf_r6_s,
        "cf_r6_m": cf_r6_m,
        "r_cf_r6_s": r_cf_r6_s,
        "r_cf_r6_m": r_cf_r6_m,
        "cf_oof_s": cf_oof_s,
        "cf_oof_m": cf_oof_m,
        "r_cf_oof_s": r_cf_oof_s,
        "r_cf_oof_m": r_cf_oof_m,
        "fold_embs": fold_embs,
        "art_fold": art_fold,
        "n_pairs_main": ext_main["n_pairs"],
        "n_svd_main": ext_main["n_svd_covered_tracks"],
        "n_pairs_r6": ext_r6["n_pairs"],
        "n_svd_r6": ext_r6["n_svd_covered_tracks"],
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            cf_main_s=cf_main_s.astype(np.float16),
            cf_main_m=cf_main_m.astype(np.float16),
            r_cf_main_s=r_cf_main_s,
            r_cf_main_m=r_cf_main_m,
            cf_r6_s=cf_r6_s.astype(np.float16),
            cf_r6_m=cf_r6_m.astype(np.float16),
            r_cf_r6_s=r_cf_r6_s,
            r_cf_r6_m=r_cf_r6_m,
            cf_oof_s=cf_oof_s.astype(np.float16),
            cf_oof_m=cf_oof_m.astype(np.float16),
            r_cf_oof_s=r_cf_oof_s,
            r_cf_oof_m=r_cf_oof_m,
            n_pairs_main=np.int64(ext_main["n_pairs"]),
            n_svd_main=np.int64(ext_main["n_svd_covered_tracks"]),
            n_pairs_r6=np.int64(ext_r6["n_pairs"]),
            n_svd_r6=np.int64(ext_r6["n_svd_covered_tracks"]),
        )
    return bundle


# ---------------------------------------------------------------------------
# 5. Random-Noise-Audio Mutant Test (Zero Transductive Z_tgt Proof!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_random_noise_inductive_mutant_p6(
    model_main: AttentiveStatsCFProjector,
    w_main_s: PCAWhitener,
    w_main_m: PCAWhitener,
    cf_inputs_clean: list[np.ndarray],
    views_clean: dict[str, np.ndarray],
    prec_m: dict[str, np.ndarray],
    bg_grams_m: dict[str, np.ndarray],
    cfg_v3: UnifiedV3Config,
    arts: np.ndarray,
    eval_users: list[dict[str, Any]],
    p6_ctx_base: dict[str, Any],
    *,
    maxsim_alpha: float = 0.12,
    device: str = "cpu",
    seed: int = 1337,
) -> dict[str, Any]:
    """Replace ALL catalog audio views with Gaussian noise and run the exact Stage-1 inductive path.

    Proves ZERO transductive `Z_tgt` lookup: replacing audio with Gaussian noise MUST collapse
    Stage-1 inductive `bench_p6` cold NDCG@20 to `~0.005` (near random chance).
    """
    rng = np.random.default_rng(seed)
    noise_cf_inputs: list[np.ndarray] = []
    for arr in cf_inputs_clean:
        z = rng.standard_normal(arr.shape).astype(np.float32)
        noise_cf_inputs.append(_l2_norm(z, axis=-1))

    model_main = model_main.to(device).eval()
    vt_noise = [torch.from_numpy(v).to(device) for v in noise_cf_inputs]
    cf_noise_raw = model_main(vt_noise, noise_std=0.0).cpu().numpy().astype(np.float32)
    model_main.cpu()

    cf_noise_s = w_main_s.transform(cf_noise_raw, l2_norm=True).astype(np.float32)
    cf_noise_m = w_main_m.transform(cf_noise_raw, l2_norm=True).astype(np.float32)
    r_cf_ns = compute_csls_hubness(cf_noise_s, 20)
    r_cf_nm = compute_csls_hubness(cf_noise_m, 20)

    noise_views: dict[str, np.ndarray] = {}
    for k in ("mu_s", "mu_m", "mert_s", "clap2_s", "omar_w", "stems_w"):
        z = _l2_norm(rng.standard_normal(views_clean[k].shape).astype(np.float32), axis=-1)
        noise_views[k] = z
        noise_views[f"r_{k}"] = compute_csls_hubness(z, 20)
    for k in ("mu3_w", "c23_w", "me3_w"):
        noise_views[k] = _l2_norm(rng.standard_normal(views_clean[k].shape).astype(np.float32), axis=-1)

    specs = make_p6g_stage1_specs(cf_noise_s, r_cf_ns, cf_noise_m, r_cf_nm, noise_views, prec_m)
    for sp in specs:
        if sp.name in bg_grams_m:
            sp.bg_gram = bg_grams_m[sp.name]
    u_noise = EigenRhythmUnifiedV3(specs, cfg_v3)
    c_items = [u["c_train_items"] for u in eval_users]
    r_items = [u["r6_train_items"] for u in eval_users]
    sc_n = combine_track_and_artist_coherence(
        *u_noise.score_components(c_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    sr_n = combine_track_and_artist_coherence(
        *u_noise.score_components(r_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    if maxsim_alpha > 0.0:
        ms_c = score_3chunk_maxsim_stage1(noise_views, c_items, arts, precs=prec_m, bg_grams=bg_grams_m, v3_cfg=cfg_v3)
        ms_r = score_3chunk_maxsim_stage1(noise_views, r_items, arts, precs=prec_m, bg_grams=bg_grams_m, v3_cfg=cfg_v3)
        sc_n = (1.0 - maxsim_alpha) * zscore_rows(sc_n) + maxsim_alpha * ms_c
        sr_n = (1.0 - maxsim_alpha) * zscore_rows(sr_n) + maxsim_alpha * ms_r

    pl = CallableRankerPlugin("random_noise_audio_mutant", lambda c: c["base_scores"])
    ctx_n = {**p6_ctx_base, "base_scores": sc_n, "r6_eval_ctx": {"base_scores": sr_n}}
    res_cap2 = eval_bench_p6(pl, ctx_n, cap=2, n_boot=50, enforce_depth_gate=False)
    res_peak = eval_bench_p6(pl, ctx_n, cap=None, n_boot=50, enforce_depth_gate=False)
    cold_cap2 = float(res_cap2["cold_ndcg@20"]["mean"])
    cold_peak = float(res_peak["cold_ndcg@20"]["mean"])
    r6_v = res_cap2["r6_ndcg@20"]
    r6_mean = float(r6_v["mean"]) if isinstance(r6_v, dict) else float(r6_v)
    passed = bool(cold_cap2 < 0.015 and cold_peak < 0.015)
    return {
        "passed": passed,
        "cold_ndcg20_cap2": round(cold_cap2, 6),
        "cold_ndcg20_peak": round(cold_peak, 6),
        "r6_ndcg20_cap2": round(r6_mean, 6),
        "roc_auc": round(float(res_cap2["roc_auc"]), 6),
        "threshold_max_ndcg20": 0.015,
    }


@torch.no_grad()
def run_random_noise_inductive_mutant_ug1k(
    model_main: AttentiveStatsCFProjector,
    w_main_s: PCAWhitener,
    w_main_m: PCAWhitener,
    cf_inputs_clean: list[np.ndarray],
    views_clean: dict[str, np.ndarray],
    prec_m: dict[str, np.ndarray],
    bg_grams_m: dict[str, np.ndarray],
    cfg_ug: UnifiedV3Config,
    arts: np.ndarray,
    corpus: dict[str, Any],
    neutral: np.ndarray,
    *,
    maxsim_alpha: float = 0.0,
    device: str = "cpu",
    seed: int = 1337,
) -> dict[str, Any]:
    """Replace ALL `ug1k` catalog audio views with Gaussian noise and run the exact Stage-1 inductive path.

    Proves ZERO transductive `Z_tgt` lookup on `ug1k`: replacing audio with Gaussian noise MUST
    collapse Stage-1 inductive `ug1k` cold NDCG@20 to `< 0.015` (near random chance).
    """
    rng = np.random.default_rng(seed)
    noise_cf_inputs: list[np.ndarray] = []
    for arr in cf_inputs_clean:
        z = rng.standard_normal(arr.shape).astype(np.float32)
        noise_cf_inputs.append(_l2_norm(z, axis=-1))

    model_main = model_main.to(device).eval()
    vt_noise = [torch.from_numpy(v).to(device) for v in noise_cf_inputs]
    cf_noise_raw = model_main(vt_noise, noise_std=0.0).cpu().numpy().astype(np.float32)
    model_main.cpu()

    cf_noise_s = w_main_s.transform(cf_noise_raw, l2_norm=True).astype(np.float32)
    cf_noise_m = w_main_m.transform(cf_noise_raw, l2_norm=True).astype(np.float32)
    r_cf_ns = compute_csls_hubness(cf_noise_s, 20)
    r_cf_nm = compute_csls_hubness(cf_noise_m, 20)

    noise_views: dict[str, np.ndarray] = {}
    for k in ("mu_s", "mu_m", "mert_s", "clap2_s", "omar_w", "stems_w"):
        z = _l2_norm(rng.standard_normal(views_clean[k].shape).astype(np.float32), axis=-1)
        noise_views[k] = z
        noise_views[f"r_{k}"] = compute_csls_hubness(z, 20)
    for k in ("mu3_w", "c23_w", "me3_w"):
        noise_views[k] = _l2_norm(rng.standard_normal(views_clean[k].shape).astype(np.float32), axis=-1)

    specs = make_p6g_stage1_specs(cf_noise_s, r_cf_ns, cf_noise_m, r_cf_nm, noise_views, prec_m)
    for sp in specs:
        if sp.name in bg_grams_m:
            sp.bg_gram = bg_grams_m[sp.name]
    u_noise = EigenRhythmUnifiedV3(specs, cfg_ug)
    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    st_n = combine_track_and_artist_coherence(
        *u_noise.score_components(t_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    sc_n = combine_track_and_artist_coherence(
        *u_noise.score_components(c_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    sr_n = combine_track_and_artist_coherence(
        *u_noise.score_components(r_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    if maxsim_alpha > 0.0:
        st_n = (1.0 - maxsim_alpha) * zscore_rows(st_n) + maxsim_alpha * score_3chunk_maxsim_stage1(noise_views, t_items, arts, precs=prec_m, bg_grams=bg_grams_m, v3_cfg=cfg_ug)
        sc_n = (1.0 - maxsim_alpha) * zscore_rows(sc_n) + maxsim_alpha * score_3chunk_maxsim_stage1(noise_views, c_items, arts, precs=prec_m, bg_grams=bg_grams_m, v3_cfg=cfg_ug)
        sr_n = (1.0 - maxsim_alpha) * zscore_rows(sr_n) + maxsim_alpha * score_3chunk_maxsim_stage1(noise_views, r_items, arts, precs=prec_m, bg_grams=bg_grams_m, v3_cfg=cfg_ug)

    pl = CallableRankerPlugin("ug1k_random_noise_audio_mutant", lambda c: c["base_scores"])
    res_n = eval_bench_ug1k(
        pl,
        {
            "corpus": corpus,
            "arts": arts,
            "neutral_emb": neutral,
            "temporal_ctx": {"base_scores": st_n},
            "cold_ctx": {"base_scores": sc_n},
            "r6_ctx": {"base_scores": sr_n},
        },
        cap=None,
        n_boot=50,
        enforce_depth_gate=False,
    )
    cold_ndcg = float(res_n["cold_ndcg@20"])
    passed = bool(cold_ndcg < 0.015)
    return {
        "passed": passed,
        "cold_ndcg20": round(cold_ndcg, 6),
        "ultra_underground_ndcg20": round(float(res_n["ultra_underground_ndcg@20"]), 6),
        "indie_underground_ndcg20": round(float(res_n["indie_underground_ndcg@20"]), 6),
        "r6_ndcg20": round(float(res_n["r6_ndcg@20"]), 6),
        "roc_auc": round(float(res_n["roc_auc"]), 6),
        "threshold_max_ndcg20": 0.015,
    }


# ---------------------------------------------------------------------------
# 6. Shared Stage-2 Helpers (History Packing, Val Weight Search, Ensembling)
# ---------------------------------------------------------------------------


def _pack_user_histories(user_items: list[tuple[np.ndarray, np.ndarray]], max_len: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u_cnt = len(user_items)
    h_idx = np.zeros((u_cnt, max_len), dtype=np.int64)
    h_w = np.zeros((u_cnt, max_len), dtype=np.float32)
    h_mask = np.zeros((u_cnt, max_len), dtype=bool)
    for ui, (idxs, ws) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        if len(idxs) > max_len:
            ord_h = np.argsort(-ws)[:max_len]
            idxs, ws = idxs[ord_h], ws[ord_h]
        L = len(idxs)
        h_idx[ui, :L] = idxs
        h_w[ui, :L] = ws
        h_mask[ui, :L] = True
    return h_idx, h_w, h_mask


def _grid_search_ensemble_weights(
    preds_dict: dict[str, np.ndarray],
    y_val: np.ndarray,
    cand_arts: np.ndarray,
    *,
    cap: int | None = 2,
    step: float = 0.05,
) -> tuple[dict[str, float], np.ndarray, float]:
    """Grid-search convex simplex weights over 2 or 3 Stage-2 models strictly on disjoint val."""
    from eigenrhythm.model.phase8_wave2 import _eval_val_ndcg20_fast

    names = list(preds_dict.keys())
    z_preds = {k: zscore_rows(np.asarray(v, dtype=np.float32)) for k, v in preds_dict.items()}
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    best_score = -1.0
    best_w: dict[str, float] = {k: 1.0 / len(names) for k in names}
    best_blend = sum(z_preds[k] * best_w[k] for k in names)

    if len(names) == 2:
        n0, n1 = names
        for w0 in grid:
            w1 = round(1.0 - float(w0), 4)
            bl = float(w0) * z_preds[n0] + w1 * z_preds[n1]
            sc = _eval_val_ndcg20_fast(bl, y_val, cand_arts, max_per_artist=cap)
            if sc > best_score:
                best_score = sc
                best_w = {n0: float(w0), n1: float(w1)}
                best_blend = bl
    elif len(names) == 3:
        n0, n1, n2 = names
        for w0 in grid:
            for w1 in grid:
                w2 = round(1.0 - float(w0) - float(w1), 4)
                if w2 < -1e-6:
                    continue
                w2 = max(0.0, w2)
                bl = float(w0) * z_preds[n0] + float(w1) * z_preds[n1] + w2 * z_preds[n2]
                sc = _eval_val_ndcg20_fast(bl, y_val, cand_arts, max_per_artist=cap)
                if sc > best_score:
                    best_score = sc
                    best_w = {n0: float(w0), n1: float(w1), n2: float(w2)}
                    best_blend = bl
    return best_w, best_blend.astype(np.float32), float(best_score)


def _strip_depth_correlated_cols(
    X_tr: np.ndarray,
    C_tr: np.ndarray,
    arts: np.ndarray,
    other_arrays: Sequence[np.ndarray],
    *,
    max_abs_corr: float = 0.25,
) -> list[int]:
    """Zero out any Stage-2 feature column correlated with artist depth (prevents W1-BUG-2)."""
    n_other_all = np.array([int((arts == a).sum()) - 1 for a in arts], dtype=np.float32)
    tr_depth = np.log1p(n_other_all[np.asarray(C_tr, dtype=np.int64)]).ravel()
    tr_depth_z = (tr_depth - tr_depth.mean()) / (tr_depth.std() + 1e-8)
    drop_cols: list[int] = []
    for fi in range(X_tr.shape[-1]):
        col = X_tr[:, :, fi].ravel()
        sd = float(col.std())
        if sd < 1e-8:
            continue
        r = abs(float(np.mean(((col - col.mean()) / sd) * tr_depth_z)))
        if r > max_abs_corr:
            drop_cols.append(fi)
    if drop_cols:
        X_tr[:, :, drop_cols] = 0.0
        for arr in other_arrays:
            arr[:, :, drop_cols] = 0.0
    return drop_cols


def _make_pure_audio_rich_specs(
    views: dict[str, np.ndarray],
    precs: dict[str, np.ndarray] | None = None,
    bg_grams: dict[str, np.ndarray] | None = None,
) -> list[UnifiedViewSpec]:
    """Rich 0%-CF pure-audio specs including 3-chunk temporal stats & K=6 sub-tokens."""
    p = precs or {}
    bg = bg_grams or {}
    specs = [
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.28 * 0.88, w_csls=0.28 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mu_s"), bg_gram=bg.get("mu_s")),
        UnifiedViewSpec("mu_st", views["mu_st"], views["r_mu_st"], w_ridge=0.07 * 0.88, w_csls=0.07 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mu_st"), bg_gram=bg.get("mu_st")),
        UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.28 * 0.88, w_csls=0.28 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("clap2_s"), bg_gram=bg.get("clap2_s")),
        UnifiedViewSpec("clap2_st", views["clap2_st"], views["r_clap2_st"], w_ridge=0.07 * 0.88, w_csls=0.07 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("clap2_st"), bg_gram=bg.get("clap2_st")),
        UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.16 * 0.88, w_csls=0.16 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mert_s"), bg_gram=bg.get("mert_s")),
        UnifiedViewSpec("mert_std", views["mert_std"], views["r_mert_std"], w_ridge=0.04 * 0.88, w_csls=0.04 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("mert_std"), bg_gram=bg.get("mert_std")),
        UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_ridge=0.05 * 0.88, w_csls=0.05 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("stems_w"), bg_gram=bg.get("stems_w")),
        UnifiedViewSpec("omar_k_st", views["omar_k_st"], views["r_omar_k_st"], w_ridge=0.05 * 0.88, w_csls=0.05 * 0.12, ridge_lam=10.0, ridge_bg=3.0, eb_prec=p.get("omar_k_st"), bg_gram=bg.get("omar_k_st")),
    ]
    return specs


def _build_p6_stage2_chunked_clean(
    users: list[dict[str, Any]],
    views: dict[str, np.ndarray],
    precs: dict[str, np.ndarray],
    bg_grams: dict[str, np.ndarray],
    arts: np.ndarray,
    cfg_v3: UnifiedV3Config,
    *,
    top_k: int = 500,
    maxsim_alpha: float = 0.10,
    exclude_track_ids: set[int] | None = None,
    chunk_size: int = 800,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Build clean debiased `(U, K, 48)` Stage-2 features (`build_wave1_stage2_features` + 5 pure-audio MaxSim/dyn)."""
    specs = make_p6g_stage1_specs(views["cf_s"], views["r_cf_s"], views["cf_m"], views["r_cf_m"], views, precs)
    for sp in specs:
        if sp.name in bg_grams:
            sp.bg_gram = bg_grams[sp.name]
    u_v3 = EigenRhythmUnifiedV3(specs, cfg_v3)
    n_tracks = len(arts)
    excl_mask = np.zeros(n_tracks, dtype=bool)
    if exclude_track_ids:
        excl_mask[list(exclude_track_ids)] = True

    aux_cat: dict[str, np.ndarray] | None = None
    X_chunks, Y_chunks, C_chunks, A_chunks, PA_chunks = [], [], [], [], []
    all_items: list[tuple[np.ndarray, np.ndarray]] = []

    for i0 in range(0, len(users), chunk_size):
        sub_u = users[i0 : i0 + chunk_size]
        u_items = [u["train_items"] for u in sub_u]
        all_items.extend(u_items)
        s_tr, s_ar = u_v3.score_components(u_items, arts, compute_artist_coherence=True)
        sc = combine_track_and_artist_coherence(s_tr, s_ar, arts, beta=cfg_v3.artist_coherence_beta, tau=cfg_v3.artist_coherence_tau, variance_preserve=True)
        if maxsim_alpha > 0.0:
            ms = score_3chunk_maxsim_stage1(views, u_items, arts, precs=precs, bg_grams=bg_grams, v3_cfg=cfg_v3)
            sc = (1.0 - maxsim_alpha) * zscore_rows(sc) + maxsim_alpha * ms

        cands = np.zeros((len(sub_u), top_k), dtype=np.int64)
        ys = np.zeros((len(sub_u), top_k), dtype=np.float32)
        for ui, u in enumerate(sub_u):
            seen = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
            pool_m = ~np.isin(arts, seen)
            if exclude_track_ids:
                pool_m &= ~excl_mask
            pool = np.where(pool_m)[0]
            ck = fast_rank_subset(sc[ui], pool, top_k=top_k)
            cands[ui, : len(ck)] = ck
            tp = u.get("test_plays") or {}
            if tp:
                for pos, tid in enumerate(ck):
                    p_cnt = tp.get(int(tid), 0.0)
                    if p_cnt > 0:
                        ys[ui, pos] = float(math.log1p(p_cnt))
            else:
                ys[ui, : len(ck)] = np.isin(ck, list(u["test_tracks"])).astype(np.float32)

        if aux_cat is None:
            E_cf_t = torch.from_numpy(views["cf_s"])
            cat_kde = torch.empty(n_tracks, dtype=torch.float32)
            log_n = math.log(max(n_tracks, 1))
            for k0 in range(0, n_tracks, 1024):
                k1 = min(n_tracks, k0 + 1024)
                cat_kde[k0:k1] = torch.logsumexp((E_cf_t[k0:k1] @ E_cf_t.T) / 0.15, dim=1) - log_n
            loo_cf, _ = make_loo_artist_embeddings(views["cf_s"], arts)
            loo_mu, _ = make_loo_artist_embeddings(views["mu_s"], arts)
            loo_me, _ = make_loo_artist_embeddings(views["mert_s"], arts)
            loo_c2, _ = make_loo_artist_embeddings(views["clap2_s"], arts)
            aux_cat = {
                "cat_kde_cf": cat_kde.numpy().astype(np.float32),
                "loo_cf": loo_cf,
                "loo_mu": loo_mu,
                "loo_mert": loo_me,
                "loo_c2": loo_c2,
                "coh_cf": np.sum(views["cf_s"] * loo_cf, axis=1).astype(np.float32),
                "coh_mu": np.sum(views["mu_s"] * loo_mu, axis=1).astype(np.float32),
                "coh_c2": np.sum(views["clap2_s"] * loo_c2, axis=1).astype(np.float32),
            }

        X_w1, A_w1, PA_w1, _ = build_wave1_stage2_features(
            u_items,
            [cands[i] for i in range(len(sub_u))],
            sc,
            views,
            arts,
            atyp_clap2=views["atyp_clap2"],
            atyp_mulan=views["atyp_mulan"],
            precs=precs,
            bg_grams=bg_grams,
            v3_cfg=cfg_v3,
            catalog_aux=aux_cat,
        )
        X_extra = compute_stage2_multichunk_extra_features(u_items, cands, views, device=device)
        X_chunks.append(np.concatenate([X_w1, X_extra], axis=-1).astype(np.float32))
        Y_chunks.append(ys)
        C_chunks.append(cands)
        A_chunks.append(A_w1)
        PA_chunks.append(PA_w1)

    return (
        np.concatenate(X_chunks, axis=0),
        np.concatenate(Y_chunks, axis=0),
        np.concatenate(C_chunks, axis=0),
        np.concatenate(A_chunks, axis=0),
        np.concatenate(PA_chunks, axis=0),
        all_items,
    )


def _build_eval_stage2_feats(
    u_items: list[tuple[np.ndarray, np.ndarray]],
    cands: np.ndarray,
    base_scores: np.ndarray,
    views: dict[str, np.ndarray],
    precs: dict[str, np.ndarray],
    bg_grams: dict[str, np.ndarray],
    arts: np.ndarray,
    cfg_v3: UnifiedV3Config,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_w1, A_w1, PA_w1, _ = build_wave1_stage2_features(
        u_items,
        [cands[i] for i in range(len(cands))],
        base_scores,
        views,
        arts,
        atyp_clap2=views["atyp_clap2"],
        atyp_mulan=views["atyp_mulan"],
        precs=precs,
        bg_grams=bg_grams,
        v3_cfg=cfg_v3,
    )
    X_extra = compute_stage2_multichunk_extra_features(u_items, cands, views, device=device)
    return np.concatenate([X_w1, X_extra], axis=-1).astype(np.float32), A_w1, PA_w1


# ---------------------------------------------------------------------------
# 7. Full `bench_p6` 100% Audio-Inductive Evaluator (Wave-2 LB or Wave-3 LB)
# ---------------------------------------------------------------------------


def _fit_fold_inductive_precisions_and_bg(
    views: dict[str, np.ndarray],
    fe: dict[str, np.ndarray],
    arts: np.ndarray,
    train_npz: Path,
    pop_counts: np.ndarray,
    *,
    held_a: set[int],
    held_r6_set: set[int],
    base_audio_keys: tuple[str, ...] = ("mu_s", "mu_m", "mert_s", "clap2_s"),
    max_users: int = 25000,
    eta: float = 0.45,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit per-fold debiased taste precisions and exposure background Grams strictly on non-held artists in `fe`'s basis."""
    n_tracks = len(arts)
    f_allow = np.ones(n_tracks, dtype=bool)
    if held_r6_set:
        f_allow[list(held_r6_set)] = False
    if held_a:
        f_allow &= ~np.isin(arts, list(held_a))

    prec_f: dict[str, np.ndarray] = {
        k: fit_debiased_taste_precision(
            views[k],
            train_npz,
            exclude_track_ids=held_r6_set,
            exclude_artist_ids=held_a,
            max_users=max_users,
            seed=seed,
        )
        for k in base_audio_keys
    }
    prec_f["cf_s"] = fit_debiased_taste_precision(
        fe["cf_s"],
        train_npz,
        exclude_track_ids=held_r6_set,
        exclude_artist_ids=held_a,
        max_users=max_users,
        seed=seed,
    )
    prec_f["cf_m"] = fit_debiased_taste_precision(
        fe["cf_m"],
        train_npz,
        exclude_track_ids=held_r6_set,
        exclude_artist_ids=held_a,
        max_users=max_users,
        seed=seed,
    )

    bg_f: dict[str, np.ndarray] = {
        k: compute_exposure_background_gram(views[k], pop_counts, eta=eta, allow_mask=f_allow)
        for k in base_audio_keys
    }
    bg_f["cf_s"] = compute_exposure_background_gram(fe["cf_s"], pop_counts, eta=eta, allow_mask=f_allow)
    bg_f["cf_m"] = compute_exposure_background_gram(fe["cf_m"], pop_counts, eta=eta, allow_mask=f_allow)
    return prec_f, bg_f


def evaluate_bench_p6_inductive_w2a(
    data_root: Path,
    *,
    emb_npz: Path,
    lb_regime: str = "wave2",
    use_trajectory: bool = True,
    maxsim_alpha_pa: float = 0.0,
    maxsim_alpha_s1: float = 0.0,
    proj_dim: int = 512,
    proj_steps: int = 1400,
    oof_steps: int = 900,
    run_stage2: bool = True,
    run_noise_mutant: bool = True,
    run_5fold_inductive: bool = True,
    n_boot: int = 200,
    device: str = "cpu",
    seed: int = 7,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `bench_p6` with 100% audio-inductive `512-d` projector, OOF `r6`, and `W2A` Stage-2 ensemble."""
    t0 = time.perf_counter()
    bdir = data_root / "bench_p6"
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
    held_r6 = np.asarray(pack.held_r6_indices, dtype=np.int64)
    held_r6_set = {int(x) for x in held_r6}
    allow_r6 = np.ones(len(arts), dtype=bool)
    allow_r6[held_r6] = False
    mix_db = pack.dynamics[:, 8]

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(
        bdir / "external_lb_100k.npz", held_r6, seed=2026, track_artist_id_override=arts
    )

    train_w2_npz = bdir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    if lb_regime == "wave3":
        ext_cf_npz = data_root / "wave3_dataprep" / "external_lb_wave3_p6.npz"
    elif lb_regime == "wave2":
        ext_cf_npz = train_w2_npz
    else:
        raise ValueError(f"Unsupported lb_regime={lb_regime!r}; expected 'wave2' or 'wave3'")

    with np.load(train_w2_npz, allow_pickle=False) as d:
        train_orig_ids = np.asarray(d["train_orig_ids"], dtype=np.int64)
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert train_meta["zero_overlap_verified"] is True
    assert set(train_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    # Disjoint validation users strictly from in-domain LB 2026 (train_w2_npz)
    val_users, val_local_ids, _ = sample_stratified_1k_users(
        train_w2_npz,
        held_r6,
        n_light=200,
        n_medium=200,
        n_heavy_mid=100,
        n_heavy_super=100,
        seed=9001,
        track_artist_id_override=arts,
    )
    val_local_set = {int(x) for x in val_local_ids}
    val_orig_ids = train_orig_ids[val_local_ids]
    assert set(val_orig_ids.tolist()).isdisjoint(set(eval_orig_ids.tolist()))

    lt_mask = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))
    pop_prior_train = np.maximum(pop_p6.astype(np.float64), 0.0) + 1e-6

    with np.load(data_root / "phase8_wave1" / "cache_p6_views.npz", allow_pickle=False) as vp6:
        neutral = _l2_norm(np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1))

    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]
    val_c_train_items = [u["c_train_items"] for u in val_users]
    val_r6_train_items = [u["r6_train_items"] for u in val_users]

    test_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in eval_users
    ]
    test_targets = [u["c_test_tracks"] for u in eval_users]
    val_pools = [
        np.where(~np.isin(arts, np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))))[0]
        for u in val_users
    ]
    val_targets = [u["c_test_tracks"] for u in val_users]

    cfg_v3 = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    def _make_p6_ctx(sc: np.ndarray, sr: np.ndarray) -> dict[str, Any]:
        return {
            "arts": arts,
            "eval_users": eval_users,
            "plays_p6": plays_p6,
            "lt_mask": lt_mask,
            "neutral_emb": neutral,
            "track_dom_genre": track_dom_genre,
            "held_r6": held_r6,
            "base_scores": sc,
            "r6_eval_ctx": {"base_scores": sr},
        }

    # --- 1. Build rich audio views (3-chunk stats, K=6, dynamics, stem_active, trajectory) ---
    views, health, _ = build_rich_encoder_views(
        emb_npz, raw_loudness=mix_db, include_cf_enc=False, use_trajectory=use_trajectory, seed=seed
    )

    # --- 2. Pure-Audio (0%-CF) with 3-chunk stats + K=6 + 3-chunk MaxSim ---
    u_pa = EigenRhythmUnifiedV3(_make_pure_audio_rich_specs(views), cfg_v3)
    s_pa_c = combine_track_and_artist_coherence(
        *u_pa.score_components(c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_pa_r = combine_track_and_artist_coherence(
        *u_pa.score_components(r6_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    s_pa_val = combine_track_and_artist_coherence(
        *u_pa.score_components(val_c_train_items, arts, compute_artist_coherence=True),
        arts, beta=0.35, tau=2.0, variance_preserve=True,
    )
    if maxsim_alpha_pa > 0.0:
        ms_pa_c = score_3chunk_maxsim_stage1(views, c_train_items, arts, v3_cfg=cfg_v3)
        ms_pa_r = score_3chunk_maxsim_stage1(views, r6_train_items, arts, v3_cfg=cfg_v3)
        ms_pa_v = score_3chunk_maxsim_stage1(views, val_c_train_items, arts, v3_cfg=cfg_v3)
        s_pa_c = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_c) + maxsim_alpha_pa * ms_pa_c
        s_pa_r = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_r) + maxsim_alpha_pa * ms_pa_r
        s_pa_val = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_val) + maxsim_alpha_pa * ms_pa_v

    pl_pa = CallableRankerPlugin("pure_audio_0pct_cf_rich", lambda c: c["base_scores"])
    res_pa_cap2 = eval_bench_p6(pl_pa, _make_p6_ctx(s_pa_c, s_pa_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
    res_pa_peak = eval_bench_p6(pl_pa, _make_p6_ctx(s_pa_c, s_pa_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
    bits_pa = compute_disjoint_bits_per_play(
        s_pa_val, val_pools, val_targets, s_pa_c, test_pools, test_targets, pop_prior=pop_prior_train
    )

    # --- 3. 100% Audio-Inductive 512-d AttentiveStatsCFProjector (Main, R6, 5-Fold OOF) ---
    cf_inputs, cf_input_names, anchor_idx = get_cf_projector_audio_inputs(views)
    cf_cache_p = (cache_dir / f"p6_ind_cf_{lb_regime}_s{seed}.npz") if cache_dir else None
    need_oof = bool(run_stage2 or run_5fold_inductive)
    cf_bundle = train_inductive_cf_bundle(
        cf_inputs,
        anchor_idx,
        arts,
        ext_cf_npz,
        held_r6_set,
        proj_dim=proj_dim,
        steps=proj_steps,
        oof_steps=oof_steps,
        svd_dim=384,
        train_oof=need_oof,
        device=device,
        seed=seed,
        cache_path=cf_cache_p,
        need_main_model=bool(run_noise_mutant),
        need_fold_embs=bool(run_5fold_inductive),
    )

    # Fit in-domain debiased taste precisions + exposure background Grams (strictly on train_w2_npz!)
    base_audio_keys = ("mu_s", "mu_m", "mert_s", "clap2_s")
    prec_m = {k: fit_debiased_taste_precision(views[k], train_w2_npz, max_users=25000, seed=seed) for k in base_audio_keys}
    prec_m["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], train_w2_npz, max_users=25000, seed=seed)
    prec_m["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], train_w2_npz, max_users=25000, seed=seed)

    prec_r = {k: fit_debiased_taste_precision(views[k], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10) for k in base_audio_keys}
    prec_r["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_r6_s"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10)
    prec_r["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_r6_m"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10)

    prec_oof = dict(prec_r)
    if need_oof:
        prec_oof["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_oof_s"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 20)
        prec_oof["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_oof_m"], train_w2_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 20)

    bg_m = {k: compute_exposure_background_gram(views[k], pop_p6, eta=0.45) for k in base_audio_keys}
    bg_m["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_p6, eta=0.45)
    bg_m["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_p6, eta=0.45)

    bg_r = {k: compute_exposure_background_gram(views[k], pop_p6, eta=0.45, allow_mask=allow_r6) for k in base_audio_keys}
    bg_r["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_r6_s"], pop_p6, eta=0.45, allow_mask=allow_r6)
    bg_r["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_r6_m"], pop_p6, eta=0.45, allow_mask=allow_r6)

    bg_oof = dict(bg_r)
    if need_oof:
        bg_oof["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_oof_s"], pop_p6, eta=0.45, allow_mask=allow_r6)
        bg_oof["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_oof_m"], pop_p6, eta=0.45, allow_mask=allow_r6)

    specs_m = make_p6g_stage1_specs(cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec_m)
    for sp in specs_m:
        if sp.name in bg_m:
            sp.bg_gram = bg_m[sp.name]
    specs_r = make_p6g_stage1_specs(cf_bundle["cf_r6_s"], cf_bundle["r_cf_r6_s"], cf_bundle["cf_r6_m"], cf_bundle["r_cf_r6_m"], views, prec_r)
    for sp in specs_r:
        if sp.name in bg_r:
            sp.bg_gram = bg_r[sp.name]

    u_s1_m = EigenRhythmUnifiedV3(specs_m, cfg_v3)
    u_s1_r = EigenRhythmUnifiedV3(specs_r, cfg_v3)

    s1_c = combine_track_and_artist_coherence(*u_s1_m.score_components(c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_r = combine_track_and_artist_coherence(*u_s1_r.score_components(r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_vc = combine_track_and_artist_coherence(*u_s1_m.score_components(val_c_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_vr = combine_track_and_artist_coherence(*u_s1_r.score_components(val_r6_train_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)

    if maxsim_alpha_s1 > 0.0:
        ms_c = score_3chunk_maxsim_stage1(views, c_train_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_v3)
        ms_r = score_3chunk_maxsim_stage1(views, r6_train_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_v3)
        ms_vc = score_3chunk_maxsim_stage1(views, val_c_train_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_v3)
        ms_vr = score_3chunk_maxsim_stage1(views, val_r6_train_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_v3)
        s1_c = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_c) + maxsim_alpha_s1 * ms_c
        s1_r = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_r) + maxsim_alpha_s1 * ms_r
        s1_vc = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_vc) + maxsim_alpha_s1 * ms_vc
        s1_vr = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_vr) + maxsim_alpha_s1 * ms_vr

    pl_s1 = CallableRankerPlugin("stage1_inductive_512d", lambda c: c["base_scores"])
    res_s1_cap2 = eval_bench_p6(pl_s1, _make_p6_ctx(s1_c, s1_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
    res_s1_peak = eval_bench_p6(pl_s1, _make_p6_ctx(s1_c, s1_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
    bits_s1 = compute_disjoint_bits_per_play(
        s1_vc, val_pools, val_targets, s1_c, test_pools, test_targets, pop_prior=pop_prior_train
    )

    out: dict[str, Any] = {
        "lb_regime": lb_regime,
        "ext_cf_npz": str(ext_cf_npz),
        "transductive_z_tgt_used": False,
        "cf_input_views": cf_input_names,
        "proj_dim": int(proj_dim),
        "n_pairs_main": cf_bundle["n_pairs_main"],
        "n_svd_main": cf_bundle["n_svd_main"],
        "n_pairs_r6": cf_bundle["n_pairs_r6"],
        "n_svd_r6": cf_bundle["n_svd_r6"],
        "health": health,
        "cf_main_health": check_embedding_health(cf_bundle["cf_main_s"], raw_loudness=mix_db, seed=seed),
        "pure_audio_0pct_cf": {"cap2": res_pa_cap2, "peak": res_pa_peak, "bits": bits_pa},
        "stage1_inductive": {"cap2": res_s1_cap2, "peak": res_s1_peak, "bits": bits_s1},
    }

    # --- 4. Random-Noise-Audio Mutant Test (proving ZERO Z_tgt shortcut!) ---
    if run_noise_mutant:
        mutant_res = run_random_noise_inductive_mutant_p6(
            cf_bundle["model_main"],
            cf_bundle["w_main_s"],
            cf_bundle["w_main_m"],
            cf_inputs,
            views,
            prec_m,
            bg_m,
            cfg_v3,
            arts,
            eval_users,
            _make_p6_ctx(s1_c, s1_r),
            maxsim_alpha=maxsim_alpha_s1,
            device=device,
            seed=seed + 1330,
        )
        out["random_noise_audio_mutant"] = mutant_res
        if not mutant_res["passed"]:
            raise AssertionError(
                f"RANDOM-NOISE MUTANT FAILED: Stage-1 inductive p6 NDCG@20 stayed at "
                f"{mutant_res['cold_ndcg20_cap2']:.5f} >= 0.015! Possible transductive shortcut!"
            )

    # --- 5. Strict 5-Fold 0-Play-Artist Inductive CF (matching W2A strict_5fold_clean) ---
    if run_5fold_inductive:
        art_fold = cf_bundle["art_fold"]
        folds_5f: list[dict[str, Any]] = []
        for fi, fe in enumerate(cf_bundle["fold_embs"]):
            held_a = {a for a, ff in art_fold.items() if ff == fi}
            f_items, f_pools, f_tgts, f_sticky = [], [], [], []
            for u in eval_users:
                tg_f = {t for t in u["c_test_tracks"] if int(arts[t]) in held_a}
                if not tg_f:
                    continue
                seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
                pool_full = np.where(~np.isin(arts, seen))[0]
                tr_idx, tr_w = u["c_train_items"]
                keep_tr = ~np.isin(arts[tr_idx], list(held_a))
                if int(keep_tr.sum()) < 3:
                    continue
                f_items.append((tr_idx[keep_tr], tr_w[keep_tr]))
                f_pools.append(pool_full)
                f_tgts.append(tg_f)
                f_sticky.append({t for t in u.get("c_sticky_test_tracks", set()) if t in tg_f})
            prec_f, bg_f = _fit_fold_inductive_precisions_and_bg(
                views,
                fe,
                arts,
                train_w2_npz,
                pop_p6,
                held_a=held_a,
                held_r6_set=held_r6_set,
                base_audio_keys=base_audio_keys,
                max_users=25000,
                eta=0.45,
                seed=seed + 300 + fi,
            )
            f_specs = make_p6g_stage1_specs(fe["cf_s"], fe["r_cf_s"], fe["cf_m"], fe["r_cf_m"], views, prec_f)
            for sp in f_specs:
                if sp.name in bg_f:
                    sp.bg_gram = bg_f[sp.name]
            u_f = EigenRhythmUnifiedV3(f_specs, cfg_v3)
            sc_f = combine_track_and_artist_coherence(
                *u_f.score_components(f_items, arts, compute_artist_coherence=True),
                arts, beta=0.35, tau=2.0, variance_preserve=True,
            )
            folds_5f.append({"base_scores": sc_f, "pools": f_pools, "tgts": f_tgts, "sticky": f_sticky})
        pl_5f = CallableRankerPlugin("strict_5fold_inductive_s1", lambda c: c["base_scores"])
        f5_ctx = {"arts": arts, "plays": plays_p6, "folds": folds_5f}
        out["strict_5fold_inductive_s1"] = {
            "cap2": eval_strict_5fold(pl_5f, f5_ctx, cap=2),
            "peak": eval_strict_5fold(pl_5f, f5_ctx, cap=None),
        }

    # --- 6. Clean OOF Stage-2 W2A Ensemble (`STRM-Set-T2 + MiniWHALE + MiniTastePFN`) ---
    if run_stage2:
        top_k = 500
        tr_users_all, tr_ids_all = sample_disjoint_external_users(
            train_w2_npz, arts, n_users=6000, exclude_local_user_ids=val_local_set, seed=seed + 2027
        )
        assert set(train_orig_ids[tr_ids_all].tolist()).isdisjoint(set(eval_orig_ids.tolist()))
        assert set(train_orig_ids[tr_ids_all].tolist()).isdisjoint(set(val_orig_ids.tolist()))

        # 50% OOF + 50% Main for Cold Stage-2 (matches W2A anti-collapse protocol!)
        n_half = len(tr_users_all) // 2
        tr_users_oof = tr_users_all[:n_half]
        tr_users_main = tr_users_all[n_half:]

        # Strictly 100% OOF inductive users for R6 Stage-2 (NEVER in-sample allow_r6!)
        tr_users_r, _ = sample_disjoint_external_users(
            train_w2_npz, arts, n_users=4500, exclude_local_user_ids=val_local_set,
            exclude_track_ids=held_r6_set, seed=seed + 3037,
        )

        views_main = {**views, "cf_s": cf_bundle["cf_main_s"], "r_cf_s": cf_bundle["r_cf_main_s"], "cf_m": cf_bundle["cf_main_m"], "r_cf_m": cf_bundle["r_cf_main_m"]}
        views_r6 = {**views, "cf_s": cf_bundle["cf_r6_s"], "r_cf_s": cf_bundle["r_cf_r6_s"], "cf_m": cf_bundle["cf_r6_m"], "r_cf_m": cf_bundle["r_cf_r6_m"]}
        views_oof = {**views, "cf_s": cf_bundle["cf_oof_s"], "r_cf_s": cf_bundle["r_cf_oof_s"], "cf_m": cf_bundle["cf_oof_m"], "r_cf_m": cf_bundle["r_cf_oof_m"]}

        X_tr1, Y_tr1, C_tr1, A_tr1, PA_tr1, it_tr1 = _build_p6_stage2_chunked_clean(
            tr_users_oof, views_oof, prec_oof, bg_oof, arts, cfg_v3, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, exclude_track_ids=held_r6_set, device=device
        )
        X_tr2, Y_tr2, C_tr2, A_tr2, PA_tr2, it_tr2 = _build_p6_stage2_chunked_clean(
            tr_users_main, views_main, prec_m, bg_m, arts, cfg_v3, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, device=device
        )
        X_tr_c = np.concatenate([X_tr1, X_tr2], axis=0)
        Y_tr_c = np.concatenate([Y_tr1, Y_tr2], axis=0)
        C_tr_c = np.concatenate([C_tr1, C_tr2], axis=0)
        A_tr_c = np.concatenate([A_tr1, A_tr2], axis=0)
        PA_tr_c = np.concatenate([PA_tr1, PA_tr2], axis=0)
        it_tr_c = it_tr1 + it_tr2
        del X_tr1, Y_tr1, C_tr1, A_tr1, PA_tr1, X_tr2, Y_tr2, C_tr2, A_tr2, PA_tr2
        gc.collect()

        # R6 Stage-2 training strictly on 100% OOF inductive CF (NEVER in-sample allow_r6!)
        X_tr_r, Y_tr_r, C_tr_r, A_tr_r, PA_tr_r, it_tr_r = _build_p6_stage2_chunked_clean(
            tr_users_r, views_oof, prec_oof, bg_oof, arts, cfg_v3, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, exclude_track_ids=held_r6_set, device=device
        )

        def _cands(u_list: list[dict[str, Any]], sc: np.ndarray, sr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cc, rc = [], []
            for ui, u in enumerate(u_list):
                seen = np.fromiter(u["c_seen_artists"], dtype=np.int64, count=len(u["c_seen_artists"]))
                cc.append(fast_rank_subset(sc[ui], np.where(~np.isin(arts, seen))[0], top_k=top_k))
                rc.append(fast_rank_subset(sr[ui], held_r6, top_k=top_k))
            return np.asarray(cc, dtype=np.int64), np.asarray(rc, dtype=np.int64)

        v_cc, v_rc = _cands(val_users, s1_vc, s1_vr)
        e_cc, e_rc = _cands(eval_users, s1_c, s1_r)

        X_vc, A_vc, _ = _build_eval_stage2_feats(val_c_train_items, v_cc, s1_vc, views_main, prec_m, bg_m, arts, cfg_v3, device=device)
        X_vr, A_vr, _ = _build_eval_stage2_feats(val_r6_train_items, v_rc, s1_vr, views_r6, prec_r, bg_r, arts, cfg_v3, device=device)
        X_ec, A_ec, _ = _build_eval_stage2_feats(c_train_items, e_cc, s1_c, views_main, prec_m, bg_m, arts, cfg_v3, device=device)
        X_er, A_er, _ = _build_eval_stage2_feats(r6_train_items, e_rc, s1_r, views_r6, prec_r, bg_r, arts, cfg_v3, device=device)

        drop_cols = _strip_depth_correlated_cols(X_tr_c, C_tr_c, arts, (X_tr_r, X_vc, X_vr, X_ec, X_er), max_abs_corr=0.25)

        y_vc = np.zeros((len(val_users), top_k), dtype=np.float32)
        y_vr = np.zeros((len(val_users), top_k), dtype=np.float32)
        for ui, u in enumerate(val_users):
            y_vc[ui] = np.isin(v_cc[ui], list(u["c_test_tracks"])).astype(np.float32)
            y_vr[ui] = np.isin(v_rc[ui], list(u["r6_test_tracks"])).astype(np.float32)

        f_dim = int(X_tr_c.shape[-1])
        # Pair-sims for MiniTastePFN (coord-free, L_h=32)
        embs_c_pfn = {"cf": cf_bundle["cf_main_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}
        embs_r_pfn = {"cf": cf_bundle["cf_r6_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}
        embs_oof_pfn = {"cf": cf_bundle["cf_oof_s"], "mu": views["mu_s"], "c2": views["clap2_s"], "mert": views["mert_s"]}

        def _make_pfn_extra(items: list[tuple[np.ndarray, np.ndarray]], cands: np.ndarray, embs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            hi, hw, hm = _pack_user_histories(items, max_len=32)
            ps = build_pair_sims_coord_free(cands, hi, hw, hm, embs, device=device)
            return {"pair_sims": ps, "u_hist_mask": hm}

        # Cold Stage-2 3-model W2A ensemble: STRM-Set-T2 + MiniWHALE + MiniTastePFN
        ex_tr_c = _make_pfn_extra(it_tr_c, C_tr_c, embs_c_pfn)
        ex_vc = _make_pfn_extra(val_c_train_items, v_cc, embs_c_pfn)
        ex_ec = _make_pfn_extra(c_train_items, e_cc, embs_c_pfn)

        strm_c, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=True),
            X_tr_c, Y_tr_c, A_tr_c, pure_aud_tr=PA_tr_c,
            X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed, device=device,
        )
        whale_c, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_tr_c, Y_tr_c, A_tr_c, pure_aud_tr=PA_tr_c,
            X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 1, device=device,
        )
        pfn_c, _ = train_stage2_ranker(
            MiniTastePFNRanker(f_dim, pair_dim=5, d_model=32, n_heads=4, hidden_dim=64, dropout=0.20),
            X_tr_c, Y_tr_c, A_tr_c, pure_aud_tr=PA_tr_c, extra_tr=ex_tr_c,
            X_val=X_vc, y_val=y_vc, cand_arts_val=A_vc, extra_val=ex_vc,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 2, device=device,
        )
        X_gate_c = X_tr_c[:32].copy()
        A_gate_c = A_tr_c[:32].copy()
        del X_tr_c, Y_tr_c, C_tr_c, A_tr_c, PA_tr_c, ex_tr_c
        gc.collect()

        # R6 Stage-2 3-model W2A ensemble (strictly 100% OOF inductive training!)
        ex_tr_r = _make_pfn_extra(it_tr_r, C_tr_r, embs_oof_pfn)
        ex_vr = _make_pfn_extra(val_r6_train_items, v_rc, embs_r_pfn)
        ex_er = _make_pfn_extra(r6_train_items, e_rc, embs_r_pfn)

        strm_r, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=True),
            X_tr_r, Y_tr_r, A_tr_r, pure_aud_tr=PA_tr_r,
            X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 10, device=device,
        )
        whale_r, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_tr_r, Y_tr_r, A_tr_r, pure_aud_tr=PA_tr_r,
            X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 11, device=device,
        )
        pfn_r, _ = train_stage2_ranker(
            MiniTastePFNRanker(f_dim, pair_dim=5, d_model=32, n_heads=4, hidden_dim=64, dropout=0.20),
            X_tr_r, Y_tr_r, A_tr_r, pure_aud_tr=PA_tr_r, extra_tr=ex_tr_r,
            X_val=X_vr, y_val=y_vr, cand_arts_val=A_vr, extra_val=ex_vr,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.10,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 12, device=device,
        )
        del X_tr_r, Y_tr_r, C_tr_r, A_tr_r, PA_tr_r, ex_tr_r
        gc.collect()

        # Predict & tune ensemble weights + splice alphas strictly on disjoint val
        vc_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_c, X_vc, cand_arts=A_vc, device=device),
            "mini_whale": predict_stage2_ranker(whale_c, X_vc, cand_arts=A_vc, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_c, X_vc, cand_arts=A_vc, extra=ex_vc, device=device),
        }
        vr_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_r, X_vr, cand_arts=A_vr, device=device),
            "mini_whale": predict_stage2_ranker(whale_r, X_vr, cand_arts=A_vr, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_r, X_vr, cand_arts=A_vr, extra=ex_vr, device=device),
        }
        ec_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_c, X_ec, cand_arts=A_ec, device=device),
            "mini_whale": predict_stage2_ranker(whale_c, X_ec, cand_arts=A_ec, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_c, X_ec, cand_arts=A_ec, extra=ex_ec, device=device),
        }
        er_preds = {
            "strm_set_t2": predict_stage2_ranker(strm_r, X_er, cand_arts=A_er, device=device),
            "mini_whale": predict_stage2_ranker(whale_r, X_er, cand_arts=A_er, device=device),
            "mini_tastepfn": predict_stage2_ranker(pfn_r, X_er, cand_arts=A_er, extra=ex_er, device=device),
        }

        val_w_c, vc_ens, val_ndcg_c = _grid_search_ensemble_weights(vc_preds, y_vc, A_vc, cap=2)
        val_w_r, vr_ens, val_ndcg_r = _grid_search_ensemble_weights(vr_preds, y_vr, A_vr, cap=2)
        ec_ens = sum(val_w_c[k] * zscore_rows(ec_preds[k]) for k in val_w_c).astype(np.float32)
        er_ens = sum(val_w_r[k] * zscore_rows(er_preds[k]) for k in val_w_r).astype(np.float32)

        alpha_c, _ = _tune_splice_alpha_internal(s1_vc, [v_cc[i] for i in range(len(v_cc))], vc_ens, val_users, arts, is_r6=False)
        alpha_r, _ = _tune_splice_alpha_internal(s1_vr, [v_rc[i] for i in range(len(v_rc))], vr_ens, val_users, arts, is_r6=True, held_r6_indices=held_r6)

        # Also evaluate solo STRM-Set-T2 for step-by-step ablation transparency
        alpha_c_strm, _ = _tune_splice_alpha_internal(s1_vc, [v_cc[i] for i in range(len(v_cc))], vc_preds["strm_set_t2"], val_users, arts, is_r6=False)
        alpha_r_strm, _ = _tune_splice_alpha_internal(s1_vr, [v_rc[i] for i in range(len(v_rc))], vr_preds["strm_set_t2"], val_users, arts, is_r6=True, held_r6_indices=held_r6)
        s2_c_strm = splice_top_k_scores(s1_c, [e_cc[i] for i in range(len(e_cc))], ec_preds["strm_set_t2"], alpha=alpha_c_strm)
        s2_r_strm = splice_top_k_scores(s1_r, [e_rc[i] for i in range(len(e_rc))], er_preds["strm_set_t2"], alpha=alpha_r_strm)
        pl_strm = CallableRankerPlugin("strm_solo_oof", lambda c: c["base_scores"])
        res_strm_cap2 = eval_bench_p6(pl_strm, _make_p6_ctx(s2_c_strm, s2_r_strm), cap=2, n_boot=n_boot, enforce_depth_gate=True)
        res_strm_peak = eval_bench_p6(pl_strm, _make_p6_ctx(s2_c_strm, s2_r_strm), cap=None, n_boot=n_boot, enforce_depth_gate=True)

        # Full 3-model W2A ensemble
        val_s2_c = splice_top_k_scores(s1_vc, [v_cc[i] for i in range(len(v_cc))], vc_ens, alpha=alpha_c)
        s2_c = splice_top_k_scores(s1_c, [e_cc[i] for i in range(len(e_cc))], ec_ens, alpha=alpha_c)
        s2_r = splice_top_k_scores(s1_r, [e_rc[i] for i in range(len(e_rc))], er_ens, alpha=alpha_r)

        pl_ens = CallableRankerPlugin("w2a_3model_oof_stage2", lambda c: c["base_scores"])
        res_s2_cap2 = eval_bench_p6(pl_ens, _make_p6_ctx(s2_c, s2_r), cap=2, n_boot=n_boot, enforce_depth_gate=True)
        res_s2_peak = eval_bench_p6(pl_ens, _make_p6_ctx(s2_c, s2_r), cap=None, n_boot=n_boot, enforce_depth_gate=True)
        bits_s2 = compute_disjoint_bits_per_play(
            val_s2_c, val_pools, val_targets, s2_c, test_pools, test_targets, pop_prior=pop_prior_train
        )

        # Hard Gates 1, 2, 3, 4 on final Stage-2 ensemble
        strm_c.train()
        strm_c.zero_grad(set_to_none=True)
        gp = torch.Generator(device="cpu").manual_seed(seed + 55)
        out_g = strm_c(torch.from_numpy(X_gate_c), cand_arts=torch.from_numpy(A_gate_c))
        (out_g * torch.randn(out_g.shape, generator=gp)).mean().backward()

        rng_null = np.random.default_rng(seed + 777)
        null_ndcgs = []
        for _ in range(3):
            perm = rng_null.permutation(len(eval_users))
            sn = s2_c[perm]
            null_ndcgs.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset_artist_capped(sn[i], test_pools[i], arts, top_k=20, max_per_artist=2), test_targets[i])["ndcg@20"]
                for i in range(len(eval_users))
            ])))
        held_mask_r6 = np.zeros(len(arts), dtype=bool)
        held_mask_r6[held_r6] = True

        def _fit_r6_precision_gate(emb_in: np.ndarray) -> np.ndarray:
            return fit_external_taste_precision(emb_in, train_w2_npz, exclude_track_ids=held_r6_set, max_users=20000, seed=seed + 10)

        gates = run_hard_gates(
            zero_leakage={"fit_fn": _fit_r6_precision_gate, "clean_data": views["mu_s"], "held_mask": held_mask_r6},
            depth_variance={"scores": s2_c, "track_artist_id": arts, "unseen_masks": test_pools, "max_ratio": 1.05},
            placebo_and_null={
                "candidate_score": float(res_s2_cap2["cold_ndcg@20"]["mean"]),
                "baseline_score": float(np.mean(null_ndcgs)),
                "placebo_score": float(res_pa_cap2["cold_ndcg@20"]["mean"]),
                "null_scores": null_ndcgs,
            },
            neural_health={"model": strm_c, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        strm_c.eval()

        out["stage2_strm_solo"] = {
            "alpha_c": float(alpha_c_strm),
            "alpha_r": float(alpha_r_strm),
            "cap2": res_strm_cap2,
            "peak": res_strm_peak,
        }
        out["stage2_w2a_ensemble"] = {
            "val_weights_cold": val_w_c,
            "val_weights_r6": val_w_r,
            "val_ndcg20_cold": round(val_ndcg_c, 6),
            "val_ndcg20_r6": round(val_ndcg_r, 6),
            "alpha_c": float(alpha_c),
            "alpha_r": float(alpha_r),
            "dropped_depth_cols": drop_cols,
            "feature_dim": f_dim,
            "r6_training_regime": "100pct_oof_5fold_artist_disjoint",
            "cap2": res_s2_cap2,
            "peak": res_s2_peak,
            "bits": bits_s2,
            "hard_gates": gates,
        }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# 8. Full `ug1k` 100% Audio-Inductive Evaluator (Wave-2 LB or Wave-3 LB)
# ---------------------------------------------------------------------------


def evaluate_ug1k_inductive_w2a(
    data_root: Path,
    *,
    emb_npz: Path,
    lb_regime: str = "wave2",
    use_trajectory: bool = True,
    maxsim_alpha_pa: float = 0.0,
    maxsim_alpha_s1: float = 0.0,
    proj_dim: int = 512,
    proj_steps: int = 1400,
    oof_steps: int = 900,
    run_stage2: bool = True,
    run_noise_mutant: bool = True,
    n_boot: int = 200,
    device: str = "cpu",
    seed: int = 7,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `ug1k` with 100% audio-inductive `512-d` projector, OOF `r6`, and `W2A` Stage-2 ensemble."""
    t0 = time.perf_counter()
    ug_dir = data_root / "bench_underground_1k"
    bdir = data_root / "bench_p6"

    p6_records = _load_catalog_records_ro(bdir / "corpus.sqlite")
    ug_records = _load_catalog_records_ro(ug_dir / "corpus.sqlite")
    mbid_nfkd_audit = audit_catalog_mbid_and_nfkd_overlap(p6_records, ug_records)

    corpus = load_ug1k_corpus(ug_dir, r6_seed=seed)
    arts = np.asarray(corpus["track_artist_id"], dtype=np.int64)
    n_tracks = len(arts)
    held_r6_ug = {int(x) for x in corpus["held_r6_set"]}
    allow_r6 = np.ones(n_tracks, dtype=bool)
    allow_r6[list(held_r6_ug)] = False

    with np.load(data_root / "phase8_wave1" / "cache_ug1k_views.npz", allow_pickle=False) as vug:
        neutral = np.asarray(vug["neutral_emb"], dtype=np.float32)

    dyn_ug_raw = np.asarray(np.load(ug_dir / "embeddings_v2" / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    mix_db_ug = dyn_ug_raw[:, 0] if dyn_ug_raw.shape[-1] == 8 else dyn_ug_raw[:, 8]

    ext_w2_npz = ug_dir / "external_lb_underground.npz"
    if lb_regime == "wave3":
        ext_cf_npz = data_root / "wave3_dataprep" / "external_lb_wave3_ug1k.npz"
    elif lb_regime == "wave2":
        ext_cf_npz = ext_w2_npz
    else:
        raise ValueError(f"Unsupported lb_regime={lb_regime!r}; expected 'wave2' or 'wave3'")

    with np.load(ext_w2_npz, allow_pickle=False) as du:
        t_ptr_u, t_idx_u, t_cnt_u = du["t_ptr"], du["t_idx"], du["t_cnt"]
        meta_u = json.loads(bytes(du["meta_json"]).decode("utf-8"))
        assert int(meta_u["overlap_with_bench_users"]) == 0
    pop_ug = np.bincount(t_idx_u.astype(np.int64), minlength=n_tracks).astype(np.float64) + 1e-6

    def _sample_ug_ext_users(
        exclude_track_ids: set[int] | None = None,
        *,
        max_users: int = 3400,
        sample_seed: int = seed + 700,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng_u = np.random.default_rng(sample_seed)
        excl_mask = np.zeros(n_tracks, dtype=bool)
        if exclude_track_ids:
            excl_mask[np.fromiter(exclude_track_ids, dtype=np.int64, count=len(exclude_track_ids))] = True
        all_u: list[dict[str, Any]] = []
        for u_i in rng_u.permutation(len(t_ptr_u) - 1):
            p0, p1 = int(t_ptr_u[u_i]), int(t_ptr_u[u_i + 1])
            if (p1 - p0) < 15 or (p1 - p0) > 1200:
                continue
            idxs = t_idx_u[p0:p1].astype(np.int64)
            cnts = t_cnt_u[p0:p1].astype(np.float32)
            if exclude_track_ids:
                keep = ~excl_mask[idxs]
                idxs, cnts = idxs[keep], cnts[keep]
                if len(idxs) < 15:
                    continue
            u_arts = arts[idxs]
            uniq_a = np.unique(u_arts)
            if len(uniq_a) < 8:
                continue
            n_hold = min(max(2, round(0.20 * len(uniq_a))), len(uniq_a) - 3)
            hold_a = {int(a) for a in rng_u.choice(uniq_a, size=n_hold, replace=False)}
            is_hold = np.array([int(a) in hold_a for a in u_arts], dtype=bool)
            if int(is_hold.sum()) < 2 or int((~is_hold).sum()) < 8:
                continue
            tr_idx, te_idx = idxs[~is_hold], idxs[is_hold]
            all_u.append({
                "train_items": (tr_idx, np.log1p(cnts[~is_hold]).astype(np.float32)),
                "seen_artists": {int(a) for a in arts[tr_idx]},
                "test_tracks": {int(x) for x in te_idx},
                "test_plays": {int(x): float(c) for x, c in zip(te_idx, cnts[is_hold])},
            })
            if len(all_u) >= max_users:
                break
        n_tr = int(0.82 * len(all_u))
        return all_u[:n_tr], all_u[n_tr:]

    ug_tr_u, ug_val_u = _sample_ug_ext_users(exclude_track_ids=None, max_users=3400, sample_seed=seed + 700)
    ug_tr_u_r, ug_val_u_r = _sample_ug_ext_users(exclude_track_ids=held_r6_ug, max_users=3400, sample_seed=seed + 1700)

    t_items, c_items, r_items = corpus["t_train_items"], corpus["c_train_items"], corpus["r6_train_items"]
    test_pools = [
        np.where(~np.isin(arts, np.fromiter(sp.seen_artists, dtype=np.int64, count=len(sp.seen_artists))))[0]
        for sp in corpus["c_splits"]
    ]
    test_targets = [sp.test_tracks for sp in corpus["c_splits"]]
    val_items_ug = [u["train_items"] for u in ug_val_u]
    val_pools_ug = [
        np.where(~np.isin(arts, np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))))[0]
        for u in ug_val_u
    ]
    val_targets_ug = [u["test_tracks"] for u in ug_val_u]

    cfg_ug = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.35, artist_coherence_tau=2.0)

    # --- 1. Build rich audio views ---
    views, health, _ = build_rich_encoder_views(
        emb_npz, raw_loudness=mix_db_ug, include_cf_enc=False, use_trajectory=use_trajectory, seed=seed
    )

    # --- 2. Pure-Audio (0%-CF) on ug1k ---
    u_pa = EigenRhythmUnifiedV3(_make_pure_audio_rich_specs(views), cfg_ug)
    s_pa_t = combine_track_and_artist_coherence(*u_pa.score_components(t_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s_pa_c = combine_track_and_artist_coherence(*u_pa.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s_pa_r = combine_track_and_artist_coherence(*u_pa.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s_pa_v = combine_track_and_artist_coherence(*u_pa.score_components(val_items_ug, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    if maxsim_alpha_pa > 0.0:
        s_pa_t = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_t) + maxsim_alpha_pa * score_3chunk_maxsim_stage1(views, t_items, arts, v3_cfg=cfg_ug)
        s_pa_c = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_c) + maxsim_alpha_pa * score_3chunk_maxsim_stage1(views, c_items, arts, v3_cfg=cfg_ug)
        s_pa_r = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_r) + maxsim_alpha_pa * score_3chunk_maxsim_stage1(views, r_items, arts, v3_cfg=cfg_ug)
        s_pa_v = (1.0 - maxsim_alpha_pa) * zscore_rows(s_pa_v) + maxsim_alpha_pa * score_3chunk_maxsim_stage1(views, val_items_ug, arts, v3_cfg=cfg_ug)

    pl_pa = CallableRankerPlugin("ug1k_pure_audio_0pct_cf", lambda c: c["base_scores"])
    res_ug_pa = eval_bench_ug1k(
        pl_pa,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s_pa_t}, "cold_ctx": {"base_scores": s_pa_c}, "r6_ctx": {"base_scores": s_pa_r}},
        cap=None, n_boot=n_boot, enforce_depth_gate=True,
    )
    bits_pa = compute_disjoint_bits_per_play(s_pa_v, val_pools_ug, val_targets_ug, s_pa_c, test_pools, test_targets, pop_prior=pop_ug)

    # --- 3. 100% Audio-Inductive 512-d AttentiveStatsCFProjector (Main, R6, 5-Fold OOF) ---
    cf_inputs, cf_input_names, anchor_idx = get_cf_projector_audio_inputs(views)
    cf_cache_p = (cache_dir / f"ug1k_ind_cf_{lb_regime}_s{seed}.npz") if cache_dir else None
    cf_bundle = train_inductive_cf_bundle(
        cf_inputs,
        anchor_idx,
        arts,
        ext_cf_npz,
        held_r6_ug,
        proj_dim=proj_dim,
        steps=proj_steps,
        oof_steps=oof_steps,
        svd_dim=384,
        woodbury_rank=384 if lb_regime == "wave2" else 0,
        train_oof=bool(run_stage2),
        device=device,
        seed=seed,
        cache_path=cf_cache_p,
        need_main_model=bool(run_noise_mutant),
        need_fold_embs=False,
    )

    base_audio_keys = ("mu_s", "mu_m", "mert_s", "clap2_s")
    prec_m = {k: fit_debiased_taste_precision(views[k], ext_w2_npz, max_users=25000, seed=seed) for k in base_audio_keys}
    prec_m["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_main_s"], ext_w2_npz, max_users=25000, seed=seed)
    prec_m["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_main_m"], ext_w2_npz, max_users=25000, seed=seed)

    prec_r = {k: fit_debiased_taste_precision(views[k], ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10) for k in base_audio_keys}
    prec_r["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_r6_s"], ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10)
    prec_r["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_r6_m"], ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 10)

    prec_oof = dict(prec_r)
    if run_stage2:
        prec_oof["cf_s"] = fit_debiased_taste_precision(cf_bundle["cf_oof_s"], ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 20)
        prec_oof["cf_m"] = fit_debiased_taste_precision(cf_bundle["cf_oof_m"], ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=25000, seed=seed + 20)

    bg_m = {k: compute_exposure_background_gram(views[k], pop_ug, eta=0.45) for k in base_audio_keys}
    bg_m["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_main_s"], pop_ug, eta=0.45)
    bg_m["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_main_m"], pop_ug, eta=0.45)

    bg_r = {k: compute_exposure_background_gram(views[k], pop_ug, eta=0.45, allow_mask=allow_r6) for k in base_audio_keys}
    bg_r["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_r6_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
    bg_r["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_r6_m"], pop_ug, eta=0.45, allow_mask=allow_r6)

    bg_oof = dict(bg_r)
    if run_stage2:
        bg_oof["cf_s"] = compute_exposure_background_gram(cf_bundle["cf_oof_s"], pop_ug, eta=0.45, allow_mask=allow_r6)
        bg_oof["cf_m"] = compute_exposure_background_gram(cf_bundle["cf_oof_m"], pop_ug, eta=0.45, allow_mask=allow_r6)

    specs_m = make_p6g_stage1_specs(cf_bundle["cf_main_s"], cf_bundle["r_cf_main_s"], cf_bundle["cf_main_m"], cf_bundle["r_cf_main_m"], views, prec_m)
    for sp in specs_m:
        if sp.name in bg_m:
            sp.bg_gram = bg_m[sp.name]
    specs_r = make_p6g_stage1_specs(cf_bundle["cf_r6_s"], cf_bundle["r_cf_r6_s"], cf_bundle["cf_r6_m"], cf_bundle["r_cf_r6_m"], views, prec_r)
    for sp in specs_r:
        if sp.name in bg_r:
            sp.bg_gram = bg_r[sp.name]

    u_m = EigenRhythmUnifiedV3(specs_m, cfg_ug)
    u_r = EigenRhythmUnifiedV3(specs_r, cfg_ug)
    s1_t = combine_track_and_artist_coherence(*u_m.score_components(t_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_c = combine_track_and_artist_coherence(*u_m.score_components(c_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_r = combine_track_and_artist_coherence(*u_r.score_components(r_items, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    s1_v = combine_track_and_artist_coherence(*u_m.score_components(val_items_ug, arts, compute_artist_coherence=True), arts, beta=0.35, tau=2.0, variance_preserve=True)
    if maxsim_alpha_s1 > 0.0:
        s1_t = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_t) + maxsim_alpha_s1 * score_3chunk_maxsim_stage1(views, t_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug)
        s1_c = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_c) + maxsim_alpha_s1 * score_3chunk_maxsim_stage1(views, c_items, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug)
        s1_r = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_r) + maxsim_alpha_s1 * score_3chunk_maxsim_stage1(views, r_items, arts, precs=prec_r, bg_grams=bg_r, v3_cfg=cfg_ug)
        s1_v = (1.0 - maxsim_alpha_s1) * zscore_rows(s1_v) + maxsim_alpha_s1 * score_3chunk_maxsim_stage1(views, val_items_ug, arts, precs=prec_m, bg_grams=bg_m, v3_cfg=cfg_ug)

    pl_s1 = CallableRankerPlugin("ug1k_stage1_inductive_512d", lambda c: c["base_scores"])
    res_ug_s1 = eval_bench_ug1k(
        pl_s1,
        {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s1_t}, "cold_ctx": {"base_scores": s1_c}, "r6_ctx": {"base_scores": s1_r}},
        cap=None, n_boot=n_boot, enforce_depth_gate=True,
    )
    bits_s1 = compute_disjoint_bits_per_play(s1_v, val_pools_ug, val_targets_ug, s1_c, test_pools, test_targets, pop_prior=pop_ug)

    out: dict[str, Any] = {
        "lb_regime": lb_regime,
        "ext_cf_npz": str(ext_cf_npz),
        "transductive_z_tgt_used": False,
        "cf_input_views": cf_input_names,
        "proj_dim": int(proj_dim),
        "n_pairs_main": cf_bundle["n_pairs_main"],
        "n_svd_main": cf_bundle["n_svd_main"],
        "mbid_nfkd_overlap_audit": mbid_nfkd_audit,
        "health": health,
        "cf_main_health": check_embedding_health(cf_bundle["cf_main_s"], raw_loudness=mix_db_ug, seed=seed),
        "pure_audio_0pct_cf": {"metrics": res_ug_pa, "bits": bits_pa},
        "stage1_inductive": {"metrics": res_ug_s1, "bits": bits_s1},
    }
    log.info(
        "ug1k[%s] Pure-Audio=%.5f | Stage-1 Inductive=%.5f (ultra=%.5f indie=%.5f r6=%.5f auc=%.5f)",
        lb_regime,
        res_ug_pa["cold_ndcg@20"],
        res_ug_s1["cold_ndcg@20"],
        res_ug_s1["ultra_underground_ndcg@20"],
        res_ug_s1["indie_underground_ndcg@20"],
        res_ug_s1["r6_ndcg@20"],
        res_ug_s1["roc_auc"],
    )

    if run_noise_mutant:
        mutant_res = run_random_noise_inductive_mutant_ug1k(
            cf_bundle["model_main"],
            cf_bundle["w_main_s"],
            cf_bundle["w_main_m"],
            cf_inputs,
            views,
            prec_m,
            bg_m,
            cfg_ug,
            arts,
            corpus,
            neutral,
            maxsim_alpha=maxsim_alpha_s1,
            device=device,
            seed=seed + 1330,
        )
        out["random_noise_audio_mutant"] = mutant_res
        log.info("ug1k[%s] random-noise mutant: %s", lb_regime, mutant_res)
        if not mutant_res["passed"]:
            raise RuntimeError(
                f"FAIL-CLOSED: ug1k random-noise-audio mutant did NOT collapse to chance: "
                f"{mutant_res['cold_ndcg20']:.5f} >= 0.015! Possible transductive shortcut!"
            )

    # --- 4. Clean OOF Stage-2 W2A Ensemble (`STRM-Pointwise-T2 + MiniWHALE + DealRank16x32`) ---
    if run_stage2:
        top_k = 500
        views_main = {**views, "cf_s": cf_bundle["cf_main_s"], "r_cf_s": cf_bundle["r_cf_main_s"], "cf_m": cf_bundle["cf_main_m"], "r_cf_m": cf_bundle["r_cf_main_m"]}
        views_r6 = {**views, "cf_s": cf_bundle["cf_r6_s"], "r_cf_s": cf_bundle["r_cf_r6_s"], "cf_m": cf_bundle["cf_r6_m"], "r_cf_m": cf_bundle["r_cf_r6_m"]}
        views_oof = {**views, "cf_s": cf_bundle["cf_oof_s"], "r_cf_s": cf_bundle["r_cf_oof_s"], "cf_m": cf_bundle["cf_oof_m"], "r_cf_m": cf_bundle["r_cf_oof_m"]}

        n_half = len(ug_tr_u) // 2
        X_u1, Y_u1, C_u1, A_u1, PA_u1, _ = _build_p6_stage2_chunked_clean(
            ug_tr_u[:n_half], views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, exclude_track_ids=held_r6_ug, chunk_size=700, device=device
        )
        X_u2, Y_u2, C_u2, A_u2, PA_u2, _ = _build_p6_stage2_chunked_clean(
            ug_tr_u[n_half:], views_main, prec_m, bg_m, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, chunk_size=700, device=device
        )
        X_utr = np.concatenate([X_u1, X_u2], axis=0)
        Y_utr = np.concatenate([Y_u1, Y_u2], axis=0)
        C_utr = np.concatenate([C_u1, C_u2], axis=0)
        A_utr = np.concatenate([A_u1, A_u2], axis=0)
        PA_utr = np.concatenate([PA_u1, PA_u2], axis=0)
        del X_u1, Y_u1, C_u1, A_u1, PA_u1, X_u2, Y_u2, C_u2, A_u2, PA_u2
        gc.collect()

        X_uva, Y_uva, C_uva, A_uva, _, _ = _build_p6_stage2_chunked_clean(
            ug_val_u, views_main, prec_m, bg_m, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, chunk_size=700, device=device
        )

        # Strictly 100% OOF inductive CF for R6 Stage-2 (NEVER in-sample allow_r6!)
        X_utr_r, Y_utr_r, C_utr_r, A_utr_r, PA_utr_r, _ = _build_p6_stage2_chunked_clean(
            ug_tr_u_r, views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, exclude_track_ids=held_r6_ug, chunk_size=700, device=device
        )
        X_uva_r, Y_uva_r, C_uva_r, A_uva_r, _, _ = _build_p6_stage2_chunked_clean(
            ug_val_u_r, views_oof, prec_oof, bg_oof, arts, cfg_ug, top_k=top_k, maxsim_alpha=maxsim_alpha_s1, exclude_track_ids=held_r6_ug, chunk_size=700, device=device
        )

        c_t = np.asarray([fast_rank_subset(s1_t[i], np.arange(n_tracks), top_k=top_k) for i in range(len(t_items))], dtype=np.int64)
        c_c = np.asarray([fast_rank_subset(s1_c[i], test_pools[i], top_k=top_k) for i in range(len(c_items))], dtype=np.int64)
        c_r = np.asarray([fast_rank_subset(s1_r[i], corpus["held_r6_arr"], top_k=top_k) for i in range(len(r_items))], dtype=np.int64)

        X_et, A_et, _ = _build_eval_stage2_feats(t_items, c_t, s1_t, views_main, prec_m, bg_m, arts, cfg_ug, device=device)
        X_ec, A_ec, _ = _build_eval_stage2_feats(c_items, c_c, s1_c, views_main, prec_m, bg_m, arts, cfg_ug, device=device)
        X_er, A_er, _ = _build_eval_stage2_feats(r_items, c_r, s1_r, views_r6, prec_r, bg_r, arts, cfg_ug, device=device)

        drop_cols = _strip_depth_correlated_cols(X_utr, C_utr, arts, (X_utr_r, X_uva, X_uva_r, X_et, X_ec, X_er), max_abs_corr=0.25)
        f_dim = int(X_utr.shape[-1])

        # Cold 3-model W2A ensemble: STRM-Pointwise-T2 + MiniWHALE + DealRank16x32
        strm_ug, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=False),
            X_utr, Y_utr, A_utr, pure_aud_tr=PA_utr, X_val=X_uva, y_val=Y_uva, cand_arts_val=A_uva,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed, device=device,
        )
        whale_ug, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_utr, Y_utr, A_utr, pure_aud_tr=PA_utr, X_val=X_uva, y_val=Y_uva, cand_arts_val=A_uva,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 1, device=device,
        )
        deal_ug, _ = train_stage2_ranker(
            DealRank16x32Ranker(f_dim, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
            X_utr, Y_utr, A_utr, pure_aud_tr=PA_utr, X_val=X_uva, y_val=Y_uva, cand_arts_val=A_uva,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 2, device=device,
        )
        X_gate_u = X_utr[:32].copy()
        A_gate_u = A_utr[:32].copy()
        del X_utr, Y_utr, C_utr, A_utr, PA_utr
        gc.collect()

        # R6 3-model W2A ensemble (strictly 100% OOF inductive CF!)
        strm_ugr, _ = train_stage2_ranker(
            STRMStage2Ranker(f_dim, d_model=48, n_steps=2, dropout=0.15, use_set_context=False),
            X_utr_r, Y_utr_r, A_utr_r, pure_aud_tr=PA_utr_r, X_val=X_uva_r, y_val=Y_uva_r, cand_arts_val=A_uva_r,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 10, device=device,
        )
        whale_ugr, _ = train_stage2_ranker(
            MiniWHALERanker(f_dim, d_emb=32, n_fm=16, dropout=0.25),
            X_utr_r, Y_utr_r, A_utr_r, pure_aud_tr=PA_utr_r, X_val=X_uva_r, y_val=Y_uva_r, cand_arts_val=A_uva_r,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 11, device=device,
        )
        deal_ugr, _ = train_stage2_ranker(
            DealRank16x32Ranker(f_dim, d_model=32, n_heads=4, n_buckets=16, bucket_size=32, dropout=0.20),
            X_utr_r, Y_utr_r, A_utr_r, pure_aud_tr=PA_utr_r, X_val=X_uva_r, y_val=Y_uva_r, cand_arts_val=A_uva_r,
            cf_dropout_prob=0.35, cf_feature_indices=WAVE1_CF_FEATURE_INDICES,
            cap=2, mult_ips_target=0.35, audio_corr_penalty=0.20,
            epochs=16, batch_size=128, lr=1.5e-3, weight_decay=0.04, seed=seed + 12, device=device,
        )
        del X_utr_r, Y_utr_r, C_utr_r, A_utr_r, PA_utr_r
        gc.collect()

        va_preds = {
            "strm_pointwise_t2": predict_stage2_ranker(strm_ug, X_uva, cand_arts=A_uva, device=device),
            "mini_whale": predict_stage2_ranker(whale_ug, X_uva, cand_arts=A_uva, device=device),
            "dealrank_16x32": predict_stage2_ranker(deal_ug, X_uva, cand_arts=A_uva, device=device),
        }
        var_preds = {
            "strm_pointwise_t2": predict_stage2_ranker(strm_ugr, X_uva_r, cand_arts=A_uva_r, device=device),
            "mini_whale": predict_stage2_ranker(whale_ugr, X_uva_r, cand_arts=A_uva_r, device=device),
            "dealrank_16x32": predict_stage2_ranker(deal_ugr, X_uva_r, cand_arts=A_uva_r, device=device),
        }
        val_w_c, va_ens, val_ndcg_c = _grid_search_ensemble_weights(va_preds, Y_uva, A_uva, cap=None)
        val_w_r, _, val_ndcg_r = _grid_search_ensemble_weights(var_preds, Y_uva_r, A_uva_r, cap=None)

        et_ens = sum(val_w_c[k] * zscore_rows(predict_stage2_ranker(m, X_et, cand_arts=A_et, device=device)) for k, m in (("strm_pointwise_t2", strm_ug), ("mini_whale", whale_ug), ("dealrank_16x32", deal_ug))).astype(np.float32)
        ec_ens = sum(val_w_c[k] * zscore_rows(predict_stage2_ranker(m, X_ec, cand_arts=A_ec, device=device)) for k, m in (("strm_pointwise_t2", strm_ug), ("mini_whale", whale_ug), ("dealrank_16x32", deal_ug))).astype(np.float32)
        er_ens = sum(val_w_r[k] * zscore_rows(predict_stage2_ranker(m, X_er, cand_arts=A_er, device=device)) for k, m in (("strm_pointwise_t2", strm_ugr), ("mini_whale", whale_ugr), ("dealrank_16x32", deal_ugr))).astype(np.float32)

        # Tune splice alpha strictly on disjoint ug1k val users
        best_a_c, best_val_s = 0.80, -1.0
        for a_try in (0.35, 0.50, 0.65, 0.75, 0.85, 0.95):
            sc_try = splice_top_k_scores(s1_v, [C_uva[i] for i in range(len(C_uva))], va_ens, alpha=a_try)
            nd = float(np.mean([
                extended_rank_metrics(fast_rank_subset(sc_try[i], val_pools_ug[i], top_k=20), val_targets_ug[i])["ndcg@20"]
                for i in range(len(ug_val_u))
            ]))
            if nd > best_val_s:
                best_val_s = nd
                best_a_c = a_try

        alpha_r = 0.80
        s2_val = splice_top_k_scores(s1_v, [C_uva[i] for i in range(len(C_uva))], va_ens, alpha=best_a_c)
        s2_t = splice_top_k_scores(s1_t, [c_t[i] for i in range(len(c_t))], et_ens, alpha=best_a_c)
        s2_c = splice_top_k_scores(s1_c, [c_c[i] for i in range(len(c_c))], ec_ens, alpha=best_a_c)
        s2_r = splice_top_k_scores(s1_r, [c_r[i] for i in range(len(c_r))], er_ens, alpha=alpha_r)

        pl_s2 = CallableRankerPlugin("ug1k_w2a_3model_oof_s2", lambda c: c["base_scores"])
        res_ug_s2 = eval_bench_ug1k(
            pl_s2,
            {"corpus": corpus, "arts": arts, "neutral_emb": neutral, "temporal_ctx": {"base_scores": s2_t}, "cold_ctx": {"base_scores": s2_c}, "r6_ctx": {"base_scores": s2_r}},
            cap=None, n_boot=n_boot, enforce_depth_gate=True,
        )
        bits_s2 = compute_disjoint_bits_per_play(s2_val, val_pools_ug, val_targets_ug, s2_c, test_pools, test_targets, pop_prior=pop_ug)

        # Hard Gates 1, 2, 3, 4 on ug1k Stage-2
        strm_ug.train()
        strm_ug.zero_grad(set_to_none=True)
        gp = torch.Generator(device="cpu").manual_seed(seed + 88)
        og = strm_ug(torch.from_numpy(X_gate_u), cand_arts=torch.from_numpy(A_gate_u))
        (og * torch.randn(og.shape, generator=gp)).mean().backward()

        rng_null = np.random.default_rng(seed + 888)
        null_ndcgs = []
        for _ in range(3):
            perm = rng_null.permutation(len(c_items))
            sn = s2_c[perm]
            null_ndcgs.append(float(np.mean([
                extended_rank_metrics(fast_rank_subset(sn[i], test_pools[i], top_k=20), test_targets[i])["ndcg@20"]
                for i in range(len(c_items))
            ])))
        held_mask_ug = np.zeros(n_tracks, dtype=bool)
        held_mask_ug[list(held_r6_ug)] = True

        def _fit_ug_r6_gate(emb_in: np.ndarray) -> np.ndarray:
            return fit_external_taste_precision(emb_in, ext_w2_npz, exclude_track_ids=held_r6_ug, max_users=20000, seed=seed + 10)

        gates = run_hard_gates(
            zero_leakage={"fit_fn": _fit_ug_r6_gate, "clean_data": views["mu_s"], "held_mask": held_mask_ug},
            depth_variance={
                "scores": s2_c,
                "track_artist_id": arts,
                "unseen_masks": test_pools,
                "max_ratio": 1.05,
                "fallback_to_max_depth": True,
            },
            placebo_and_null={
                "candidate_score": float(res_ug_s2["cold_ndcg@20"]),
                "baseline_score": float(np.mean(null_ndcgs)),
                "placebo_score": float(res_ug_pa["cold_ndcg@20"]),
                "null_scores": null_ndcgs,
            },
            neural_health={"model": strm_ug, "max_dead_grad_frac": 0.05},
            require_all=True,
        )
        strm_ug.eval()

        out["stage2_w2a_ensemble"] = {
            "val_weights_cold": val_w_c,
            "val_weights_r6": val_w_r,
            "val_ndcg20_cold": round(val_ndcg_c, 6),
            "val_ndcg20_r6": round(val_ndcg_r, 6),
            "alpha_c": float(best_a_c),
            "alpha_r": float(alpha_r),
            "dropped_depth_cols": drop_cols,
            "feature_dim": f_dim,
            "r6_training_regime": "100pct_oof_5fold_artist_disjoint",
            "metrics": res_ug_s2,
            "bits": bits_s2,
            "hard_gates": gates,
        }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# 9. Teacher Fidelity & Dead-Silence Recovery Diagnostics (`ug1k` & `p6`)
# ---------------------------------------------------------------------------


def evaluate_ug1k_padding_fidelity(
    data_root: Path,
    emb_npz: Path,
    *,
    stage1_ckpt: Path | None = None,
    use_ema: bool = True,
    device: str = "cpu",
    seed: int = 7,
) -> dict[str, Any]:
    """Verify `mix_db`, `stem_active`, `clap2_emb` anisotropy, `mulan` R@1, and OMAR `stream_mix` cos on `ug1k`."""
    ug_v2 = data_root / "bench_underground_1k" / "embeddings_v2"
    t_mulan = np.asarray(np.load(ug_v2 / "mulan.npy", mmap_mode="r"), dtype=np.float32)  # (N, 3, 512)
    t_omar = np.asarray(np.load(ug_v2 / "omar.npy", mmap_mode="r"), dtype=np.float32)  # (N, 3, 3, 1024)
    t_dyn = np.asarray(np.load(ug_v2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32)  # (N, 3, 8)
    t_mix_db = t_dyn[:, :, 0]  # (N, 3)

    with np.load(emb_npz, allow_pickle=False) as d:
        s_mulan = np.asarray(d["mulan_emb"], dtype=np.float32)
        s_clap2 = np.asarray(d["clap2_emb"], dtype=np.float32)
        s_mert = np.asarray(d["mert_emb"], dtype=np.float32) if "mert_emb" in d.files else None
        s_mx = np.asarray(d["stream_mix"], dtype=np.float32)
        s_sa = np.asarray(d["stem_active"], dtype=np.float32)
        s_dyn = np.asarray(d["dynamics"], dtype=np.float32)
        s_trj = np.asarray(d["trajectory"], dtype=np.float32) if "trajectory" in d.files else None

    s_mix_db = s_dyn[:, :, 8]
    mix_db_r = float(np.corrcoef(s_mix_db.ravel(), t_mix_db.ravel())[0, 1])
    mix_db_mae = float(np.mean(np.abs(s_mix_db - t_mix_db)))
    mix_db_mean_s = float(s_mix_db.mean())
    mix_db_mean_t = float(t_mix_db.mean())

    # Embedding health (anisotropy + loudness PC corr)
    loud_track = t_mix_db.mean(axis=1)
    c2_mean = _l2_norm(s_clap2.mean(axis=1), axis=-1)
    mu_mean = _l2_norm(s_mulan.mean(axis=1), axis=-1)
    mx_mean = _l2_norm(s_mx.mean(axis=1), axis=-1)
    h_c2 = check_embedding_health(c2_mean, raw_loudness=loud_track, seed=seed)
    h_mu = check_embedding_health(mu_mean, raw_loudness=loud_track, seed=seed)
    h_mx = check_embedding_health(mx_mean, raw_loudness=loud_track, seed=seed)
    h_me = check_embedding_health(_l2_norm(s_mert.mean(axis=1), axis=-1), raw_loudness=loud_track, seed=seed) if s_mert is not None else None

    # Load optional Stage-1 teacher whitener (`v2.1` PC1, `v2.2` ZCA+oblique loudness, or Wave-4 per-slot)
    whitener = None
    if stage1_ckpt is not None:
        w_path = stage1_ckpt.parent / "stage1_teacher_whitener.npz"
        if w_path.exists():
            from eigenrhythm.encoder_v2.distill import TeacherZCAWhitener

            whitener = TeacherZCAWhitener.load(w_path)

    # MuLan fidelity: cosine & full-catalog retrieval R@1 / R@5 (17,303-way!)
    # For `v2.2`+ checkpoints whose `mulan` targets were ZCA-whitened, align raw `t_mulan` through
    # the exact same train-fitted whitener so `mulan_cos` and `mulan_r1` compare aligned spaces!
    t_mu_raw = _l2_norm(t_mulan.mean(axis=1), axis=-1)
    mulan_whitener_applied = bool(whitener is not None and "mulan" in whitener.stats)
    if mulan_whitener_applied and whitener is not None:
        t_mu_mean = _l2_norm(whitener.transform_key("mulan", t_mu_raw, normalize=True), axis=-1)
    else:
        t_mu_mean = t_mu_raw
    mulan_cos = float(np.mean(np.sum(mu_mean * t_mu_mean, axis=-1)))
    mulan_raw_cos = float(np.mean(np.sum(mu_mean * t_mu_raw, axis=-1)))
    dev = torch.device(device)
    s_t = torch.from_numpy(mu_mean).to(dev)
    t_t = torch.from_numpy(t_mu_mean).to(dev)
    n_tot = len(mu_mean)
    r1_hits, r5_hits = 0, 0
    for i0 in range(0, n_tot, 1024):
        i1 = min(n_tot, i0 + 1024)
        sim = s_t[i0:i1] @ t_t.T  # (B, N)
        top5 = torch.topk(sim, k=min(5, n_tot), dim=1).indices.cpu().numpy()
        tgt = np.arange(i0, i1)
        r1_hits += int(np.sum(top5[:, 0] == tgt))
        r5_hits += int(np.sum(np.any(top5 == tgt[:, None], axis=1)))
    mulan_r1 = float(r1_hits / n_tot)
    mulan_r5 = float(r5_hits / n_tot)

    # OMAR stream_mix cos recovery:
    # (a) Linear ridge probe (80/20 held-out tracks) mapping stream_mix (256) -> teacher omar_mean (1024)
    # Unit-normalize each `(chunk, group)` vector before averaging so scale matches teacher extraction.
    t_omar_unit = _l2_norm(t_omar, axis=-1)  # (N, C, G, 1024)
    t_om_mean = _l2_norm(t_omar_unit.mean(axis=(1, 2)), axis=-1)  # (N, 1024)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tot)
    n_tr = int(0.80 * n_tot)
    tr_i, te_i = perm[:n_tr], perm[n_tr:]
    X_tr = mx_mean[tr_i].astype(np.float64)
    Y_tr = t_om_mean[tr_i].astype(np.float64)
    W_om = np.linalg.solve(X_tr.T @ X_tr + 1.0 * np.eye(X_tr.shape[1]), X_tr.T @ Y_tr).astype(np.float32)
    pred_om = _l2_norm(mx_mean[te_i] @ W_om, axis=-1)
    omar_probe_cos = float(np.mean(np.sum(pred_om * t_om_mean[te_i], axis=-1)))

    # (b) Direct zero-fit teacher_proj cosine (if stage1_ckpt provided)
    # Includes BOTH `stream_projs[0]` AND `group_projs` (exact `TeacherDistillProjector.forward` parity!),
    # unit-normalizes raw OMAR before whitening, and applies full `v2.1`/`v2.2`/Wave-4 whitener (`loud_w`+`zca_mat`).
    omar_teacher_proj_cos: float | None = None
    if stage1_ckpt is not None and stage1_ckpt.exists():
        from eigenrhythm.bench.v2_suite import load_encoder_checkpoint

        m_t, _ = load_encoder_checkpoint(stage1_ckpt, device=device, with_teacher_heads=True, use_ema=use_ema)
        if getattr(m_t, "teacher_proj", None) is not None:
            with torch.no_grad():
                proj0 = m_t.teacher_proj.stream_projs[0]
                grp_projs = list(getattr(m_t.teacher_proj, "group_projs", ()))
                preds_g: list[np.ndarray] = []
                for i0 in range(0, n_tot, 2048):
                    xb = torch.from_numpy(mx_mean[i0 : i0 + 2048]).to(dev)
                    base_b = proj0(xb)  # (B, D)
                    if grp_projs:
                        grp_off = torch.stack([gp(xb) for gp in grp_projs], dim=1)  # (B, G, D)
                        grouped_b = base_b.unsqueeze(1) + grp_off
                    else:
                        grouped_b = base_b.reshape(xb.shape[0], -1, t_omar.shape[-1])
                    preds_g.append(F.normalize(grouped_b, dim=-1).cpu().numpy())
                p_all_g = np.concatenate(preds_g, axis=0)  # (N, G, 1024)

                if whitener is not None and "omar_mix_g" in whitener.stats:
                    om_mu = whitener.stats["omar_mix_g"]["mean"]
                    mu_norm = float(np.max(np.linalg.norm(om_mu, axis=-1)))
                    # Unit-norm raw OMAR (norm ~15.77) to match unit-norm teacher shard domain (||mean|| <= 2.0)
                    om_in_g = (
                        _l2_norm(t_omar_unit.mean(axis=1), axis=-1)
                        if mu_norm <= 2.0
                        else t_omar.mean(axis=1)
                    )
                    t_om_g_w = whitener.transform_key("omar_mix_g", om_in_g, normalize=True)  # (N, G, 1024)
                    if p_all_g.shape[1] == t_om_g_w.shape[1]:
                        omar_teacher_proj_cos = float(np.mean(np.sum(p_all_g * t_om_g_w, axis=-1)))
                    else:
                        p_mean = _l2_norm(p_all_g.mean(axis=1), axis=-1)
                        t_mean = _l2_norm(t_om_g_w.mean(axis=1), axis=-1)
                        omar_teacher_proj_cos = float(np.mean(np.sum(p_mean * t_mean, axis=-1)))
                else:
                    om_in_g = _l2_norm(t_omar_unit.mean(axis=1), axis=-1)
                    if p_all_g.shape[1] == om_in_g.shape[1]:
                        omar_teacher_proj_cos = float(np.mean(np.sum(p_all_g * om_in_g, axis=-1)))
                    else:
                        p_mean = _l2_norm(p_all_g.mean(axis=1), axis=-1)
                        omar_teacher_proj_cos = float(np.mean(np.sum(p_mean * t_om_mean, axis=-1)))
        del m_t
        gc.collect()

    return {
        "emb_npz": str(emb_npz),
        "n_tracks": n_tot,
        "mix_db": {
            "pearson_r": round(mix_db_r, 5),
            "mae": round(mix_db_mae, 5),
            "student_mean": round(mix_db_mean_s, 5),
            "teacher_mean": round(mix_db_mean_t, 5),
        },
        "stem_active": {
            "per_stem_mean": [round(float(x), 5) for x in s_sa.mean(axis=(0, 1))],
            "per_stem_std": [round(float(x), 5) for x in s_sa.std(axis=(0, 1))],
            "overall_mean": round(float(s_sa.mean()), 5),
            "frac_gt_05": round(float((s_sa > 0.5).mean()), 5),
        },
        "clap2_anisotropy": {
            "mean_pair_cosine": round(float(h_c2["mean_pair_cosine"]), 5),
            "pc1_var_ratio": round(float(h_c2["pc1_var_ratio"]), 5),
            "max_loudness_pc_corr": round(float(h_c2["max_loudness_pc_corr"]), 5),
            "ok": bool(h_c2["ok"]),
        },
        "mulan_fidelity": {
            "mean_cosine": round(mulan_cos, 5),
            "raw_mean_cosine": round(mulan_raw_cos, 5),
            "whitener_applied": mulan_whitener_applied,
            "r_at_1_17k": round(mulan_r1, 5),
            "r_at_5_17k": round(mulan_r5, 5),
            "mean_pair_cosine": round(float(h_mu["mean_pair_cosine"]), 5),
        },
        "omar_stream_mix": {
            "heldout_ridge_cos": round(omar_probe_cos, 5),
            "teacher_proj_whitened_cos": round(omar_teacher_proj_cos, 5) if omar_teacher_proj_cos is not None else None,
            "mean_pair_cosine": round(float(h_mx["mean_pair_cosine"]), 5),
            "ok": bool(h_mx["ok"]),
        },
        "mert_anisotropy": {
            "mean_pair_cosine": round(float(h_me["mean_pair_cosine"]), 5),
            "max_loudness_pc_corr": round(float(h_me["max_loudness_pc_corr"]), 5),
            "ok": bool(h_me["ok"]),
        } if h_me is not None else None,
        "trajectory_std": [round(float(x), 5) for x in s_trj.std(axis=(0, 1))] if s_trj is not None else None,
    }


__all__ = [
    "build_lb_rdlae_pairs_and_svd",
    "build_rich_encoder_views",
    "compute_stage2_multichunk_extra_features",
    "evaluate_bench_p6_inductive_w2a",
    "evaluate_ug1k_inductive_w2a",
    "evaluate_ug1k_padding_fidelity",
    "fit_whiten_allow_only",
    "get_cf_projector_audio_inputs",
    "run_random_noise_inductive_mutant_p6",
    "run_random_noise_inductive_mutant_ug1k",
    "score_3chunk_maxsim_stage1",
    "train_inductive_cf_bundle",
]
