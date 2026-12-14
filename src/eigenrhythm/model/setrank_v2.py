"""Top-500 Cross-Candidate SetRank Listwise Transformer Reranker (Phase 6g).

Replaces the pointwise 4K-param Top-200 MLP (`ListNetRerankerMLP`) with a lean ~75K-param
2-layer Cross-Candidate Self-Attention (`SetRankV2`) Transformer operating over the Top-500
Stage-1 candidates:
  - Pre-norm + RMSNorm + QK-Norm + optional learnable same-artist attention head bias
  - Residual skip from Stage-1 score + linear skip
  - Rich listwise & candidate-artist context features (within-Top-500 z-scores & rank
    percentiles, candidate-artist frequency & within-artist rank inside Top-500, artist
    catalog track depth, multi-view EB-Ridge / CSLS / KDE-Ratio / sticky MaxSim, user
    history length & taste entropy)
  - Trained strictly on 10,000-15,000 disjoint external ListenBrainz users (0/1,000 test
    overlap AND 0/939 corpus overlap) using graded ListNet + LambdaRank (exact |delta-NDCG|
    weighting with sticky >= 3 > 1-2 plays > hard negatives) + internal-validation early stopping.
"""

from __future__ import annotations

import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.reranker_v1 import fast_ridge_weights_for_view
from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    compute_artist_other_counts,
    make_loo_artist_embeddings,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Feature Specification (Strictly Single-Track vs +Artist Context)
# ---------------------------------------------------------------------------

SETRANK_SINGLE_TRACK_FEATURES: tuple[str, ...] = (
    # Group A: Stage-1 & multi-view EB-Ridge (0..9)
    "stage1_z",
    "stage1_global_z",
    "stage1_rank_pct",
    "stage1_gap_top1",
    "cf_s_ridge_z",
    "cf_m_ridge_z",
    "mu_s_ridge_z",
    "mert_s_ridge_z",
    "clap2_s_ridge_z",
    "ridge_view_std",
    # Group B: Local / CSLS / KDE-Ratio / Sticky MaxSim / Hubness (10..21)
    "cf_knn5_z",
    "cf_knn15_z",
    "cf_csls15_z",
    "mu_csls15_z",
    "mert_csls15_z",
    "clap2_csls15_z",
    "omar_stems_csls_z",
    "kde_cf_015_z",
    "sticky_maxsim_cf_z",
    "sticky_maxsim_mu_z",
    "r_hub_cf_z",
    "r_hub_mu_z",
    # Group C: Within-Top-K relative rank percentiles (22..26)
    "cf_ridge_pct",
    "mu_ridge_pct",
    "clap2_ridge_pct",
    "kde_cf_pct",
    "sticky_cf_pct",
    # Group D: User history context & view gating (27..33)
    "u_log_len",
    "u_entropy",
    "u_top_art_share",
    "gate_ent_cf",
    "gate_ent_mu",
    "gate_ent_clap2",
    "gate_len_cf",
)

SETRANK_ARTIST_FEATURES: tuple[str, ...] = (
    # Group E: Leak-free LOO artist centroids, depth & Top-K artist listwise context (34..46)
    "loo_cf_ridge_z",
    "loo_mu_ridge_z",
    "loo_mert_ridge_z",
    "loo_clap2_ridge_z",
    "loo_cf_knn15_z",
    "art_coh_cf",
    "art_coh_mu",
    "art_coh_clap2",
    "art_log_depth",
    "art_topk_freq",
    "art_within_rank",
    "art_score_vs_best",
    "art_mean_stage1_z",
)

SETRANK_SINGLE_TRACK_FEATURE_COUNT = len(SETRANK_SINGLE_TRACK_FEATURES)
SETRANK_ALL_FEATURES: tuple[str, ...] = SETRANK_SINGLE_TRACK_FEATURES + SETRANK_ARTIST_FEATURES


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


def _rank_pct_1d(x: np.ndarray) -> np.ndarray:
    """Rank percentile in [0, 1] where 1.0 = highest score in list."""
    n = len(x)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return ranks


def precompute_catalog_setrank_aux(
    views: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
) -> dict[str, np.ndarray]:
    """Precompute catalog-level audio-only arrays (KDE prior, LOO centroids, artist depth) once."""
    E_cf = np.asarray(views["cf_s"], dtype=np.float32)
    E_mu = np.asarray(views["mu_s"], dtype=np.float32)
    E_mert = np.asarray(views["mert_s"], dtype=np.float32)
    E_c2 = np.asarray(views["clap2_s"], dtype=np.float32)

    E_cf_t = torch.from_numpy(E_cf)
    N = E_cf_t.shape[0]
    cat_kde_cf = torch.empty(N, dtype=torch.float32)
    log_n = math.log(max(N, 1))
    for i0 in range(0, N, 1024):
        i1 = min(N, i0 + 1024)
        cat_kde_cf[i0:i1] = torch.logsumexp((E_cf_t[i0:i1] @ E_cf_t.T) / 0.15, dim=1) - log_n

    loo_cf, _ = make_loo_artist_embeddings(E_cf, track_artist_id)
    loo_mu, _ = make_loo_artist_embeddings(E_mu, track_artist_id)
    loo_mert, _ = make_loo_artist_embeddings(E_mert, track_artist_id)
    loo_c2, _ = make_loo_artist_embeddings(E_c2, track_artist_id)

    n_other = compute_artist_other_counts(track_artist_id)
    return {
        "cat_kde_cf": cat_kde_cf.numpy().astype(np.float32),
        "loo_cf": loo_cf,
        "loo_mu": loo_mu,
        "loo_mert": loo_mert,
        "loo_c2": loo_c2,
        "coh_cf": np.sum(E_cf * loo_cf, axis=1).astype(np.float32),
        "coh_mu": np.sum(E_mu * loo_mu, axis=1).astype(np.float32),
        "coh_c2": np.sum(E_c2 * loo_c2, axis=1).astype(np.float32),
        "art_log_depth": np.log1p(n_other).astype(np.float32),
    }


@torch.no_grad()
def build_setrank_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    base_stage1_scores: np.ndarray,
    views: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    precs: dict[str, np.ndarray] | None = None,
    eb_mix: float = 0.50,
    v3_cfg: UnifiedV3Config | None = None,
    include_artist_features: bool = True,
    catalog_aux: dict[str, np.ndarray] | None = None,
    precomputed_W: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build `(U, K, F)` listwise features and `(U, K)` artist IDs for SetRank over Top-K candidates.

    Returns `(feats (U, K, F) float32, cand_artist_ids (U, K) int64, feature_names)`.
    Padding positions (when a user has `< K` candidates) have `cand_artist_ids == -1` and zero features.
    """
    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    f_names = list(SETRANK_ALL_FEATURES if include_artist_features else SETRANK_SINGLE_TRACK_FEATURES)
    F_dim = len(f_names)
    feats = np.zeros((U, K, F_dim), dtype=np.float32)
    cand_arts = np.full((U, K), -1, dtype=np.int64)
    if U == 0 or K == 0:
        return feats, cand_arts, f_names

    aux = catalog_aux if catalog_aux is not None else precompute_catalog_setrank_aux(views, track_artist_id)

    E_cf = np.asarray(views["cf_s"], dtype=np.float32)
    E_cfm = np.asarray(views["cf_m"], dtype=np.float32)
    E_mu = np.asarray(views["mu_s"], dtype=np.float32)
    E_mert = np.asarray(views["mert_s"], dtype=np.float32)
    E_c2 = np.asarray(views["clap2_s"], dtype=np.float32)
    E_omar = np.asarray(views["omar_w"], dtype=np.float32)
    E_stems = np.asarray(views["stems_w"], dtype=np.float32)

    r_cf = np.asarray(views["r_cf_s"], dtype=np.float32)
    r_mu = np.asarray(views["r_mu_s"], dtype=np.float32)
    r_mert = np.asarray(views["r_mert_s"], dtype=np.float32)
    r_c2 = np.asarray(views["r_clap2_s"], dtype=np.float32)
    r_omar = np.asarray(views["r_omar"], dtype=np.float32)
    r_stems = np.asarray(views["r_stems"], dtype=np.float32)

    pm = precs or {}
    if precomputed_W is not None:
        W_cf = precomputed_W["cf_s"]
        W_cfm = precomputed_W["cf_m"]
        W_mu = precomputed_W["mu_s"]
        W_mert = precomputed_W["mert_s"]
        W_c2 = precomputed_W["clap2_s"]
    else:
        W_cf = fast_ridge_weights_for_view(E_cf, user_items, track_artist_id, prec_mat=pm.get("cf_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_cfm = fast_ridge_weights_for_view(E_cfm, user_items, track_artist_id, prec_mat=pm.get("cf_m"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_mu = fast_ridge_weights_for_view(E_mu, user_items, track_artist_id, prec_mat=pm.get("mu_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_mert = fast_ridge_weights_for_view(E_mert, user_items, track_artist_id, prec_mat=pm.get("mert_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)
        W_c2 = fast_ridge_weights_for_view(E_c2, user_items, track_artist_id, prec_mat=pm.get("clap2_s"), eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost, v3_cfg=v3_cfg)

    base_gz = zscore_rows(base_stage1_scores)
    cat_kde_cf_np = aux["cat_kde_cf"]
    loo_cf = aux["loo_cf"]
    loo_mu = aux["loo_mu"]
    loo_mert = aux["loo_mert"]
    loo_c2 = aux["loo_c2"]
    coh_cf = aux["coh_cf"]
    coh_mu = aux["coh_mu"]
    coh_c2 = aux["coh_c2"]
    art_log_depth = aux["art_log_depth"]
    arts_all = np.asarray(track_artist_id, dtype=np.int64)

    def _topk_wmean_one(sim_m: np.ndarray, kk: int, w: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
        L_m = sim_m.shape[1]
        if kk >= L_m:
            return (sim_m @ w_norm).astype(np.float32)
        part = np.argpartition(-sim_m, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(sim_m, part, axis=1)
        tw = w[part]
        return ((vals * tw).sum(axis=1) / (tw.sum(axis=1) + 1e-8)).astype(np.float32)

    def _topk_wmean_pair(sim_m: np.ndarray, k_lo: int, k_hi: int, w: np.ndarray, w_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L_m = sim_m.shape[1]
        if k_hi >= L_m:
            r_hi = (sim_m @ w_norm).astype(np.float32)
            r_lo = r_hi if k_lo >= L_m else _topk_wmean_one(sim_m, k_lo, w, w_norm)
            return r_lo, r_hi
        part_hi = np.argpartition(-sim_m, k_hi - 1, axis=1)[:, :k_hi]
        vals_hi = np.take_along_axis(sim_m, part_hi, axis=1)
        tw_hi = w[part_hi]
        r_hi = ((vals_hi * tw_hi).sum(axis=1) / (tw_hi.sum(axis=1) + 1e-8)).astype(np.float32)
        if k_lo >= k_hi:
            return r_hi, r_hi
        sub_lo = np.argpartition(-vals_hi, k_lo - 1, axis=1)[:, :k_lo]
        vals_lo = np.take_along_axis(vals_hi, sub_lo, axis=1)
        tw_lo = np.take_along_axis(tw_hi, sub_lo, axis=1)
        r_lo = ((vals_lo * tw_lo).sum(axis=1) / (tw_lo.sum(axis=1) + 1e-8)).astype(np.float32)
        return r_lo, r_hi

    def _process_chunk(u_indices: list[int]) -> None:
        st_thresh = np.float32(math.log(4.0) - 1e-3)
        for ui in u_indices:
            idxs, y = user_items[ui]
            cands = cand_indices_per_user[ui]
            k_act = len(cands)
            L = len(idxs)
            if L == 0 or k_act == 0:
                continue

            c_arts = arts_all[cands]
            cand_arts[ui, :k_act] = c_arts

            y_f32 = np.asarray(y, dtype=np.float32)
            w = y_f32.copy()
            if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
                w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
            w_norm = w / (w.sum() + 1e-8)

            # Gather candidate & history embeddings ONCE per user
            Ec_cf = E_cf[cands]
            Ec_mu = E_mu[cands]
            Ec_mert = E_mert[cands]
            Ec_c2 = E_c2[cands]
            Xp_cf = E_cf[idxs]
            Xp_mu = E_mu[idxs]
            Xp_mert = E_mert[idxs]
            Xp_c2 = E_c2[idxs]

            # User context scalars
            u_mean_mu = Xp_mu.mean(axis=0)
            u_mean_mu /= np.linalg.norm(u_mean_mu) + 1e-8
            u_ent = float(1.0 - np.mean(Xp_mu @ u_mean_mu))
            u_llen = float(math.log1p(L))
            _, u_acnt = np.unique(arts_all[idxs], return_counts=True)
            u_top_share = float(u_acnt.max() / max(L, 1))

            # Sticky plays (>= 3 plays -> log1p(3) = log(4) = 1.3863)
            st_mask = y_f32 >= st_thresh
            st_pos = np.flatnonzero(st_mask) if st_mask.any() else np.argsort(-y)[: max(1, min(5, L))]

            # Group A: Stage-1 & multi-view EB-Ridge
            s1_raw = base_stage1_scores[ui, cands].astype(np.float32)
            s1_gz = base_gz[ui, cands].astype(np.float32)
            f_s1_z = _zscore_1d(s1_raw)
            f_s1_pct = _rank_pct_1d(s1_raw)
            f_s1_gap = (s1_gz - float(s1_gz.max())).astype(np.float32)

            raw_cfr = (Ec_cf @ W_cf[ui]).astype(np.float32)
            raw_cfmr = (E_cfm[cands] @ W_cfm[ui]).astype(np.float32)
            raw_mur = (Ec_mu @ W_mu[ui]).astype(np.float32)
            raw_mer = (Ec_mert @ W_mert[ui]).astype(np.float32)
            raw_c2r = (Ec_c2 @ W_c2[ui]).astype(np.float32)

            f_cfr = _zscore_1d(raw_cfr)
            f_cfmr = _zscore_1d(raw_cfmr)
            f_mur = _zscore_1d(raw_mur)
            f_mer = _zscore_1d(raw_mer)
            f_c2r = _zscore_1d(raw_c2r)
            f_rstd = np.std(np.stack([f_cfr, f_cfmr, f_mur, f_mer, f_c2r], axis=0), axis=0).astype(np.float32)

            # Group B: Local / CSLS / KDE / Sticky MaxSim (subtracting row-constant r_hub AFTER topk!)
            k5 = min(5, L)
            k15 = min(15, L)
            sim_cf = Ec_cf @ Xp_cf.T
            sim_mu = Ec_mu @ Xp_mu.T
            raw_cf5, raw_cf15 = _topk_wmean_pair(sim_cf, k5, k15, w, w_norm)
            f_cf5 = _zscore_1d(raw_cf5)
            f_cf15 = _zscore_1d(raw_cf15)
            f_cfc15 = _zscore_1d(raw_cf15 - np.float32(0.22) * r_cf[cands])
            f_muc15 = _zscore_1d(_topk_wmean_one(sim_mu, k15, w, w_norm) - np.float32(0.22) * r_mu[cands])
            f_mec15 = _zscore_1d(_topk_wmean_one(Ec_mert @ Xp_mert.T, k15, w, w_norm) - np.float32(0.22) * r_mert[cands])
            f_c2c15 = _zscore_1d(_topk_wmean_one(Ec_c2 @ Xp_c2.T, k15, w, w_norm) - np.float32(0.22) * r_c2[cands])
            raw_om15 = _topk_wmean_one(E_omar[cands] @ E_omar[idxs].T, k15, w, w_norm) - np.float32(0.22) * r_omar[cands]
            raw_st15 = _topk_wmean_one(E_stems[cands] @ E_stems[idxs].T, k15, w, w_norm) - np.float32(0.22) * r_stems[cands]
            f_omst = _zscore_1d(np.float32(0.5) * raw_om15 + np.float32(0.5) * raw_st15)

            s_t = sim_cf * np.float32(1.0 / 0.15) + np.log(np.maximum(w_norm, 1e-12))[None, :]
            m_s = s_t.max(axis=1, keepdims=True)
            log_pu = m_s[:, 0] + np.log(np.sum(np.exp(s_t - m_s), axis=1) + 1e-12)
            raw_kde = (log_pu - np.float32(0.7) * cat_kde_cf_np[cands]).astype(np.float32)
            f_kde = _zscore_1d(raw_kde)

            # Reuse columns of `sim_cf` & `sim_mu` directly for sticky MaxSim (zero extra GEMMs!)
            ks = min(3, len(st_pos))
            sim_st_cf = sim_cf[:, st_pos]
            sim_st_mu = sim_mu[:, st_pos]
            raw_st_cf = (
                sim_st_cf.mean(axis=1).astype(np.float32)
                if ks >= len(st_pos)
                else np.partition(sim_st_cf, -ks, axis=1)[:, -ks:].mean(axis=1).astype(np.float32)
            )
            raw_st_mu = (
                sim_st_mu.mean(axis=1).astype(np.float32)
                if ks >= len(st_pos)
                else np.partition(sim_st_mu, -ks, axis=1)[:, -ks:].mean(axis=1).astype(np.float32)
            )
            f_st_cf = _zscore_1d(raw_st_cf)
            f_st_mu = _zscore_1d(raw_st_mu)

            cols = [
                f_s1_z, s1_gz, f_s1_pct, f_s1_gap,
                f_cfr, f_cfmr, f_mur, f_mer, f_c2r, f_rstd,
                f_cf5, f_cf15, f_cfc15, f_muc15, f_mec15, f_c2c15, f_omst,
                f_kde, f_st_cf, f_st_mu,
                _zscore_1d(r_cf[cands]), _zscore_1d(r_mu[cands]),
                _rank_pct_1d(raw_cfr), _rank_pct_1d(raw_mur), _rank_pct_1d(raw_c2r),
                _rank_pct_1d(raw_kde), _rank_pct_1d(raw_st_cf),
                np.full(k_act, u_llen, dtype=np.float32),
                np.full(k_act, u_ent, dtype=np.float32),
                np.full(k_act, u_top_share, dtype=np.float32),
                (u_ent * f_cfr).astype(np.float32),
                (u_ent * f_mur).astype(np.float32),
                (u_ent * f_c2r).astype(np.float32),
                (u_llen * f_cfr).astype(np.float32),
            ]

            if include_artist_features:
                # Vectorized candidate-artist frequency, within-artist rank, best/mean Stage-1 score inside Top-K!
                order_s1 = np.argsort(-s1_raw, kind="mergesort")
                sorted_arts = c_arts[order_s1]
                _, inv_s, cnt_s = np.unique(sorted_arts, return_inverse=True, return_counts=True)
                n_ua = len(cnt_s)
                grp_ord = np.argsort(inv_s, kind="mergesort")
                grp_starts = np.empty(n_ua, dtype=np.int64)
                grp_starts[0] = 0
                if n_ua > 1:
                    np.cumsum(cnt_s[:-1], out=grp_starts[1:])
                rank_in_grp = np.arange(k_act, dtype=np.float32) - np.repeat(grp_starts, cnt_s).astype(np.float32)

                within_rank = np.empty(k_act, dtype=np.float32)
                within_rank[order_s1[grp_ord]] = 1.0 / (1.0 + rank_in_grp)

                art_freq = np.empty(k_act, dtype=np.float32)
                art_freq[order_s1] = np.log1p(cnt_s[inv_s]).astype(np.float32)

                best_s1_per_art = s1_gz[order_s1[grp_ord[grp_starts]]]
                art_vs_best = np.empty(k_act, dtype=np.float32)
                art_vs_best[order_s1] = (s1_gz[order_s1] - best_s1_per_art[inv_s]).astype(np.float32)

                sum_s1z_per_art = np.bincount(inv_s, weights=f_s1_z[order_s1], minlength=n_ua)
                art_mean_z = np.empty(k_act, dtype=np.float32)
                art_mean_z[order_s1] = (sum_s1z_per_art[inv_s] / cnt_s[inv_s]).astype(np.float32)

                Lc_cf = loo_cf[cands]
                cols.extend([
                    _zscore_1d(Lc_cf @ W_cf[ui]),
                    _zscore_1d(loo_mu[cands] @ W_mu[ui]),
                    _zscore_1d(loo_mert[cands] @ W_mert[ui]),
                    _zscore_1d(loo_c2[cands] @ W_c2[ui]),
                    _zscore_1d(_topk_wmean_one(Lc_cf @ Xp_cf.T, k15, w, w_norm)),
                    coh_cf[cands],
                    coh_mu[cands],
                    coh_c2[cands],
                    art_log_depth[cands],
                    art_freq,
                    within_rank,
                    art_vs_best,
                    art_mean_z,
                ])

            feats[ui, :k_act, :] = np.stack(cols, axis=1)

    n_cpu = os.cpu_count() or 4
    n_workers = min(32, max(1, n_cpu))
    if U >= 32 and n_workers > 1:
        try:
            from threadpoolctl import threadpool_limits as _tp_limits
        except Exception:  # noqa: BLE001
            from contextlib import nullcontext as _tp_limits  # type: ignore[assignment]
        u_chunks = [list(range(i, U, n_workers)) for i in range(n_workers)]
        with _tp_limits(limits=1), ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_process_chunk, u_chunks))
    else:
        _process_chunk(list(range(U)))

    return feats, cand_arts, f_names


# ---------------------------------------------------------------------------
# 2. Lean Cross-Candidate SetRank Transformer (~75K params)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SetRankSelfAttention(nn.Module):
    """Multi-head cross-candidate self-attention with QK-Norm and optional same-artist bias."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
        use_artist_bias: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_artist_bias = bool(use_artist_bias)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_drop = nn.Dropout(dropout)
        self.same_art_bias = nn.Parameter(torch.zeros(n_heads)) if use_artist_bias else None

    def forward(
        self,
        x: torch.Tensor,
        *,
        same_art_mask: torch.Tensor | None = None,
        key_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, K, D)
        B, K, D = x.shape
        qkv = self.qkv(x).view(B, K, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, K, H, Dh)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, K, Dh)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias: torch.Tensor | None = None
        if self.same_art_bias is not None and same_art_mask is not None:
            # same_art_mask: (B, K, K) float/bool -> (B, H, K, K)
            attn_bias = self.same_art_bias.view(1, self.n_heads, 1, 1) * same_art_mask.unsqueeze(1).to(q.dtype)
        if key_pad_mask is not None and key_pad_mask.any():
            # key_pad_mask: (B, K) True where padded
            pad_b = torch.zeros((B, 1, 1, K), dtype=q.dtype, device=q.device)
            pad_b = pad_b.masked_fill(key_pad_mask[:, None, None, :], -1e4)
            attn_bias = pad_b if attn_bias is None else (attn_bias + pad_b)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, H, K, Dh)
        out = out.transpose(1, 2).contiguous().view(B, K, D)
        return self.out_drop(self.out_proj(out))


class SetRankBlock(nn.Module):
    """Pre-norm RMSNorm Cross-Candidate Transformer block."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.15,
        use_artist_bias: bool = True,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SetRankSelfAttention(d_model, n_heads, dropout=dropout, use_artist_bias=use_artist_bias)
        self.norm2 = RMSNorm(d_model)
        ffn_dim = int(d_model * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        same_art_mask: torch.Tensor | None = None,
        key_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), same_art_mask=same_art_mask, key_pad_mask=key_pad_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class MultiheadCrossAttention(nn.Module):
    """Multi-head attention with QK-Norm (RMSNorm on Q and K per head)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        key_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_norm(self.q_proj(q_in).view(B, Lq, self.n_heads, self.d_head)).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(B, Lk, 2, self.n_heads, self.d_head)
        k, v = kv.unbind(dim=2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias: torch.Tensor | None = None
        if key_pad_mask is not None and key_pad_mask.any():
            attn_bias = torch.zeros((B, 1, 1, Lk), dtype=q.dtype, device=q.device)
            attn_bias = attn_bias.masked_fill(key_pad_mask[:, None, None, :], -1e4)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_drop(self.out_proj(out))


class ISABSetRankBlock(nn.Module):
    """Pre-norm Induced Set Attention Block (Set Transformer) for fast O(K * M) Top-500 cross-candidate attention."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_inducing: int = 24,
        ffn_mult: int = 2,
        dropout: float = 0.15,
        use_artist_bias: bool = True,
    ):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, int(n_inducing), d_model) * (1.0 / math.sqrt(d_model)))
        self.norm_x1 = RMSNorm(d_model)
        self.mab_encode = MultiheadCrossAttention(d_model, n_heads, dropout=dropout)
        self.norm_h = RMSNorm(d_model)
        self.norm_x2 = RMSNorm(d_model)
        self.mab_decode = MultiheadCrossAttention(d_model, n_heads, dropout=dropout)
        self.use_artist_bias = bool(use_artist_bias)
        if self.use_artist_bias:
            self.norm_art = RMSNorm(d_model)
            self.art_proj = nn.Linear(d_model, d_model)
            self.art_gate = nn.Parameter(torch.zeros(1))
        self.norm_ffn = RMSNorm(d_model)
        ffn_dim = int(d_model * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        same_art_mask: torch.Tensor | None = None,
        key_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ind = self.inducing.expand(x.shape[0], -1, -1)
        h = ind + self.mab_encode(ind, self.norm_x1(x), key_pad_mask=key_pad_mask)
        x = x + self.mab_decode(self.norm_x2(x), self.norm_h(h))
        if self.use_artist_bias and same_art_mask is not None:
            # Explicit permutation-equivariant same-artist sibling pooled residual (RET-03)
            other_same = same_art_mask.clone()
            other_same.diagonal(dim1=1, dim2=2).zero_()
            if key_pad_mask is not None and key_pad_mask.any():
                other_same = other_same & (~key_pad_mask[:, None, :])
            other_f = other_same.to(x.dtype)
            cnt = other_f.sum(dim=-1, keepdim=True)
            art_mean = torch.bmm(other_f, self.norm_art(x)) / cnt.clamp(min=1.0)
            x = x + self.art_gate * self.art_proj(art_mean) * (cnt > 0.0).to(x.dtype)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class SetRankV2(nn.Module):
    """Lean ~70K-115K-param 2-layer Cross-Candidate Self-Attention Reranker over Top-500 candidates."""

    def __init__(
        self,
        in_dim: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_mult: int = 2,
        n_inducing: int = 24,
        dropout: float = 0.15,
        stage1_col_idx: int = 0,
        use_artist_bias: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_inducing = int(n_inducing)
        self.stage1_col_idx = int(stage1_col_idx)
        self.use_artist_bias = bool(use_artist_bias)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            RMSNorm(d_model),
        )
        if self.n_inducing > 0:
            self.blocks = nn.ModuleList([
                ISABSetRankBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_inducing=self.n_inducing,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    use_artist_bias=self.use_artist_bias,
                )
                for _ in range(int(n_layers))
            ])
        else:
            self.blocks = nn.ModuleList([
                SetRankBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    use_artist_bias=self.use_artist_bias,
                )
                for _ in range(int(n_layers))
            ])
        self.out_norm = RMSNorm(d_model)
        self.out_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.out_head.weight, std=0.01)
        nn.init.zeros_(self.out_head.bias)

        # Direct linear + Stage-1 residual skips for fast stable convergence
        self.lin_skip = nn.Linear(in_dim, 1)
        self.stage1_skip = nn.Parameter(torch.tensor(1.00))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cand_artist_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, K, F)
        same_art_mask = None
        if self.use_artist_bias and cand_artist_ids is not None:
            valid_a = cand_artist_ids >= 0
            same_art_mask = (cand_artist_ids.unsqueeze(2) == cand_artist_ids.unsqueeze(1)) & valid_a.unsqueeze(2) & valid_a.unsqueeze(1)
        key_pad_mask = (~valid_mask) if valid_mask is not None else None

        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, same_art_mask=same_art_mask, key_pad_mask=key_pad_mask)
        delta = self.out_head(self.out_norm(h)).squeeze(-1)
        skip = self.lin_skip(x).squeeze(-1) + self.stage1_skip * x[:, :, self.stage1_col_idx]
        logits = skip + delta
        if key_pad_mask is not None and key_pad_mask.any():
            logits = logits.masked_fill(key_pad_mask, -1e4)
        return logits


# ---------------------------------------------------------------------------
# 3. Graded Listwise Loss (`ListNet` + `LambdaRank |delta-NDCG|`) & Trainer
# ---------------------------------------------------------------------------


def setrank_listwise_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    listnet_weight: float = 0.45,
    lambdarank_weight: float = 0.35,
    bce_weight: float = 0.20,
    temp: float = 1.0,
) -> torch.Tensor:
    """Compute graded ListNet + vectorized LambdaRank (|delta-NDCG|) + weighted BCE loss over `(B, K)` lists."""
    B, K = logits.shape
    if valid_mask is not None:
        logits_m = logits.masked_fill(~valid_mask, -1e4)
        y_m = y.masked_fill(~valid_mask, 0.0)
    else:
        logits_m = logits
        y_m = y

    # 1. Graded ListNet (distribution matching over Top-K; mask out zero-positive lists so they never dilute mean!)
    has_pos = y_m.sum(dim=1) > 0.0
    if has_pos.any():
        y_pos_lists = y_m[has_pos]
        l_pos_lists = logits_m[has_pos]
        y_sum = y_pos_lists.sum(dim=1, keepdim=True).clamp(min=1e-6)
        p_tgt = y_pos_lists / y_sum
        loss_listnet = -(p_tgt * F.log_softmax(l_pos_lists / float(temp), dim=-1)).sum(dim=-1).mean()
    else:
        loss_listnet = logits.sum() * 0.0

    # 2. Balanced pos/neg BCE calibration (avoids 497:3 negative dilution & excludes zero-positive lists)
    if bce_weight > 0.0 and has_pos.any():
        l_b = logits[has_pos]
        y_b = y_m[has_pos]
        vm_b = valid_mask[has_pos] if valid_mask is not None else torch.ones_like(y_b, dtype=torch.bool)
        bce_raw = F.binary_cross_entropy_with_logits(l_b, (y_b > 0.0).float(), reduction="none")
        pos_m = vm_b & (y_b > 0.0)
        neg_m = vm_b & (y_b <= 0.0)
        pos_bce = (bce_raw * y_b)[pos_m].sum() / y_b[pos_m].sum().clamp(min=1e-6) if pos_m.any() else logits.sum() * 0.0
        neg_bce = bce_raw[neg_m].mean() if neg_m.any() else logits.sum() * 0.0
        loss_bce = 0.5 * pos_bce + 0.5 * neg_bce
    else:
        loss_bce = logits.sum() * 0.0

    if lambdarank_weight <= 0.0:
        return float(listnet_weight) * loss_listnet + float(bce_weight) * loss_bce

    # 3. Vectorized LambdaRank with exact |delta-NDCG| weighting over (pos, lower-rel) pairs
    with torch.no_grad():
        order = torch.argsort(logits_m.detach(), dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(K, device=logits.device).unsqueeze(0).expand(B, K))
        disc = 1.0 / torch.log2(ranks.float() + 2.0)  # (B, K)
        y_sorted, _ = torch.sort(y_m, dim=1, descending=True)
        ideal_disc = 1.0 / torch.log2(torch.arange(K, device=logits.device, dtype=torch.float32) + 2.0)
        idcg = (y_sorted * ideal_disc.unsqueeze(0)).sum(dim=1).clamp(min=1e-6)  # (B,)

    lr_losses: list[torch.Tensor] = []
    for b in range(B):
        yb = y_m[b]
        pos_idx = torch.where(yb > 0.0)[0]
        if pos_idx.numel() == 0:
            continue
        lb = logits_m[b]
        y_pos = yb[pos_idx]  # (P,)
        pair_m = y_pos.unsqueeze(1) > yb.unsqueeze(0)  # (P, K)
        if valid_mask is not None:
            pair_m = pair_m & valid_mask[b].unsqueeze(0)
        if not pair_m.any():
            continue
        diff = lb[pos_idx].unsqueeze(1) - lb.unsqueeze(0)  # (P, K)
        delta_g = (y_pos.unsqueeze(1) - yb.unsqueeze(0)).abs()
        delta_d = (disc[b, pos_idx].unsqueeze(1) - disc[b].unsqueeze(0)).abs()
        w_pair = (delta_g * delta_d / idcg[b]).clamp(min=1e-5)
        w_pair = w_pair + 0.02 * (delta_g / idcg[b])
        pair_loss = F.softplus(-diff) * w_pair
        lr_losses.append(pair_loss[pair_m].sum() / w_pair[pair_m].sum().clamp(min=1e-6))

    if lr_losses:
        loss_lr = torch.stack(lr_losses).mean()
    else:
        loss_lr = torch.tensor(0.0, device=logits.device)

    return float(listnet_weight) * loss_listnet + float(lambdarank_weight) * loss_lr + float(bce_weight) * loss_bce


@dataclass
class SetRankTrainConfig:
    """Training hyperparameters for `SetRankV2` (100% local CPU)."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    n_inducing: int = 16
    dropout: float = 0.25
    epochs: int = 8
    batch_size: int = 64
    lr: float = 1.0e-3
    weight_decay: float = 0.05
    listnet_weight: float = 0.45
    lambdarank_weight: float = 0.35
    bce_weight: float = 0.20
    patience: int = 3
    seed: int = 7


def _eval_val_ndcg20(
    logits: np.ndarray,
    y_val: np.ndarray,
    cand_arts_val: np.ndarray | None = None,
    *,
    max_per_artist: int | None = None,
) -> float:
    """Fast NDCG@20 on Top-K validation lists (unconstrained or artist-capped)."""
    U_v, _K = logits.shape
    nds: list[float] = []
    for ui in range(U_v):
        yv = y_val[ui]
        pos_cnt = int((yv > 0.0).sum())
        if pos_cnt == 0:
            continue
        order = np.argsort(-logits[ui], kind="mergesort")
        if max_per_artist is not None and max_per_artist > 0 and cand_arts_val is not None:
            chosen: list[int] = []
            cnts: dict[int, int] = {}
            for p in order:
                a = int(cand_arts_val[ui, p])
                if a < 0:
                    continue
                c = cnts.get(a, 0)
                if c < max_per_artist:
                    chosen.append(int(p))
                    cnts[a] = c + 1
                    if len(chosen) >= 20:
                        break
            top20 = chosen
        else:
            top20 = order[:20].tolist()
        # Graded NDCG@20 (RANK-04): matches binary NDCG on {0, 1} targets and properly rewards sticky gains on {0, 1, 3}
        dcg = sum(float(yv[p]) / math.log2(r + 2.0) for r, p in enumerate(top20) if yv[p] > 0.0)
        ideal_gains = np.sort(yv[yv > 0.0])[::-1][:20]
        idcg = sum(float(g) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
        nds.append(dcg / max(idcg, 1e-8))
    return float(np.mean(nds)) if nds else 0.0


def train_setrank_v2(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cand_arts_tr: np.ndarray | None = None,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cand_arts_val: np.ndarray | None = None,
    use_artist_bias: bool = True,
    cfg: SetRankTrainConfig | None = None,
) -> tuple[SetRankV2, dict]:
    """Train `SetRankV2` on `(U, K, F)` lists with internal-validation early stopping."""
    t0 = time.time()
    c = cfg or SetRankTrainConfig()
    torch.manual_seed(c.seed)
    rng = np.random.default_rng(c.seed)

    has_pos = y_tr.sum(axis=1) > 0.0
    X_t = torch.from_numpy(np.asarray(X_tr[has_pos], dtype=np.float32))
    Y_t = torch.from_numpy(np.asarray(y_tr[has_pos], dtype=np.float32))
    A_t = (
        torch.from_numpy(np.asarray(cand_arts_tr[has_pos], dtype=np.int64))
        if cand_arts_tr is not None
        else None
    )
    U_ok, K, F_dim = X_t.shape

    model = SetRankV2(
        F_dim,
        d_model=c.d_model,
        n_heads=c.n_heads,
        n_layers=c.n_layers,
        ffn_mult=c.ffn_mult,
        n_inducing=c.n_inducing,
        dropout=c.dropout,
        stage1_col_idx=0,
        use_artist_bias=use_artist_bias and (A_t is not None),
    )
    if U_ok == 0:
        model.eval()
        return model, {"n_train_users": 0, "n_params": model.num_parameters(), "wall_seconds": 0.0}

    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    steps_per_epoch = max(1, (U_ok + c.batch_size - 1) // c.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=c.lr,
        total_steps=c.epochs * steps_per_epoch,
        pct_start=0.15,
    )

    best_state = None
    best_val_score = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict] = []

    for ep in range(1, c.epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(U_ok)
        ep_loss = 0.0
        n_batches = 0
        for i0 in range(0, U_ok, c.batch_size):
            idx = perm[i0 : i0 + c.batch_size]
            xb = X_t[idx]
            yb = Y_t[idx]
            ab_raw = A_t[idx] if A_t is not None else None
            vm = (ab_raw >= 0) if ab_raw is not None else None
            ab = ab_raw if model.use_artist_bias else None
            logits = model(xb, cand_artist_ids=ab, valid_mask=vm)
            loss = setrank_listwise_loss(
                logits,
                yb,
                valid_mask=vm,
                listnet_weight=c.listnet_weight,
                lambdarank_weight=c.lambdarank_weight,
                bce_weight=c.bce_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_batches += 1

        avg_loss = ep_loss / max(n_batches, 1)
        row = {"epoch": ep, "train_loss": round(avg_loss, 5), "seconds": round(time.time() - ep_t0, 2)}

        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_preds = predict_setrank_v2(
                model,
                X_val,
                cand_arts=cand_arts_val,
                batch_size=64,
            )
            v_unc = _eval_val_ndcg20(val_preds, y_val)
            v_c2 = _eval_val_ndcg20(val_preds, y_val, cand_arts_val, max_per_artist=2) if cand_arts_val is not None else v_unc
            val_obj = 0.5 * v_unc + 0.5 * v_c2
            row["val_ndcg20_unc"] = round(v_unc, 5)
            row["val_ndcg20_cap2"] = round(v_c2, 5)
            row["val_obj"] = round(val_obj, 5)
            if val_obj > best_val_score + 1e-5:
                best_val_score = val_obj
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
        history.append(row)
        log.info("  SetRank ep %02d/%02d | loss=%.4f | val_unc=%.4f val_cap2=%.4f | %.1fs",
                 ep, c.epochs, avg_loss, row.get("val_ndcg20_unc", 0.0), row.get("val_ndcg20_cap2", 0.0), row["seconds"])
        if X_val is not None and no_improve >= c.patience:
            log.info("  SetRank early stopping at epoch %d (best epoch %d, val_obj=%.4f)", ep, best_epoch, best_val_score)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "n_train_users": int(U_ok),
        "n_val_users": len(X_val) if X_val is not None else 0,
        "top_k": int(K),
        "in_dim": int(F_dim),
        "n_params": model.num_parameters(),
        "best_epoch": int(best_epoch or c.epochs),
        "best_val_obj": round(float(best_val_score), 5) if best_state is not None else None,
        "wall_seconds": round(time.time() - t0, 2),
        "history": history,
    }


@torch.no_grad()
def predict_setrank_v2(
    model: SetRankV2,
    X: np.ndarray,
    *,
    cand_arts: np.ndarray | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict `(U, K)` reranking scores in batches on CPU."""
    model.eval()
    U, K, _ = X.shape
    out = np.zeros((U, K), dtype=np.float32)
    for i0 in range(0, U, batch_size):
        i1 = min(U, i0 + batch_size)
        xb = torch.from_numpy(np.asarray(X[i0:i1], dtype=np.float32))
        ab_raw = (
            torch.from_numpy(np.asarray(cand_arts[i0:i1], dtype=np.int64))
            if cand_arts is not None
            else None
        )
        # Always enforce padding mask independently of use_artist_bias (RET-03)
        vm = (ab_raw >= 0) if ab_raw is not None else None
        ab = ab_raw if (ab_raw is not None and model.use_artist_bias) else None
        out[i0:i1] = model(xb, cand_artist_ids=ab, valid_mask=vm).numpy().astype(np.float32)
    return out
