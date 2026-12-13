"""Phase 6f-Probes Local CPU Evaluation & Strict Promote/Kill Benchmark (`results_p6f_probes.json`).

Evaluates orthogonal teacher probes (`CLAP2-L` and `Meta Audiobox Aesthetics`) strictly on top of
the Phase 6f-CPU winning stack (`6e59f92`, `fast_pack_p6f.npz`, `p6f_cf_embeddings.npz`) across
the exact same 258-user benchmark splits, `unique_artists@20`, `ILD@20`, strict 0-play Regime 6,
and strict 5-fold 0-play-artist audit.

Promote / Kill gates (strictly enforced):
  - `CLAP2-L`: PROMOTE for Phase 7 distillation ONLY if it yields `>= +0.0020` Cold NDCG@20 on top
    of Phase 6f (`1-track` or `flagship cap=2`) without regressing `Sticky`, `IPS`, `R6`, or `ILD@20`.
  - `Meta Audiobox Aesthetics`: PROMOTE ONLY if it yields `>= +0.0015` on BOTH `IPS Cold` AND
    `Sticky (>=3)` AND `|r(score, log_pop)| < 0.25`.

Strictly ZERO GPU (`torch.set_num_threads(8)`), strictly READ-ONLY on `corpus.sqlite` and all
earlier benchmark results.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from eigenrhythm.bench.eval_p6b import load_p6b_corpus_readonly
from eigenrhythm.bench.eval_suite import (
    fit_catalog_taste_clusters,
    make_session_samples,
    make_temporal_split,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    evaluate_scores,
    fast_rank_subset,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.bench.phase6e import (
    _build_internal_val_split,
    _evaluate_session_regime4,
    build_multiteacher_audio_views,
)
from eigenrhythm.bench.phase6f import _full_evaluate_model_p6f
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.reranker_v1 import (
    SINGLE_TRACK_FEATURE_COUNT,
    build_top_k_rerank_features,
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    make_loo_artist_embeddings,
    train_attentive_stats_cf_projector,
    tune_artist_coherence_beta_internal,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)

AES_AXES = ("CE", "CU", "PC", "PQ")


# ---------------------------------------------------------------------------
# 1. Health & Bias Audits (`CLAP2-L` + `Meta Audiobox Aesthetics`)
# ---------------------------------------------------------------------------


def _pca_whiten_drop_pc1(
    X: np.ndarray,
    *,
    k: int = 512,
    eps_ratio: float = 0.005,
    power: float = 0.50,
    drop_pc1: bool = True,
    seed: int = 7,
) -> np.ndarray:
    """Unsupervised L2-norm + PCA-whitening (`drop_pc1`, `power=0.50`, scaled shrinkage)."""
    arr = np.asarray(X, dtype=np.float64)
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
    Xc = arr - arr.mean(axis=0, keepdims=True)
    # Match scale of `pca_whiten_embeddings`: lam = eps_ratio * mean(eig)
    mean_eig = float(np.sum(Xc * Xc) / max((arr.shape[0] - 1) * arr.shape[1], 1))
    lam = max(float(eps_ratio) * mean_eig, 1e-6)
    k_eff = min(int(k), arr.shape[1] - (1 if drop_pc1 else 0), arr.shape[0] - 2)
    wh = PCAWhitener.fit(arr, k=k_eff, lam=lam, power=power, drop_pc1=drop_pc1, seed=seed)
    return wh.transform(arr, l2_norm=True)


def whiten_clap2_views(
    clap2_3: np.ndarray,
    mix_db: np.ndarray,
    *,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Build PCA-whitened (`drop_pc1=True, power=0.50`) views & health audit for `CLAP2-L`."""
    c3 = np.asarray(clap2_3, dtype=np.float32)
    assert c3.ndim == 3 and c3.shape[1] == 3, f"expected (N, 3, D), got {c3.shape}"
    assert np.isfinite(c3).all(), "clap2_l contains NaN/Inf"

    c_mean = c3.mean(axis=1)  # (N, D)
    c_std = c3.std(axis=1)
    c_delta = c3[:, 2, :] - c3[:, 0, :]

    health: dict[str, dict] = {}

    def _audit(label: str, arr: np.ndarray) -> dict:
        rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        entry = {
            "ok": bool(rep["ok"]),
            "dim": int(rep["dim"]),
            "pc1_var_ratio": round(float(rep["pc1_var_ratio"]), 5),
            "max_loudness_pc_corr": round(float(rep["max_loudness_pc_corr"]), 5),
            "mean_pair_cosine": round(float(rep["mean_pair_cosine"]), 5),
            "failures": list(rep["failures"]),
        }
        health[label] = entry
        return entry

    # Raw & no-drop-pc1 audit for diagnostics
    c_raw_norm = c_mean / (np.linalg.norm(c_mean, axis=1, keepdims=True) + 1e-8)
    _audit("clap2_raw", c_raw_norm)

    # Required PCA-whitening (`drop_pc1=True, power=0.50`) — single shared eigendecomposition for c_mean!
    c_arr = np.asarray(c_mean, dtype=np.float64)
    c_arr = c_arr / (np.linalg.norm(c_arr, axis=1, keepdims=True) + 1e-8)
    c_xc = c_arr - c_arr.mean(axis=0, keepdims=True)
    c_mean_eig = float(np.sum(c_xc * c_xc) / max((c_arr.shape[0] - 1) * c_arr.shape[1], 1))
    k_max = min(512, c_arr.shape[1] - 1, c_arr.shape[0] - 2)
    wh_base = PCAWhitener.fit(c_arr, k=k_max, lam=max(0.005 * c_mean_eig, 1e-6), power=0.50, drop_pc1=True, seed=seed)
    c_proj = (c_arr - wh_base.mean) @ wh_base.components  # (N, k_max)

    def _from_c_proj(k_use: int, eps_ratio: float) -> np.ndarray:
        ke = min(int(k_use), wh_base.k)
        lam = max(float(eps_ratio) * c_mean_eig, 1e-6)
        sc = (wh_base.eigenvalues[:ke] + lam) ** (-0.50)
        out = c_proj[:, :ke] * sc[None, :]
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
        return out.astype(np.float32)

    clap2_s = _from_c_proj(512, 0.005)
    clap2_m = _from_c_proj(512, 0.05)

    # Temporal stats view across the 3 chunks (mean + std + delta), also whitened with drop_pc1=True
    p_m = _from_c_proj(256, 0.01)
    p_s = _pca_whiten_drop_pc1(c_std, k=128, eps_ratio=0.02, power=0.50, drop_pc1=True, seed=seed + 1)
    p_d = _pca_whiten_drop_pc1(c_delta, k=128, eps_ratio=0.02, power=0.50, drop_pc1=True, seed=seed + 2)
    cat_st = np.concatenate([p_m, 0.50 * p_s, 0.35 * p_d], axis=1)
    cat_st /= np.linalg.norm(cat_st, axis=1, keepdims=True) + 1e-8
    clap2_st = _pca_whiten_drop_pc1(cat_st, k=384, eps_ratio=0.01, power=0.50, drop_pc1=True, seed=seed + 3)

    for nm, arr in (("clap2_s", clap2_s), ("clap2_m", clap2_m), ("clap2_st", clap2_st)):
        entry = _audit(nm, arr)
        assert entry["ok"], f"{nm} failed embedding health gate: {entry['failures']}"

    out_views = {
        "clap2_s": clap2_s,
        "clap2_m": clap2_m,
        "clap2_st": clap2_st,
        "r_clap2_s": compute_csls_hubness(clap2_s, 20),
        "r_clap2_m": compute_csls_hubness(clap2_m, 20),
    }
    return out_views, health


def _external_track_playcounts(ext_npz: Path, N: int) -> np.ndarray:
    """Compute total external ListenBrainz playcount per track across all external users."""
    counts = np.zeros(N, dtype=np.float64)
    if not ext_npz.exists():
        return counts
    with np.load(ext_npz, allow_pickle=False) as d:
        t_idx = np.asarray(d["t_idx"], dtype=np.int64)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.float64)
    np.add.at(counts, t_idx, t_cnt)
    return counts


def audit_audiobox_aesthetics(
    aes_3: np.ndarray,
    mix_db: np.ndarray,
    corpus_plays: np.ndarray,
    ext_plays: np.ndarray | None = None,
) -> dict:
    """Compute exact Pearson & Spearman correlations of Audiobox Aesthetics (`CE, CU, PC, PQ`) vs `log_pop` and `mix_db`."""
    a3 = np.asarray(aes_3, dtype=np.float32)
    assert a3.ndim == 3 and a3.shape[1:] == (3, 4), f"expected (N, 3, 4), got {a3.shape}"
    assert np.isfinite(a3).all(), "audiobox_aesthetics contains NaN/Inf"

    a_mean = a3.mean(axis=1)  # (N, 4)
    a_std = a3.std(axis=1)    # (N, 4)
    log_pop_corpus = np.log1p(np.maximum(np.asarray(corpus_plays, dtype=np.float64), 0.0))
    log_pop_ext = (
        np.log1p(np.maximum(np.asarray(ext_plays, dtype=np.float64), 0.0))
        if ext_plays is not None
        else None
    )
    ldb = np.asarray(mix_db, dtype=np.float64)

    axes_report: dict[str, dict] = {}
    max_abs_pop_r = 0.0
    for j, ax in enumerate(AES_AXES):
        col = a_mean[:, j].astype(np.float64)
        pr_pop, pp_pop = pearsonr(col, log_pop_corpus)
        sr_pop, sp_pop = spearmanr(col, log_pop_corpus)
        pr_db, pp_db = pearsonr(col, ldb)
        sr_db, sp_db = spearmanr(col, ldb)
        entry = {
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
            "p05": round(float(np.percentile(col, 5)), 4),
            "p50": round(float(np.percentile(col, 50)), 4),
            "p95": round(float(np.percentile(col, 95)), 4),
            "within_track_chunk_std_mean": round(float(a_std[:, j].mean()), 4),
            "pearson_log_pop_corpus": round(float(pr_pop), 5),
            "spearman_log_pop_corpus": round(float(sr_pop), 5),
            "pearson_mix_db": round(float(pr_db), 5),
            "spearman_mix_db": round(float(sr_db), 5),
        }
        max_abs_pop_r = max(max_abs_pop_r, abs(float(pr_pop)))
        if log_pop_ext is not None and float(log_pop_ext.std()) > 0:
            pr_ext, _ = pearsonr(col, log_pop_ext)
            sr_ext, _ = spearmanr(col, log_pop_ext)
            entry["pearson_log_pop_ext_lb"] = round(float(pr_ext), 5)
            entry["spearman_log_pop_ext_lb"] = round(float(sr_ext), 5)
            max_abs_pop_r = max(max_abs_pop_r, abs(float(pr_ext)))
        axes_report[ax] = entry

    return {
        "n_tracks": int(a3.shape[0]),
        "zero_nan_inf": True,
        "axes": axes_report,
        "max_abs_pearson_log_pop": round(max_abs_pop_r, 5),
        "pop_corr_below_025": bool(max_abs_pop_r < 0.25),
    }


# ---------------------------------------------------------------------------
# 2. Extra Feature Builders for `CLAP2-L` and `Audiobox Aesthetics`
# ---------------------------------------------------------------------------


def build_clap2_extra_rerank_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    clap2_s: np.ndarray,
    r_clap2_s: np.ndarray,
    mu_s: np.ndarray,
    track_artist_id: np.ndarray,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
    clap2_prec: np.ndarray | None = None,
    eb_mix: float = 0.50,
    include_artist_features: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build per-candidate scalar features for `CLAP2-L` to append to Top-K reranker features."""
    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    names = ["clap2_ridge", "clap2_knn15", "gate_ent_clap2"]
    if include_artist_features:
        names.extend(["loo_clap2_ridge", "art_coh_clap2"])
    feats = np.zeros((U, K, len(names)), dtype=np.float32)
    if U == 0 or K == 0:
        return feats, names

    E = np.asarray(clap2_s, dtype=np.float32)
    r_c = np.asarray(r_clap2_s, dtype=np.float32)
    E_mu = np.asarray(mu_s, dtype=np.float32)
    W = fast_ridge_weights_for_view(
        E, user_items, track_artist_id, prec_mat=clap2_prec, eb_mix=eb_mix, user_recs=user_recs, rec_boost=rec_boost
    )
    if include_artist_features:
        loo_c, _ = make_loo_artist_embeddings(E, track_artist_id)
        coh_c = np.sum(E * loo_c, axis=1).astype(np.float32)
    else:
        loo_c = coh_c = None

    def _zn(x: np.ndarray) -> np.ndarray:
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    for ui, (idxs, y) in enumerate(user_items):
        cands = cand_indices_per_user[ui]
        k_act = len(cands)
        L = len(idxs)
        if L == 0 or k_act == 0:
            continue
        w = np.asarray(y, dtype=np.float32).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
        w_norm = w / (w.sum() + 1e-8)

        Xp_mu = E_mu[idxs]
        u_mean_mu = Xp_mu.mean(axis=0)
        u_mean_mu /= np.linalg.norm(u_mean_mu) + 1e-8
        u_ent = float(1.0 - np.mean(Xp_mu @ u_mean_mu))

        f_r = _zn(E[cands] @ W[ui])
        k15 = min(15, L)
        sim = E[cands] @ E[idxs].T - 0.22 * r_c[cands, None]
        if k15 >= L:
            f_k = _zn((sim @ w_norm).astype(np.float32))
        else:
            part = np.argpartition(-sim, k15 - 1, axis=1)[:, :k15]
            vals = np.take_along_axis(sim, part, axis=1)
            tw = w[part]
            tw /= tw.sum(axis=1, keepdims=True) + 1e-8
            f_k = _zn((vals * tw).sum(axis=1).astype(np.float32))

        cols = [f_r, f_k, u_ent * f_r]
        if include_artist_features and loo_c is not None and coh_c is not None:
            cols.extend([_zn(loo_c[cands] @ W[ui]), coh_c[cands]])
        feats[ui, :k_act, :] = np.stack(cols, axis=1)
    return feats, names


def standardize_audiobox_track(aes_3: np.ndarray) -> np.ndarray:
    """Mean-pool `(N, 3, 4)` -> `(N, 4)` and z-score each axis across the catalog."""
    a = np.asarray(aes_3, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=1)
    mu = a.mean(axis=0, keepdims=True)
    sd = a.std(axis=0, keepdims=True) + 1e-6
    return ((a - mu) / sd).astype(np.float32)


def build_audiobox_rerank_features(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    cand_indices_per_user: list[np.ndarray],
    aes_z: np.ndarray,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
) -> tuple[np.ndarray, list[str]]:
    """Build 10-d Audiobox Aesthetics + user-matched aesthetic delta features `(U, K, 10)`."""
    names = [
        "aes_CE", "aes_CU", "aes_PC", "aes_PQ",
        "aes_match_CE", "aes_match_CU", "aes_match_PC", "aes_match_PQ",
        "aes_neg_l2", "aes_dot",
    ]
    U = len(user_items)
    K = max((len(c) for c in cand_indices_per_user), default=0)
    feats = np.zeros((U, K, len(names)), dtype=np.float32)
    if U == 0 or K == 0:
        return feats, names

    A = np.asarray(aes_z, dtype=np.float32)  # (N, 4)

    def _zn(x: np.ndarray) -> np.ndarray:
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    for ui, (idxs, y) in enumerate(user_items):
        cands = cand_indices_per_user[ui]
        k_act = len(cands)
        L = len(idxs)
        if L == 0 or k_act == 0:
            continue
        w = np.asarray(y, dtype=np.float32).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
        w /= w.sum() + 1e-8

        u_prof = (w[:, None] * A[idxs]).sum(axis=0)  # (4,)
        c_aes = A[cands]  # (k_act, 4)
        abs_diff = np.abs(c_aes - u_prof[None, :])  # (k_act, 4)
        neg_l2 = -np.sqrt(np.sum((c_aes - u_prof[None, :]) ** 2, axis=1) + 1e-8)
        dot_p = c_aes @ u_prof

        cols = [
            _zn(c_aes[:, 0]), _zn(c_aes[:, 1]), _zn(c_aes[:, 2]), _zn(c_aes[:, 3]),
            _zn(-abs_diff[:, 0]), _zn(-abs_diff[:, 1]), _zn(-abs_diff[:, 2]), _zn(-abs_diff[:, 3]),
            _zn(neg_l2), _zn(dot_p),
        ]
        feats[ui, :k_act, :] = np.stack(cols, axis=1)
    return feats, names


def compute_audiobox_v3_match_scores(
    user_items: list[tuple[np.ndarray, np.ndarray]],
    aes_z: np.ndarray,
    *,
    user_recs: list[np.ndarray] | None = None,
    rec_boost: float = 0.0,
) -> np.ndarray:
    """Compute `(U, N)` z-scored user-matched aesthetic similarity (`-L2 + 0.5*dot`)."""
    A = np.asarray(aes_z, dtype=np.float32)
    U = len(user_items)
    N = A.shape[0]
    out = np.zeros((U, N), dtype=np.float32)
    for ui, (idxs, y) in enumerate(user_items):
        L = len(idxs)
        if L == 0:
            continue
        w = np.asarray(y, dtype=np.float32).copy()
        if rec_boost > 0.0 and user_recs is not None and len(user_recs[ui]) == L:
            w *= 1.0 + float(rec_boost) * (np.asarray(user_recs[ui], dtype=np.float32) ** 1.5)
        w /= w.sum() + 1e-8
        u_prof = (w[:, None] * A[idxs]).sum(axis=0)
        neg_l2 = -np.sqrt(np.sum((A - u_prof[None, :]) ** 2, axis=1) + 1e-8)
        dot_p = A @ u_prof
        out[ui] = (neg_l2 + 0.5 * dot_p).astype(np.float32)
    return zscore_rows(out)


def _mean_score_pop_corr(scores: np.ndarray, log_pop: np.ndarray) -> float:
    """Mean Pearson correlation across users between score vector and `log(1 + track_playcount)`."""
    lp = np.asarray(log_pop, dtype=np.float64)
    lp_c = lp - lp.mean()
    lp_n = np.linalg.norm(lp_c) + 1e-12
    rs = []
    for ui in range(scores.shape[0]):
        s = scores[ui].astype(np.float64)
        sc = s - s.mean()
        sn = np.linalg.norm(sc)
        if sn > 1e-12:
            rs.append(float(np.dot(sc, lp_c) / (sn * lp_n)))
    return float(np.mean(rs)) if rs else 0.0


# ---------------------------------------------------------------------------
# 3. Promote / Kill Gate Logic
# ---------------------------------------------------------------------------


def evaluate_promote_kill_gates(
    base_models: dict[str, dict],
    clap2_models: dict[str, dict],
    aes_models: dict[str, dict],
    aes_audit: dict,
    aes_score_pop_corr: dict[str, float],
) -> dict:
    """Apply strict Phase 6f-Probes promote/kill gates and return structured verdicts."""

    def _m(d: dict, key: str) -> dict[str, float]:
        r = d[key]
        return {
            "cold": float(r["cold_unseen_artist"]["ndcg@20"]["mean"]),
            "cold_auc": float(r["cold_unseen_artist"]["roc_auc"]["mean"]),
            "sticky": float(r["cold_sticky_adoption_p3"]["ndcg@20"]["mean"]),
            "ips": float(r["cold_ips_debiased"]["ips_ndcg@20"]["mean"]),
            "r6": float(r["zero_play_cold_start"]["ndcg@20"]["mean"]),
            "ild": float(r["long_tail_and_diversity"]["ild@20"]["mean"]),
        }

    # --- CLAP2-L gate ---
    # Promote ONLY if >= +0.0020 Cold NDCG@20 on top of Phase 6f (1-track or flagship cap=2)
    # without regressing Sticky, IPS, R6, or ILD@20 (tolerance -0.0005 for bootstrap noise).
    tol = -0.0005
    c_checks = {}
    clap2_pass_any = False
    for label, bk, ck in (
        ("1track_rerank", "p6f_v3_eb_+rerank_1track", "p6f_+clap2_v3_eb_+rerank_1track"),
        ("flagship_cap2", "p6f_flagship_+art_coh_+rerank_cap2", "p6f_+clap2_flagship_+art_coh_+rerank_cap2"),
        ("flagship_unconstrained", "p6f_flagship_+art_coh_+rerank", "p6f_+clap2_flagship_+art_coh_+rerank"),
        ("v3_eb_1track_closedform", "p6f_v3_rdlae_eb_1track", "p6f_+clap2_v3_eb_1track"),
    ):
        if bk not in base_models or ck not in clap2_models:
            continue
        b = _m(base_models, bk)
        c = _m(clap2_models, ck)
        d_cold = c["cold"] - b["cold"]
        d_stk = c["sticky"] - b["sticky"]
        d_ips = c["ips"] - b["ips"]
        d_r6 = c["r6"] - b["r6"]
        d_ild = c["ild"] - b["ild"]
        no_reg = (d_stk >= tol) and (d_ips >= tol) and (d_r6 >= tol) and (d_ild >= tol)
        passes = (d_cold >= 0.0020) and no_reg
        c_checks[label] = {
            "d_cold": round(d_cold, 5),
            "d_sticky": round(d_stk, 5),
            "d_ips": round(d_ips, 5),
            "d_r6": round(d_r6, 5),
            "d_ild": round(d_ild, 5),
            "no_regression": bool(no_reg),
            "passes_gate": bool(passes),
        }
        if label in ("1track_rerank", "flagship_cap2") and passes:
            clap2_pass_any = True

    clap2_verdict = "PROMOTE" if clap2_pass_any else "KILL"

    # --- Meta Audiobox Aesthetics gate ---
    # Promote ONLY if >= +0.0015 on BOTH IPS Cold AND Sticky (>=3) AND |r(score, log_pop)| < 0.25.
    a_checks = {}
    aes_pass_any = False
    max_axis_pop_r = float(aes_audit.get("max_abs_pearson_log_pop", 1.0))
    for label, bk, ak in (
        ("1track_rerank", "p6f_v3_eb_+rerank_1track", "p6f_+aes_v3_eb_+rerank_1track"),
        ("flagship_cap2", "p6f_flagship_+art_coh_+rerank_cap2", "p6f_+aes_flagship_+art_coh_+rerank_cap2"),
        ("flagship_unconstrained", "p6f_flagship_+art_coh_+rerank", "p6f_+aes_flagship_+art_coh_+rerank"),
        ("v3_eb_1track_mild", "p6f_v3_rdlae_eb_1track", "p6f_+aes_v3_eb_1track_mild"),
    ):
        if bk not in base_models or ak not in aes_models:
            continue
        b = _m(base_models, bk)
        a = _m(aes_models, ak)
        d_cold = a["cold"] - b["cold"]
        d_stk = a["sticky"] - b["sticky"]
        d_ips = a["ips"] - b["ips"]
        d_r6 = a["r6"] - b["r6"]
        d_ild = a["ild"] - b["ild"]
        sc_pop_r = float(aes_score_pop_corr.get(ak, 0.0))
        pop_ok = (abs(sc_pop_r) < 0.25) and (max_axis_pop_r < 0.25)
        passes = (d_ips >= 0.0015) and (d_stk >= 0.0015) and pop_ok
        a_checks[label] = {
            "d_cold": round(d_cold, 5),
            "d_sticky": round(d_stk, 5),
            "d_ips": round(d_ips, 5),
            "d_r6": round(d_r6, 5),
            "d_ild": round(d_ild, 5),
            "score_pop_pearson": round(sc_pop_r, 5),
            "max_axis_pop_pearson": round(max_axis_pop_r, 5),
            "pop_gate_ok": bool(pop_ok),
            "passes_gate": bool(passes),
        }
        if passes:
            aes_pass_any = True

    aes_verdict = "PROMOTE" if aes_pass_any else "KILL"

    return {
        "clap2_l": {
            "verdict": clap2_verdict,
            "gate": ">= +0.0020 Cold NDCG@20 on 1-track or flagship cap=2 without regressing Sticky, IPS, R6, or ILD@20",
            "checks": c_checks,
        },
        "audiobox_aesthetics": {
            "verdict": aes_verdict,
            "gate": ">= +0.0015 on BOTH IPS Cold AND Sticky (>=3) AND |r(score, log_pop)| < 0.25",
            "checks": a_checks,
        },
    }


# ---------------------------------------------------------------------------
# 4. Full Benchmark Runner
# ---------------------------------------------------------------------------


def _train_reranker_pair_ext(
    ext_path: Path,
    views_dict: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    *,
    precs: dict[str, np.ndarray] | None = None,
    eb_mix: float = 0.50,
    clap2_views: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    aes_z: np.ndarray | None = None,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    n_users: int = 3500,
    top_k: int = 200,
    seed: int = 7,
):
    """Train 1-track and +artist `ListNetRerankerMLP` strictly on leak-free external LB users with optional probe features."""
    N = len(track_artist_id)
    allow = np.ones(N, dtype=bool)
    if exclude_track_ids:
        allow[list(int(x) for x in exclude_track_ids)] = False
    if exclude_artist_ids:
        allow &= ~np.isin(track_artist_id, list(int(x) for x in exclude_artist_ids))

    ext_users = sample_external_unseen_artist_users(
        ext_path,
        track_artist_id,
        n_users=n_users,
        exclude_track_ids=exclude_track_ids,
        exclude_artist_ids=exclude_artist_ids,
        seed=seed,
    )
    ext_items = [u["train_items"] for u in ext_users]
    W_cf = fast_ridge_weights_for_view(views_dict["cf_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("cf_s"), eb_mix=eb_mix)
    W_mu = fast_ridge_weights_for_view(views_dict["mu_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("mu_s"), eb_mix=eb_mix)
    W_me = fast_ridge_weights_for_view(views_dict["mert_s"], ext_items, track_artist_id, prec_mat=(precs or {}).get("mert_s"), eb_mix=eb_mix)
    ext_base = (
        0.65 * zscore_rows(W_cf @ views_dict["cf_s"].T)
        + 0.25 * zscore_rows(W_mu @ views_dict["mu_s"].T)
        + 0.10 * zscore_rows(W_me @ views_dict["mert_s"].T)
    ).astype(np.float32)
    if clap2_views is not None:
        c2_s, _, c2_prec = clap2_views
        W_c2 = fast_ridge_weights_for_view(c2_s, ext_items, track_artist_id, prec_mat=c2_prec, eb_mix=eb_mix)
        ext_base = (0.90 * ext_base + 0.10 * zscore_rows(W_c2 @ c2_s.T)).astype(np.float32)

    ext_cands: list[np.ndarray] = []
    ext_y = np.zeros((len(ext_users), top_k), dtype=np.float32)
    for ui, u in enumerate(ext_users):
        seen_arr = np.fromiter(u["seen_artists"], dtype=np.int64, count=len(u["seen_artists"]))
        pool = np.where((~np.isin(track_artist_id, seen_arr)) & allow)[0]
        tk = fast_rank_subset(ext_base[ui], pool, top_k=top_k)
        ext_cands.append(tk)
        for ki, tid in enumerate(tk):
            pl = u["test_plays"].get(int(tid), 0.0)
            if pl > 0:
                ext_y[ui, ki] = 2.5 if pl >= 3.0 else 1.0

    X_base_full, _ = build_top_k_rerank_features(
        ext_items, ext_cands, ext_base, views_dict, track_artist_id,
        precs=precs, eb_mix=eb_mix, include_artist_features=True,
    )
    X_1t_parts = [X_base_full[:, :, :SINGLE_TRACK_FEATURE_COUNT]]
    X_art_parts = [X_base_full]

    if clap2_views is not None:
        c2_s, r_c2_s, c2_prec = clap2_views
        Xc2_full, _ = build_clap2_extra_rerank_features(
            ext_items, ext_cands, c2_s, r_c2_s, views_dict["mu_s"], track_artist_id,
            clap2_prec=c2_prec, eb_mix=eb_mix, include_artist_features=True,
        )
        X_1t_parts.append(Xc2_full[:, :, :3])
        X_art_parts.append(Xc2_full)

    if aes_z is not None:
        Xaes, _ = build_audiobox_rerank_features(ext_items, ext_cands, aes_z)
        X_1t_parts.append(Xaes)
        X_art_parts.append(Xaes)

    X_1t = np.concatenate(X_1t_parts, axis=2)
    X_art = np.concatenate(X_art_parts, axis=2)
    mlp_1t = train_listnet_mlp_reranker(X_1t, ext_y, epochs=18, seed=seed)
    mlp_art = train_listnet_mlp_reranker(X_art, ext_y, epochs=18, seed=seed + 1)
    return mlp_1t, mlp_art, len(ext_users)


def run_phase6f_probes_benchmark(
    bench_dir: Path,
    *,
    seed: int = 7,
    run_strict_5fold_audit: bool = True,
) -> dict:
    """Run full Phase 6f-Probes local CPU evaluation -> `data/bench_p6/results_p6f_probes.json`."""
    t_start = time.time()
    torch.set_num_threads(8)

    v2_dir = bench_dir / "embeddings_v2"
    clap2_p = v2_dir / "clap2_l.npy"
    aes_p = v2_dir / "audiobox_aesthetics.npy"
    if not clap2_p.exists() or not aes_p.exists():
        raise FileNotFoundError(f"Missing probe arrays in {v2_dir}: clap2={clap2_p.exists()} aes={aes_p.exists()}")

    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    data = load_p6b_corpus_readonly(bench_dir)
    users = data["users"]
    U, N = pack.U, pack.N
    neutral_emb = data["neutral_emb"]
    mix_db = pack.dynamics[:, 8]
    arts = pack.track_artist_id
    ext_npz = bench_dir / "external_lb_100k.npz"
    if not ext_npz.exists():
        ext_npz = bench_dir / "external_lb_10k.npz"

    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, arts, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users)
    ]
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)
    user_cluster_dists: list[np.ndarray] = []
    for ui in range(U):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists.append(p)
    val_items, val_recs, val_tgts, val_seen = _build_internal_val_split(t_splits)

    # 1. Health & bias audits
    log.info("=== STAGE 1: Health & Bias Audits (`CLAP2-L` + `Meta Audiobox Aesthetics`) ===")
    views, base_health = build_multiteacher_audio_views(bench_dir, pack, seed=seed)

    clap2_3 = np.asarray(np.load(clap2_p, mmap_mode="r"), dtype=np.float32)
    clap2_views, clap2_health = whiten_clap2_views(clap2_3, mix_db, seed=seed)
    views.update(clap2_views)
    log.info("CLAP2-L health: %s", json.dumps(clap2_health))

    aes_3 = np.asarray(np.load(aes_p, mmap_mode="r"), dtype=np.float32)
    ext_plays = _external_track_playcounts(ext_npz, N)
    aes_audit = audit_audiobox_aesthetics(aes_3, mix_db, pack.global_train_plays, ext_plays)
    aes_z = standardize_audiobox_track(aes_3)
    log_pop_corpus = np.log1p(np.maximum(pack.global_train_plays.astype(np.float64), 0.0))
    log.info("Audiobox Aesthetics audit: %s", json.dumps(aes_audit))

    # Load Phase 6f exact saved CF embeddings (`p6f_cf_embeddings.npz`) + results_p6f.json reference
    with np.load(bench_dir / "p6f_cf_embeddings.npz", allow_pickle=False) as d_cf:
        p6f_cf_main_s = np.asarray(d_cf["cf_main_s"], dtype=np.float32)
        p6f_cf_main_m = np.asarray(d_cf["cf_main_m"], dtype=np.float32)
        p6f_cf_r6_s = np.asarray(d_cf["cf_r6_s"], dtype=np.float32)
        p6f_cf_r6_m = np.asarray(d_cf["cf_r6_m"], dtype=np.float32)
        r_p6f_cf_main_s = np.asarray(d_cf["r_cf_main_s"], dtype=np.float32)
        r_p6f_cf_main_m = np.asarray(d_cf["r_cf_main_m"], dtype=np.float32)
        r_p6f_cf_r6_s = np.asarray(d_cf["r_cf_r6_s"], dtype=np.float32)
        r_p6f_cf_r6_m = np.asarray(d_cf["r_cf_r6_m"], dtype=np.float32)

    p6f_results_ref = json.loads((bench_dir / "results_p6f.json").read_text())
    base_models_ref = p6f_results_ref["models"]

    held_r6_set = set(int(x) for x in pack.held_r6_indices)
    EB_MIX = 0.50
    K_TOP = 200

    # Shared helper to record full metrics
    standalone_out: dict[str, dict] = {}
    clap2_models_out: dict[str, dict] = {}
    aes_models_out: dict[str, dict] = {}
    session_out: dict[str, dict] = {}
    aes_score_pop_corr: dict[str, float] = {}

    def _eval_and_log(bucket: dict, name: str, st, sc, sr, *, max_per_artist: int | None = None, sess_emb=None, track_pop_corr: bool = False):
        res, _ = _full_evaluate_model_p6f(
            pack, neutral_emb, cluster_ids, user_cluster_dists, users,
            temporal_scores=st, cold_scores=sc, r6_scores=sr,
            max_per_artist=max_per_artist, n_boot=500, seed=seed,
        )
        bucket[name] = res
        if sess_emb is not None:
            session_out[name] = _evaluate_session_regime4(sess_cases, arts, st, sess_emb, n_boot=500, seed=seed)
        if track_pop_corr:
            aes_score_pop_corr[name] = round(_mean_score_pop_corr(sc, log_pop_corpus), 5)
        log.info(
            "  %-44s | ov=%.4f new=%.4f lt=%.4f | cold=%.4f/%.4f | stk=%.4f/%.4f | ips=%.4f | r6=%.4f/%.4f | ua=%.2f ild=%.4f",
            name,
            res["overall_chrono"]["ndcg@20"]["mean"],
            res["chrono_new"]["ndcg@20"]["mean"],
            res["long_tail_and_diversity"]["long_tail_ndcg@20"]["mean"],
            res["cold_unseen_artist"]["ndcg@20"]["mean"],
            res["cold_unseen_artist"]["roc_auc"]["mean"],
            res["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
            res["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
            res["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
            res["zero_play_cold_start"]["ndcg@20"]["mean"],
            res["zero_play_cold_start"]["roc_auc"]["mean"],
            res["long_tail_and_diversity"]["unique_artists@20"]["mean"],
            res["long_tail_and_diversity"]["ild@20"]["mean"],
        )

    # Fit EB-Ridge precision matrices for base views + CLAP2-L
    log.info("=== STAGE 2: Standalone Audio Teacher Comparison (`CLAP2-L` vs `MuQ-MuLan` vs `MERT-v1-330M`) ===")
    precs_main = {
        "cf_s": fit_external_taste_precision(p6f_cf_main_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(p6f_cf_main_m, ext_npz, max_users=25000, seed=seed),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, max_users=25000, seed=seed),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, max_users=25000, seed=seed),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, max_users=25000, seed=seed),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, max_users=25000, seed=seed),
        "clap2_m": fit_external_taste_precision(views["clap2_m"], ext_npz, max_users=25000, seed=seed),
    }
    precs_r6 = {
        "cf_s": fit_external_taste_precision(p6f_cf_r6_s, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(p6f_cf_r6_m, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "clap2_m": fit_external_taste_precision(views["clap2_m"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
    }

    # 2a. Identical single-view UnifiedV3 comparison (zero CF): CLAP2-L vs MuQ-MuLan vs MERT-v1-330M
    for tag, vk, rk in (
        ("standalone_mulan", "mu_s", "r_mu_s"),
        ("standalone_mert330m", "mert_s", "r_mert_s"),
        ("standalone_clap2_l", "clap2_s", "r_clap2_s"),
    ):
        u_t = EigenRhythmUnifiedV3(
            [UnifiedViewSpec(vk, views[vk], views[rk], w_ridge=0.50, w_local=0.25, w_csls=0.25, eb_prec=precs_main[vk])],
            UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX),
        )
        u_r = EigenRhythmUnifiedV3(
            [UnifiedViewSpec(vk, views[vk], views[rk], w_ridge=0.50, w_local=0.25, w_csls=0.25, eb_prec=precs_r6[vk])],
            UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX),
        )
        st = u_t.score(pack.t_train_items, arts, user_recs=pack.t_train_rec)
        sc = u_t.score(pack.c_train_items, arts, user_recs=pack.c_train_rec)
        sr = u_r.score(pack.r6_train_items, arts)
        _eval_and_log(standalone_out, tag, st, sc, sr, sess_emb=u_t.build_session_embedding())

    # 2b. Pure-audio multi-teacher fusion: MuLan+MERT+OMAR+stems vs +CLAP2-L (zero CF)
    def _pure_audio_specs(pm, include_clap2: bool):
        if not include_clap2:
            return [
                UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.35, w_local=0.18, w_csls=0.14, eb_prec=pm["mu_s"]),
                UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.08, eb_prec=pm["mu_m"]),
                UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.12, w_local=0.07, eb_prec=pm["mert_s"]),
                UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.03),
                UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.03),
            ]
        return [
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.30, w_local=0.15, w_csls=0.12, eb_prec=pm["mu_s"]),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.07, eb_prec=pm["mu_m"]),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.11, w_local=0.06, eb_prec=pm["mert_s"]),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.09, w_local=0.05, eb_prec=pm["clap2_s"]),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.025),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.025),
        ]

    for tag, inc_c2 in (("pure_audio_p6f_base", False), ("pure_audio_p6f_+clap2_l", True)):
        u_t = EigenRhythmUnifiedV3(_pure_audio_specs(precs_main, inc_c2), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
        u_r = EigenRhythmUnifiedV3(_pure_audio_specs(precs_r6, inc_c2), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
        st = u_t.score(pack.t_train_items, arts, user_recs=pack.t_train_rec)
        sc = u_t.score(pack.c_train_items, arts, user_recs=pack.c_train_rec)
        sr = u_r.score(pack.r6_train_items, arts)
        _eval_and_log(standalone_out, tag, st, sc, sr, sess_emb=u_t.build_session_embedding())

    # -----------------------------------------------------------------------
    # 3. PROBE 1: `CLAP2-L` integrated into Projector + UnifiedV3 + Reranker
    # -----------------------------------------------------------------------
    log.info("=== STAGE 3: Probe 1 — `CLAP2-L` in AttentiveStatsCFProjector + UnifiedV3 + ListNetRerankerMLP ===")
    cf_inputs_c2 = [
        views["mu_s"], views["mu_m"], views["mu_st"],
        views["mert_s"], views["mert_m"], views["mert_std"],
        views["clap2_s"], views["clap2_m"], views["clap2_st"],
        views["omar_w"], views["stems_w"], pack.dynamics_w,
    ]
    anchor_c2 = (0, 1, 3, 6)

    ext_main = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=384, seed=seed
    )
    _, cf_c2_main_raw = train_attentive_stats_cf_projector(
        cf_inputs_c2, ext_main["pairs"], ext_main["weights"], arts,
        anchor_indices=anchor_c2, svd_target=ext_main["svd_target"], svd_mask=ext_main["svd_mask"],
        proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed,
    )
    cf_c2_main_s = pca_whiten_embeddings(cf_c2_main_raw, eps_ratio=0.005, power=0.5)
    cf_c2_main_m = pca_whiten_embeddings(cf_c2_main_raw, eps_ratio=0.04, power=0.5)
    r_cf_c2_main_s = compute_csls_hubness(cf_c2_main_s, 20)
    r_cf_c2_main_m = compute_csls_hubness(cf_c2_main_m, 20)
    rep_c2_cf = check_embedding_health(cf_c2_main_s, raw_loudness=mix_db, seed=seed)
    assert rep_c2_cf["ok"], f"cf_c2_main_s failed health gate: {rep_c2_cf['failures']}"
    clap2_health["cf_p6f_+clap2_main_s"] = {
        "ok": rep_c2_cf["ok"],
        "dim": rep_c2_cf["dim"],
        "pc1_var_ratio": round(rep_c2_cf["pc1_var_ratio"], 5),
        "max_loudness_pc_corr": round(rep_c2_cf["max_loudness_pc_corr"], 5),
        "mean_pair_cosine": round(rep_c2_cf["mean_pair_cosine"], 5),
    }

    ext_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
        top_k_per_track=35, svd_dim=384, seed=seed + 10,
    )
    _, cf_c2_r6_raw = train_attentive_stats_cf_projector(
        cf_inputs_c2, ext_r6["pairs"], ext_r6["weights"], arts,
        anchor_indices=anchor_c2, svd_target=ext_r6["svd_target"], svd_mask=ext_r6["svd_mask"],
        proj_dim=512, steps=1400, batch_size=384, lr=1.5e-3, geo_weight=0.25, svd_weight=0.40, noise_std=0.12, seed=seed + 10,
    )
    cf_c2_r6_s = pca_whiten_embeddings(cf_c2_r6_raw, eps_ratio=0.005, power=0.5)
    cf_c2_r6_m = pca_whiten_embeddings(cf_c2_r6_raw, eps_ratio=0.04, power=0.5)
    r_cf_c2_r6_s = compute_csls_hubness(cf_c2_r6_s, 20)
    r_cf_c2_r6_m = compute_csls_hubness(cf_c2_r6_m, 20)
    rep_c2_r6 = check_embedding_health(cf_c2_r6_s, raw_loudness=mix_db, seed=seed + 10)
    assert rep_c2_r6["ok"], f"cf_c2_r6_s failed health gate: {rep_c2_r6['failures']}"
    clap2_health["cf_p6f_+clap2_r6_s"] = {
        "ok": rep_c2_r6["ok"],
        "dim": rep_c2_r6["dim"],
        "pc1_var_ratio": round(rep_c2_r6["pc1_var_ratio"], 5),
        "max_loudness_pc_corr": round(rep_c2_r6["max_loudness_pc_corr"], 5),
        "mean_pair_cosine": round(rep_c2_r6["mean_pair_cosine"], 5),
    }

    precs_c2_main = {
        **precs_main,
        "cf_s": fit_external_taste_precision(cf_c2_main_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(cf_c2_main_m, ext_npz, max_users=25000, seed=seed),
    }
    precs_c2_r6 = {
        **precs_r6,
        "cf_s": fit_external_taste_precision(cf_c2_r6_s, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(cf_c2_r6_m, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
    }

    def _make_c2_specs(cfs, rcfs, cfm, rcfm, pm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.16, w_csls=0.16, eb_prec=pm.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.08, w_local=0.04, w_csls=0.04, eb_prec=pm.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.08, w_local=0.04, w_csls=0.03, eb_prec=pm.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=pm.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.04, w_local=0.02, eb_prec=pm.get("mert_s")),
            UnifiedViewSpec("clap2_s", views["clap2_s"], views["r_clap2_s"], w_ridge=0.03, w_local=0.02, eb_prec=pm.get("clap2_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.005),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.005),
        ]

    u_c2_t = EigenRhythmUnifiedV3(_make_c2_specs(cf_c2_main_s, r_cf_c2_main_s, cf_c2_main_m, r_cf_c2_main_m, precs_c2_main), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    u_c2_r = EigenRhythmUnifiedV3(_make_c2_specs(cf_c2_r6_s, r_cf_c2_r6_s, cf_c2_r6_m, r_cf_c2_r6_m, precs_c2_r6), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    c2_eb_t, c2_art_t = u_c2_t.score_components(pack.t_train_items, arts, user_recs=pack.t_train_rec, compute_artist_coherence=True)
    c2_eb_c, c2_art_c = u_c2_t.score_components(pack.c_train_items, arts, user_recs=pack.c_train_rec, compute_artist_coherence=True)
    c2_eb_r, c2_art_r = u_c2_r.score_components(pack.r6_train_items, arts, compute_artist_coherence=True)
    sess_c2 = u_c2_t.build_session_embedding()
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_1track", c2_eb_t, c2_eb_c, c2_eb_r, sess_emb=sess_c2)
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_1track_cap2", c2_eb_t, c2_eb_c, c2_eb_r, max_per_artist=2)

    vt_c2, va_c2 = u_c2_t.score_components(val_items, arts, user_recs=val_recs, compute_artist_coherence=True)
    best_b_c2, _ = tune_artist_coherence_beta_internal(vt_c2, va_c2, val_tgts, val_seen, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55))
    c2_coh_t = zscore_rows(c2_eb_t) + best_b_c2 * zscore_rows(c2_art_t)
    c2_coh_c = zscore_rows(c2_eb_c) + best_b_c2 * zscore_rows(c2_art_c)
    c2_coh_r = zscore_rows(c2_eb_r) + best_b_c2 * zscore_rows(c2_art_r)
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_+art_coh", c2_coh_t, c2_coh_c, c2_coh_r, sess_emb=sess_c2)
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_+art_coh_cap2", c2_coh_t, c2_coh_c, c2_coh_r, max_per_artist=2)

    # Reranker with CLAP2-L
    v_dict_c2_m = {
        "cf_s": cf_c2_main_s, "r_cf_s": r_cf_c2_main_s,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    v_dict_c2_r = {**v_dict_c2_m, "cf_s": cf_c2_r6_s, "r_cf_s": r_cf_c2_r6_s}
    mlp_c2_1m, mlp_c2_am, _ = _train_reranker_pair_ext(
        ext_npz, v_dict_c2_m, arts, precs=precs_c2_main, eb_mix=EB_MIX,
        clap2_views=(views["clap2_s"], views["r_clap2_s"], precs_c2_main["clap2_s"]),
        n_users=3500, top_k=K_TOP, seed=seed,
    )
    mlp_c2_1r, mlp_c2_ar, _ = _train_reranker_pair_ext(
        ext_npz, v_dict_c2_r, arts, precs=precs_c2_r6, eb_mix=EB_MIX,
        clap2_views=(views["clap2_s"], views["r_clap2_s"], precs_c2_r6["clap2_s"]),
        exclude_track_ids=held_r6_set, n_users=3000, top_k=K_TOP, seed=seed + 10,
    )

    def _build_bm_cands(bt, bc, br):
        tc, cc, rc = [], [], []
        for ui in range(U):
            uh = np.ones(N, dtype=bool)
            if pack.t_train_set[ui]:
                uh[list(pack.t_train_set[ui])] = False
            tc.append(fast_rank_subset(bt[ui], np.where(uh)[0], top_k=K_TOP))
            seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
            cc.append(fast_rank_subset(bc[ui], np.where(~np.isin(arts, seen_arr))[0], top_k=K_TOP))
            rc.append(fast_rank_subset(br[ui], pack.held_r6_indices, top_k=K_TOP))
        return tc, cc, rc

    def _cat_rr_feats(u_items, cands, base_sc, vd, pm, *, u_recs=None, rec_boost=0.0, include_art=False, inc_clap2=False, inc_aes=False):
        Xb, _ = build_top_k_rerank_features(
            u_items, cands, base_sc, vd, arts, user_recs=u_recs, rec_boost=rec_boost,
            precs=pm, eb_mix=EB_MIX, include_artist_features=include_art,
        )
        parts = [Xb]
        if inc_clap2:
            Xc, _ = build_clap2_extra_rerank_features(
                u_items, cands, views["clap2_s"], views["r_clap2_s"], vd["mu_s"], arts,
                user_recs=u_recs, rec_boost=rec_boost, clap2_prec=pm.get("clap2_s"), eb_mix=EB_MIX,
                include_artist_features=include_art,
            )
            parts.append(Xc)
        if inc_aes:
            Xa, _ = build_audiobox_rerank_features(u_items, cands, aes_z, user_recs=u_recs, rec_boost=rec_boost)
            parts.append(Xa)
        return np.concatenate(parts, axis=2)

    tc_c1, cc_c1, rc_c1 = _build_bm_cands(c2_eb_t, c2_eb_c, c2_eb_r)
    Xt_c1 = _cat_rr_feats(pack.t_train_items, tc_c1, c2_eb_t, v_dict_c2_m, precs_c2_main, u_recs=pack.t_train_rec, rec_boost=0.45, include_art=False, inc_clap2=True)
    Xc_c1 = _cat_rr_feats(pack.c_train_items, cc_c1, c2_eb_c, v_dict_c2_m, precs_c2_main, u_recs=pack.c_train_rec, rec_boost=0.45, include_art=False, inc_clap2=True)
    Xr_c1 = _cat_rr_feats(pack.r6_train_items, rc_c1, c2_eb_r, v_dict_c2_r, precs_c2_r6, rec_boost=0.0, include_art=False, inc_clap2=True)
    c2_rr1_t = splice_top_k_scores(c2_eb_t, tc_c1, predict_listnet_reranker(mlp_c2_1m, Xt_c1), alpha=0.55)
    c2_rr1_c = splice_top_k_scores(c2_eb_c, cc_c1, predict_listnet_reranker(mlp_c2_1m, Xc_c1), alpha=0.55)
    c2_rr1_r = splice_top_k_scores(c2_eb_r, rc_c1, predict_listnet_reranker(mlp_c2_1r, Xr_c1), alpha=0.25)
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_+rerank_1track", c2_rr1_t, c2_rr1_c, c2_rr1_r, sess_emb=sess_c2)
    _eval_and_log(clap2_models_out, "p6f_+clap2_v3_eb_+rerank_1track_cap2", c2_rr1_t, c2_rr1_c, c2_rr1_r, max_per_artist=2)

    tc_ca, cc_ca, rc_ca = _build_bm_cands(c2_coh_t, c2_coh_c, c2_coh_r)
    Xt_ca = _cat_rr_feats(pack.t_train_items, tc_ca, c2_coh_t, v_dict_c2_m, precs_c2_main, u_recs=pack.t_train_rec, rec_boost=0.45, include_art=True, inc_clap2=True)
    Xc_ca = _cat_rr_feats(pack.c_train_items, cc_ca, c2_coh_c, v_dict_c2_m, precs_c2_main, u_recs=pack.c_train_rec, rec_boost=0.45, include_art=True, inc_clap2=True)
    Xr_ca = _cat_rr_feats(pack.r6_train_items, rc_ca, c2_coh_r, v_dict_c2_r, precs_c2_r6, rec_boost=0.0, include_art=True, inc_clap2=True)
    c2_rra_t = splice_top_k_scores(c2_coh_t, tc_ca, predict_listnet_reranker(mlp_c2_am, Xt_ca), alpha=0.75)
    c2_rra_c = splice_top_k_scores(c2_coh_c, cc_ca, predict_listnet_reranker(mlp_c2_am, Xc_ca), alpha=0.75)
    c2_rra_r = splice_top_k_scores(c2_coh_r, rc_ca, predict_listnet_reranker(mlp_c2_ar, Xr_ca), alpha=0.45)
    _eval_and_log(clap2_models_out, "p6f_+clap2_flagship_+art_coh_+rerank", c2_rra_t, c2_rra_c, c2_rra_r, sess_emb=sess_c2)
    _eval_and_log(clap2_models_out, "p6f_+clap2_flagship_+art_coh_+rerank_cap2", c2_rra_t, c2_rra_c, c2_rra_r, max_per_artist=2)
    _eval_and_log(clap2_models_out, "p6f_+clap2_flagship_+art_coh_+rerank_cap1", c2_rra_t, c2_rra_c, c2_rra_r, max_per_artist=1)

    # -----------------------------------------------------------------------
    # 4. PROBE 2: `Meta Audiobox Aesthetics` on top of exact Phase 6f stack
    # -----------------------------------------------------------------------
    log.info("=== STAGE 4: Probe 2 — `Meta Audiobox Aesthetics` on Phase 6f Base (`UnifiedV3` + `ListNetRerankerMLP`) ===")
    def _make_p6f_specs(cfs, rcfs, cfm, rcfm, pm):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.17, w_csls=0.17, eb_prec=pm.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=pm.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=pm.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=pm.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.05, w_local=0.03, eb_prec=pm.get("mert_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.01),
        ]

    u_p6f_t = EigenRhythmUnifiedV3(_make_p6f_specs(p6f_cf_main_s, r_p6f_cf_main_s, p6f_cf_main_m, r_p6f_cf_main_m, precs_main), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    u_p6f_r = EigenRhythmUnifiedV3(_make_p6f_specs(p6f_cf_r6_s, r_p6f_cf_r6_s, p6f_cf_r6_m, r_p6f_cf_r6_m, precs_r6), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    p6f_eb_t, p6f_art_t = u_p6f_t.score_components(pack.t_train_items, arts, user_recs=pack.t_train_rec, compute_artist_coherence=True)
    p6f_eb_c, p6f_art_c = u_p6f_t.score_components(pack.c_train_items, arts, user_recs=pack.c_train_rec, compute_artist_coherence=True)
    p6f_eb_r, p6f_art_r = u_p6f_r.score_components(pack.r6_train_items, arts, compute_artist_coherence=True)
    sess_p6f = u_p6f_t.build_session_embedding()
    best_b_p6f = float(p6f_results_ref["internal_val_tuning"]["p6f_v3_rdlae_eb_+art_coh"]["tuned_beta"])
    p6f_coh_t = zscore_rows(p6f_eb_t) + best_b_p6f * zscore_rows(p6f_art_t)
    p6f_coh_c = zscore_rows(p6f_eb_c) + best_b_p6f * zscore_rows(p6f_art_c)
    p6f_coh_r = zscore_rows(p6f_eb_r) + best_b_p6f * zscore_rows(p6f_art_r)

    # 4a. Mild UnifiedV3 user-matched aesthetic similarity signal (w_aes = 0.04)
    aes_m_t = compute_audiobox_v3_match_scores(pack.t_train_items, aes_z, user_recs=pack.t_train_rec, rec_boost=0.45)
    aes_m_c = compute_audiobox_v3_match_scores(pack.c_train_items, aes_z, user_recs=pack.c_train_rec, rec_boost=0.45)
    aes_m_r = compute_audiobox_v3_match_scores(pack.r6_train_items, aes_z, rec_boost=0.0)
    aes_mild_t = zscore_rows(p6f_eb_t) + 0.04 * aes_m_t
    aes_mild_c = zscore_rows(p6f_eb_c) + 0.04 * aes_m_c
    aes_mild_r = zscore_rows(p6f_eb_r) + 0.04 * aes_m_r
    _eval_and_log(aes_models_out, "p6f_+aes_v3_eb_1track_mild", aes_mild_t, aes_mild_c, aes_mild_r, track_pop_corr=True)

    # 4b. Audiobox Aesthetics inside Top-200 ListNetRerankerMLP (strictly trained on 3,500 ext LB users)
    v_dict_p6f_m = {
        "cf_s": p6f_cf_main_s, "r_cf_s": r_p6f_cf_main_s,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    v_dict_p6f_r = {**v_dict_p6f_m, "cf_s": p6f_cf_r6_s, "r_cf_s": r_p6f_cf_r6_s}
    mlp_a_1m, mlp_a_am, _ = _train_reranker_pair_ext(
        ext_npz, v_dict_p6f_m, arts, precs=precs_main, eb_mix=EB_MIX, aes_z=aes_z,
        n_users=3500, top_k=K_TOP, seed=seed,
    )
    mlp_a_1r, mlp_a_ar, _ = _train_reranker_pair_ext(
        ext_npz, v_dict_p6f_r, arts, precs=precs_r6, eb_mix=EB_MIX, aes_z=aes_z,
        exclude_track_ids=held_r6_set, n_users=3000, top_k=K_TOP, seed=seed + 10,
    )

    tc_b1, cc_b1, rc_b1 = _build_bm_cands(p6f_eb_t, p6f_eb_c, p6f_eb_r)
    Xt_a1 = _cat_rr_feats(pack.t_train_items, tc_b1, p6f_eb_t, v_dict_p6f_m, precs_main, u_recs=pack.t_train_rec, rec_boost=0.45, include_art=False, inc_aes=True)
    Xc_a1 = _cat_rr_feats(pack.c_train_items, cc_b1, p6f_eb_c, v_dict_p6f_m, precs_main, u_recs=pack.c_train_rec, rec_boost=0.45, include_art=False, inc_aes=True)
    Xr_a1 = _cat_rr_feats(pack.r6_train_items, rc_b1, p6f_eb_r, v_dict_p6f_r, precs_r6, rec_boost=0.0, include_art=False, inc_aes=True)
    a_rr1_t = splice_top_k_scores(p6f_eb_t, tc_b1, predict_listnet_reranker(mlp_a_1m, Xt_a1), alpha=0.55)
    a_rr1_c = splice_top_k_scores(p6f_eb_c, cc_b1, predict_listnet_reranker(mlp_a_1m, Xc_a1), alpha=0.55)
    a_rr1_r = splice_top_k_scores(p6f_eb_r, rc_b1, predict_listnet_reranker(mlp_a_1r, Xr_a1), alpha=0.25)
    _eval_and_log(aes_models_out, "p6f_+aes_v3_eb_+rerank_1track", a_rr1_t, a_rr1_c, a_rr1_r, sess_emb=sess_p6f, track_pop_corr=True)
    _eval_and_log(aes_models_out, "p6f_+aes_v3_eb_+rerank_1track_cap2", a_rr1_t, a_rr1_c, a_rr1_r, max_per_artist=2, track_pop_corr=True)

    tc_ba, cc_ba, rc_ba = _build_bm_cands(p6f_coh_t, p6f_coh_c, p6f_coh_r)
    Xt_aa = _cat_rr_feats(pack.t_train_items, tc_ba, p6f_coh_t, v_dict_p6f_m, precs_main, u_recs=pack.t_train_rec, rec_boost=0.45, include_art=True, inc_aes=True)
    Xc_aa = _cat_rr_feats(pack.c_train_items, cc_ba, p6f_coh_c, v_dict_p6f_m, precs_main, u_recs=pack.c_train_rec, rec_boost=0.45, include_art=True, inc_aes=True)
    Xr_aa = _cat_rr_feats(pack.r6_train_items, rc_ba, p6f_coh_r, v_dict_p6f_r, precs_r6, rec_boost=0.0, include_art=True, inc_aes=True)
    a_rra_t = splice_top_k_scores(p6f_coh_t, tc_ba, predict_listnet_reranker(mlp_a_am, Xt_aa), alpha=0.75)
    a_rra_c = splice_top_k_scores(p6f_coh_c, cc_ba, predict_listnet_reranker(mlp_a_am, Xc_aa), alpha=0.75)
    a_rra_r = splice_top_k_scores(p6f_coh_r, rc_ba, predict_listnet_reranker(mlp_a_ar, Xr_aa), alpha=0.45)
    _eval_and_log(aes_models_out, "p6f_+aes_flagship_+art_coh_+rerank", a_rra_t, a_rra_c, a_rra_r, sess_emb=sess_p6f, track_pop_corr=True)
    _eval_and_log(aes_models_out, "p6f_+aes_flagship_+art_coh_+rerank_cap2", a_rra_t, a_rra_c, a_rra_r, max_per_artist=2, track_pop_corr=True)
    _eval_and_log(aes_models_out, "p6f_+aes_flagship_+art_coh_+rerank_cap1", a_rra_t, a_rra_c, a_rra_r, max_per_artist=1, track_pop_corr=True)

    # -----------------------------------------------------------------------
    # 5. Strict 5-Fold 0-Play-Artist Audit for BOTH probes
    # -----------------------------------------------------------------------
    strict_audit: dict = {}
    if run_strict_5fold_audit:
        log.info("=== STAGE 5: Strict 5-Fold Brand-New 0-Play-Artist Audit (`+CLAP2-L` and `+Audiobox Aesthetics`) ===")
        t_aud = time.time()
        u2f = [int(x) for x in pack.user_folds]
        folds: list[list[int]] = [[] for _ in range(5)]
        for ui, fi in enumerate(u2f):
            folds[fi].append(ui)

        c2_eb_1t = np.zeros((U, N), dtype=np.float32)
        c2_rr_1t = np.zeros((U, N), dtype=np.float32)
        c2_rr_ar = np.zeros((U, N), dtype=np.float32)
        aes_rr_1t = np.zeros((U, N), dtype=np.float32)
        aes_rr_ar = np.zeros((U, N), dtype=np.float32)

        cf_inputs_base = [
            views["mu_s"], views["mu_m"], views["mu_st"],
            views["mert_s"], views["mert_m"], views["mert_std"],
            views["omar_w"], views["stems_w"], pack.dynamics_w,
        ]
        for fi, f_users in enumerate(folds):
            held_a = set()
            for ui in f_users:
                for tid in pack.c_test_tracks[ui]:
                    held_a.add(int(arts[tid]))
            ext_f = build_external_rdlae_fease_cf_pairs_and_svd(
                ext_npz, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                top_k_per_track=35, svd_dim=384, seed=seed + 100 + fi,
            )
            sub_items = [pack.c_train_items[ui] for ui in f_users]
            sub_recs = [pack.c_train_rec[ui] for ui in f_users]

            # (A) +CLAP2-L fold projector & reranker
            _, cf_c2f_raw = train_attentive_stats_cf_projector(
                cf_inputs_c2, ext_f["pairs"], ext_f["weights"], arts,
                anchor_indices=anchor_c2, svd_target=ext_f["svd_target"], svd_mask=ext_f["svd_mask"],
                proj_dim=512, steps=900, batch_size=384, lr=1.5e-3, geo_weight=0.30, svd_weight=0.35, noise_std=0.12, seed=seed + 100 + fi,
            )
            cf_c2fs = pca_whiten_embeddings(cf_c2f_raw, eps_ratio=0.005, power=0.5)
            cf_c2fm = pca_whiten_embeddings(cf_c2f_raw, eps_ratio=0.04, power=0.5)
            r_c2fs, r_c2fm = compute_csls_hubness(cf_c2fs, 20), compute_csls_hubness(cf_c2fm, 20)
            precs_c2f = {
                "cf_s": fit_external_taste_precision(cf_c2fs, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "cf_m": fit_external_taste_precision(cf_c2fm, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "clap2_s": fit_external_taste_precision(views["clap2_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
            }
            u_c2f = EigenRhythmUnifiedV3(_make_c2_specs(cf_c2fs, r_c2fs, cf_c2fm, r_c2fm, precs_c2f), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
            sub_tr_c2, sub_ar_c2 = u_c2f.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
            sub_coh_c2 = zscore_rows(sub_tr_c2) + best_b_c2 * zscore_rows(sub_ar_c2)

            vd_c2f = {**v_dict_c2_m, "cf_s": cf_c2fs, "r_cf_s": r_c2fs}
            m_c2_1f, m_c2_af, _ = _train_reranker_pair_ext(
                ext_npz, vd_c2f, arts, precs=precs_c2f, eb_mix=EB_MIX,
                clap2_views=(views["clap2_s"], views["r_clap2_s"], precs_c2f["clap2_s"]),
                exclude_artist_ids=held_a, n_users=2000, top_k=K_TOP, seed=seed + 100 + fi,
            )
            sc1_c2, sca_c2 = [], []
            for k_i, ui in enumerate(f_users):
                seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
                pool = np.where(~np.isin(arts, seen_arr))[0]
                sc1_c2.append(fast_rank_subset(sub_tr_c2[k_i], pool, top_k=K_TOP))
                sca_c2.append(fast_rank_subset(sub_coh_c2[k_i], pool, top_k=K_TOP))
            Xf_c2_1 = _cat_rr_feats(sub_items, sc1_c2, sub_tr_c2, vd_c2f, precs_c2f, u_recs=sub_recs, rec_boost=0.45, include_art=False, inc_clap2=True)
            Xf_c2_a = _cat_rr_feats(sub_items, sca_c2, sub_coh_c2, vd_c2f, precs_c2f, u_recs=sub_recs, rec_boost=0.45, include_art=True, inc_clap2=True)
            s_c2_rr1 = splice_top_k_scores(sub_tr_c2, sc1_c2, predict_listnet_reranker(m_c2_1f, Xf_c2_1), alpha=0.55)
            s_c2_rra = splice_top_k_scores(sub_coh_c2, sca_c2, predict_listnet_reranker(m_c2_af, Xf_c2_a), alpha=0.75)

            # (B) +Audiobox fold reranker on base Phase 6f fold projector
            _, cf_bf_raw = train_attentive_stats_cf_projector(
                cf_inputs_base, ext_f["pairs"], ext_f["weights"], arts,
                anchor_indices=(0, 1, 3), svd_target=ext_f["svd_target"], svd_mask=ext_f["svd_mask"],
                proj_dim=512, steps=900, batch_size=384, lr=1.5e-3, geo_weight=0.30, svd_weight=0.35, noise_std=0.12, seed=seed + 100 + fi,
            )
            cf_bfs = pca_whiten_embeddings(cf_bf_raw, eps_ratio=0.005, power=0.5)
            cf_bfm = pca_whiten_embeddings(cf_bf_raw, eps_ratio=0.04, power=0.5)
            r_bfs, r_bfm = compute_csls_hubness(cf_bfs, 20), compute_csls_hubness(cf_bfm, 20)
            precs_bf = {
                "cf_s": fit_external_taste_precision(cf_bfs, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "cf_m": fit_external_taste_precision(cf_bfm, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_s": precs_c2f["mu_s"], "mu_m": precs_c2f["mu_m"], "mert_s": precs_c2f["mert_s"],
            }
            u_bf = EigenRhythmUnifiedV3(_make_p6f_specs(cf_bfs, r_bfs, cf_bfm, r_bfm, precs_bf), UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
            sub_tr_b, sub_ar_b = u_bf.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
            sub_coh_b = zscore_rows(sub_tr_b) + best_b_p6f * zscore_rows(sub_ar_b)
            vd_bf = {**v_dict_p6f_m, "cf_s": cf_bfs, "r_cf_s": r_bfs}
            m_a_1f, m_a_af, _ = _train_reranker_pair_ext(
                ext_npz, vd_bf, arts, precs=precs_bf, eb_mix=EB_MIX, aes_z=aes_z,
                exclude_artist_ids=held_a, n_users=2000, top_k=K_TOP, seed=seed + 100 + fi,
            )
            sc1_a, sca_a = [], []
            for k_i, ui in enumerate(f_users):
                seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
                pool = np.where(~np.isin(arts, seen_arr))[0]
                sc1_a.append(fast_rank_subset(sub_tr_b[k_i], pool, top_k=K_TOP))
                sca_a.append(fast_rank_subset(sub_coh_b[k_i], pool, top_k=K_TOP))
            Xf_a_1 = _cat_rr_feats(sub_items, sc1_a, sub_tr_b, vd_bf, precs_bf, u_recs=sub_recs, rec_boost=0.45, include_art=False, inc_aes=True)
            Xf_a_a = _cat_rr_feats(sub_items, sca_a, sub_coh_b, vd_bf, precs_bf, u_recs=sub_recs, rec_boost=0.45, include_art=True, inc_aes=True)
            s_a_rr1 = splice_top_k_scores(sub_tr_b, sc1_a, predict_listnet_reranker(m_a_1f, Xf_a_1), alpha=0.55)
            s_a_rra = splice_top_k_scores(sub_coh_b, sca_a, predict_listnet_reranker(m_a_af, Xf_a_a), alpha=0.75)

            for k_i, ui in enumerate(f_users):
                c2_eb_1t[ui] = sub_tr_c2[k_i]
                c2_rr_1t[ui] = s_c2_rr1[k_i]
                c2_rr_ar[ui] = s_c2_rra[k_i]
                aes_rr_1t[ui] = s_a_rr1[k_i]
                aes_rr_ar[ui] = s_a_rra[k_i]
            log.info("  strict 0-play-artist fold %d/5 done (held_arts=%d)", fi + 1, len(held_a))

        strict_audit = {
            "wall_seconds": round(time.time() - t_aud, 1),
            "clap2_v3_eb_1track": evaluate_scores(pack, cold_scores=c2_eb_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "clap2_v3_eb_+rerank_1track": evaluate_scores(pack, cold_scores=c2_rr_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "clap2_flagship_+art_coh_+rerank": evaluate_scores(pack, cold_scores=c2_rr_ar, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "clap2_flagship_+art_coh_+rerank_cap2": evaluate_scores(pack, cold_scores=c2_rr_ar, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "aes_v3_eb_+rerank_1track": evaluate_scores(pack, cold_scores=aes_rr_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "aes_flagship_+art_coh_+rerank": evaluate_scores(pack, cold_scores=aes_rr_ar, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "aes_flagship_+art_coh_+rerank_cap2": evaluate_scores(pack, cold_scores=aes_rr_ar, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
        }

    verdicts = evaluate_promote_kill_gates(base_models_ref, clap2_models_out, aes_models_out, aes_audit, aes_score_pop_corr)
    log.info("=== VERDICTS === %s", json.dumps(verdicts, indent=2))

    # Optionally save promoted CLAP2-L CF embeddings only if promoted
    if verdicts["clap2_l"]["verdict"] == "PROMOTE":
        cf_c2_save = bench_dir / "p6f_probes_clap2_cf.npz"
        tmp_c = cf_c2_save.with_name(f".tmp_{cf_c2_save.name}")
        np.savez_compressed(
            tmp_c,
            cf_main_s=cf_c2_main_s.astype(np.float16),
            cf_main_m=cf_c2_main_m.astype(np.float16),
            cf_r6_s=cf_c2_r6_s.astype(np.float16),
            cf_r6_m=cf_c2_r6_m.astype(np.float16),
            r_cf_main_s=r_cf_c2_main_s.astype(np.float32),
            r_cf_main_m=r_cf_c2_main_m.astype(np.float32),
            r_cf_r6_s=r_cf_c2_r6_s.astype(np.float32),
            r_cf_r6_m=r_cf_c2_r6_m.astype(np.float32),
        )
        os.replace(tmp_c, cf_c2_save)

    colab_run_meta = {}
    colab_meta_p = v2_dir / "colab_p6f_probes_run.json"
    if colab_meta_p.exists():
        colab_run_meta = json.loads(colab_meta_p.read_text())

    payload = {
        "meta": {
            "phase": "6f-probes",
            "baseline_commit": "6e59f92",
            "U": U,
            "N": N,
            "external_lb_file": ext_npz.name,
            "wall_seconds": round(time.time() - t_start, 1),
            "seed": seed,
            "colab_extraction": colab_run_meta,
            "tuned_beta_clap2": best_b_c2,
            "tuned_beta_p6f": best_b_p6f,
        },
        "health_and_bias_audit": {
            "clap2_l": clap2_health,
            "audiobox_aesthetics": aes_audit,
            "audiobox_score_pop_pearson": aes_score_pop_corr,
        },
        "standalone_audio_comparison": standalone_out,
        "phase6f_baseline_reference": {
            k: base_models_ref[k]
            for k in (
                "p6f_v3_rdlae_eb_1track",
                "p6f_v3_rdlae_eb_+art_coh",
                "p6f_v3_eb_+rerank_1track",
                "p6f_v3_eb_+rerank_1track_cap2",
                "p6f_flagship_+art_coh_+rerank",
                "p6f_flagship_+art_coh_+rerank_cap2",
                "p6f_flagship_+art_coh_+rerank_cap1",
            )
            if k in base_models_ref
        },
        "clap2_probe_models": clap2_models_out,
        "audiobox_probe_models": aes_models_out,
        "session_next_cross_artist": session_out,
        "strict_5fold_zero_play_artist_audit": strict_audit,
        "verdicts": verdicts,
    }

    out_json = bench_dir / "results_p6f_probes.json"
    tmp_j = out_json.with_name(f".tmp_{out_json.name}")
    tmp_j.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_j, out_json)
    log.info("saved Phase 6f-Probes results -> %s in %.1fs", out_json, time.time() - t_start)
    return payload


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 6f-Probes local CPU promote/kill benchmark")
    ap.add_argument("--bench-dir", default="data/bench_p6")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-5fold-audit", action="store_true")
    args = ap.parse_args()
    run_phase6f_probes_benchmark(Path(args.bench_dir), seed=args.seed, run_strict_5fold_audit=not args.skip_5fold_audit)


if __name__ == "__main__":
    main()
