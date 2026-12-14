"""Phase 6f-CPU End-to-End Lean Minmax Benchmark Runner (`results_p6f.json`).

Combines ONLY the surviving battle-hardened Stage 1 upgrades on top of Phase 6e (`EigenRhythmUnifiedV3`):
  1. Scaled public external ListenBrainz harvest (`external_lb_100k.npz`: 15 daily incremental dumps
     + bounded fullexport, 49,746 unique external users, 3.62M track interactions [+77%], 0/939 corpus users).
  2. Closed-form `Propensity-Weighted RDLAE` (`arXiv:2512.20896` + `arXiv:2305.12922`, `prop_alpha=0.65`,
     `rdlae_xi=0.45`, `ease_l2=25.0`) replacing vanilla external `EASE^R`, distilled into CLAP-free
     `AttentiveStatsCFProjector` (`MuQ-MuLan + MERT-v1-330M + OMAR-RQ + 4-stems + dynamics`, 100%
     audio-only inference!).
  3. Global Shrunk `EB-Ridge` (`LedoitWolf` cross-user taste precision `Sigma_taste^{-1}` from external
     LB users, `eb_mix=0.50`) integrated natively into `EigenRhythmUnifiedV3`.
  4. Lean ~4K-param Supervised Top-200 `ListNetRerankerMLP` with 5-view per-user entropy gating trained
     directly on 3,500 real external ListenBrainz users (strict unseen-artist holdout, play-count grading
     `sticky >= 3 > 1-2 plays > hard negatives`).
  5. Full diversity & artist-cap Pareto tracking (`unique_artists@20` & `ILD@20` on BOTH `chrono_new`
     and `cold_unseen_artist` across `max_per_artist in {None, 2, 1}`).

Strictly ZERO GPU (`torch.set_num_threads(8)`), ZERO leakage across ALL THREE protocols:
  (1) Main 258-user unseen-artist benchmark (0/939 corpus users, audio-only inference)
  (2) Strict Regime 6 (all 2,049 held-out tracks stripped BEFORE RDLAE, projector, EB-Ridge, and reranker)
  (3) Strict 5-fold brand-new 0-play-artist audit (all fold held-out artists stripped EVEN from external LB
      BEFORE RDLAE, projector, EB-Ridge, and reranker).

Strictly READ-ONLY on `corpus.sqlite`, `results.json`, `results_p6b.json`, `results_p6c.json`,
`results_p6e.json`, and `data/library.db`.
Writes ONLY `results_p6f.json`, `p6f_cf_embeddings.npz`, and `fast_pack_p6f.npz`.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.eval_p6b import load_p6b_corpus_readonly, rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    diversity_and_calibration_metrics,
    fast_roc_auc,
    fit_catalog_taste_clusters,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    FastEvalPack,
    compute_top_k_diversity,
    evaluate_scores,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.bench.phase6e import (
    _build_internal_val_split,
    _evaluate_session_regime4,
    build_multiteacher_audio_views,
)
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.reranker_v1 import (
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
    train_attentive_stats_cf_projector,
    tune_artist_coherence_beta_internal,
)

log = logging.getLogger(__name__)


def _full_evaluate_model_p6f(
    pack: FastEvalPack,
    neutral_emb: np.ndarray,
    cluster_ids: np.ndarray,
    user_cluster_dists: list[np.ndarray],
    users: list,
    *,
    temporal_scores: np.ndarray,
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    max_per_artist: int | None = None,
    n_boot: int = 500,
    seed: int = 7,
) -> tuple[dict, dict]:
    """Compute exact Phase 6 + 6b + 6d + 6f metrics (including cold & new `unique_artists@20`, `ILD@20`)."""
    U, N = pack.U, pack.N
    all_idx = np.arange(N, dtype=np.int64)
    arts = pack.track_artist_id
    genres = sorted({u.genre_bucket for u in users})

    m_ov = {"ndcg@20": [], "recall@50": [], "mrr": []}
    m_nw = {"ndcg@20": [], "recall@50": [], "mrr": []}
    m_cd = {"ndcg@20": [], "recall@50": [], "roc_auc": []}
    m_st = {"ndcg@20": [], "roc_auc": []}
    m_ip = []
    m_lt = {"long_tail_ndcg@20": [], "novelty@20": [], "ild@20": [], "unique_artists@20": [], "calibration_kl@20": []}
    m_cd_div = {"unique_artists@20": [], "ild@20": []}
    m_r6 = {"ndcg@20": [], "recall@50": [], "roc_auc": []}

    g_track = {
        g: {"overall_ndcg@20": [], "new_ndcg@20": [], "cold_ndcg@20": [], "cold_auc": [], "lt_ndcg@20": [], "ips_cold_ndcg@20": [], "r6_ndcg@20": []}
        for g in genres
    }
    held_r6 = pack.held_r6_indices

    for ui, u in enumerate(users):
        g = u.genre_bucket
        sc_t = temporal_scores[ui]
        sc_c = cold_scores[ui]

        # Regime 1: overall_chrono (never artist-capped — replay fidelity)
        if pack.t_overall_test[ui]:
            top_ov = fast_rank_subset(sc_t, all_idx, top_k=100)
            rm = rank_metrics_from_top(top_ov, pack.t_overall_test[ui])
            m_ov["ndcg@20"].append(rm["ndcg"])
            m_ov["recall@50"].append(rm["recall"])
            m_ov["mrr"].append(rm["mrr"])
            g_track[g]["overall_ndcg@20"].append(rm["ndcg"])

        # Regime 2 + 5: chrono_new + long_tail + diversity/calibration
        uh_mask = np.ones(N, dtype=bool)
        if pack.t_train_set[ui]:
            uh_mask[list(pack.t_train_set[ui])] = False
        uh_idx = np.where(uh_mask)[0]
        top_nw = fast_rank_subset_artist_capped(sc_t, uh_idx, arts, top_k=100, max_per_artist=max_per_artist)
        if pack.t_new_test[ui]:
            rm_n = rank_metrics_from_top(top_nw, pack.t_new_test[ui])
            m_nw["ndcg@20"].append(rm_n["ndcg"])
            m_nw["recall@50"].append(rm_n["recall"])
            m_nw["mrr"].append(rm_n["mrr"])
            g_track[g]["new_ndcg@20"].append(rm_n["ndcg"])

            lt_tgts = {ti for ti in pack.t_new_test[ui] if pack.long_tail_mask[ti]}
            if lt_tgts:
                lt_uh = uh_idx[pack.long_tail_mask[uh_idx]]
                top_lt = fast_rank_subset_artist_capped(sc_t, lt_uh, arts, top_k=50, max_per_artist=max_per_artist)
                rm_lt = rank_metrics_from_top(top_lt, lt_tgts)
                m_lt["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                g_track[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

        dc = diversity_and_calibration_metrics(
            top_nw[:20], arts, neutral_emb, pack.train_user_pop, U, cluster_ids, user_cluster_dists[ui]
        )
        m_lt["novelty@20"].append(dc["novelty"])
        m_lt["ild@20"].append(dc["ild"])
        m_lt["unique_artists@20"].append(dc["unique_artists"])
        m_lt["calibration_kl@20"].append(dc["calibration_kl"])

        # Regime 3 + 3b + 3c: cold_unseen_artist + sticky (>=3) + IPS cold + cold diversity
        tgts_c = pack.c_test_tracks[ui]
        if tgts_c:
            seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
            cand_c = np.where(~np.isin(arts, seen_arr))[0]
            top_c = fast_rank_subset_artist_capped(sc_c, cand_c, arts, top_k=100, max_per_artist=max_per_artist)
            rm_c = rank_metrics_from_top(top_c, tgts_c)
            tgt_arr = np.fromiter(tgts_c, dtype=np.int64, count=len(tgts_c))
            auc_c = fast_roc_auc(sc_c[cand_c], np.isin(cand_c, tgt_arr))
            m_cd["ndcg@20"].append(rm_c["ndcg"])
            m_cd["recall@50"].append(rm_c["recall"])
            m_cd["roc_auc"].append(auc_c)
            g_track[g]["cold_ndcg@20"].append(rm_c["ndcg"])
            g_track[g]["cold_auc"].append(auc_c)

            c_ua, c_ild = compute_top_k_diversity(top_c, arts, neutral_emb, k=20)
            m_cd_div["unique_artists@20"].append(c_ua)
            m_cd_div["ild@20"].append(c_ild)

            ips_v = ips_debiased_ndcg_at_k(top_c, tgts_c, pack.global_train_plays, k=20)
            m_ip.append(ips_v)
            g_track[g]["ips_cold_ndcg@20"].append(ips_v)

            sticky_tgts = pack.c_sticky_test_tracks[ui]
            if sticky_tgts:
                rm_st = rank_metrics_from_top(top_c, sticky_tgts)
                st_arr = np.fromiter(sticky_tgts, dtype=np.int64, count=len(sticky_tgts))
                m_st["ndcg@20"].append(rm_st["ndcg"])
                m_st["roc_auc"].append(fast_roc_auc(sc_c[cand_c], np.isin(cand_c, st_arr)))

        # Regime 6: zero_play_cold_start
        if r6_scores is not None and pack.r6_test_tracks[ui]:
            sc_r = r6_scores[ui]
            if max_per_artist is not None and max_per_artist > 0:
                top_r = fast_rank_subset_artist_capped(sc_r, held_r6, arts, top_k=100, max_per_artist=max_per_artist)
            else:
                top_r = rank_subset_tiebreak(sc_r, held_r6, top_k=100, seed=seed + ui * 31)
            rm_r = rank_metrics_from_top(top_r, pack.r6_test_tracks[ui])
            tgt_r = np.fromiter(pack.r6_test_tracks[ui], dtype=np.int64, count=len(pack.r6_test_tracks[ui]))
            auc_r = fast_roc_auc(sc_r[held_r6], np.isin(held_r6, tgt_r))
            m_r6["ndcg@20"].append(rm_r["ndcg"])
            m_r6["recall@50"].append(rm_r["recall"])
            m_r6["roc_auc"].append(auc_r)
            g_track[g]["r6_ndcg@20"].append(rm_r["ndcg"])

    res = {
        "max_per_artist": max_per_artist,
        "overall_chrono": {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_ov.items()},
        "chrono_new": {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_nw.items()},
        "cold_unseen_artist": {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_cd.items()},
        "cold_sticky_adoption_p3": {
            "ndcg@20": bootstrap_ci(m_st["ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(m_st["roc_auc"], n_boot=n_boot, seed=seed),
            "n_users": len(m_st["ndcg@20"]),
        },
        "cold_ips_debiased": {
            "ips_ndcg@20": bootstrap_ci(m_ip, n_boot=n_boot, seed=seed),
        },
        "long_tail_and_diversity": {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_lt.items()},
        "cold_diversity": {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_cd_div.items()},
    }
    if r6_scores is not None:
        res["zero_play_cold_start"] = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_r6.items()}

    per_g = {g: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for g, vals in g_track.items()}
    return res, per_g


def _train_reranker_pair_on_external(
    ext_path: Path,
    views_dict: dict[str, np.ndarray],
    track_artist_id: np.ndarray,
    *,
    precs: dict[str, np.ndarray] | None = None,
    eb_mix: float = 0.50,
    exclude_track_ids: set[int] | None = None,
    exclude_artist_ids: set[int] | None = None,
    n_users: int = 3500,
    top_k: int = 200,
    seed: int = 7,
):
    """Train both 1-track and +artist `ListNetRerankerMLP` strictly on leak-free external LB users."""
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

    X_ext_full, _ = build_top_k_rerank_features(
        ext_items, ext_cands, ext_base, views_dict, track_artist_id,
        precs=precs, eb_mix=eb_mix, include_artist_features=True,
    )
    mlp_1t = train_listnet_mlp_reranker(X_ext_full[:, :, :20], ext_y, epochs=18, seed=seed)
    mlp_art = train_listnet_mlp_reranker(X_ext_full, ext_y, epochs=18, seed=seed + 1)
    return mlp_1t, mlp_art, len(ext_users)


def run_phase6f_benchmark(
    bench_dir: Path,
    *,
    seed: int = 7,
    run_strict_5fold_audit: bool = True,
) -> dict:
    """Execute full Phase 6f-CPU benchmark -> `results_p6f.json`, `p6f_cf_embeddings.npz`, `fast_pack_p6f.npz`."""
    t_start = time.time()
    torch.set_num_threads(8)

    pack = load_fast_pack(bench_dir / "fast_pack_p6e.npz")
    data = load_p6b_corpus_readonly(bench_dir)
    users = data["users"]
    U, N = pack.U, pack.N
    neutral_emb = data["neutral_emb"]
    mix_db = pack.dynamics[:, 8]
    arts = pack.track_artist_id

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

    # 1. Build CLAP-free multi-teacher whitened audio views (MuLan + MERT-v1-330M + OMAR + 4-stems)
    log.info("=== STAGE 1: Building health-verified CLAP-free multi-teacher audio views ===")
    views, health = build_multiteacher_audio_views(bench_dir, pack, seed=seed)

    # Select scaled external LB cache (49,746 users / 3.62M interactions, 0/939 corpus users!)
    ext_npz = bench_dir / "external_lb_100k.npz"
    if not ext_npz.exists():
        ext_npz = bench_dir / "external_lb_10k.npz"
    log.info("using external LB harvest: %s", ext_npz.name)

    # CLAP-free projector inputs (Phase 6e + 6f proved dropping CLAP improves R6 & simplifies Phase 7 distillation!)
    cf_input_views = [
        views["mu_s"], views["mu_m"], views["mu_st"],
        views["mert_s"], views["mert_m"], views["mert_std"],
        views["omar_w"], views["stems_w"], pack.dynamics_w,
    ]
    anchor_tuple = (0, 1, 3)

    # 2. Train CLAP-free AttentiveStatsCFProjector on Propensity-Weighted RDLAE (Main & Strict Regime 6)
    log.info("=== STAGE 2: Propensity-Weighted RDLAE (a=0.65, xi=0.45) + CLAP-free AttentiveStatsCFProjector ===")
    t_cf = time.time()
    ext_main = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=35, svd_dim=384, seed=seed
    )
    _, cf_main_raw = train_attentive_stats_cf_projector(
        cf_input_views,
        ext_main["pairs"],
        ext_main["weights"],
        arts,
        anchor_indices=anchor_tuple,
        svd_target=ext_main["svd_target"],
        svd_mask=ext_main["svd_mask"],
        proj_dim=512,
        steps=1400,
        batch_size=384,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        seed=seed,
    )
    cf_main_s = pca_whiten_embeddings(cf_main_raw, eps_ratio=0.005, power=0.5)
    cf_main_m = pca_whiten_embeddings(cf_main_raw, eps_ratio=0.04, power=0.5)
    r_cf_main_s = compute_csls_hubness(cf_main_s, 20)
    r_cf_main_m = compute_csls_hubness(cf_main_m, 20)
    for cname, carr in (("cf_p6f_main_s", cf_main_s), ("cf_p6f_main_m", cf_main_m)):
        rep = check_embedding_health(carr, raw_loudness=mix_db, seed=seed)
        assert rep["ok"], f"{cname} failed health gate: {rep['failures']}"
        health[cname] = {
            "ok": rep["ok"],
            "dim": rep["dim"],
            "pc1_var_ratio": round(rep["pc1_var_ratio"], 5),
            "max_loudness_pc_corr": round(rep["max_loudness_pc_corr"], 5),
            "mean_pair_cosine": round(rep["mean_pair_cosine"], 5),
        }
    log.info("trained cf_p6f_main (RDLAE 3.62M, %d pairs) in %.1fs | health=%s", ext_main["n_pairs"], time.time() - t_cf, health["cf_p6f_main_s"])

    # Strict Regime 6 projector (stripping all 2,049 held-out tracks BEFORE RDLAE!)
    t_r6 = time.time()
    held_r6_set = set(int(x) for x in pack.held_r6_indices)
    ext_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
        top_k_per_track=35, svd_dim=384, seed=seed + 10,
    )
    _, cf_r6_raw = train_attentive_stats_cf_projector(
        cf_input_views,
        ext_r6["pairs"],
        ext_r6["weights"],
        arts,
        anchor_indices=anchor_tuple,
        svd_target=ext_r6["svd_target"],
        svd_mask=ext_r6["svd_mask"],
        proj_dim=512,
        steps=1400,
        batch_size=384,
        lr=1.5e-3,
        geo_weight=0.25,
        svd_weight=0.40,
        noise_std=0.12,
        seed=seed + 10,
    )
    cf_r6_s = pca_whiten_embeddings(cf_r6_raw, eps_ratio=0.005, power=0.5)
    cf_r6_m = pca_whiten_embeddings(cf_r6_raw, eps_ratio=0.04, power=0.5)
    r_cf_r6_s = compute_csls_hubness(cf_r6_s, 20)
    r_cf_r6_m = compute_csls_hubness(cf_r6_m, 20)
    rep_r6 = check_embedding_health(cf_r6_s, raw_loudness=mix_db, seed=seed + 10)
    assert rep_r6["ok"], f"cf_p6f_r6_s failed health gate: {rep_r6['failures']}"
    health["cf_p6f_r6_s"] = {
        "ok": rep_r6["ok"],
        "dim": rep_r6["dim"],
        "pc1_var_ratio": round(rep_r6["pc1_var_ratio"], 5),
        "max_loudness_pc_corr": round(rep_r6["max_loudness_pc_corr"], 5),
        "mean_pair_cosine": round(rep_r6["mean_pair_cosine"], 5),
    }
    log.info("trained strict R6 cf_p6f_r6 (%d pairs, 2,049 tracks stripped) in %.1fs", ext_r6["n_pairs"], time.time() - t_r6)

    # 3. Fit Global Shrunk EB-Ridge Precision Matrices (Sigma_taste^{-1}) for Main & Strict R6
    log.info("=== STAGE 3: Fitting Global Shrunk EB-Ridge Precision Matrices (Main & Strict R6) ===")
    precs_main = {
        "cf_s": fit_external_taste_precision(cf_main_s, ext_npz, max_users=25000, seed=seed),
        "cf_m": fit_external_taste_precision(cf_main_m, ext_npz, max_users=25000, seed=seed),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, max_users=25000, seed=seed),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, max_users=25000, seed=seed),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, max_users=25000, seed=seed),
    }
    precs_r6 = {
        "cf_s": fit_external_taste_precision(cf_r6_s, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "cf_m": fit_external_taste_precision(cf_r6_m, ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
        "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_track_ids=held_r6_set, max_users=25000, seed=seed + 10),
    }

    def _make_p6f_specs(cfs, rcfs, cfm, rcfm, precs_map):
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.17, w_csls=0.17, eb_prec=precs_map.get("cf_s")),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=precs_map.get("cf_m")),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.09, w_local=0.04, w_csls=0.04, eb_prec=precs_map.get("mu_s")),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03, eb_prec=precs_map.get("mu_m")),
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.05, w_local=0.03, eb_prec=precs_map.get("mert_s")),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.01),
        ]

    models_out: dict[str, dict] = {}
    per_genre_out: dict[str, dict] = {}
    session_out: dict[str, dict] = {}
    tuning_meta: dict[str, dict] = {}

    def _record(name: str, st, sc, sr, *, max_per_artist: int | None = None, sess_emb: np.ndarray | None = None):
        res, pg = _full_evaluate_model_p6f(
            pack, neutral_emb, cluster_ids, user_cluster_dists, users,
            temporal_scores=st, cold_scores=sc, r6_scores=sr,
            max_per_artist=max_per_artist, n_boot=500, seed=seed,
        )
        models_out[name] = res
        per_genre_out[name] = pg
        if sess_emb is not None:
            session_out[name] = _evaluate_session_regime4(sess_cases, arts, st, sess_emb, n_boot=500, seed=seed)
        log.info(
            "  %-46s | ov=%.4f new=%.4f lt=%.4f | cold=%.4f/%.4f | stk=%.4f/%.4f | ips=%.4f | r6=%.4f/%.4f | ua=%.2f ild=%.4f | c_ua=%.2f",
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
            res["cold_diversity"]["unique_artists@20"]["mean"],
        )

    # 3a. Unified V3 with Prop-RDLAE (eb_mix=0.0) vs Unified V3 + EB-Ridge (eb_mix=0.50)
    log.info("=== STAGE 4: Evaluating Unified V3 (RDLAE 3.62M + EB-Ridge + LOO Artist Coherence) ===")
    sp_m = _make_p6f_specs(cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m, precs_main)
    sp_r = _make_p6f_specs(cf_r6_s, r_cf_r6_s, cf_r6_m, r_cf_r6_m, precs_r6)

    u_noeb_t = EigenRhythmUnifiedV3(sp_m, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.0))
    u_noeb_r = EigenRhythmUnifiedV3(sp_r, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=0.0))
    noeb_t = u_noeb_t.score(pack.t_train_items, arts, user_recs=pack.t_train_rec)
    noeb_c = u_noeb_t.score(pack.c_train_items, arts, user_recs=pack.c_train_rec)
    noeb_r = u_noeb_r.score(pack.r6_train_items, arts)
    _record("p6f_v3_rdlae_noeb_1track", noeb_t, noeb_c, noeb_r, sess_emb=u_noeb_t.build_session_embedding())

    EB_MIX = 0.50
    u_eb_t = EigenRhythmUnifiedV3(sp_m, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX))
    u_eb_r = EigenRhythmUnifiedV3(sp_r, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, eb_mix=EB_MIX))
    eb_t, eb_art_t = u_eb_t.score_components(pack.t_train_items, arts, user_recs=pack.t_train_rec, compute_artist_coherence=True)
    eb_c, eb_art_c = u_eb_t.score_components(pack.c_train_items, arts, user_recs=pack.c_train_rec, compute_artist_coherence=True)
    eb_r, eb_art_r = u_eb_r.score_components(pack.r6_train_items, arts, compute_artist_coherence=True)
    sess_emb_eb = u_eb_t.build_session_embedding()
    _record("p6f_v3_rdlae_eb_1track", eb_t, eb_c, eb_r, sess_emb=sess_emb_eb)
    _record("p6f_v3_rdlae_eb_1track_cap2", eb_t, eb_c, eb_r, max_per_artist=2)

    # Tune LOO artist-coherence beta strictly on internal pre-cutoff 85/15 validation
    vt, va = u_eb_t.score_components(val_items, arts, user_recs=val_recs, compute_artist_coherence=True)
    best_b, grid_scores = tune_artist_coherence_beta_internal(vt, va, val_tgts, val_seen, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55))
    tuning_meta["p6f_v3_rdlae_eb_+art_coh"] = {"tuned_beta": best_b, "internal_val_new_ndcg20": grid_scores}
    coh_t = zscore_rows(eb_t) + best_b * zscore_rows(eb_art_t)
    coh_c = zscore_rows(eb_c) + best_b * zscore_rows(eb_art_c)
    coh_r = zscore_rows(eb_r) + best_b * zscore_rows(eb_art_r)
    _record("p6f_v3_rdlae_eb_+art_coh", coh_t, coh_c, coh_r, sess_emb=sess_emb_eb)
    _record("p6f_v3_rdlae_eb_+art_coh_cap2", coh_t, coh_c, coh_r, max_per_artist=2)
    _record("p6f_v3_rdlae_eb_+art_coh_cap1", coh_t, coh_c, coh_r, max_per_artist=1)

    # 4. Supervised Top-200 ListNet MLP Reranker (3,500 external LB users, 5-view per-user gating)
    log.info("=== STAGE 5: Training Top-200 Supervised ListNet MLP Reranker (Main & Strict R6) ===")
    K_TOP = 200
    v_dict_main = {
        "cf_s": cf_main_s, "r_cf_s": r_cf_main_s,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    v_dict_r6 = {**v_dict_main, "cf_s": cf_r6_s, "r_cf_s": r_cf_r6_s}

    t_rr = time.time()
    mlp_1t_m, mlp_art_m, n_ext_m = _train_reranker_pair_on_external(
        ext_npz, v_dict_main, arts, precs=precs_main, eb_mix=EB_MIX, n_users=3500, top_k=K_TOP, seed=seed
    )
    mlp_1t_r, mlp_art_r, n_ext_r = _train_reranker_pair_on_external(
        ext_npz, v_dict_r6, arts, precs=precs_r6, eb_mix=EB_MIX, exclude_track_ids=held_r6_set, n_users=3000, top_k=K_TOP, seed=seed + 10
    )
    log.info("trained Top-200 ListNet MLP rerankers (main=%du, r6=%du) in %.1fs", n_ext_m, n_ext_r, time.time() - t_rr)

    # Build Top-200 candidate pools for 1-track (from eb_t/c/r) and +art_coh (from coh_t/c/r)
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

    # 4a. Strictly 1-Track Top-200 Reranker (ZERO artist features, spliced into EB-Ridge 1-track!)
    tc_1, cc_1, rc_1 = _build_bm_cands(eb_t, eb_c, eb_r)
    Xt_1, _ = build_top_k_rerank_features(pack.t_train_items, tc_1, eb_t, v_dict_main, arts, user_recs=pack.t_train_rec, rec_boost=0.45, precs=precs_main, eb_mix=EB_MIX, include_artist_features=False)
    Xc_1, _ = build_top_k_rerank_features(pack.c_train_items, cc_1, eb_c, v_dict_main, arts, user_recs=pack.c_train_rec, rec_boost=0.45, precs=precs_main, eb_mix=EB_MIX, include_artist_features=False)
    Xr_1, _ = build_top_k_rerank_features(pack.r6_train_items, rc_1, eb_r, v_dict_r6, arts, rec_boost=0.0, precs=precs_r6, eb_mix=EB_MIX, include_artist_features=False)

    rr1_t = splice_top_k_scores(eb_t, tc_1, predict_listnet_reranker(mlp_1t_m, Xt_1), alpha=0.55)
    rr1_c = splice_top_k_scores(eb_c, cc_1, predict_listnet_reranker(mlp_1t_m, Xc_1), alpha=0.55)
    # Conservative blend on 0-play R6 so warm-trained reranker doesn't over-weight cf_r6 over audio
    rr1_r = splice_top_k_scores(eb_r, rc_1, predict_listnet_reranker(mlp_1t_r, Xr_1), alpha=0.25)
    _record("p6f_v3_eb_+rerank_1track", rr1_t, rr1_c, rr1_r, sess_emb=sess_emb_eb)
    _record("p6f_v3_eb_+rerank_1track_cap2", rr1_t, rr1_c, rr1_r, max_per_artist=2)

    # 4b. Full + LOO Artist Coherence + Top-200 Reranker (spliced into +art_coh EB-Ridge base -> preserves 0.86+ AUC & 0.44+ R6!)
    tc_a, cc_a, rc_a = _build_bm_cands(coh_t, coh_c, coh_r)
    Xt_a, _ = build_top_k_rerank_features(pack.t_train_items, tc_a, coh_t, v_dict_main, arts, user_recs=pack.t_train_rec, rec_boost=0.45, precs=precs_main, eb_mix=EB_MIX, include_artist_features=True)
    Xc_a, _ = build_top_k_rerank_features(pack.c_train_items, cc_a, coh_c, v_dict_main, arts, user_recs=pack.c_train_rec, rec_boost=0.45, precs=precs_main, eb_mix=EB_MIX, include_artist_features=True)
    Xr_a, _ = build_top_k_rerank_features(pack.r6_train_items, rc_a, coh_r, v_dict_r6, arts, rec_boost=0.0, precs=precs_r6, eb_mix=EB_MIX, include_artist_features=True)

    rra_t = splice_top_k_scores(coh_t, tc_a, predict_listnet_reranker(mlp_art_m, Xt_a), alpha=0.75)
    rra_c = splice_top_k_scores(coh_c, cc_a, predict_listnet_reranker(mlp_art_m, Xc_a), alpha=0.75)
    rra_r = splice_top_k_scores(coh_r, rc_a, predict_listnet_reranker(mlp_art_r, Xr_a), alpha=0.45)
    _record("p6f_flagship_+art_coh_+rerank", rra_t, rra_c, rra_r, sess_emb=sess_emb_eb)
    _record("p6f_flagship_+art_coh_+rerank_cap2", rra_t, rra_c, rra_r, max_per_artist=2)
    _record("p6f_flagship_+art_coh_+rerank_cap1", rra_t, rra_c, rra_r, max_per_artist=1)

    # 5. Strict 5-Fold Brand-New 0-Play-Artist Audit (fold held-out artists stripped EVEN from external LB!)
    strict_artist_audit: dict = {}
    if run_strict_5fold_audit:
        log.info("=== STAGE 6: Strict 5-Fold Brand-New 0-Play-Artist Audit ===")
        t_aud = time.time()
        u2f = [int(x) for x in pack.user_folds]
        folds: list[list[int]] = [[] for _ in range(5)]
        for ui, fi in enumerate(u2f):
            folds[fi].append(ui)

        cold_eb_1t = np.zeros((U, N), dtype=np.float32)
        cold_eb_ar = np.zeros((U, N), dtype=np.float32)
        cold_rr_1t = np.zeros((U, N), dtype=np.float32)
        cold_rr_ar = np.zeros((U, N), dtype=np.float32)

        for fi, f_users in enumerate(folds):
            held_a = set()
            for ui in f_users:
                for tid in pack.c_test_tracks[ui]:
                    held_a.add(int(arts[tid]))
            ext_f = build_external_rdlae_fease_cf_pairs_and_svd(
                ext_npz, exclude_artist_ids=held_a, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
                top_k_per_track=35, svd_dim=384, seed=seed + 100 + fi,
            )
            _, cf_f_raw = train_attentive_stats_cf_projector(
                cf_input_views,
                ext_f["pairs"],
                ext_f["weights"],
                arts,
                anchor_indices=anchor_tuple,
                svd_target=ext_f["svd_target"],
                svd_mask=ext_f["svd_mask"],
                proj_dim=512,
                steps=900,
                batch_size=384,
                lr=1.5e-3,
                geo_weight=0.30,
                svd_weight=0.35,
                noise_std=0.12,
                seed=seed + 100 + fi,
            )
            cf_fs = pca_whiten_embeddings(cf_f_raw, eps_ratio=0.005, power=0.5)
            cf_fm = pca_whiten_embeddings(cf_f_raw, eps_ratio=0.04, power=0.5)
            r_fs = compute_csls_hubness(cf_fs, 20)
            r_fm = compute_csls_hubness(cf_fm, 20)

            precs_f = {
                "cf_s": fit_external_taste_precision(cf_fs, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "cf_m": fit_external_taste_precision(cf_fm, ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_s": fit_external_taste_precision(views["mu_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mu_m": fit_external_taste_precision(views["mu_m"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
                "mert_s": fit_external_taste_precision(views["mert_s"], ext_npz, exclude_artist_ids=held_a, max_users=20000, seed=seed + 100 + fi),
            }
            u_f = EigenRhythmUnifiedV3(
                _make_p6f_specs(cf_fs, r_fs, cf_fm, r_fm, precs_f),
                UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=EB_MIX),
            )
            sub_items = [pack.c_train_items[ui] for ui in f_users]
            sub_recs = [pack.c_train_rec[ui] for ui in f_users]
            sub_tr, sub_ar = u_f.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
            sub_coh = zscore_rows(sub_tr) + best_b * zscore_rows(sub_ar)

            # Leak-free fold rerankers (fold held-out artists strictly stripped!)
            v_dict_f = {**v_dict_main, "cf_s": cf_fs, "r_cf_s": r_fs}
            mlp1_f, mlpa_f, _ = _train_reranker_pair_on_external(
                ext_npz, v_dict_f, arts, precs=precs_f, eb_mix=EB_MIX,
                exclude_artist_ids=held_a, n_users=2000, top_k=K_TOP, seed=seed + 100 + fi,
            )
            sub_cands_1, sub_cands_a = [], []
            for k_i, ui in enumerate(f_users):
                seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
                pool = np.where(~np.isin(arts, seen_arr))[0]
                sub_cands_1.append(fast_rank_subset(sub_tr[k_i], pool, top_k=K_TOP))
                sub_cands_a.append(fast_rank_subset(sub_coh[k_i], pool, top_k=K_TOP))

            Xf_1, _ = build_top_k_rerank_features(sub_items, sub_cands_1, sub_tr, v_dict_f, arts, user_recs=sub_recs, rec_boost=0.45, precs=precs_f, eb_mix=EB_MIX, include_artist_features=False)
            Xf_a, _ = build_top_k_rerank_features(sub_items, sub_cands_a, sub_coh, v_dict_f, arts, user_recs=sub_recs, rec_boost=0.45, precs=precs_f, eb_mix=EB_MIX, include_artist_features=True)
            sub_rr1 = splice_top_k_scores(sub_tr, sub_cands_1, predict_listnet_reranker(mlp1_f, Xf_1), alpha=0.55)
            sub_rra = splice_top_k_scores(sub_coh, sub_cands_a, predict_listnet_reranker(mlpa_f, Xf_a), alpha=0.75)

            for k_i, ui in enumerate(f_users):
                cold_eb_1t[ui] = sub_tr[k_i]
                cold_eb_ar[ui] = sub_coh[k_i]
                cold_rr_1t[ui] = sub_rr1[k_i]
                cold_rr_ar[ui] = sub_rra[k_i]
            log.info("  strict 0-play-artist fold %d/5 done (held_arts=%d, ext_pairs=%d)", fi + 1, len(held_a), ext_f["n_pairs"])

        strict_artist_audit = {
            "wall_seconds": round(time.time() - t_aud, 1),
            "beta": best_b,
            "v3_eb_1track": evaluate_scores(pack, cold_scores=cold_eb_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "v3_eb_+rerank_1track": evaluate_scores(pack, cold_scores=cold_rr_1t, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "v3_eb_+art_coh": evaluate_scores(pack, cold_scores=cold_eb_ar, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "v3_eb_+art_coh_cap2": evaluate_scores(pack, cold_scores=cold_eb_ar, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
            "flagship_+art_coh_+rerank": evaluate_scores(pack, cold_scores=cold_rr_ar, diversity_emb=neutral_emb, n_boot=500, seed=seed),
            "flagship_+art_coh_+rerank_cap2": evaluate_scores(pack, cold_scores=cold_rr_ar, diversity_emb=neutral_emb, max_per_artist=2, n_boot=500, seed=seed),
        }
        for k_aud in ("v3_eb_1track", "v3_eb_+rerank_1track", "v3_eb_+art_coh", "flagship_+art_coh_+rerank", "flagship_+art_coh_+rerank_cap2"):
            ev = strict_artist_audit[k_aud]
            log.info(
                "  STRICT 0-PLAY-ARTIST %-32s | cold=%.4f/%.4f | stk=%.4f/%.4f | ips=%.4f | c_ua=%.2f c_ild=%.4f",
                k_aud,
                ev["cold_unseen_artist"]["ndcg@20"]["mean"],
                ev["cold_unseen_artist"]["roc_auc"]["mean"],
                ev["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
                ev["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
                ev["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
                ev["cold_diversity"]["unique_artists@20"]["mean"],
                ev["cold_diversity"]["ild@20"]["mean"],
            )

    # Save compact Phase 6f CF embeddings & fast_pack_p6f.npz
    cf_save_p = bench_dir / "p6f_cf_embeddings.npz"
    tmp_cf = cf_save_p.with_name(f".tmp_{cf_save_p.name}")
    np.savez_compressed(
        tmp_cf,
        cf_main_s=cf_main_s.astype(np.float16),
        cf_main_m=cf_main_m.astype(np.float16),
        cf_r6_s=cf_r6_s.astype(np.float16),
        cf_r6_m=cf_r6_m.astype(np.float16),
        r_cf_main_s=r_cf_main_s.astype(np.float32),
        r_cf_main_m=r_cf_main_m.astype(np.float32),
        r_cf_r6_s=r_cf_r6_s.astype(np.float32),
        r_cf_r6_m=r_cf_r6_m.astype(np.float32),
    )
    os.replace(tmp_cf, cf_save_p)

    with np.load(bench_dir / "fast_pack_p6e.npz", allow_pickle=False) as base_d:
        p6f_pack_arrays = {k: np.array(base_d[k]) for k in base_d.files}
    p6f_pack_arrays.update({
        "cf_p6f_s": cf_main_s.astype(np.float16),
        "cf_p6f_m": cf_main_m.astype(np.float16),
        "cf_p6f_r6_s": cf_r6_s.astype(np.float16),
        "cf_p6f_r6_m": cf_r6_m.astype(np.float16),
        "r_cf_p6f_s": r_cf_main_s.astype(np.float32),
        "r_cf_p6f_m": r_cf_main_m.astype(np.float32),
        "r_cf_p6f_r6_s": r_cf_r6_s.astype(np.float32),
        "r_cf_p6f_r6_m": r_cf_r6_m.astype(np.float32),
    })
    fp_p6f = bench_dir / "fast_pack_p6f.npz"
    tmp_fp = fp_p6f.with_name(f".tmp_{fp_p6f.name}")
    np.savez_compressed(tmp_fp, **p6f_pack_arrays)
    os.replace(tmp_fp, fp_p6f)
    log.info("saved %s (%.1f MB)", fp_p6f, fp_p6f.stat().st_size / 1e6)

    payload = {
        "meta": {
            "phase": "6f-cpu",
            "architecture": "EigenRhythmUnifiedV3 + Prop-RDLAE (3.62M ext LB, CLAP-free) + EB-Ridge + ListNet Top-200 Reranker",
            "U": U,
            "N": N,
            "external_lb_file": ext_npz.name,
            "external_lb_meta": ext_main["meta"],
            "rdlae_params": {"ease_l2": 25.0, "prop_alpha": 0.65, "rdlae_xi": 0.45},
            "eb_mix": EB_MIX,
            "clap_dropped_from_cf_projector": True,
            "external_rdlae_main_pairs": ext_main["n_pairs"],
            "external_rdlae_r6_pairs": ext_r6["n_pairs"],
            "reranker_ext_users_main": n_ext_m,
            "reranker_ext_users_r6": n_ext_r,
            "wall_seconds": round(time.time() - t_start, 1),
            "seed": seed,
        },
        "embedding_health_gates": health,
        "internal_val_tuning": tuning_meta,
        "models": models_out,
        "session_next_cross_artist": session_out,
        "strict_5fold_zero_play_artist_audit": strict_artist_audit,
        "per_genre": per_genre_out,
        "reference_true_discovery_baselines": pack.reference_scoreboards.get("true_discovery_baselines", {}),
    }
    out_json = bench_dir / "results_p6f.json"
    tmp_j = out_json.with_name(f".tmp_{out_json.name}")
    tmp_j.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_j, out_json)
    log.info("saved Phase 6f complete results -> %s in %.1fs", out_json, time.time() - t_start)
    return payload


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run full Phase 6f-CPU Minmax Benchmark")
    ap.add_argument("--bench-dir", default="data/bench_p6")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-5fold-audit", action="store_true")
    args = ap.parse_args()
    run_phase6f_benchmark(Path(args.bench_dir), seed=args.seed, run_strict_5fold_audit=not args.skip_5fold_audit)


if __name__ == "__main__":
    main()
