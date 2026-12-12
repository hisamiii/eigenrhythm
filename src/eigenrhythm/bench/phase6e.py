"""Phase 6e End-to-End Unified Single-Architecture Benchmark Runner (`results_p6e.json`).

Evaluates ONE unified architecture (`EigenRhythmUnifiedV3`) across ALL 6 benchmark regimes +
Unseen-Artist Sticky Adoption (`plays >= 3`) + IPS Popularity-Debiased Cold NDCG@20 +
Regime 4 (`session_next_cross_artist`) + Regime 5 Diversity/Calibration + Regime 6 (`zero_play_cold_start`):

  - Stage 1: Unified V3 on existing `MuQ-MuLan + OMAR + stems` (pure single-track & +LOO artist coherence)
  - Stage 2: Standalone `CLAP-music`, standalone `MERT-v1-330M`, and Pure-Audio Multi-Teacher Unified V3
             (ZERO CF! both single-track & +LOO artist coherence)
  - Stage 3: Attentive-Stats Multi-Teacher `SigLIP + InfoNCE + EASE^R-SVD` CF Projector trained strictly
             on 45k external public ListenBrainz users (0/939 benchmark users, 100% audio-only at inference!),
             including:
               * Strict Regime 6 zero-play holdout (`cf_r6`, stripping all 2,049 held-out tracks)
               * Strict 5-fold unseen-artist audit (stripping fold held-out artists even from 45k external LB!)
               * Main flagship (`p6e_s3_unified_v3_45k_cf` & `p6e_s3_unified_v3_45k_cf_+art_coh`)

Strictly READ-ONLY on `corpus.sqlite`, `results.json`, `results_p6b.json`, `results_p6c.json`.
Writes ONLY `results_p6e.json`, `p6e_cf_embeddings.npz`, and `fast_pack_p6e.npz`.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.baselines import score_exp_centroid_session
from eigenrhythm.bench.eval_p6b import load_p6b_corpus_readonly, rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    diversity_and_calibration_metrics,
    fast_roc_auc,
    fit_catalog_taste_clusters,
    make_cold_artist_split,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import build_external_ease_cf_pairs_and_svd
from eigenrhythm.bench.fast_eval import (
    FastEvalPack,
    evaluate_scores,
    fast_rank_subset,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings
from eigenrhythm.model.diagnostics import check_embedding_health
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    build_temporal_stats_embedding,
    train_attentive_stats_cf_projector,
    tune_artist_coherence_beta_internal,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


def build_multiteacher_audio_views(bench_dir: Path, pack: FastEvalPack, *, seed: int = 7) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Build strictly unsupervised, health-verified whitened views for all available audio teachers."""
    v2_dir = bench_dir / "embeddings_v2"
    mix_db = pack.dynamics[:, 0]
    views: dict[str, np.ndarray] = {}
    health: dict[str, dict] = {}

    def _register(name: str, emb: np.ndarray, *, compute_hub: bool = True) -> None:
        arr = np.asarray(emb, dtype=np.float32)
        rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        if not rep["ok"]:
            log.warning("view %s failed initial health check (%s); retrying with drop_pc1=True", name, rep["failures"])
            arr = PCAWhitener.fit(arr, k=min(arr.shape[1] - 1, 384), lam=0.02, drop_pc1=True, seed=seed).transform(arr, l2_norm=True)
            rep = check_embedding_health(arr, raw_loudness=mix_db, seed=seed)
        assert rep["ok"], f"view {name} failed embedding health gate: {rep['failures']}"
        views[name] = arr
        if compute_hub:
            views[f"r_{name}"] = compute_csls_hubness(arr, 20)
        health[name] = {
            "ok": rep["ok"],
            "dim": rep["dim"],
            "pc1_var_ratio": round(rep["pc1_var_ratio"], 5),
            "max_loudness_pc_corr": round(rep["max_loudness_pc_corr"], 5),
            "mean_pair_cosine": round(rep["mean_pair_cosine"], 5),
        }

    # 1. MuQ-MuLan full-512 multi-scale + temporal section stats
    mulan_3 = np.asarray(np.load(v2_dir / "mulan.npy", mmap_mode="r"), dtype=np.float32)
    mu_mean = mulan_3.mean(axis=1)
    _register("mu_s", pca_whiten_embeddings(mu_mean, eps_ratio=0.002, power=0.5))
    _register("mu_m", pca_whiten_embeddings(mu_mean, eps_ratio=0.025, power=0.5))
    _register("mu_l", pca_whiten_embeddings(mu_mean, eps_ratio=0.12, power=0.5), compute_hub=False)
    _register("mu_st", build_temporal_stats_embedding(mulan_3, k=512, eps_ratio=0.005, seed=seed))

    # 2. Loudness-clean OMAR-RQ & 4-stems (from fast_pack, already drop_pc1=True!)
    _register("omar_w", pack.omar_w)
    _register("stems_w", pack.stems_w)

    # 3. Teacher 2: laion/larger_clap_music (512-d, 3 sections, -16 dBFS RMS-normalized!)
    clap_p = v2_dir / "clap_music.npy"
    if clap_p.exists():
        clap_3 = np.asarray(np.load(clap_p, mmap_mode="r"), dtype=np.float32)
        clap_mean = clap_3.mean(axis=1)
        _register("clap_s", pca_whiten_embeddings(clap_mean, eps_ratio=0.005, power=0.5))
        _register("clap_m", pca_whiten_embeddings(clap_mean, eps_ratio=0.05, power=0.5))
        _register("clap_st", build_temporal_stats_embedding(clap_3, k=384, eps_ratio=0.01, seed=seed))
        log.info("loaded & whitened CLAP-music: %s", clap_3.shape)

    # 4. Teacher 3: m-a-p/MERT-v1-330M (3 layer groups x 1024-d + temporal std, -16 dBFS RMS-normalized!)
    mert_p = v2_dir / "mert_330m.npy"
    if mert_p.exists():
        mert_raw = np.asarray(np.load(mert_p, mmap_mode="r"), dtype=np.float32)  # (N, 3, 3, 1024)
        # Whiten each layer group cleanly (early/timbre, mid/harmonic, late/semantic) then fuse
        g_parts = []
        for g in range(mert_raw.shape[2]):
            mg = mert_raw[:, :, g, :].mean(axis=1)  # (N, 1024)
            # Check loudness correlation on each group; drop_pc1 if needed
            wg = pca_whiten_embeddings(mg, eps_ratio=0.01, power=0.5, n_components=256)
            rep_g = check_embedding_health(wg, raw_loudness=mix_db, seed=seed + g)
            if not rep_g["ok"]:
                wg = PCAWhitener.fit(mg, k=256, lam=0.02, drop_pc1=True, seed=seed + g).transform(mg, l2_norm=True)
            g_parts.append(wg)
        mert_cat = np.concatenate(g_parts, axis=1)  # (N, 768)
        mert_cat /= np.linalg.norm(mert_cat, axis=1, keepdims=True) + 1e-8
        _register("mert_s", pca_whiten_embeddings(mert_cat, eps_ratio=0.005, power=0.5, n_components=512))
        _register("mert_m", pca_whiten_embeddings(mert_cat, eps_ratio=0.05, power=0.5, n_components=512))

        mstd_p = v2_dir / "mert_330m_std.npy"
        if mstd_p.exists():
            mstd_3 = np.asarray(np.load(mstd_p, mmap_mode="r"), dtype=np.float32)  # (N, 3, 1024)
            mstd_mean = mstd_3.mean(axis=1)
            mstd_w = pca_whiten_embeddings(mstd_mean, eps_ratio=0.02, power=0.5, n_components=256)
            rep_ms = check_embedding_health(mstd_w, raw_loudness=mix_db, seed=seed + 9)
            if not rep_ms["ok"]:
                mstd_w = PCAWhitener.fit(mstd_mean, k=256, lam=0.03, drop_pc1=True, seed=seed + 9).transform(mstd_mean, l2_norm=True)
            _register("mert_std", mstd_w)
        log.info("loaded & whitened MERT-v1-330M: %s", mert_raw.shape)

    return views, health


def _build_internal_val_split(t_splits: list) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray], list[set[int]], list[set[int]]]:
    """Strict pre-cutoff 85/15 split of each user's training history for leak-free hyperparameter tuning."""
    from eigenrhythm.bench.fast_eval import _pack_events

    val_items, val_recs, val_tgts, val_seen = [], [], [], []
    for sp in t_splits:
        sub = make_temporal_split(sp.train_events, train_frac=0.85)
        idxs, w, rec = _pack_events(sub.train_events)
        val_items.append((idxs.astype(np.int64), w.astype(np.float32)))
        val_recs.append(rec.astype(np.float32))
        val_tgts.append(sub.new_test_tracks)
        val_seen.append(sub.train_tracks)
    return val_items, val_recs, val_tgts, val_seen


def _full_evaluate_model(
    pack: FastEvalPack,
    t_splits: list,
    c_splits: list,
    neutral_emb: np.ndarray,
    cluster_ids: np.ndarray,
    user_cluster_dists: list[np.ndarray],
    users: list,
    *,
    temporal_scores: np.ndarray,
    cold_scores: np.ndarray,
    r6_scores: np.ndarray | None,
    n_boot: int = 500,
    seed: int = 7,
) -> tuple[dict, dict]:
    """Compute exact Phase 6 + Phase 6b + Phase 6d metrics with 95% bootstrap CIs and per-genre slices."""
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

        # Regime 1: overall_chrono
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
        top_nw = fast_rank_subset(sc_t, uh_idx, top_k=100)
        if pack.t_new_test[ui]:
            rm_n = rank_metrics_from_top(top_nw, pack.t_new_test[ui])
            m_nw["ndcg@20"].append(rm_n["ndcg"])
            m_nw["recall@50"].append(rm_n["recall"])
            m_nw["mrr"].append(rm_n["mrr"])
            g_track[g]["new_ndcg@20"].append(rm_n["ndcg"])

            lt_tgts = {ti for ti in pack.t_new_test[ui] if pack.long_tail_mask[ti]}
            if lt_tgts:
                lt_uh = uh_idx[pack.long_tail_mask[uh_idx]]
                rm_lt = rank_metrics_from_top(fast_rank_subset(sc_t, lt_uh, top_k=50), lt_tgts)
                m_lt["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                g_track[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

        dc = diversity_and_calibration_metrics(
            top_nw[:20], arts, neutral_emb, pack.train_user_pop, U, cluster_ids, user_cluster_dists[ui]
        )
        m_lt["novelty@20"].append(dc["novelty"])
        m_lt["ild@20"].append(dc["ild"])
        m_lt["unique_artists@20"].append(dc["unique_artists"])
        m_lt["calibration_kl@20"].append(dc["calibration_kl"])

        # Regime 3 + 3b + 3c: cold_unseen_artist + sticky (>=3) + IPS cold
        tgts_c = pack.c_test_tracks[ui]
        if tgts_c:
            seen_arr = np.fromiter(pack.c_seen_artists[ui], dtype=np.int64, count=len(pack.c_seen_artists[ui]))
            cand_c = np.where(~np.isin(arts, seen_arr))[0]
            top_c = fast_rank_subset(sc_c, cand_c, top_k=100)
            rm_c = rank_metrics_from_top(top_c, tgts_c)
            tgt_arr = np.fromiter(tgts_c, dtype=np.int64, count=len(tgts_c))
            auc_c = fast_roc_auc(sc_c[cand_c], np.isin(cand_c, tgt_arr))
            m_cd["ndcg@20"].append(rm_c["ndcg"])
            m_cd["recall@50"].append(rm_c["recall"])
            m_cd["roc_auc"].append(auc_c)
            g_track[g]["cold_ndcg@20"].append(rm_c["ndcg"])
            g_track[g]["cold_auc"].append(auc_c)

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
            top_r = rank_subset_tiebreak(sc_r, held_r6, top_k=100, seed=seed + ui * 31)
            rm_r = rank_metrics_from_top(top_r, pack.r6_test_tracks[ui])
            tgt_r = np.fromiter(pack.r6_test_tracks[ui], dtype=np.int64, count=len(pack.r6_test_tracks[ui]))
            auc_r = fast_roc_auc(sc_r[held_r6], np.isin(held_r6, tgt_r))
            m_r6["ndcg@20"].append(rm_r["ndcg"])
            m_r6["recall@50"].append(rm_r["recall"])
            m_r6["roc_auc"].append(auc_r)
            g_track[g]["r6_ndcg@20"].append(rm_r["ndcg"])

    res = {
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
    }
    if r6_scores is not None:
        res["zero_play_cold_start"] = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_r6.items()}

    per_g = {g: {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in vals.items() if v} for g, vals in g_track.items()}
    return res, per_g


def _evaluate_session_regime4(
    sess_cases: list,
    track_artist_id: np.ndarray,
    static_scores: np.ndarray,
    sess_emb: np.ndarray,
    *,
    alphas: tuple[float, ...] = (0.0, 0.20, 0.35),
    n_boot: int = 500,
    seed: int = 7,
) -> dict[str, dict]:
    """Evaluate Regime 4 (`session_next_cross_artist`) matching `phase6c.py` bit-for-bit (247 users, 5,751 transitions)."""
    out: dict[str, dict] = {}
    for alpha in alphas:
        u_hits, u_mrrs = [], []
        for ui, cases in enumerate(sess_cases):
            if not cases:
                continue
            hits_u, mrrs_u = [], []
            st_u = static_scores[ui]
            for case in cases:
                same_prev_art = track_artist_id == case.prev_artist_id
                tgt = int(case.target_idx)
                if alpha > 0.0:
                    sc = score_exp_centroid_session(
                        case.prefix_events, case.target_ts, sess_emb, st_u, blend_alpha=float(alpha)
                    )
                else:
                    sc = st_u
                tgt_sc = float(sc[tgt])
                rank = int(((sc > tgt_sc) & (~same_prev_art)).sum()) + 1
                hits_u.append(1.0 if rank <= 20 else 0.0)
                mrrs_u.append(1.0 / float(rank))
            u_hits.append(float(np.mean(hits_u)))
            u_mrrs.append(float(np.mean(mrrs_u)))
        key = "static" if alpha == 0.0 else f"exp_a{int(round(alpha * 100)):03d}"
        out[key] = {
            "hit@20": bootstrap_ci(u_hits, n_boot=n_boot, seed=seed),
            "mrr": bootstrap_ci(u_mrrs, n_boot=n_boot, seed=seed),
            "n_users": len(u_hits),
        }
    return out


def run_phase6e_benchmark(bench_dir: Path, *, seed: int = 7, run_strict_5fold_audit: bool = True) -> dict:
    """Execute complete Phase 6e benchmark -> `data/bench_p6/results_p6e.json` & `fast_pack_p6e.npz`."""
    t_start = time.time()
    torch.set_num_threads(max(1, min(10, (os.cpu_count() or 8) // 2)))

    pack = load_fast_pack(bench_dir / "fast_pack.npz")
    data = load_p6b_corpus_readonly(bench_dir)
    users = data["users"]
    U, N = pack.U, pack.N
    neutral_emb = data["neutral_emb"]
    mix_db = pack.dynamics[:, 0]

    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, pack.track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, pack.track_artist_id, max_len=12, session_gap_s=1800)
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

    # Strict internal pre-cutoff 85/15 split for leak-free beta tuning (artist-centroid coherence)
    val_items, val_recs, val_tgts, val_seen = _build_internal_val_split(t_splits)

    # 1. Build all health-verified whitened audio views (MuLan + CLAP-music + MERT-330M + OMAR + stems)
    log.info("building multi-teacher whitened audio views & running diagnostics health gates...")
    views, health = build_multiteacher_audio_views(bench_dir, pack, seed=seed)
    has_clap = "clap_s" in views
    has_mert = "mert_s" in views
    log.info("teachers available: mulan=True, omar=True, stems=True, clap_music=%s, mert_330m=%s", has_clap, has_mert)

    cfg_t = UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45)
    cfg_r = UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0)

    models_out: dict[str, dict] = {}
    per_genre_out: dict[str, dict] = {}
    session_out: dict[str, dict] = {}
    tuning_meta: dict[str, dict] = {}

    def _eval_and_record(
        name: str,
        specs_t: list[UnifiedViewSpec],
        specs_r: list[UnifiedViewSpec] | None = None,
        *,
        also_art_coh: bool = False,
        also_session: bool = False,
    ) -> None:
        u_t = EigenRhythmUnifiedV3(specs_t, cfg_t)
        u_r = EigenRhythmUnifiedV3(specs_r or specs_t, cfg_r)

        tr_t, ar_t = u_t.score_components(pack.t_train_items, pack.track_artist_id, user_recs=pack.t_train_rec, compute_artist_coherence=also_art_coh)
        tr_c, ar_c = u_t.score_components(pack.c_train_items, pack.track_artist_id, user_recs=pack.c_train_rec, compute_artist_coherence=also_art_coh)
        tr_r, ar_r = u_r.score_components(pack.r6_train_items, pack.track_artist_id, compute_artist_coherence=also_art_coh)

        res, pg = _full_evaluate_model(
            pack, t_splits, c_splits, neutral_emb, cluster_ids, user_cluster_dists, users,
            temporal_scores=tr_t, cold_scores=tr_c, r6_scores=tr_r, n_boot=500, seed=seed,
        )
        models_out[name] = res
        per_genre_out[name] = pg
        log.info(
            "  %-44s | ov=%.4f new=%.4f lt=%.4f | cold=%.4f auc=%.4f | stk=%.4f/%.4f | ips=%.4f | r6=%.4f/%.4f",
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
        )

        if also_session:
            sess_e = u_t.build_session_embedding()
            session_out[name] = _evaluate_session_regime4(sess_cases, pack.track_artist_id, tr_t, sess_e, n_boot=500, seed=seed)

        if also_art_coh and ar_t is not None and ar_c is not None and ar_r is not None:
            # Tune beta strictly on internal pre-cutoff 85/15 validation!
            vt, va = u_t.score_components(val_items, pack.track_artist_id, user_recs=val_recs, compute_artist_coherence=True)
            best_b, grid_scores = tune_artist_coherence_beta_internal(vt, va, val_tgts, val_seen, beta_grid=(0.0, 0.15, 0.25, 0.35, 0.45, 0.55))
            tuning_meta[f"{name}_+art_coh"] = {"tuned_beta": best_b, "internal_val_new_ndcg20": grid_scores}
            ct_t = zscore_rows(tr_t) + best_b * zscore_rows(ar_t)
            ct_c = zscore_rows(tr_c) + best_b * zscore_rows(ar_c)
            ct_r = zscore_rows(tr_r) + best_b * zscore_rows(ar_r)
            res_a, pg_a = _full_evaluate_model(
                pack, t_splits, c_splits, neutral_emb, cluster_ids, user_cluster_dists, users,
                temporal_scores=ct_t, cold_scores=ct_c, r6_scores=ct_r, n_boot=500, seed=seed,
            )
            res_a["tuned_artist_coherence_beta"] = best_b
            models_out[f"{name}_+art_coh"] = res_a
            per_genre_out[f"{name}_+art_coh"] = pg_a
            log.info(
                "  %-44s | ov=%.4f new=%.4f lt=%.4f | cold=%.4f auc=%.4f | stk=%.4f/%.4f | ips=%.4f | r6=%.4f/%.4f (beta=%.2f)",
                f"{name}_+art_coh",
                res_a["overall_chrono"]["ndcg@20"]["mean"],
                res_a["chrono_new"]["ndcg@20"]["mean"],
                res_a["long_tail_and_diversity"]["long_tail_ndcg@20"]["mean"],
                res_a["cold_unseen_artist"]["ndcg@20"]["mean"],
                res_a["cold_unseen_artist"]["roc_auc"]["mean"],
                res_a["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
                res_a["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
                res_a["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
                res_a["zero_play_cold_start"]["ndcg@20"]["mean"],
                res_a["zero_play_cold_start"]["roc_auc"]["mean"],
                best_b,
            )
            if also_session:
                sess_e = u_t.build_session_embedding()
                session_out[f"{name}_+art_coh"] = _evaluate_session_regime4(sess_cases, pack.track_artist_id, ct_t, sess_e, n_boot=500, seed=seed)

    # --- STAGE 1: Unified V3 on existing MuLan + OMAR + Stems (Pure Audio) ---
    log.info("=== STAGE 1: Unified V3 on existing MuQ-MuLan + OMAR + stems ===")
    s1_specs = [
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.28, w_local=0.16, w_csls=0.18),
        UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.14, w_local=0.06, w_csls=0.06),
        UnifiedViewSpec("mu_l", views["mu_l"], None, w_ridge=0.04),
        UnifiedViewSpec("mu_st", views["mu_st"], views["r_mu_st"], w_ridge=0.02, w_local=0.02),
        UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.02),
        UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.02),
    ]
    _eval_and_record("p6e_s1_unified_v3_mulan_audio", s1_specs, also_art_coh=True, also_session=True)

    # --- STAGE 2: 2nd & 3rd Open Audio Teachers Standalone & Multi-Teacher Pure-Audio Fusion ---
    log.info("=== STAGE 2: Standalone CLAP-music, MERT-v1-330M, and Multi-Teacher Pure-Audio Fusion ===")
    if has_clap:
        clap_specs = [
            UnifiedViewSpec("clap_s", views["clap_s"], views["r_clap_s"], w_ridge=0.35, w_local=0.22, w_csls=0.23),
            UnifiedViewSpec("clap_m", views["clap_m"], views["r_clap_m"], w_ridge=0.10, w_local=0.05),
            UnifiedViewSpec("clap_st", views["clap_st"], views["r_clap_st"], w_ridge=0.05),
        ]
        _eval_and_record("p6e_s2_clap_music_standalone", clap_specs)

    if has_mert:
        mert_specs = [
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.35, w_local=0.22, w_csls=0.23),
            UnifiedViewSpec("mert_m", views["mert_m"], views["r_mert_m"], w_ridge=0.12, w_local=0.04),
        ]
        if "mert_std" in views:
            mert_specs.append(UnifiedViewSpec("mert_std", views["mert_std"], views["r_mert_std"], w_csls=0.04))
        _eval_and_record("p6e_s2_mert_330m_standalone", mert_specs)

    # Multi-teacher pure-audio fusion (weights reflect standalone strengths, zero CF!)
    s2_fuse_specs = [
        UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.22, w_local=0.13, w_csls=0.14),
        UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.09, w_local=0.04, w_csls=0.04),
        UnifiedViewSpec("mu_st", views["mu_st"], views["r_mu_st"], w_ridge=0.02, w_local=0.02),
        UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.02),
        UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.02),
    ]
    if has_clap:
        s2_fuse_specs.extend([
            UnifiedViewSpec("clap_s", views["clap_s"], views["r_clap_s"], w_ridge=0.08, w_local=0.05, w_csls=0.05),
            UnifiedViewSpec("clap_m", views["clap_m"], views["r_clap_m"], w_ridge=0.03),
        ])
    if has_mert:
        s2_fuse_specs.extend([
            UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.07, w_local=0.04, w_csls=0.04),
            UnifiedViewSpec("mert_m", views["mert_m"], views["r_mert_m"], w_ridge=0.02),
        ])
        if "mert_std" in views:
            s2_fuse_specs.append(UnifiedViewSpec("mert_std", views["mert_std"], views["r_mert_std"], w_csls=0.02))
    _eval_and_record("p6e_s2_unified_v3_multiteacher_pure_audio", s2_fuse_specs, also_art_coh=True, also_session=True)

    # --- STAGE 3: 45k-User External Public ListenBrainz CF Alignment (100% Audio-Only at Inference!) ---
    log.info("=== STAGE 3: 45k-User External Public ListenBrainz CF Alignment (Multi-Teacher Attentive-Stats) ===")
    ext_npz = bench_dir / "external_lb_10k.npz"
    cf_input_views = [views["mu_s"], views["mu_m"], views["mu_st"]]
    anchor_idxs = [0, 1]
    if has_clap:
        anchor_idxs.append(len(cf_input_views))
        cf_input_views.extend([views["clap_s"], views["clap_m"], views["clap_st"]])
    if has_mert:
        anchor_idxs.append(len(cf_input_views))
        cf_input_views.extend([views["mert_s"], views["mert_m"]])
        if "mert_std" in views:
            cf_input_views.append(views["mert_std"])
    cf_input_views.extend([views["omar_w"], views["stems_w"], pack.dynamics_w])
    anchor_tuple = tuple(anchor_idxs)
    log.info("CF projector consuming %d audio views (anchors=%s)", len(cf_input_views), anchor_tuple)

    # 3a. Main 45k-user external EASE^R-precision CF projector (0/939 benchmark users, audio-only inference!)
    t_cf = time.time()
    ext_main = build_external_ease_cf_pairs_and_svd(ext_npz, ease_l2=25.0, top_k_per_track=35, svd_dim=384, seed=seed)
    _, cf_main_raw = train_attentive_stats_cf_projector(
        cf_input_views,
        ext_main["pairs"],
        ext_main["weights"],
        pack.track_artist_id,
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
    rep_cf = check_embedding_health(cf_main_s, raw_loudness=mix_db, seed=seed)
    assert rep_cf["ok"], f"cf_main_s failed health gate: {rep_cf['failures']}"
    health["cf_45k_main_s"] = {
        "ok": rep_cf["ok"],
        "dim": rep_cf["dim"],
        "pc1_var_ratio": round(rep_cf["pc1_var_ratio"], 5),
        "max_loudness_pc_corr": round(rep_cf["max_loudness_pc_corr"], 5),
        "mean_pair_cosine": round(rep_cf["mean_pair_cosine"], 5),
    }
    log.info("trained cf_main (45k ext users, %d pairs) in %.1fs | health ok=%s pc1=%.4f loud_r=%.4f aniso=%.4f",
             ext_main["n_pairs"], time.time() - t_cf, rep_cf["ok"], rep_cf["pc1_var_ratio"], rep_cf["max_loudness_pc_corr"], rep_cf["mean_pair_cosine"])

    # 3b. Strict Regime 6 0-play CF projector (stripping ALL 2,049 held-out tracks from external LB BEFORE EASE^R!)
    t_r6 = time.time()
    held_r6_set = set(int(x) for x in pack.held_r6_indices)
    ext_r6 = build_external_ease_cf_pairs_and_svd(
        ext_npz, exclude_track_ids=held_r6_set, ease_l2=25.0, top_k_per_track=35, svd_dim=384, seed=seed + 10
    )
    _, cf_r6_raw = train_attentive_stats_cf_projector(
        cf_input_views,
        ext_r6["pairs"],
        ext_r6["weights"],
        pack.track_artist_id,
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
    log.info("trained strict R6 cf_r6 (2,049 tracks strictly stripped, %d pairs) in %.1fs", ext_r6["n_pairs"], time.time() - t_r6)

    # Evaluate CF-solo (audio-only inference) and Unified V3 Flagship (45k CF + all audio teachers!)
    _eval_and_record(
        "p6e_s3_cf45k_solo",
        [
            UnifiedViewSpec("cf_s", cf_main_s, r_cf_main_s, w_ridge=0.35, w_local=0.25, w_csls=0.25),
            UnifiedViewSpec("cf_m", cf_main_m, r_cf_main_m, w_ridge=0.15),
        ],
        [
            UnifiedViewSpec("cf_r6_s", cf_r6_s, r_cf_r6_s, w_ridge=0.35, w_local=0.25, w_csls=0.25),
            UnifiedViewSpec("cf_r6_m", cf_r6_m, r_cf_r6_m, w_ridge=0.15),
        ],
    )

    def _make_flagship_specs(cfs, rcfs, cfm, rcfm):
        sp = [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=0.22, w_local=0.17, w_csls=0.17),
            UnifiedViewSpec("cf_m", cfm, rcfm, w_ridge=0.09, w_local=0.04, w_csls=0.04),
            UnifiedViewSpec("mu_s", views["mu_s"], views["r_mu_s"], w_ridge=0.09, w_local=0.04, w_csls=0.04),
            UnifiedViewSpec("mu_m", views["mu_m"], views["r_mu_m"], w_ridge=0.03),
            UnifiedViewSpec("omar_w", views["omar_w"], views["r_omar_w"], w_csls=0.01),
            UnifiedViewSpec("stems_w", views["stems_w"], views["r_stems_w"], w_csls=0.01),
        ]
        if has_clap:
            sp.append(UnifiedViewSpec("clap_s", views["clap_s"], views["r_clap_s"], w_ridge=0.03, w_local=0.02))
        if has_mert:
            sp.append(UnifiedViewSpec("mert_s", views["mert_s"], views["r_mert_s"], w_ridge=0.03, w_local=0.02))
        return sp

    _eval_and_record(
        "p6e_s3_unified_v3_45k_cf",
        _make_flagship_specs(cf_main_s, r_cf_main_s, cf_main_m, r_cf_main_m),
        _make_flagship_specs(cf_r6_s, r_cf_r6_s, cf_r6_m, r_cf_r6_m),
        also_art_coh=True,
        also_session=True,
    )

    # 3c. Strict 5-Fold Brand-New 0-Play-Artist Audit (held-out artists stripped EVEN from 45k external LB!)
    strict_artist_audit: dict = {}
    if run_strict_5fold_audit:
        log.info("=== STAGE 3c: Strict 5-Fold 0-Play-Artist External CF Generalization Audit ===")
        t_aud = time.time()
        u2f = [int(x) for x in pack.user_folds]
        folds = [[] for _ in range(5)]
        for ui, fi in enumerate(u2f):
            folds[fi].append(ui)

        cold_strict = np.zeros((U, N), dtype=np.float32)
        cold_strict_ar = np.zeros((U, N), dtype=np.float32)
        for fi, f_users in enumerate(folds):
            held_a = set()
            for ui in f_users:
                for tid in pack.c_test_tracks[ui]:
                    held_a.add(int(pack.track_artist_id[tid]))
            ext_f = build_external_ease_cf_pairs_and_svd(
                ext_npz, exclude_artist_ids=held_a, ease_l2=25.0, top_k_per_track=35, svd_dim=384, seed=seed + 100 + fi
            )
            _, cf_f_raw = train_attentive_stats_cf_projector(
                cf_input_views,
                ext_f["pairs"],
                ext_f["weights"],
                pack.track_artist_id,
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
            u_f = EigenRhythmUnifiedV3(
                _make_flagship_specs(cf_fs, compute_csls_hubness(cf_fs, 20), cf_fm, compute_csls_hubness(cf_fm, 20)),
                cfg_t,
            )
            sub_tr, sub_ar = u_f.score_components(
                [pack.c_train_items[ui] for ui in f_users],
                pack.track_artist_id,
                user_recs=[pack.c_train_rec[ui] for ui in f_users],
                compute_artist_coherence=True,
            )
            for k_i, ui in enumerate(f_users):
                cold_strict[ui] = sub_tr[k_i]
                cold_strict_ar[ui] = sub_ar[k_i]
            log.info("  strict 0-play-artist fold %d/5 done (held_arts=%d, ext_pairs=%d)", fi + 1, len(held_a), ext_f["n_pairs"])

        ev_st_single = evaluate_scores(pack, cold_scores=cold_strict, n_boot=500, seed=seed)
        beta_aud = tuning_meta.get("p6e_s3_unified_v3_45k_cf_+art_coh", {}).get("tuned_beta", 0.35)
        ev_st_coh = evaluate_scores(pack, cold_scores=zscore_rows(cold_strict) + beta_aud * zscore_rows(cold_strict_ar), n_boot=500, seed=seed)
        strict_artist_audit = {
            "wall_seconds": round(time.time() - t_aud, 1),
            "single_track": ev_st_single,
            "with_art_coh": {**ev_st_coh, "beta": beta_aud},
        }
        log.info(
            "  STRICT 0-PLAY-ARTIST AUDIT (single): cold=%.4f auc=%.4f | stk=%.4f/%.4f | ips=%.4f",
            ev_st_single["cold_unseen_artist"]["ndcg@20"]["mean"],
            ev_st_single["cold_unseen_artist"]["roc_auc"]["mean"],
            ev_st_single["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
            ev_st_single["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
            ev_st_single["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
        )
        log.info(
            "  STRICT 0-PLAY-ARTIST AUDIT (+art_coh b=%.2f): cold=%.4f auc=%.4f | stk=%.4f/%.4f | ips=%.4f",
            beta_aud,
            ev_st_coh["cold_unseen_artist"]["ndcg@20"]["mean"],
            ev_st_coh["cold_unseen_artist"]["roc_auc"]["mean"],
            ev_st_coh["cold_sticky_adoption_p3"]["ndcg@20"]["mean"],
            ev_st_coh["cold_sticky_adoption_p3"]["roc_auc"]["mean"],
            ev_st_coh["cold_ips_debiased"]["ips_ndcg@20"]["mean"],
        )

    # Save compact Phase 6e CF embeddings cache + fast_pack_p6e.npz for sub-second Phase 7 reuse
    cf_save_p = bench_dir / "p6e_cf_embeddings.npz"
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

    # Also build fast_pack_p6e.npz extending fast_pack.npz with Phase 6e multi-teacher + 45k-CF views
    with np.load(bench_dir / "fast_pack.npz", allow_pickle=False) as base_d:
        p6e_pack_arrays = {k: np.array(base_d[k]) for k in base_d.files}
    p6e_pack_arrays.update({
        "mu_512_s": views["mu_s"].astype(np.float16),
        "mu_512_m": views["mu_m"].astype(np.float16),
        "r_mu_512_s": views["r_mu_s"].astype(np.float32),
        "r_mu_512_m": views["r_mu_m"].astype(np.float32),
        "cf_45k_s": cf_main_s.astype(np.float16),
        "cf_45k_m": cf_main_m.astype(np.float16),
        "cf_45k_r6_s": cf_r6_s.astype(np.float16),
        "r_cf_45k_s": r_cf_main_s.astype(np.float32),
        "r_cf_45k_r6_s": r_cf_r6_s.astype(np.float32),
    })
    if has_clap:
        p6e_pack_arrays["clap_s"] = views["clap_s"].astype(np.float16)
        p6e_pack_arrays["r_clap_s"] = views["r_clap_s"].astype(np.float32)
    if has_mert:
        p6e_pack_arrays["mert_s"] = views["mert_s"].astype(np.float16)
        p6e_pack_arrays["r_mert_s"] = views["r_mert_s"].astype(np.float32)
    fp_p6e = bench_dir / "fast_pack_p6e.npz"
    tmp_fp = fp_p6e.with_name(f".tmp_{fp_p6e.name}")
    np.savez_compressed(tmp_fp, **p6e_pack_arrays)
    os.replace(tmp_fp, fp_p6e)
    log.info("saved %s (%.1f MB)", fp_p6e, fp_p6e.stat().st_size / 1e6)

    # Write results_p6e.json (strictly never touching results.json / results_p6b.json / results_p6c.json!)
    payload = {
        "meta": {
            "phase": "6e",
            "architecture": "EigenRhythmUnifiedV3 (ONE unified single architecture)",
            "U": U,
            "N": N,
            "teachers": {
                "mulan": True,
                "omar_rq_drop_pc1": True,
                "omar_4stems_drop_pc1": True,
                "clap_music": has_clap,
                "mert_330m": has_mert,
            },
            "external_lb_meta": ext_main["meta"],
            "external_ease_main_pairs": ext_main["n_pairs"],
            "external_ease_r6_pairs": ext_r6["n_pairs"],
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
    out_json = bench_dir / "results_p6e.json"
    tmp_j = out_json.with_name(f".tmp_{out_json.name}")
    tmp_j.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_j, out_json)
    log.info("saved Phase 6e complete results -> %s in %.1fs", out_json, time.time() - t_start)
    return payload


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run full Phase 6e Unified Single-Architecture Benchmark")
    ap.add_argument("--bench-dir", default="data/bench_p6")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-strict-audit", action="store_true")
    args = ap.parse_args()
    run_phase6e_benchmark(Path(args.bench_dir), seed=args.seed, run_strict_5fold_audit=not args.skip_strict_audit)


if __name__ == "__main__":
    main()
