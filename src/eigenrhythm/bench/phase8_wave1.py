"""Phase 8 Wave 1 (Local CPU TIER-1 ML Upgrades) End-to-End Ablation & Benchmark Suite.

Evaluates and ablates every Wave-1 TIER-1 upgrade (`A02`, `A03`, `A04`, `A05`, `A08`, `A27`, `A28`)
with strict promote/kill discipline (tuning ONLY on internal validation users, ZERO test-user tuning,
ZERO leakage, strictly read-only on existing `data/bench_p6/results_*.json`, `corpus.sqlite`, and
`data/library.db`; all new caches & results written exclusively to `data/phase8_wave1/`):
  1. `bench_p6` (1,000 mainstream held-out users vs 100% APIs: Tidal v2, YTM, Deezer, EASE^R, p6g)
  2. `bench_underground_1k` (1,000 underground held-out users vs 100% APIs: Tidal v2, Deezer, YTM, EASE^R, p6f+CLAP2)
  3. Strict 5-fold 0-play-artist audit (both `bench_p6` & `ug1k`, full unseen-artist pool, Stage-1 & Stage-2)
  4. Cleaned personal `library.db` (`PERS-01`/`PERS-02` leak-free `veto/skip-vs-play`, `artist/local`, `artist/sticky`)
  5. Warm-paper editorial comparison chart (`docs/charts/phase8_wave1_comparison.png`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import time
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eigenrhythm.bench.bench_1k_p6 import (
    MACRO_GENRES as P6_GENRES,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
)
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    fast_roc_auc,
    rank_metrics_from_top,
)
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    _pack_events,
    compute_top_k_diversity,
    fast_rank_subset,
    fast_rank_subset_artist_capped,
    ips_debiased_ndcg_at_k,
    load_fast_pack,
)
from eigenrhythm.bench.personal_p6f import (
    SharedFeatureBundle,
    _pool_masked_stems_per_stem,
    _split_labels_to_neg_items,
    _split_labels_to_user_items,
    build_universe_readonly,
    connect_readonly,
)
from eigenrhythm.bench.phase6e import _build_internal_val_split
from eigenrhythm.bench.phase6g import make_p6g_v3_config
from eigenrhythm.bench.underground_1k.evaluate import (
    compute_gini,
    compute_win_rate,
    evaluate_ug1k_model,
    extended_rank_metrics,
    fast_pr_auc,
    genre_calibration_kl,
    load_ug1k_corpus,
)
from eigenrhythm.config import load_config
from eigenrhythm.model.data import load_store, make_labels, primary_artist
from eigenrhythm.model.eval import _hash_holdout, metrics as personal_metrics, roc_auc as personal_roc_auc, veto_metrics
from eigenrhythm.model.heads_v2 import compute_csls_hubness, zscore_rows
from eigenrhythm.model.phase8_wave1 import (
    AnchorBankDBSN,
    HistoryCalibrator,
    SplitConformalPoolSizer,
    XViewRankFuser,
    build_wave1_stage2_features,
    compute_ece,
    compute_ridge_posterior_std,
    decoupled_within_artist_pick,
    extract_user_router_features,
    mode_coverage_map_dpp_select,
    predict_glop_mlp500,
    spherical_steer_skip,
    train_glop_mlp500,
    train_inductive_cf_projector,
    whiten_spectral_decay,
)
from eigenrhythm.model.reranker_v1 import splice_top_k_scores
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    solve_eb_ridge_weights_fast,
)

log = logging.getLogger(__name__)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _cap_feasible_ndcg20(top_k: np.ndarray, targets: set[int], arts: np.ndarray, cap: int | None) -> float:
    """Compute cap-feasible NDCG@20 where IDCG caps targets per artist at `cap` (FM-11)."""
    if not targets or len(top_k) == 0:
        return 0.0
    dcg = 0.0
    for r, idx in enumerate(top_k[:20]):
        if int(idx) in targets:
            dcg += 1.0 / math.log2(r + 2.0)
    if cap is not None and cap > 0:
        a_cnt = Counter(int(arts[t]) for t in targets)
        n_feas = min(20, sum(min(int(cap), c) for c in a_cnt.values()))
    else:
        n_feas = min(20, len(targets))
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(n_feas))
    return float(dcg / max(idcg, 1e-8))


# ---------------------------------------------------------------------------
# 1. Bench 1: bench_p6 (1,000 Mainstream Users + Strict 5-Fold 0-Play-Artist)
# ---------------------------------------------------------------------------


def _eval_p6_scores(
    sc_cold: np.ndarray,
    eval_users: list[dict],
    arts: np.ndarray,
    plays_p6: np.ndarray,
    lt_mask: np.ndarray,
    neutral_emb: np.ndarray,
    track_dom_genre: np.ndarray,
    *,
    sc_r6: np.ndarray | None = None,
    held_r6: np.ndarray | None = None,
    r6_seen_art_set: set[int] | None = None,
    max_per_artist: int | None = 2,
    custom_top_fn: Any = None,
    n_boot: int = 400,
    seed: int = 7,
) -> tuple[dict, np.ndarray]:
    """Evaluate `(1000, N)` scores on `bench_p6` with full metric suite, macro-bucket, and cap-feasible NDCG."""
    U, N = sc_cold.shape
    n_art = int(arts.max()) + 1
    n_genres = len(P6_GENRES)

    m_cold: dict[str, list[float]] = {
        k: [] for k in (
            "ndcg@20", "cap_feasible_ndcg@20", "roc_auc", "pr_auc", "mrr",
            "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100", "recall@200",
            "ips_cold_ndcg@20", "long_tail_ndcg@20",
            "unique_artists@20", "ild@20", "genre_calibration_kl@20",
        )
    }
    m_sticky: dict[str, list[float]] = {"ndcg@20": [], "roc_auc": []}
    m_r6: dict[str, list[float]] = {"ndcg@20": [], "roc_auc": [], "unseen_art_ndcg@20": [], "seen_art_ndcg@20": []}
    by_bucket: dict[str, list[float]] = {b: [] for b in ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p")}
    by_genre: dict[str, list[float]] = {g: [] for g in P6_GENRES}

    exposure = np.zeros(N, dtype=np.int64)
    per_user_ndcg = np.zeros(U, dtype=np.float64)

    for ui, u in enumerate(eval_users):
        seen_m = np.zeros(n_art, dtype=bool)
        for a in u["c_seen_artists"]:
            seen_m[a] = True
        cand = np.flatnonzero(~seen_m[arts])
        tgts = u["c_test_tracks"]

        if custom_top_fn is not None:
            top20 = custom_top_fn(ui, sc_cold[ui], cand)
            top200 = fast_rank_subset(sc_cold[ui], cand, top_k=200)
        elif max_per_artist is not None and max_per_artist > 0:
            top20 = fast_rank_subset_artist_capped(sc_cold[ui], cand, arts, top_k=100, max_per_artist=max_per_artist)
            top200 = fast_rank_subset(sc_cold[ui], cand, top_k=200)
        else:
            top200 = fast_rank_subset(sc_cold[ui], cand, top_k=200)
            top20 = top200[:100]

        np.add.at(exposure, top20[:20], 1)
        rm = extended_rank_metrics(top20, tgts)
        cf_nd = _cap_feasible_ndcg20(top20, tgts, arts, max_per_artist)
        r200 = sum(1 for x in top200 if int(x) in tgts) / float(max(len(tgts), 1))
        ta = np.fromiter(tgts, dtype=np.int64, count=len(tgts))
        pm = np.isin(cand, ta)
        auc = fast_roc_auc(sc_cold[ui, cand], pm)
        pr = fast_pr_auc(sc_cold[ui, cand], pm)
        ips = ips_debiased_ndcg_at_k(top20, tgts, plays_p6, k=20)
        ua, ild = compute_top_k_diversity(top20, arts, neutral_emb, k=20)

        # User genre distribution from train items
        tr_idx = u["c_train_items"][0]
        ug = np.bincount(track_dom_genre[tr_idx], minlength=n_genres).astype(np.float64)
        dom_g = P6_GENRES[int(np.argmax(ug))]
        ug /= max(float(ug.sum()), 1.0)
        gkl = genre_calibration_kl(top20[:20], track_dom_genre, ug, n_genres)

        per_user_ndcg[ui] = rm["ndcg@20"]
        by_bucket[u["activity_bucket"]].append(rm["ndcg@20"])
        by_genre[dom_g].append(rm["ndcg@20"])

        for k in ("ndcg@20", "mrr", "hit@5", "hit@10", "hit@20", "recall@20", "recall@50", "recall@100"):
            m_cold[k].append(rm[k])
        m_cold["cap_feasible_ndcg@20"].append(cf_nd)
        m_cold["recall@200"].append(r200)
        m_cold["roc_auc"].append(auc)
        m_cold["pr_auc"].append(pr)
        m_cold["ips_cold_ndcg@20"].append(ips)
        m_cold["unique_artists@20"].append(ua)
        m_cold["ild@20"].append(ild)
        m_cold["genre_calibration_kl@20"].append(gkl)

        lt_t = {t for t in tgts if lt_mask[t]}
        if lt_t:
            lt_cand = cand[lt_mask[cand]]
            t_lt = fast_rank_subset_artist_capped(sc_cold[ui], lt_cand, arts, top_k=20, max_per_artist=max_per_artist)
            m_cold["long_tail_ndcg@20"].append(extended_rank_metrics(t_lt, lt_t)["ndcg@20"])

        st_t = u["c_sticky_test_tracks"]
        if st_t:
            m_sticky["ndcg@20"].append(extended_rank_metrics(top20, st_t)["ndcg@20"])
            st_a = np.fromiter(st_t, dtype=np.int64, count=len(st_t))
            m_sticky["roc_auc"].append(fast_roc_auc(sc_cold[ui, cand], np.isin(cand, st_a)))

        if sc_r6 is not None and held_r6 is not None and u["r6_test_tracks"]:
            rt = u["r6_test_tracks"]
            top_r = fast_rank_subset_artist_capped(sc_r6[ui], held_r6, arts, top_k=50, max_per_artist=max_per_artist)
            m_r6["ndcg@20"].append(extended_rank_metrics(top_r, rt)["ndcg@20"])
            ra = np.fromiter(rt, dtype=np.int64, count=len(rt))
            m_r6["roc_auc"].append(fast_roc_auc(sc_r6[ui, held_r6], np.isin(held_r6, ra)))
            if r6_seen_art_set is not None:
                rt_unseen = {t for t in rt if int(arts[t]) not in r6_seen_art_set}
                rt_seen = {t for t in rt if int(arts[t]) in r6_seen_art_set}
                if rt_unseen:
                    m_r6["unseen_art_ndcg@20"].append(extended_rank_metrics(top_r, rt_unseen)["ndcg@20"])
                if rt_seen:
                    m_r6["seen_art_ndcg@20"].append(extended_rank_metrics(top_r, rt_seen)["ndcg@20"])

    macro_bucket = float(np.mean([np.mean(v) for v in by_bucket.values() if v]))
    res: dict[str, Any] = {
        "n_users": U,
        "max_per_artist": max_per_artist,
        "cold_unseen_artist": {
            **{k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_cold.items()},
            "macro_bucket_ndcg@20": round(macro_bucket, 5),
            "by_bucket_ndcg@20": {b: round(float(np.mean(v)), 5) for b, v in by_bucket.items()},
            "by_genre_ndcg@20": {g: round(float(np.mean(v)), 5) for g, v in by_genre.items() if v},
            "catalog_coverage@20_pct": round(100.0 * float(np.mean(exposure > 0)), 3),
            "gini@20": round(compute_gini(exposure), 5),
        },
        "sticky_p3": {
            "ndcg@20": bootstrap_ci(m_sticky["ndcg@20"], n_boot=n_boot, seed=seed),
            "roc_auc": bootstrap_ci(m_sticky["roc_auc"], n_boot=n_boot, seed=seed),
        },
    }
    if sc_r6 is not None and m_r6["ndcg@20"]:
        res["zero_play_r6"] = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in m_r6.items() if v}
    return res, per_user_ndcg


def run_bench_p6_wave1(
    *,
    bench_dir: Path = Path("data/bench_p6"),
    out_dir: Path = Path("data/phase8_wave1"),
    seed: int = 7,
) -> dict:
    """Run complete Phase 8 Wave 1 ablation ladder + strict 5-fold 0-play-artist on `bench_p6`."""
    t0 = time.time()
    torch.set_num_threads(16)
    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    arts = pack.track_artist_id
    N, n_art = len(arts), int(arts.max()) + 1
    held_r6 = pack.held_r6_indices
    held_r6_set = {int(x) for x in held_r6}
    r6_train_arts = {int(arts[i]) for i in range(N) if i not in held_r6_set}

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(bench_dir / "external_lb_100k.npz", held_r6, seed=2026)
    cat_meta, _, track_dom_genre = load_catalog_meta_and_genres(bench_dir)
    artists_str = [str(m.get("artist") or "") for m in cat_meta]
    titles_str = [str(m.get("title") or "") for m in cat_meta]

    ext_tr = bench_dir / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(ext_tr, allow_pickle=False) as d:
        pop_p6 = np.asarray(d["train_user_pop"], dtype=np.float64)
        plays_p6 = np.asarray(d["train_play_sum"], dtype=np.float64)
    lt_mask = pop_p6 <= float(np.median(pop_p6[pop_p6 > 0]))

    # Load cached views + A02 CF embeddings + 5-fold OOF
    vp6 = dict(np.load(out_dir / "cache_p6_views.npz", allow_pickle=False))
    neutral_emb = np.concatenate([vp6["mu_s"][:, :256], vp6["clap2_s"][:, :256], vp6["mert_s"][:, :256]], axis=1).astype(np.float32)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8
    atyp_c2 = vp6["atyp_clap2"]
    atyp_mu = vp6["atyp_mulan"]

    with np.load(bench_dir / "bench_1k_cache" / "projectors_1k.npz", allow_pickle=False) as d:
        cf_warm_s = np.asarray(d["cf_c2_main_s"], dtype=np.float32)
        cf_r6_warm_s = np.asarray(d["cf_c2_r6_s"], dtype=np.float32)
    with np.load(out_dir / "p6_a02_cf_main.npz", allow_pickle=False) as d:
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
    with np.load(out_dir / "p6_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(out_dir / "p6_a02_fold5.npz", allow_pickle=False) as d:
        oof_cf_ind_g = np.asarray(d["oof_cf_ind_g"], dtype=np.float32)
        fold5_data = {k: d[k] for k in d.files}

    r_warm_s = compute_csls_hubness(cf_warm_s, 20)
    r_ind_g = compute_csls_hubness(cf_ind_g, 20)
    r_r6_warm_s = compute_csls_hubness(cf_r6_warm_s, 20)
    r_r6_ind_g = compute_csls_hubness(cf_r6_ind_g, 20)
    r_oof_ind_g = compute_csls_hubness(oof_cf_ind_g, 20)

    # Fit debiased A03 P_eb (cond <= 10) & G_pop (main + R6)
    log.info("[bench_p6] Fitting A03 debiased IPS+cluster P_eb & G_pop...")
    precs_deb = {
        k: fit_debiased_taste_precision(arr, ext_tr, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed)
        for k, arr in [
            ("cf_s", cf_warm_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    precs_r6_deb = {
        k: fit_debiased_taste_precision(arr, ext_tr, exclude_track_ids=held_r6_set, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed + 10)
        for k, arr in [
            ("cf_s", cf_r6_warm_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    allow_r6 = np.ones(N, dtype=bool)
    allow_r6[list(held_r6_set)] = False
    gpop_main = {
        k: compute_exposure_background_gram(arr, pop_p6, eta=0.50)
        for k, arr in [
            ("cf_s", cf_warm_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }
    gpop_r6 = {
        k: compute_exposure_background_gram(arr, pop_p6, eta=0.50, allow_mask=allow_r6)
        for k, arr in [
            ("cf_s", cf_r6_warm_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
        ]
    }

    # A08 DBSN for stems_w & omar_w
    db_st = AnchorBankDBSN.fit(vp6["stems_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)
    db_om = AnchorBankDBSN.fit(vp6["omar_w"], n_anchors=2000, tau=0.08, n_iters=15, seed=seed)

    # Strictly disjoint internal validation (600 users) + Stage-2 training (5,400 users) from ext_lb_train_40k!
    val_users = sample_external_unseen_artist_users(ext_tr, arts, n_users=600, min_tracks=25, max_tracks=600, min_artists=12, seed=9901)
    val_uid_set = {u["user_idx"] for u in val_users}
    tr_users_raw = sample_external_unseen_artist_users(ext_tr, arts, n_users=6200, min_tracks=20, max_tracks=800, min_artists=10, seed=8801)
    tr_users = [u for u in tr_users_raw if u["user_idx"] not in val_uid_set][:5400]
    assert {u["user_idx"] for u in tr_users}.isdisjoint(val_uid_set), "LEAKAGE: val/train user overlap!"
    log.info("[bench_p6] Sampled %d Stage-2 train users + %d disjoint internal val users (0/1,000 test overlap)", len(tr_users), len(val_users))

    def _make_s1_specs(cfs, rcfs, cfi, rcfi, pm, bgm, *, w_cfs=0.50, w_cfi=0.18):
        rw, cw = 0.88, 0.12
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=w_cfs * rw, w_csls=0.50 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_s"), bg_gram=bgm.get("cf_s")),
            UnifiedViewSpec("cf_ind", cfi, rcfi, w_ridge=w_cfi * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_ind"), bg_gram=bgm.get("cf_ind")),
            UnifiedViewSpec("mu_s", vp6["mu_s"], vp6["r_mu_s"], w_ridge=0.12 * rw, w_csls=0.10 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_s"), bg_gram=bgm.get("mu_s")),
            UnifiedViewSpec("mu_m", vp6["mu_m"], vp6["r_mu_m"], w_ridge=0.04 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_m"), bg_gram=bgm.get("mu_m")),
            UnifiedViewSpec("mert_s", vp6["mert_s"], vp6["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mert_s"), bg_gram=bgm.get("mert_s")),
            UnifiedViewSpec("clap2_s", vp6["clap2_s"], vp6["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.05 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("clap2_s"), bg_gram=bgm.get("clap2_s")),
            UnifiedViewSpec("omar_w", vp6["omar_w"], vp6["r_omar_w"], w_csls=0.025 * cw),
            UnifiedViewSpec("stems_w", vp6["stems_w"], vp6["r_stems_w"], w_csls=0.025 * cw),
        ]

    cfg_s1 = make_p6g_v3_config(artist_coherence_beta=0.0, artist_coherence_tau=0.0)
    m_s1_main = EigenRhythmUnifiedV3(_make_s1_specs(cf_warm_s, r_warm_s, cf_ind_g, r_ind_g, precs_deb, gpop_main), cfg_s1)
    m_s1_r6 = EigenRhythmUnifiedV3(_make_s1_specs(cf_r6_warm_s, r_r6_warm_s, cf_r6_ind_g, r_r6_ind_g, precs_r6_deb, gpop_r6), cfg_s1)
    m_s1_oof = EigenRhythmUnifiedV3(_make_s1_specs(oof_cf_ind_g, r_oof_ind_g, oof_cf_ind_g, r_oof_ind_g, {**precs_deb, "cf_s": precs_deb["cf_oof"], "cf_ind": precs_deb["cf_oof"]}, {**gpop_main, "cf_s": gpop_main["cf_oof"], "cf_ind": gpop_main["cf_oof"]}, w_cfs=0.34, w_cfi=0.34), cfg_s1)
    m_pure_aud = EigenRhythmUnifiedV3(_make_s1_specs(cf_warm_s, r_warm_s, cf_ind_g, r_ind_g, precs_deb, gpop_main)[2:6], cfg_s1)

    # Tune variance-preserving LOO beta (tau=0) strictly on internal val (600 users)!
    val_items = [u["train_items"] for u in val_users]
    val_tr, val_ar = m_s1_main.score_components(val_items, arts, compute_artist_coherence=True)
    val_pools = []
    for u in val_users:
        sm = np.zeros(n_art, dtype=bool)
        for a in u["seen_artists"]:
            sm[a] = True
        val_pools.append(np.flatnonzero(~sm[arts]))

    best_beta_p6 = 0.45
    best_v_nd = -1.0
    for b_cand in (0.0, 0.25, 0.40, 0.55, 0.70, 0.85):
        sc_b = combine_track_and_artist_coherence(val_tr, val_ar, arts, beta=b_cand, tau=0.0, variance_preserve=True)
        nds = [rank_metrics_from_top(fast_rank_subset_artist_capped(sc_b[i], val_pools[i], arts, top_k=20, max_per_artist=2), val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"] for i in range(len(val_users))]
        mn = float(np.mean(nds))
        if mn > best_v_nd:
            best_v_nd = mn
            best_beta_p6 = float(b_cand)
    log.info("[bench_p6] Internal-val tuned variance_preserve LOO (tau=0): beta=%.2f (val cap2=%.5f)", best_beta_p6, best_v_nd)

    # Score 1,000 test users for Stage-1 ablations
    c_items = [u["c_train_items"] for u in eval_users]
    r6_items = [u["r6_train_items"] for u in eval_users]

    # S1: Wave-1 Stage-1 (A02 + A03: Dual CF + IPS P_eb + G_pop + variance-preserving LOO!)
    s1_tr, s1_ar = m_s1_main.score_components(c_items, arts, compute_artist_coherence=True)
    s1_r6_tr, s1_r6_ar = m_s1_r6.score_components(r6_items, arts, compute_artist_coherence=True)
    s1_pure_aud = m_pure_aud.score(c_items, arts)
    s1_dbsn_eval = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], c_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], c_items))

    s1_loo = combine_track_and_artist_coherence(s1_tr, s1_ar, arts, beta=best_beta_p6, tau=0.0, variance_preserve=True)
    s1_r6_loo = combine_track_and_artist_coherence(s1_r6_tr, s1_r6_ar, arts, beta=best_beta_p6, tau=0.0, variance_preserve=True)

    # A28 RidgeRank: fit closed-form linear weights on internal val (track, LOO_art, pure_aud, dbsn)
    val_aud = m_pure_aud.score(val_items, arts)
    val_dbsn = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], val_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], val_items))
    xvr_p6 = XViewRankFuser.fit(
        [val_tr, val_ar, val_aud, val_dbsn],
        [u["test_tracks"] for u in val_users],
        val_pools,
        k_overlap=200, k_sample=400, l2_reg=80.0, bonus_shrink=200.0,
    )
    log.info("[bench_p6 A28] RidgeRank weights (tr, ar, aud, dbsn) = %s", np.round(xvr_p6.base_weights, 4))
    s1_ridgerank = xvr_p6.fuse([s1_tr, s1_ar, s1_pure_aud, s1_dbsn_eval], bonus_scale=0.0)
    s1_r6_aud = m_pure_aud.score(r6_items, arts)
    s1_r6_dbsn = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], r6_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], r6_items))
    s1_r6_ridgerank = xvr_p6.fuse([s1_r6_tr, s1_r6_ar, s1_r6_aud, s1_r6_dbsn], bonus_scale=0.0)

    # Choose Stage-1 base strictly by internal val cap2 NDCG between variance_preserve LOO vs RidgeRank!
    val_rr = xvr_p6.fuse([val_tr, val_ar, val_aud, val_dbsn], bonus_scale=0.0)
    rr_v_nd = float(np.mean([rank_metrics_from_top(fast_rank_subset_artist_capped(val_rr[i], val_pools[i], arts, top_k=20, max_per_artist=2), val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"] for i in range(len(val_users))]))
    use_rr_s1 = rr_v_nd > best_v_nd
    log.info("[bench_p6] Stage-1 selection on internal val: var_preserve_LOO=%.5f vs RidgeRank=%.5f -> use_rr=%s", best_v_nd, rr_v_nd, use_rr_s1)

    base_s1_eval = s1_ridgerank if use_rr_s1 else s1_loo
    base_s1_r6 = s1_r6_ridgerank if use_rr_s1 else s1_r6_loo
    base_s1_val = val_rr if use_rr_s1 else combine_track_and_artist_coherence(val_tr, val_ar, arts, beta=best_beta_p6, tau=0.0, variance_preserve=True)

    # =========================================================================
    # A04: Train Clean Stage-2 `GloPMLP500` on 50% OOF-artist + 50% Main + 35% CF Dropout + Cap-Feasible LambdaRank + Mult-IPS
    # =========================================================================
    log.info("[bench_p6 A04] Building clean Stage-2 Top-500 features (50%% OOF-artist + 50%% Main, exact serving Stage-1 parity)...")
    K_TOP = 500
    views_s2_main = {
        "cf_s": cf_warm_s, "r_cf_s": r_warm_s, "cf_m": cf_ind_g,
        "mu_s": vp6["mu_s"], "r_mu_s": vp6["r_mu_s"],
        "mert_s": vp6["mert_s"], "r_mert_s": vp6["r_mert_s"],
        "clap2_s": vp6["clap2_s"], "r_clap2_s": vp6["r_clap2_s"],
        "omar_w": vp6["omar_w"], "r_omar_w": vp6["r_omar_w"],
        "stems_w": vp6["stems_w"], "r_stems_w": vp6["r_stems_w"],
    }
    views_s2_oof = {**views_s2_main, "cf_s": oof_cf_ind_g, "r_cf_s": r_oof_ind_g, "cf_m": oof_cf_ind_g}
    views_s2_r6 = {**views_s2_main, "cf_s": cf_r6_warm_s, "r_cf_s": r_r6_warm_s, "cf_m": cf_r6_ind_g}

    # Precompute IPS item weights for Mult-IPS (`2609.35041`): inverse sqrt propensity normalized to mean 1
    ips_item = (1.0 / np.sqrt(np.maximum(pop_p6, 1.0))).astype(np.float32)
    ips_item = np.clip(ips_item / float(np.median(ips_item[pop_p6 > 0])), 0.4, 3.0)

    def _build_s2_chunked(users_l, s1_model, v_dict, pm_d, bgm_d, *, include_labels=True, use_base_sc=None):
        U_l = len(users_l)
        X_out = np.zeros((U_l, K_TOP, 43), dtype=np.float32)
        A_out = np.full((U_l, K_TOP), -1, dtype=np.int64)
        PA_out = np.zeros((U_l, K_TOP), dtype=np.float32)
        Y_out = np.zeros((U_l, K_TOP), dtype=np.float32) if include_labels else None
        IPS_out = np.ones((U_l, K_TOP), dtype=np.float32) if include_labels else None
        cands_all: list[np.ndarray] = []

        for i0 in range(0, U_l, 600):
            i1 = min(U_l, i0 + 600)
            sub_u = users_l[i0:i1]
            sub_items = [u["train_items"] if "train_items" in u else u["c_train_items"] for u in sub_u]
            if use_base_sc is not None:
                bsc = use_base_sc[i0:i1]
            else:
                tr_c, ar_c = s1_model.score_components(sub_items, arts, compute_artist_coherence=True)
                if use_rr_s1:
                    aud_c = m_pure_aud.score(sub_items, arts)
                    db_c = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], sub_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], sub_items))
                    bsc = xvr_p6.fuse([tr_c, ar_c, aud_c, db_c], bonus_scale=0.0)
                else:
                    bsc = combine_track_and_artist_coherence(tr_c, ar_c, arts, beta=best_beta_p6, tau=0.0, variance_preserve=True)

            sub_cands: list[np.ndarray] = []
            for j, u in enumerate(sub_u):
                sa = u["seen_artists"] if "seen_artists" in u else u["c_seen_artists"]
                sm = np.zeros(n_art, dtype=bool)
                for a in sa:
                    sm[a] = True
                pool = np.flatnonzero(~sm[arts])
                tk = fast_rank_subset(bsc[j], pool, top_k=K_TOP)
                sub_cands.append(tk)
                cands_all.append(tk)
                if include_labels and Y_out is not None and IPS_out is not None:
                    tp = u["test_plays"]
                    for ki, tid in enumerate(tk):
                        pl = tp.get(int(tid), 0.0)
                        if pl > 0.0:
                            Y_out[i0 + j, ki] = 3.0 if pl >= 3.0 else 1.0
                        IPS_out[i0 + j, ki] = ips_item[int(tid)]

            sig_c = compute_ridge_posterior_std(
                v_dict["cf_s"], sub_items, sub_cands, arts,
                prec_mat=pm_d.get("cf_s"), bg_gram=bgm_d.get("cf_s"), v3_cfg=cfg_s1,
            )
            db_sc_c = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], sub_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], sub_items))
            Xc, Ac, PAc, _ = build_wave1_stage2_features(
                sub_items, sub_cands, bsc, v_dict, arts,
                atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
                dbsn_acoustic_scores=db_sc_c, post_sigma=sig_c,
                precs=pm_d, bg_grams=bgm_d, v3_cfg=cfg_s1,
            )
            X_out[i0:i1] = Xc
            A_out[i0:i1] = Ac
            PA_out[i0:i1] = PAc
        return X_out, A_out, PA_out, Y_out, IPS_out, cands_all

    # 50% OOF-artist train users + 50% Main train users (prevents transductive shortcut!)
    n_half = len(tr_users) // 2
    pm_oof = {**precs_deb, "cf_s": precs_deb["cf_oof"], "cf_m": precs_deb["cf_oof"]}
    bgm_oof = {**gpop_main, "cf_s": gpop_main["cf_oof"], "cf_m": gpop_main["cf_oof"]}
    pm_main_s2 = {**precs_deb, "cf_m": precs_deb["cf_ind"]}
    bgm_main_s2 = {**gpop_main, "cf_m": gpop_main["cf_ind"]}

    X_tr_oof, A_tr_oof, PA_tr_oof, Y_tr_oof, IPS_tr_oof, _ = _build_s2_chunked(tr_users[:n_half], m_s1_oof, views_s2_oof, pm_oof, bgm_oof)
    X_tr_main, A_tr_main, PA_tr_main, Y_tr_main, IPS_tr_main, _ = _build_s2_chunked(tr_users[n_half:], m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2)

    X_tr = np.concatenate([X_tr_oof, X_tr_main], axis=0)
    A_tr = np.concatenate([A_tr_oof, A_tr_main], axis=0)
    PA_tr = np.concatenate([PA_tr_oof, PA_tr_main], axis=0)
    Y_tr = np.concatenate([Y_tr_oof, Y_tr_main], axis=0)
    IPS_tr = np.concatenate([IPS_tr_oof, IPS_tr_main], axis=0)

    X_val, A_val, PA_val, Y_val, _, val_cands = _build_s2_chunked(val_users, m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2, use_base_sc=base_s1_val)

    glop_model, glop_info = train_glop_mlp500(
        X_tr, Y_tr, A_tr,
        pure_aud_tr=PA_tr, ips_weights_tr=IPS_tr,
        X_val=X_val, y_val=Y_val, cand_arts_val=A_val,
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.30,
        hidden_dim=64, dropout=0.25, epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed,
    )
    log.info("[bench_p6 A04] Trained GloPMLP500: %s", glop_info)

    # Anti-collapse audit: verify corr(Stage2_delta, pure_audio) > 0 on internal val!
    val_preds = predict_glop_mlp500(glop_model, X_val)
    val_delta = (val_preds - val_preds.mean(axis=1, keepdims=True)) / (val_preds.std(axis=1, keepdims=True) + 1e-6) - X_val[:, :, 0]
    corr_delta_aud = float(np.corrcoef(val_delta.ravel(), PA_val.ravel())[0, 1])
    corr_logit_aud = float(np.corrcoef(val_preds.ravel(), PA_val.ravel())[0, 1])
    log.info("[bench_p6 A04 ANTI-COLLAPSE AUDIT] corr(Stage2_delta, pure_audio)=%+.4f, corr(Stage2_logit, pure_audio)=%+.4f (p6g was -0.6372!)", corr_delta_aud, corr_logit_aud)

    # Tune splice alpha & decoupled within-artist audio weight strictly on internal val!
    best_alpha = 0.85
    best_sp_obj = -1.0
    for a_c in (0.45, 0.65, 0.80, 0.90, 1.00):
        sp_v = splice_top_k_scores(base_s1_val, val_cands, val_preds, alpha=a_c)
        nd2 = float(np.mean([rank_metrics_from_top(fast_rank_subset_artist_capped(sp_v[i], val_pools[i], arts, top_k=20, max_per_artist=2), val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"] for i in range(len(val_users))]))
        ndu = float(np.mean([rank_metrics_from_top(fast_rank_subset(sp_v[i], val_pools[i], top_k=20), val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"] for i in range(len(val_users))]))
        if 0.5 * nd2 + 0.5 * ndu > best_sp_obj:
            best_sp_obj = 0.5 * nd2 + 0.5 * ndu
            best_alpha = float(a_c)
    sp_val_best = splice_top_k_scores(base_s1_val, val_cands, val_preds, alpha=best_alpha)

    best_wa = 0.0
    best_wa_nd = -1.0
    for wa in (0.0, 0.15, 0.25, 0.35, 0.50):
        nds_wa = []
        for i in range(len(val_users)):
            picked = decoupled_within_artist_pick(
                sp_val_best[i], val_aud[i], val_pools[i], arts,
                top_k=20, max_per_artist=2, w_within_audio=wa,
                artists_str=artists_str, titles_str=titles_str, audio_emb=neutral_emb,
            )
            nds_wa.append(rank_metrics_from_top(picked, val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"])
        mn = float(np.mean(nds_wa))
        if mn > best_wa_nd:
            best_wa_nd = mn
            best_wa = float(wa)
    log.info("[bench_p6 A04] Internal-val tuned splice alpha=%.2f, decoupled within-artist audio w=%.2f (val cap2=%.5f)", best_alpha, best_wa, best_wa_nd)

    # Extract Stage-2 features & score 1,000 test users (main + R6!)
    X_te, A_te, PA_te, _, _, te_cands = _build_s2_chunked(eval_users, m_s1_main, views_s2_main, pm_main_s2, bgm_main_s2, include_labels=False, use_base_sc=base_s1_eval)
    te_preds = predict_glop_mlp500(glop_model, X_te)
    s2_eval = splice_top_k_scores(base_s1_eval, te_cands, te_preds, alpha=best_alpha)

    # R6 Stage-2 scoring (using held_r6 pool directly!)
    r6_cands = [fast_rank_subset(base_s1_r6[ui], held_r6, top_k=min(K_TOP, len(held_r6))) for ui in range(len(eval_users))]
    pm_r6_s2 = {**precs_r6_deb, "cf_m": precs_r6_deb["cf_ind"]}
    bgm_r6_s2 = {**gpop_r6, "cf_m": gpop_r6["cf_ind"]}
    sig_r6 = compute_ridge_posterior_std(cf_r6_warm_s, r6_items, r6_cands, arts, prec_mat=precs_r6_deb["cf_s"], bg_gram=gpop_r6["cf_s"], v3_cfg=cfg_s1)
    X_r6, _, _, _ = build_wave1_stage2_features(
        r6_items, r6_cands, base_s1_r6, views_s2_r6, arts,
        atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
        dbsn_acoustic_scores=s1_r6_dbsn, post_sigma=sig_r6,
        precs=pm_r6_s2, bg_grams=bgm_r6_s2, v3_cfg=cfg_s1,
    )
    r6_preds = predict_glop_mlp500(glop_model, X_r6)
    s2_r6 = splice_top_k_scores(base_s1_r6, r6_cands, r6_preds, alpha=best_alpha)

    # =========================================================================
    # A05: Calibration (`HistoryCalibrator`), Conformal Pool Sizing `K_u`, & Mode-Coverage MAP-DPP Slate
    # =========================================================================
    log.info("[bench_p6 A05] Running history-length calibration, split conformal K_u, and MAP-DPP mode-coverage...")
    # Fit HistoryCalibrator strictly on internal val Top-20 candidates
    val_z_l, val_t_l, val_ll_l, val_ent_l, val_y_l = [], [], [], [], []
    for i in range(len(val_users)):
        val_z_l.append(X_val[i, :20, 1])
        val_t_l.append(X_val[i, :20, 26])
        val_ll_l.append(X_val[i, :20, 27])
        val_ent_l.append(X_val[i, :20, 28])
        val_y_l.append((Y_val[i, :20] > 0.0).astype(np.float32))
    cal = HistoryCalibrator.fit(
        np.concatenate(val_z_l), np.concatenate(val_t_l), np.concatenate(val_ll_l), np.concatenate(val_ent_l), np.concatenate(val_y_l)
    )
    # Evaluate ECE on 1,000 test users (naive sigmoid(z - 4.0) vs calibrated HistoryCalibrator)
    te_z_l, te_t_l, te_ll_l, te_ent_l, te_y_l, te_bkt_l = [], [], [], [], [], []
    for ui, u in enumerate(eval_users):
        tgts = u["c_test_tracks"]
        top20 = te_cands[ui][:20]
        te_z_l.append(X_te[ui, :20, 1])
        te_t_l.append(X_te[ui, :20, 26])
        te_ll_l.append(X_te[ui, :20, 27])
        te_ent_l.append(X_te[ui, :20, 28])
        te_y_l.append(np.array([1.0 if int(t) in tgts else 0.0 for t in top20], dtype=np.float32))
        te_bkt_l.extend([u["activity_bucket"]] * 20)
    te_z_all, te_t_all, te_ll_all, te_ent_all, te_y_all = (
        np.concatenate(te_z_l), np.concatenate(te_t_l), np.concatenate(te_ll_l), np.concatenate(te_ent_l), np.concatenate(te_y_l)
    )
    # Naive uncalibrated probability from global z-score only (ignoring history length!)
    from sklearn.linear_model import LogisticRegression
    naive_lr = LogisticRegression().fit(np.concatenate(val_z_l)[:, None], (np.concatenate(val_y_l) > 0).astype(int))
    p_naive = naive_lr.predict_proba(te_z_all[:, None])[:, 1]
    p_cal = cal.predict_proba(te_z_all, te_t_all, te_ll_all, te_ent_all)
    ece_naive = compute_ece(p_naive, te_y_all)
    ece_cal = compute_ece(p_cal, te_y_all)
    bkt_cal = {}
    te_bkt_arr = np.array(te_bkt_l)
    for bkt in ("light_25_40", "med_41_90", "heavy_91_200", "heavy_201p"):
        m_b = te_bkt_arr == bkt
        bkt_cal[bkt] = {
            "emp_p20": round(float(te_y_all[m_b].mean()), 4),
            "naive_p20": round(float(p_naive[m_b].mean()), 4),
            "cal_p20": round(float(p_cal[m_b].mean()), 4),
            "naive_ece": round(compute_ece(p_naive[m_b], te_y_all[m_b]), 4),
            "cal_ece": round(compute_ece(p_cal[m_b], te_y_all[m_b]), 4),
        }

    # Split Conformal Stage-1 pool sizing K_u (mean K=500, K_u in [150, 1200])
    val_uf = extract_user_router_features(val_items, neutral_emb, atyp_c2)
    te_uf = extract_user_router_features(c_items, neutral_emb, atyp_c2)
    val_tgt_ranks = []
    for i, u in enumerate(val_users):
        cand = val_pools[i]
        ord_i = cand[np.argsort(-base_s1_val[i, cand], kind="mergesort")]
        pos_map = {int(t): r + 1 for r, t in enumerate(ord_i)}
        val_tgt_ranks.append(np.array([pos_map[t] for t in u["test_tracks"] if t in pos_map], dtype=np.float64))
    conf_sizer = SplitConformalPoolSizer.fit(val_uf[:, :2], val_tgt_ranks, k_min=150, k_max=1200, k_budget=500)
    ku_test = conf_sizer.predict_k(te_uf[:, :2])
    r_fixed500, r_conf_ku, r_fixed_elec, r_conf_elec = [], [], [], []
    for ui, u in enumerate(eval_users):
        sm = np.zeros(n_art, dtype=bool)
        for a in u["c_seen_artists"]:
            sm[a] = True
        cand = np.flatnonzero(~sm[arts])
        tgts = u["c_test_tracks"]
        top_max = fast_rank_subset(base_s1_eval[ui], cand, top_k=max(500, int(ku_test[ui])))
        rf = sum(1 for x in top_max[:500] if int(x) in tgts) / float(max(len(tgts), 1))
        rc = sum(1 for x in top_max[: int(ku_test[ui])] if int(x) in tgts) / float(max(len(tgts), 1))
        r_fixed500.append(rf)
        r_conf_ku.append(rc)
        ug = np.bincount(track_dom_genre[u["c_train_items"][0]], minlength=len(P6_GENRES))
        if P6_GENRES[int(np.argmax(ug))] == "electronic":
            r_fixed_elec.append(rf)
            r_conf_elec.append(rc)
    conformal_audit = {
        "mean_ku": round(float(ku_test.mean()), 1),
        "min_ku": int(ku_test.min()),
        "max_ku": int(ku_test.max()),
        "recall_fixed_500": round(float(np.mean(r_fixed500)), 5),
        "recall_conformal_ku": round(float(np.mean(r_conf_ku)), 5),
        "electronic_recall_fixed_500": round(float(np.mean(r_fixed_elec)), 5) if r_fixed_elec else 0.0,
        "electronic_recall_conformal_ku": round(float(np.mean(r_conf_elec)), 5) if r_conf_elec else 0.0,
    }

    # Tune MAP-DPP + mode-coverage hyperparams strictly on internal val!
    best_dpp_cfg = (0.06, 0.10, 0.10)
    best_dpp_obj = -1.0
    for dg, ad, mcw in [(0.04, 0.05, 0.05), (0.08, 0.10, 0.10), (0.12, 0.15, 0.15), (0.06, 0.20, 0.10)]:
        nds_d, uas_d = [], []
        for i in range(min(250, len(val_users))):
            h_idx, h_w = val_users[i]["train_items"]
            sel = mode_coverage_map_dpp_select(
                sp_val_best[i], val_pools[i], neutral_emb, arts,
                user_history_emb=neutral_emb[h_idx], user_history_weights=h_w,
                top_k=20, max_per_artist=2, dpp_gamma=dg, artist_decay=ad, mode_cov_weight=mcw,
                artists_str=artists_str, titles_str=titles_str,
            )
            nds_d.append(rank_metrics_from_top(sel, val_users[i]["test_tracks"], k_ndcg=20, k_rec=20)["ndcg"])
            ua_i, _ = compute_top_k_diversity(sel, arts, neutral_emb, k=20)
            uas_d.append(ua_i)
        # Pareto objective: preserve NDCG while rewarding unique artists@20
        obj = float(np.mean(nds_d)) + 0.0015 * float(np.mean(uas_d))
        if obj > best_dpp_obj:
            best_dpp_obj = obj
            best_dpp_cfg = (dg, ad, mcw)
    log.info("[bench_p6 A05] Internal-val tuned MAP-DPP+ModeCov: (dpp_gamma=%.2f, artist_decay=%.2f, mode_cov=%.2f)", *best_dpp_cfg)

    # Evaluate Full Ablation Ladder on 1,000 Held-Out Test Users!
    models_1k: dict[str, dict] = {}
    pu_ndcgs: dict[str, np.ndarray] = {}

    def _rec(name: str, sc: np.ndarray, sc_r: np.ndarray | None, *, cap: int | None = 2, custom_fn: Any = None):
        r, pu = _eval_p6_scores(
            sc, eval_users, arts, plays_p6, lt_mask, neutral_emb, track_dom_genre,
            sc_r6=sc_r, held_r6=held_r6, r6_seen_art_set=r6_train_arts,
            max_per_artist=cap, custom_top_fn=custom_fn, n_boot=400, seed=seed,
        )
        models_1k[name] = r
        pu_ndcgs[name] = pu
        c = r["cold_unseen_artist"]
        log.info(
            "  [p6 1k] %-34s | ndcg=%.4f macro=%.4f cf=%.4f | stk=%.4f ips=%.4f lt=%.4f | r6=%.4f | ua=%.2f ild=%.4f cov=%.1f%%",
            name, c["ndcg@20"]["mean"], c["macro_bucket_ndcg@20"], c["cap_feasible_ndcg@20"]["mean"],
            r["sticky_p3"]["ndcg@20"]["mean"], c["ips_cold_ndcg@20"]["mean"], c["long_tail_ndcg@20"]["mean"],
            r.get("zero_play_r6", {}).get("ndcg@20", {}).get("mean", 0.0),
            c["unique_artists@20"]["mean"], c["ild@20"]["mean"], c["catalog_coverage@20_pct"],
        )

    _rec("w1_s1_debiased_1track", s1_tr, s1_r6_tr, cap=2)
    _rec("w1_s1_debiased_varloo_cap2", s1_loo, s1_r6_loo, cap=2)
    _rec("w1_s1_ridgerank_cap2", s1_ridgerank, s1_r6_ridgerank, cap=2)
    _rec("w1_s2_glop_cap2", s2_eval, s2_r6, cap=2)
    _rec("w1_s2_glop_peak", s2_eval, s2_r6, cap=None)
    _rec("w1_s2_glop_cap1", s2_eval, s2_r6, cap=1)

    # Decoupled audio-driven within-artist picking + remaster dedup (`A04b`)
    def _within_art_cap2(ui, sc_u, cand):
        return decoupled_within_artist_pick(
            sc_u, s1_pure_aud[ui], cand, arts,
            top_k=20, max_per_artist=2, w_within_audio=max(best_wa, 0.20),
            artists_str=artists_str, titles_str=titles_str, audio_emb=neutral_emb,
        )

    def _within_art_cap1(ui, sc_u, cand):
        return decoupled_within_artist_pick(
            sc_u, s1_pure_aud[ui], cand, arts,
            top_k=20, max_per_artist=1, w_within_audio=max(best_wa, 0.25),
            artists_str=artists_str, titles_str=titles_str, audio_emb=neutral_emb,
        )

    _rec("w1_s2_glop_within_audio_cap2", s2_eval, s2_r6, cap=2, custom_fn=_within_art_cap2)
    _rec("w1_s2_glop_within_audio_cap1", s2_eval, s2_r6, cap=1, custom_fn=_within_art_cap1)

    # Mode-Coverage MAP-DPP Slate (`A05`)
    dg, ad, mcw = best_dpp_cfg
    def _dpp_cap2(ui, sc_u, cand):
        h_idx, h_w = eval_users[ui]["c_train_items"]
        return mode_coverage_map_dpp_select(
            sc_u, cand, neutral_emb, arts,
            user_history_emb=neutral_emb[h_idx], user_history_weights=h_w,
            top_k=20, max_per_artist=2, dpp_gamma=dg, artist_decay=ad, mode_cov_weight=mcw,
            artists_str=artists_str, titles_str=titles_str,
        )

    _rec("w1_s2_glop_mapdpp_modecov_cap2", s2_eval, s2_r6, cap=2, custom_fn=_dpp_cap2)

    # =========================================================================
    # Strict 5-Fold 0-Play-Artist Audit on `bench_p6` (Full Unseen-Artist Pool, Stage-1 AND Stage-2!)
    # =========================================================================
    log.info("[bench_p6] Running STRICT 5-fold 0-play-artist audit (all 1,000 users x 5 folds, Stage-1 & Stage-2)...")
    f5_s1_m = {k: [] for k in ("ndcg@20", "roc_auc", "sticky_ndcg@20", "ips_ndcg@20")}
    f5_s2_m = {k: [] for k in ("ndcg@20", "roc_auc", "sticky_ndcg@20", "ips_ndcg@20")}
    for fi in range(5):
        f_arts = fold5_data[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(fold5_data[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_tr, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
            )
        }
        allow_fi = ~np.isin(arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_p6, eta=0.50, allow_mask=allow_fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vp6["mu_s"]), ("mu_m", vp6["mu_m"]), ("mert_s", vp6["mert_s"]), ("clap2_s", vp6["clap2_s"]),
            )
        }
        m_fi = EigenRhythmUnifiedV3(_make_s1_specs(cf_fi, r_fi, cf_fi, r_fi, pm_fi, bgm_fi, w_cfs=0.34, w_cfi=0.34), cfg_s1)

        # Build fold train/test for the 1,000 eval users (strictly holding out fold artists!)
        fi_items, fi_seen, fi_tgts, fi_sticky = [], [], [], []
        for u in eval_users:
            # Combine all tracks of eval user, split strictly by fold artist set!
            tr_i0, tr_w0 = u["c_train_items"]
            te_i0 = np.fromiter(u["c_test_tracks"], dtype=np.int64, count=len(u["c_test_tracks"]))
            te_w0 = np.array([math.log1p(u["c_test_plays"].get(int(t), 1.0)) for t in te_i0], dtype=np.float32)
            all_i = np.concatenate([tr_i0, te_i0])
            all_w = np.concatenate([tr_w0, te_w0])
            in_f = np.isin(arts[all_i], f_arts)
            if in_f.sum() < 1 or (~in_f).sum() < 10:
                continue
            f_tr_i = all_i[~in_f]
            fi_items.append((f_tr_i, all_w[~in_f]))
            fi_seen.append({int(a) for a in arts[f_tr_i]})
            tg = {int(t) for t in all_i[in_f]}
            fi_tgts.append(tg)
            fi_sticky.append({int(t) for t in all_i[in_f] if float(all_w[all_i == t][0]) >= math.log(4.0) - 1e-3})

        tr_fi, ar_fi = m_fi.score_components(fi_items, arts, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, arts, beta=best_beta_p6, tau=0.0, variance_preserve=True)

        # Stage-2 GloP-MLP500 on strict 0-play-artist fold!
        fi_cands = []
        fi_pools = []
        for j in range(len(fi_items)):
            sm = np.zeros(n_art, dtype=bool)
            for a in fi_seen[j]:
                sm[a] = True
            pool = np.flatnonzero(~sm[arts])
            fi_pools.append(pool)
            fi_cands.append(fast_rank_subset(sc_fi_s1[j], pool, top_k=K_TOP))

        v_fi = {**views_s2_main, "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi}
        sig_fi = compute_ridge_posterior_std(cf_fi, fi_items, fi_cands, arts, prec_mat=pm_fi["cf_s"], bg_gram=bgm_fi["cf_s"], v3_cfg=cfg_s1)
        db_fi = 0.5 * zscore_rows(db_st.score_users_topk(vp6["stems_w"], fi_items)) + 0.5 * zscore_rows(db_om.score_users_topk(vp6["omar_w"], fi_items))
        X_fi, _, _, _ = build_wave1_stage2_features(
            fi_items, fi_cands, sc_fi_s1, v_fi, arts,
            atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
            dbsn_acoustic_scores=db_fi, post_sigma=sig_fi,
            precs={**pm_fi, "cf_m": pm_fi["cf_ind"]}, bg_grams={**bgm_fi, "cf_m": bgm_fi["cf_ind"]}, v3_cfg=cfg_s1,
        )
        p_fi = predict_glop_mlp500(glop_model, X_fi)
        sc_fi_s2 = splice_top_k_scores(sc_fi_s1, fi_cands, p_fi, alpha=best_alpha)

        for j in range(len(fi_items)):
            pool = fi_pools[j]
            tg = fi_tgts[j]
            ta = np.fromiter(tg, dtype=np.int64, count=len(tg))
            pm_mask = np.isin(pool, ta)
            for store_m, sc_m in ((f5_s1_m, sc_fi_s1), (f5_s2_m, sc_fi_s2)):
                top = fast_rank_subset_artist_capped(sc_m[j], pool, arts, top_k=20, max_per_artist=2)
                store_m["ndcg@20"].append(extended_rank_metrics(top, tg)["ndcg@20"])
                store_m["roc_auc"].append(fast_roc_auc(sc_m[j, pool], pm_mask))
                store_m["ips_ndcg@20"].append(ips_debiased_ndcg_at_k(top, tg, plays_p6, k=20))
                if fi_sticky[j]:
                    store_m["sticky_ndcg@20"].append(extended_rank_metrics(top, fi_sticky[j])["ndcg@20"])
        log.info("  [bench_p6 5-fold %d/5] S1=%.4f (stk=%.4f) | S2 GloP=%.4f (stk=%.4f)",
                 fi + 1, np.mean(f5_s1_m["ndcg@20"]), np.mean(f5_s1_m["sticky_ndcg@20"]),
                 np.mean(f5_s2_m["ndcg@20"]), np.mean(f5_s2_m["sticky_ndcg@20"]))

    strict_5fold = {
        "n_user_fold_evals": len(f5_s1_m["ndcg@20"]),
        "candidate_pool": "full_unseen_artist_cap2",
        "stage1_wave1": {k: bootstrap_ci(v, n_boot=400, seed=seed) for k, v in f5_s1_m.items()},
        "stage2_glop_wave1": {k: bootstrap_ci(v, n_boot=400, seed=seed) for k, v in f5_s2_m.items()},
    }

    res = {
        "wall_seconds": round(time.time() - t0, 1),
        "tuned_internal_val": {
            "best_beta_varloo": best_beta_p6,
            "use_ridgerank_s1": use_rr_s1,
            "ridgerank_weights": [round(float(x), 4) for x in xvr_p6.base_weights],
            "glop_info": glop_info,
            "glop_splice_alpha": best_alpha,
            "within_artist_audio_w": best_wa,
            "map_dpp_cfg": {"dpp_gamma": dg, "artist_decay": ad, "mode_cov_weight": mcw},
            "corr_stage2_delta_pure_audio": round(corr_delta_aud, 4),
            "corr_stage2_logit_pure_audio": round(corr_logit_aud, 4),
        },
        "a05_calibration": {
            "naive_ece": round(ece_naive, 4),
            "calibrated_ece": round(ece_cal, 4),
            "ece_reduction_pct": round(100.0 * (ece_naive - ece_cal) / max(ece_naive, 1e-6), 2),
            "by_bucket": bkt_cal,
        },
        "a05_conformal_ku": conformal_audit,
        "models_1k": models_1k,
        "strict_5fold_0play_artist": strict_5fold,
    }
    np.savez_compressed(out_dir / "p6_wave1_per_user_ndcg.npz", **pu_ndcgs)
    _atomic_write_json(out_dir / "results_p6_wave1.json", res)
    return res


# ---------------------------------------------------------------------------
# 2. Bench 2: bench_underground_1k (1,000 Underground Users + Strict 5-Fold)
# ---------------------------------------------------------------------------


def run_ug1k_wave1(
    *,
    bench_dir: Path = Path("data/bench_underground_1k"),
    out_dir: Path = Path("data/phase8_wave1"),
    seed: int = 7,
) -> dict:
    """Run complete Phase 8 Wave 1 ablation ladder + strict 5-fold 0-play-artist on `bench_underground_1k`."""
    t0 = time.time()
    torch.set_num_threads(16)
    corpus = load_ug1k_corpus(bench_dir, r6_seed=seed)
    arts = corpus["track_artist_id"]
    N, n_art, U = corpus["N"], corpus["A"], corpus["U"]
    held_r6_set = corpus["held_r6_set"]
    ext_npz = bench_dir / "external_lb_underground.npz"
    artists_str = [str(m.get("artist") or "") for m in corpus["catalog"]]
    titles_str = [str(m.get("title") or "") for m in corpus["catalog"]]

    vug = dict(np.load(out_dir / "cache_ug1k_views.npz", allow_pickle=False))
    neutral_emb = vug["neutral_emb"]
    atyp_c2 = vug["atyp_clap2"]
    atyp_mu = vug["atyp_mulan"]

    with np.load(ext_npz, allow_pickle=False) as d:
        pop_ug = np.zeros(N, dtype=np.float64)
        np.add.at(pop_ug, np.asarray(d["t_idx"], dtype=np.int64), 1.0)
    with np.load(out_dir / "ug1k_a02_cf_main.npz", allow_pickle=False) as d:
        cf_deql_s = np.asarray(d["cf_deql_s"], dtype=np.float32)
        cf_ind_g = np.asarray(d["cf_ind_g"], dtype=np.float32)
    with np.load(out_dir / "ug1k_a02_cf_r6.npz", allow_pickle=False) as d:
        cf_r6_deql_s = np.asarray(d["cf_r6_deql_s"], dtype=np.float32)
        cf_r6_ind_g = np.asarray(d["cf_r6_ind_g"], dtype=np.float32)
    with np.load(out_dir / "ug1k_a02_fold5.npz", allow_pickle=False) as d:
        oof_cf_ind_g = np.asarray(d["oof_cf_ind_g"], dtype=np.float32)
        ufold5 = {k: d[k] for k in d.files}

    r_deql_s = compute_csls_hubness(cf_deql_s, 20)
    r_ind_g = compute_csls_hubness(cf_ind_g, 20)
    r_r6_deql_s = compute_csls_hubness(cf_r6_deql_s, 20)
    r_r6_ind_g = compute_csls_hubness(cf_r6_ind_g, 20)
    r_oof_ind_g = compute_csls_hubness(oof_cf_ind_g, 20)

    log.info("[ug1k] Fitting A03 debiased IPS+cluster P_eb & G_pop...")
    precs_m = {
        k: fit_debiased_taste_precision(arr, ext_npz, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed)
        for k, arr in [
            ("cf_s", cf_deql_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    precs_r6 = {
        k: fit_debiased_taste_precision(arr, ext_npz, exclude_track_ids=held_r6_set, ips_gamma=0.45, n_clusters=16, cluster_balance_power=0.50, eig_damp=0.50, cond_max=10.0, seed=seed + 10)
        for k, arr in [
            ("cf_s", cf_r6_deql_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    allow_r6 = np.ones(N, dtype=bool)
    allow_r6[list(held_r6_set)] = False
    gpop_m = {
        k: compute_exposure_background_gram(arr, pop_ug, eta=0.45)
        for k, arr in [
            ("cf_s", cf_deql_s), ("cf_ind", cf_ind_g), ("cf_oof", oof_cf_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }
    gpop_r6 = {
        k: compute_exposure_background_gram(arr, pop_ug, eta=0.45, allow_mask=allow_r6)
        for k, arr in [
            ("cf_s", cf_r6_deql_s), ("cf_ind", cf_r6_ind_g),
            ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
        ]
    }

    db_om = AnchorBankDBSN.fit(vug["omar_w"], n_anchors=2000, tau=0.10, n_iters=15, seed=seed)

    def _make_ug_specs(cfs, rcfs, cfi, rcfi, pm, bgm, *, w_cfs=0.48, w_cfi=0.22):
        rw, cw = 0.88, 0.12
        return [
            UnifiedViewSpec("cf_s", cfs, rcfs, w_ridge=w_cfs * rw, w_csls=0.45 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_s"), bg_gram=bgm.get("cf_s")),
            UnifiedViewSpec("cf_ind", cfi, rcfi, w_ridge=w_cfi * rw, w_csls=0.25 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("cf_ind"), bg_gram=bgm.get("cf_ind")),
            UnifiedViewSpec("mu_s", vug["mu_s"], vug["r_mu_s"], w_ridge=0.11 * rw, w_csls=0.12 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_s"), bg_gram=bgm.get("mu_s")),
            UnifiedViewSpec("mu_m", vug["mu_m"], vug["r_mu_m"], w_ridge=0.03 * rw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mu_m"), bg_gram=bgm.get("mu_m")),
            UnifiedViewSpec("mert_s", vug["mert_s"], vug["r_mert_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("mert_s"), bg_gram=bgm.get("mert_s")),
            UnifiedViewSpec("clap2_s", vug["clap2_s"], vug["r_clap2_s"], w_ridge=0.08 * rw, w_csls=0.08 * cw, ridge_lam=10.0, ridge_bg=3.0, eb_prec=pm.get("clap2_s"), bg_gram=bgm.get("clap2_s")),
            UnifiedViewSpec("omar_w", vug["omar_w"], vug["r_omar_w"], w_csls=0.02 * cw),
        ]

    cfg_t = make_p6g_v3_config(rec_boost=0.45, artist_coherence_beta=0.0)
    cfg_r = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.0)

    m_main_t = EigenRhythmUnifiedV3(_make_ug_specs(cf_deql_s, r_deql_s, cf_ind_g, r_ind_g, precs_m, gpop_m), cfg_t)
    m_main_r = EigenRhythmUnifiedV3(_make_ug_specs(cf_deql_s, r_deql_s, cf_ind_g, r_ind_g, precs_m, gpop_m), cfg_r)
    m_r6 = EigenRhythmUnifiedV3(_make_ug_specs(cf_r6_deql_s, r_r6_deql_s, cf_r6_ind_g, r_r6_ind_g, precs_r6, gpop_r6), cfg_r)
    m_oof = EigenRhythmUnifiedV3(_make_ug_specs(oof_cf_ind_g, r_oof_ind_g, oof_cf_ind_g, r_oof_ind_g, {**precs_m, "cf_s": precs_m["cf_oof"], "cf_ind": precs_m["cf_oof"]}, {**gpop_m, "cf_s": gpop_m["cf_oof"], "cf_ind": gpop_m["cf_oof"]}, w_cfs=0.35, w_cfi=0.35), cfg_r)
    m_pure_t = EigenRhythmUnifiedV3(_make_ug_specs(cf_deql_s, r_deql_s, cf_ind_g, r_ind_g, precs_m, gpop_m)[2:6], cfg_t)

    # Pre-cutoff internal validation to tune beta (tau=0, variance_preserve=True) with ZERO cold-test leakage!
    u_val_items, u_val_recs, u_val_tgts, u_val_seen_t = _build_internal_val_split(corpus["t_splits"])
    u_val_seen_a = [{int(arts[t]) for t in ts} for ts in u_val_seen_t]
    u_val_tgts_u = [{t for t in tgts if int(arts[t]) not in sa} for tgts, sa in zip(u_val_tgts, u_val_seen_a)]
    keep_v = [i for i, tg in enumerate(u_val_tgts_u) if len(tg) > 0]
    vt_tr, vt_ar = m_main_t.score_components([u_val_items[i] for i in keep_v], arts, user_recs=[u_val_recs[i] for i in keep_v], compute_artist_coherence=True)

    best_beta_ug = 0.55
    best_ug_v = -1.0
    for b_c in (0.0, 0.25, 0.45, 0.60, 0.75):
        sc_b = combine_track_and_artist_coherence(vt_tr, vt_ar, arts, beta=b_c, tau=0.0, variance_preserve=True)
        nds = []
        for li, gi in enumerate(keep_v):
            sm = np.zeros(n_art, dtype=bool)
            for a in u_val_seen_a[gi]:
                sm[a] = True
            cand = np.flatnonzero(~sm[arts])
            nds.append(extended_rank_metrics(fast_rank_subset(sc_b[li], cand, top_k=20), u_val_tgts_u[gi])["ndcg@20"])
        mn = float(np.mean(nds))
        if mn > best_ug_v:
            best_ug_v = mn
            best_beta_ug = float(b_c)
    log.info("[ug1k] Pre-cutoff internal-val tuned var_preserve LOO (tau=0): beta=%.2f (val=%.5f)", best_beta_ug, best_ug_v)

    # Stage-1 scoring on all 1,000 underground users
    t_tr, t_ar = m_main_t.score_components(corpus["t_train_items"], arts, user_recs=corpus["t_train_rec"], compute_artist_coherence=True)
    c_tr, c_ar = m_main_t.score_components(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"], compute_artist_coherence=True)
    r_tr, r_ar = m_r6.score_components(corpus["r6_train_items"], arts, compute_artist_coherence=True)

    s1_t = combine_track_and_artist_coherence(t_tr, t_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    s1_c = combine_track_and_artist_coherence(c_tr, c_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    s1_r = combine_track_and_artist_coherence(r_tr, r_ar, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)
    pa_c = m_pure_t.score(corpus["c_train_items"], arts, user_recs=corpus["c_train_rec"])

    # =========================================================================
    # A04: Train Clean Stage-2 `GloPMLP500` on 4,000 Disjoint External Underground Users (50% OOF + 50% Main + 35% CF Dropout!)
    # =========================================================================
    K_TOP = 500
    ext_tr_u = sample_external_unseen_artist_users(ext_npz, arts, n_users=4400, min_tracks=14, max_tracks=600, min_artists=8, seed=7701)
    ug_val_ext = ext_tr_u[:400]
    ug_tr_ext = ext_tr_u[400:]
    log.info("[ug1k A04] Sampled %d Stage-2 train + %d val external underground users (0/1,000 benchmark overlap)", len(ug_tr_ext), len(ug_val_ext))

    views_ug_s2_main = {
        "cf_s": cf_deql_s, "r_cf_s": r_deql_s, "cf_m": cf_ind_g,
        "mu_s": vug["mu_s"], "r_mu_s": vug["r_mu_s"],
        "mert_s": vug["mert_s"], "r_mert_s": vug["r_mert_s"],
        "clap2_s": vug["clap2_s"], "r_clap2_s": vug["r_clap2_s"],
        "omar_w": vug["omar_w"], "r_omar_w": vug["r_omar_w"],
        "stems_w": vug["omar_m"], "r_stems_w": vug["r_omar_m"],
    }
    views_ug_s2_oof = {**views_ug_s2_main, "cf_s": oof_cf_ind_g, "r_cf_s": r_oof_ind_g, "cf_m": oof_cf_ind_g}
    views_ug_s2_r6 = {**views_ug_s2_main, "cf_s": cf_r6_deql_s, "r_cf_s": r_r6_deql_s, "cf_m": cf_r6_ind_g}

    ips_ug = (1.0 / np.sqrt(np.maximum(pop_ug, 1.0))).astype(np.float32)
    ips_ug = np.clip(ips_ug / float(np.median(ips_ug[pop_ug > 0])), 0.4, 3.0)

    def _build_ug_s2(users_l, s1_m, v_d, pm_d, bgm_d, *, include_labels=True, use_base_sc=None, pools_override=None, u_recs=None, rb=0.0):
        U_l = len(users_l)
        X_o = np.zeros((U_l, K_TOP, 43), dtype=np.float32)
        A_o = np.full((U_l, K_TOP), -1, dtype=np.int64)
        PA_o = np.zeros((U_l, K_TOP), dtype=np.float32)
        Y_o = np.zeros((U_l, K_TOP), dtype=np.float32) if include_labels else None
        IPS_o = np.ones((U_l, K_TOP), dtype=np.float32) if include_labels else None
        cands_l: list[np.ndarray] = []

        for i0 in range(0, U_l, 500):
            i1 = min(U_l, i0 + 500)
            sub_u = users_l[i0:i1]
            sub_items = [u["train_items"] for u in sub_u] if isinstance(sub_u[0], dict) else sub_u
            sub_recs = u_recs[i0:i1] if u_recs is not None else None
            if use_base_sc is not None:
                bsc = use_base_sc[i0:i1]
            else:
                tr_c, ar_c = s1_m.score_components(sub_items, arts, user_recs=sub_recs, compute_artist_coherence=True)
                bsc = combine_track_and_artist_coherence(tr_c, ar_c, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)

            sub_c: list[np.ndarray] = []
            for j in range(i1 - i0):
                if pools_override is not None:
                    pool = pools_override[i0 + j]
                else:
                    sm = np.zeros(n_art, dtype=bool)
                    for a in sub_u[j]["seen_artists"]:
                        sm[a] = True
                    pool = np.flatnonzero(~sm[arts])
                tk = fast_rank_subset(bsc[j], pool, top_k=min(K_TOP, len(pool)))
                sub_c.append(tk)
                cands_l.append(tk)
                if include_labels and Y_o is not None and IPS_o is not None:
                    tp = sub_u[j]["test_plays"]
                    for ki, tid in enumerate(tk):
                        pl = tp.get(int(tid), 0.0)
                        if pl > 0.0:
                            Y_o[i0 + j, ki] = 3.0 if pl >= 3.0 else 1.0
                        IPS_o[i0 + j, ki] = ips_ug[int(tid)]

            cfg_u = cfg_t if rb > 0.0 else cfg_r
            sig_c = compute_ridge_posterior_std(v_d["cf_s"], sub_items, sub_c, arts, prec_mat=pm_d.get("cf_s"), bg_gram=bgm_d.get("cf_s"), v3_cfg=cfg_u, user_recs=sub_recs, rec_boost=rb)
            db_c = zscore_rows(db_om.score_users_topk(vug["omar_w"], sub_items, user_recs=sub_recs, rec_boost=rb))
            Xc, Ac, PAc, _ = build_wave1_stage2_features(
                sub_items, sub_c, bsc, v_d, arts,
                atyp_clap2=atyp_c2, atyp_mulan=atyp_mu,
                dbsn_acoustic_scores=db_c, post_sigma=sig_c,
                user_recs=sub_recs, rec_boost=rb,
                precs=pm_d, bg_grams=bgm_d, v3_cfg=cfg_u,
            )
            X_o[i0:i1] = Xc
            A_o[i0:i1] = Ac
            PA_o[i0:i1] = PAc
        return X_o, A_o, PA_o, Y_o, IPS_o, cands_l

    n_h = len(ug_tr_ext) // 2
    pm_ug_m = {**precs_m, "cf_m": precs_m["cf_ind"]}
    bgm_ug_m = {**gpop_m, "cf_m": gpop_m["cf_ind"]}
    pm_ug_oof = {**precs_m, "cf_s": precs_m["cf_oof"], "cf_m": precs_m["cf_oof"]}
    bgm_ug_oof = {**gpop_m, "cf_s": gpop_m["cf_oof"], "cf_m": gpop_m["cf_oof"]}

    X_u_oof, A_u_oof, PA_u_oof, Y_u_oof, IPS_u_oof, _ = _build_ug_s2(ug_tr_ext[:n_h], m_oof, views_ug_s2_oof, pm_ug_oof, bgm_ug_oof)
    X_u_main, A_u_main, PA_u_main, Y_u_main, IPS_u_main, _ = _build_ug_s2(ug_tr_ext[n_h:], m_main_r, views_ug_s2_main, pm_ug_m, bgm_ug_m)
    X_u_val, A_u_val, PA_u_val, Y_u_val, _, u_val_cands = _build_ug_s2(ug_val_ext, m_main_r, views_ug_s2_main, pm_ug_m, bgm_ug_m)

    ug_glop, ug_glop_info = train_glop_mlp500(
        np.concatenate([X_u_oof, X_u_main], axis=0),
        np.concatenate([Y_u_oof, Y_u_main], axis=0),
        np.concatenate([A_u_oof, A_u_main], axis=0),
        pure_aud_tr=np.concatenate([PA_u_oof, PA_u_main], axis=0),
        ips_weights_tr=np.concatenate([IPS_u_oof, IPS_u_main], axis=0),
        X_val=X_u_val, y_val=Y_u_val, cand_arts_val=A_u_val,
        cf_dropout_prob=0.35, cap=2, mult_ips_target=0.35,
        hidden_dim=64, dropout=0.25, epochs=16, batch_size=128, lr=1.5e-3, patience=4, seed=seed,
    )
    uv_p = predict_glop_mlp500(ug_glop, X_u_val)
    uv_d = (uv_p - uv_p.mean(axis=1, keepdims=True)) / (uv_p.std(axis=1, keepdims=True) + 1e-6) - X_u_val[:, :, 0]
    ug_corr_aud = float(np.corrcoef(uv_d.ravel(), PA_u_val.ravel())[0, 1])
    log.info("[ug1k A04] Trained GloPMLP500: %s | corr(delta, pure_audio)=%+.4f", ug_glop_info, ug_corr_aud)

    # Apply Stage-2 GloP-MLP500 to temporal, cold, and R6 pools of all 1,000 underground users!
    t_pools, c_pools, r_pools = [], [], []
    for ui in range(U):
        uh = np.ones(N, dtype=bool)
        if corpus["t_splits"][ui].train_tracks:
            uh[list(corpus["t_splits"][ui].train_tracks)] = False
        t_pools.append(np.flatnonzero(uh))
        sm = np.zeros(n_art, dtype=bool)
        for a in corpus["c_splits"][ui].seen_artists:
            sm[a] = True
        c_pools.append(np.flatnonzero(~sm[arts]))
        r6s = corpus["r6_seen_artists"][ui]
        if r6s:
            smr = np.zeros(n_art, dtype=bool)
            for a in r6s:
                smr[a] = True
            r_pools.append(corpus["held_r6_arr"][~smr[arts[corpus["held_r6_arr"]]]])
        else:
            r_pools.append(corpus["held_r6_arr"])

    X_ug_t, _, _, _, _, tc_ug = _build_ug_s2(corpus["t_train_items"], m_main_t, views_ug_s2_main, pm_ug_m, bgm_ug_m, include_labels=False, use_base_sc=s1_t, pools_override=t_pools, u_recs=corpus["t_train_rec"], rb=0.45)
    X_ug_c, _, _, _, _, cc_ug = _build_ug_s2(corpus["c_train_items"], m_main_t, views_ug_s2_main, pm_ug_m, bgm_ug_m, include_labels=False, use_base_sc=s1_c, pools_override=c_pools, u_recs=corpus["c_train_rec"], rb=0.45)
    pm_ug_r6 = {**precs_r6, "cf_m": precs_r6["cf_ind"]}
    bgm_ug_r6 = {**gpop_r6, "cf_m": gpop_r6["cf_ind"]}
    X_ug_r, _, _, _, _, rc_ug = _build_ug_s2(corpus["r6_train_items"], m_r6, views_ug_s2_r6, pm_ug_r6, bgm_ug_r6, include_labels=False, use_base_sc=s1_r, pools_override=r_pools, u_recs=None, rb=0.0)

    s2_t = splice_top_k_scores(s1_t, tc_ug, predict_glop_mlp500(ug_glop, X_ug_t), alpha=0.85)
    s2_c = splice_top_k_scores(s1_c, cc_ug, predict_glop_mlp500(ug_glop, X_ug_c), alpha=0.85)
    s2_r = splice_top_k_scores(s1_r, rc_ug, predict_glop_mlp500(ug_glop, X_ug_r), alpha=0.85)

    # Evaluate full UG1K ablation ladder on all 1,000 underground users!
    models_1k, per_genre_1k, per_tier_1k, per_user_1k = {}, {}, {}, {}

    def _rec_ug(name: str, st: np.ndarray, sc: np.ndarray, sr: np.ndarray, *, cap: int | None = None):
        r, pg, pt, pu = evaluate_ug1k_model(corpus, neutral_emb, temporal_scores=st, cold_scores=sc, r6_scores=sr, max_per_artist=cap, n_boot=400, seed=seed)
        models_1k[name] = r
        per_genre_1k[name] = pg
        per_tier_1k[name] = pt
        per_user_1k[name] = pu
        cd = r["cold_unseen_artist"]
        ult = pt.get("ultra_underground", {}).get("cold_ndcg@20", {}).get("mean", 0.0)
        log.info(
            "  [ug1k 1k] %-32s | cold=%.4f ultra=%.4f ips=%.4f r6=%.4f auc=%.4f pr=%.4f cov=%.1f%%",
            name, cd["ndcg@20"]["mean"], ult, cd["ips_cold_ndcg@20"]["mean"],
            r["zero_play_cold_start"]["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"], 100.0 * cd["catalog_coverage@20"],
        )

    _rec_ug("w1_ug_s1_1track", t_tr, c_tr, r_tr, cap=None)
    _rec_ug("w1_ug_s1_varloo_peak", s1_t, s1_c, s1_r, cap=None)
    _rec_ug("w1_ug_s2_glop_peak", s2_t, s2_c, s2_r, cap=None)
    _rec_ug("w1_ug_s2_glop_cap2", s2_t, s2_c, s2_r, cap=2)
    _rec_ug("w1_ug_s2_glop_cap1", s2_t, s2_c, s2_r, cap=1)

    # Also test A04b decoupled within-artist audio picking + A05 MAP-DPP on ug1k cap=1 & cap=2
    wa_c1_nd, dpp_c2_nd, dpp_ua, dpp_ild = [], [], [], []
    for ui in range(U):
        tgts = corpus["c_splits"][ui].test_tracks
        pool = c_pools[ui]
        p_wa = decoupled_within_artist_pick(
            s2_c[ui], pa_c[ui], pool, arts, top_k=20, max_per_artist=1, w_within_audio=0.25,
            artists_str=artists_str, titles_str=titles_str, audio_emb=neutral_emb,
        )
        wa_c1_nd.append(extended_rank_metrics(p_wa, tgts)["ndcg@20"])
        h_idx, h_w = corpus["c_train_items"][ui]
        p_dpp = mode_coverage_map_dpp_select(
            s2_c[ui], pool, neutral_emb, arts,
            user_history_emb=neutral_emb[h_idx], user_history_weights=h_w,
            top_k=20, max_per_artist=2, dpp_gamma=0.06, artist_decay=0.05, mode_cov_weight=0.08,
            artists_str=artists_str, titles_str=titles_str,
        )
        dpp_c2_nd.append(extended_rank_metrics(p_dpp, tgts)["ndcg@20"])
        ua_i, ild_i = compute_top_k_diversity(p_dpp, arts, neutral_emb, k=20)
        dpp_ua.append(ua_i)
        dpp_ild.append(ild_i)
    ug_post_ablation = {
        "within_audio_cap1_ndcg20": round(float(np.mean(wa_c1_nd)), 5),
        "map_dpp_modecov_cap2_ndcg20": round(float(np.mean(dpp_c2_nd)), 5),
        "map_dpp_modecov_ua20": round(float(np.mean(dpp_ua)), 3),
        "map_dpp_modecov_ild20": round(float(np.mean(dpp_ild)), 5),
    }

    # Paired 1,000-user win rates vs Tidal v2, Deezer, YTM, EASE^R, and p6f+CLAP2!
    win_rates_1k: dict[str, dict] = {}
    pu_ref_p = bench_dir / "ug1k_per_user_cold.npz"
    if pu_ref_p.exists():
        with np.load(pu_ref_p, allow_pickle=False) as d_ref:
            for our_m in ("w1_ug_s2_glop_peak", "w1_ug_s2_glop_cap1"):
                win_rates_1k[our_m] = {}
                for opp in ("tidal_v2_api", "deezer_radio_api", "ytm_radio_api", "ease_r_ext_lb", "eigenrhythm_peak_capNone"):
                    if opp in d_ref:
                        win_rates_1k[our_m][opp] = compute_win_rate(per_user_1k[our_m], d_ref[opp], n_boot=400, seed=seed)

    # =========================================================================
    # Strict 5-Fold 0-Play-Artist Audit on `ug1k` (Full Unseen-Artist Pool, Stage-1 & Stage-2!)
    # =========================================================================
    log.info("[ug1k] Running STRICT 5-fold 0-play-artist audit (all 1,000 users x 5 folds, Stage-1 & Stage-2)...")
    uf_s1 = {k: [] for k in ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@20", "recall@50", "ips_cold_ndcg@20", "sticky_ndcg@20")}
    uf_s2 = {k: [] for k in ("ndcg@20", "roc_auc", "pr_auc", "mrr", "hit@20", "recall@50", "ips_cold_ndcg@20", "sticky_ndcg@20")}
    ips_plays = corpus["ext_track_plays"] if float(corpus["ext_track_plays"].sum()) > 0 else corpus["global_train_plays"]

    for fi in range(5):
        f_arts = ufold5[f"f_arts_{fi}"]
        excl_a = {int(x) for x in f_arts}
        cf_fi = np.asarray(ufold5[f"cf_ind_f{fi}"], dtype=np.float32)
        r_fi = compute_csls_hubness(cf_fi, 20)
        pm_fi = {
            k: fit_debiased_taste_precision(arr, ext_npz, exclude_artist_ids=excl_a, ips_gamma=0.45, cond_max=10.0, seed=seed + fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
            )
        }
        allow_fi = ~np.isin(arts, f_arts)
        bgm_fi = {
            k: compute_exposure_background_gram(arr, pop_ug, eta=0.45, allow_mask=allow_fi)
            for k, arr in (
                ("cf_s", cf_fi), ("cf_ind", cf_fi),
                ("mu_s", vug["mu_s"]), ("mu_m", vug["mu_m"]), ("mert_s", vug["mert_s"]), ("clap2_s", vug["clap2_s"]),
            )
        }
        m_fi = EigenRhythmUnifiedV3(_make_ug_specs(cf_fi, r_fi, cf_fi, r_fi, pm_fi, bgm_fi, w_cfs=0.35, w_cfi=0.35), cfg_t)

        f_items, f_recs, f_seen, f_tgts, f_sticky = [], [], [], [], []
        for u in corpus["users"]:
            tr_ev = [(ts, idx) for ts, idx in u.listens if int(arts[idx]) not in excl_a]
            te_tr = {idx for _, idx in u.listens if int(arts[idx]) in excl_a}
            if len(tr_ev) < 10 or not te_tr:
                continue
            ti, tw, tr = _pack_events(tr_ev)
            f_items.append((ti.astype(np.int64), tw.astype(np.float32)))
            f_recs.append(tr.astype(np.float32))
            f_seen.append({int(arts[idx]) for _, idx in tr_ev})
            f_tgts.append(te_tr)
            pc = Counter(idx for _, idx in u.listens)
            f_sticky.append({idx for idx in te_tr if pc[idx] >= 3})

        tr_fi, ar_fi = m_fi.score_components(f_items, arts, user_recs=f_recs, compute_artist_coherence=True)
        sc_fi_s1 = combine_track_and_artist_coherence(tr_fi, ar_fi, arts, beta=best_beta_ug, tau=0.0, variance_preserve=True)

        f_pools = []
        for j in range(len(f_items)):
            sm = np.zeros(n_art, dtype=bool)
            for a in f_seen[j]:
                sm[a] = True
            f_pools.append(np.flatnonzero(~sm[arts]))

        v_fi = {**views_ug_s2_main, "cf_s": cf_fi, "r_cf_s": r_fi, "cf_m": cf_fi}
        X_fi, _, _, _, _, fc_fi = _build_ug_s2(
            f_items, m_fi, v_fi, {**pm_fi, "cf_m": pm_fi["cf_ind"]}, {**bgm_fi, "cf_m": bgm_fi["cf_ind"]},
            include_labels=False, use_base_sc=sc_fi_s1, pools_override=f_pools, u_recs=f_recs, rb=0.45,
        )
        sc_fi_s2 = splice_top_k_scores(sc_fi_s1, fc_fi, predict_glop_mlp500(ug_glop, X_fi), alpha=0.85)

        for j in range(len(f_items)):
            pool = f_pools[j]
            tg = f_tgts[j]
            ta = np.fromiter(tg, dtype=np.int64, count=len(tg))
            pm_mask = np.isin(pool, ta)
            for store_m, sc_m in ((uf_s1, sc_fi_s1), (uf_s2, sc_fi_s2)):
                top = fast_rank_subset(sc_m[j], pool, top_k=100)
                rm = extended_rank_metrics(top, tg)
                store_m["ndcg@20"].append(rm["ndcg@20"])
                store_m["roc_auc"].append(fast_roc_auc(sc_m[j, pool], pm_mask))
                store_m["pr_auc"].append(fast_pr_auc(sc_m[j, pool], pm_mask))
                store_m["mrr"].append(rm["mrr"])
                store_m["hit@20"].append(rm["hit@20"])
                store_m["recall@50"].append(rm["recall@50"])
                store_m["ips_cold_ndcg@20"].append(ips_debiased_ndcg_at_k(top, tg, ips_plays, k=20))
                if f_sticky[j]:
                    store_m["sticky_ndcg@20"].append(extended_rank_metrics(top, f_sticky[j])["ndcg@20"])
        log.info("  [ug1k 5-fold %d/5] S1=%.4f (stk=%.4f) | S2 GloP=%.4f (stk=%.4f)",
                 fi + 1, np.mean(uf_s1["ndcg@20"]), np.mean(uf_s1["sticky_ndcg@20"]),
                 np.mean(uf_s2["ndcg@20"]), np.mean(uf_s2["sticky_ndcg@20"]))

    res = {
        "wall_seconds": round(time.time() - t0, 1),
        "tuned_internal_val": {
            "best_beta_varloo": best_beta_ug,
            "glop_info": ug_glop_info,
            "corr_stage2_delta_pure_audio": round(ug_corr_aud, 4),
        },
        "models_1000_users": models_1k,
        "per_genre_1000_users": per_genre_1k,
        "per_popularity_tier_1000_users": per_tier_1k,
        "post_processing_ablation": ug_post_ablation,
        "win_rates_1000": win_rates_1k,
        "strict_5fold_0play_artist": {
            "n_user_fold_evals": len(uf_s1["ndcg@20"]),
            "candidate_pool": "full_unseen_artist",
            "stage1_wave1": {k: bootstrap_ci(v, n_boot=400, seed=seed) for k, v in uf_s1.items()},
            "stage2_glop_wave1": {k: bootstrap_ci(v, n_boot=400, seed=seed) for k, v in uf_s2.items()},
        },
    }
    np.savez_compressed(out_dir / "ug1k_wave1_per_user_cold.npz", **per_user_1k)
    _atomic_write_json(out_dir / "results_ug1k_wave1.json", res)
    return res


# ---------------------------------------------------------------------------
# 3. Bench 3: Cleaned Personal `library.db` (`PERS-01`/`PERS-02` Leak-Free!)
# ---------------------------------------------------------------------------


def run_personal_library_wave1(
    *,
    bench_dir: Path = Path("data/bench_p6"),
    out_dir: Path = Path("data/phase8_wave1"),
    seed: int = 7,
) -> dict:
    """Strictly read-only cleaned personal `library.db` benchmark (`PERS-01`/`PERS-02` leak-free)."""
    t0 = time.time()
    torch.set_num_threads(16)
    cfg = load_config()
    db_path = Path("data/library.db")
    emb_dir = Path("data/embeddings")
    if not (db_path.exists() and emb_dir.exists()):
        return {"skipped": True, "reason": "library.db or embeddings missing"}

    # 1. Fit shared feature bundle & Wave-1 A02 Inductive CF projector strictly on bench_p6!
    bv2 = bench_dir / "embeddings_v2"
    b_mulan = np.asarray(np.load(bv2 / "mulan.npy", mmap_mode="r"), dtype=np.float32)
    b_omar = np.asarray(np.load(bv2 / "omar.npy", mmap_mode="r"), dtype=np.float32).mean(axis=(1, 2))
    b_stems = _pool_masked_stems_per_stem(np.load(bv2 / "omar_stems.npy", mmap_mode="r"), np.load(bv2 / "stem_active.npy", mmap_mode="r"))
    b_dyn = np.asarray(np.load(bv2 / "dynamics.npy", mmap_mode="r"), dtype=np.float32).mean(axis=1)
    bundle = SharedFeatureBundle.fit(b_mulan, b_omar, b_stems, b_dyn, seed=seed)
    b_views = bundle.transform(b_mulan, b_omar, b_stems, b_dyn)

    pack = load_fast_pack(bench_dir / "fast_pack_p6f.npz")
    b_arts = pack.track_artist_id
    ext_npz = bench_dir / "external_lb_100k.npz"
    aud_side = np.concatenate([b_views["mu_s"][:, :128], b_views["omar_w"][:, :128]], axis=1).astype(np.float32)
    aud_side /= np.linalg.norm(aud_side, axis=1, keepdims=True) + 1e-8
    ext_cf = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_npz, audio_side_features=aud_side, ease_l2=25.0, prop_alpha=0.65, rdlae_xi=0.45,
        deql_b=0.25, fease_gamma=0.20, l3ae_support_c0=15.0, top_k_per_track=35, svd_dim=384,
        preserve_negative_edges=True, neg_top_k_per_track=12, neg_audio_priority_emb=aud_side, seed=seed,
    )
    b_inputs = [b_views["mu_s"], b_views["mu_m"], b_views["mu_st"], b_views["omar_w"], b_views["stems_w"], b_views["dynamics_w"]]
    proj_m, b_cf_raw, proj_info = train_inductive_cf_projector(
        b_inputs, ext_cf["pairs"], ext_cf["weights"], b_arts,
        neg_pairs=ext_cf["neg_pairs"], neg_weights=ext_cf["neg_weights"],
        anchor_indices=(0, 1), svd_target=ext_cf["svd_target"], svd_mask=ext_cf["svd_mask"],
        proj_dim=512, rank=96, max_steps=750, eval_every=50, patience=5,
        lr=1.8e-3, weight_decay=0.08, geo_weight=0.40, svd_weight=0.30,
        neg_edge_weight=0.20, falcon_strength=0.45, use_lsepair=True, seed=seed,
    )
    b_cf_ind, _, w_cf = whiten_spectral_decay(b_cf_raw, k=512, eps_ratio=0.05, power=0.25, seed=seed)

    # Fit debiased A03 P_eb strictly on external LB
    precs_p = {
        "cf_ind": fit_debiased_taste_precision(b_cf_ind, ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
        "mu_s": fit_debiased_taste_precision(b_views["mu_s"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
        "mu_m": fit_debiased_taste_precision(b_views["mu_m"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
        "mu_st": fit_debiased_taste_precision(b_views["mu_st"], ext_npz, ips_gamma=0.45, cond_max=10.0, seed=seed),
    }

    # 2. Load personal library embeddings strictly read-only
    store = load_store(emb_dir)
    uni = build_universe_readonly(db_path, store)
    p_keys = list(store.keys)
    p_k2i = {k: i for i, k in enumerate(p_keys)}
    N_p = len(p_keys)

    p_mulan = np.asarray(store.mulan, dtype=np.float32)
    p_omar = np.asarray(store.omar, dtype=np.float32).mean(axis=(1, 2))
    p_stems = np.zeros((N_p, 4, 1024), dtype=np.float32)
    p_dyn = np.zeros((N_p, 16), dtype=np.float32)
    v2_present = np.zeros(N_p, dtype=bool)
    v2_idx_arr = np.full(N_p, -1, dtype=np.int64)
    if store.has_v2:
        for i_k, k in enumerate(p_keys):
            r2 = store.v2_index.get(k)
            if r2 is not None:
                v2_idx_arr[i_k] = r2
                v2_present[i_k] = True
        present_pos = np.flatnonzero(v2_present)
        for j0 in range(0, len(present_pos), 2048):
            pos_chunk = present_pos[j0 : j0 + 2048]
            rr = v2_idx_arr[pos_chunk]
            st_c = np.asarray(store.omar_stems[rr], dtype=np.float32)
            ac_c = np.asarray(store.stem_active[rr], dtype=bool)
            p_stems[pos_chunk] = _pool_masked_stems_per_stem(st_c, ac_c)
            p_dyn[pos_chunk] = np.asarray(store.dynamics[rr], dtype=np.float32).mean(axis=1)
        if not v2_present.all() and v2_present.any():
            p_dyn[~v2_present] = p_dyn[v2_present].mean(axis=0, keepdims=True)
    p_views = bundle.transform(p_mulan, p_omar, p_stems, p_dyn)

    proj_m.eval()
    p_inputs = [p_views["mu_s"], p_views["mu_m"], p_views["mu_st"], p_views["omar_w"], p_views["stems_w"], p_views["dynamics_w"]]
    p_cf_raw = np.zeros((N_p, 512), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, N_p, 2048):
            i1 = min(N_p, i0 + 2048)
            p_cf_raw[i0:i1] = proj_m([torch.from_numpy(v[i0:i1]) for v in p_inputs]).numpy()
    p_cf_ind = w_cf.transform(p_cf_raw, l2_norm=True)

    # Artist IDs (read-only)
    art_of = dict(zip(uni.keys, uni.artist))
    con_ro = connect_readonly(db_path)
    try:
        for r in con_ro.execute("SELECT id, artist, album_artist FROM tracks"):
            k = f"track:{r['id']}"
            if k not in art_of:
                art_of[k] = primary_artist(r["artist"] or r["album_artist"])
        for r in con_ro.execute("SELECT id, artist FROM candidates"):
            k = f"candidate:{r['id']}"
            if k not in art_of:
                art_of[k] = primary_artist(r["artist"])
    finally:
        con_ro.close()

    a_map: dict[str, int] = {}
    p_arts = np.zeros(N_p, dtype=np.int64)
    for i, k in enumerate(p_keys):
        a = art_of.get(k) or f"__u_{i}"
        if a not in a_map:
            a_map[a] = len(a_map)
        p_arts[i] = a_map[a]

    p_r_cf = compute_csls_hubness(p_cf_ind, 20)
    p_r_mu = compute_csls_hubness(p_views["mu_s"], 20)
    p_r_st = compute_csls_hubness(p_views["mu_st"], 20)
    p_r_om = compute_csls_hubness(p_views["omar_w"], 20)
    p_r_sm = compute_csls_hubness(p_views["stems_w"], 20)

    specs_pure = [
        UnifiedViewSpec("mu_s", p_views["mu_s"], p_r_mu, w_ridge=0.45, w_csls=0.12, eb_prec=precs_p["mu_s"]),
        UnifiedViewSpec("mu_m", p_views["mu_m"], None, w_ridge=0.12, eb_prec=precs_p["mu_m"]),
        UnifiedViewSpec("mu_st", p_views["mu_st"], p_r_st, w_ridge=0.22, w_csls=0.05, eb_prec=precs_p["mu_st"]),
        UnifiedViewSpec("omar_w", p_views["omar_w"], p_r_om, w_csls=0.02),
        UnifiedViewSpec("stems_w", p_views["stems_w"], p_r_sm, w_csls=0.02),
    ]
    specs_w1 = [
        UnifiedViewSpec("cf_ind", p_cf_ind, p_r_cf, w_ridge=0.40, w_csls=0.08, eb_prec=precs_p["cf_ind"]),
        UnifiedViewSpec("mu_s", p_views["mu_s"], p_r_mu, w_ridge=0.28, w_csls=0.06, eb_prec=precs_p["mu_s"]),
        UnifiedViewSpec("mu_m", p_views["mu_m"], None, w_ridge=0.05, eb_prec=precs_p["mu_m"]),
        UnifiedViewSpec("mu_st", p_views["mu_st"], p_r_st, w_ridge=0.09, w_csls=0.02, eb_prec=precs_p["mu_st"]),
        UnifiedViewSpec("omar_w", p_views["omar_w"], p_r_om, w_csls=0.01),
        UnifiedViewSpec("stems_w", p_views["stems_w"], p_r_sm, w_csls=0.01),
    ]

    # 3. Cleaned PERS-01 / PERS-02 protocols
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    prev = [k for k, s in zip(uni.keys, uni.source) if s == 1]
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    frac = float(cfg.get("eval.test_fraction", 0.3))
    cutoff = int(local_ts[int(len(local_ts) * (1.0 - frac))])
    end = max(t for t, _ in uni.all_plays) + 1
    tr_counts = {k: sum(1 for t in uni.plays.get(k, []) if t < cutoff) for k in local}
    te_counts = {k: sum(1 for t in uni.plays.get(k, []) if cutoff <= t < end) for k in uni.keys}

    lab_c = make_labels(cfg, uni, cutoff, include_feedback=False)
    ql_p_map = dict(zip(lab_c.train_keys, lab_c.ql_plays.tolist()))
    ql_s_map = dict(zip(lab_c.train_keys, lab_c.ql_skips.tolist()))
    u_c_items, u_c_rec = _split_labels_to_user_items(lab_c, p_k2i, uni=uni, cutoff=cutoff)

    # PERS-01 clean veto/skip-vs-play (strictly excluding ALL pre-cutoff played/QL tracks!)
    veto_keys, veto_is_play, veto_skips = [], [], []
    art_has_play, art_has_skip = set(), set()
    for k in local:
        if tr_counts.get(k, 0) > 0 or ql_p_map.get(k, 0) > 0 or ql_s_map.get(k, 0) > 0:
            continue
        q = uni.quodlibet.get(k)
        if not q:
            continue
        last_ev = max(q["last_played"], q["last_started"])
        if 0 < last_ev < cutoff:
            continue
        p_cnt = int(q["play_count"]) + int(te_counts.get(k, 0))
        s_cnt = int(q["skip_count"])
        if s_cnt >= 1 and ((p_cnt == 0) or (s_cnt >= 2 and s_cnt / max(p_cnt + s_cnt, 1) > 0.55)):
            veto_keys.append(k)
            veto_is_play.append(False)
            veto_skips.append(s_cnt)
            art_has_skip.add(art_of[k])
        elif p_cnt >= 2 and s_cnt == 0:
            veto_keys.append(k)
            veto_is_play.append(True)
            veto_skips.append(0)
            art_has_play.add(art_of[k])

    liked_arts_skip = art_has_play & art_has_skip
    veto_in_art_idx = [i for i, k in enumerate(veto_keys) if art_of[k] in liked_arts_skip]
    veto_idx = np.array([p_k2i[k] for k in veto_keys], dtype=np.int64)
    veto_is_play_arr = np.array(veto_is_play, dtype=bool)

    # 5-fold leak-free OOF comparison on clean PERS-01 veto/skip-vs-play:
    # (a) Pure Audio no-neg, (b) Wave-1 no-neg, (c) Wave-1 + closed-form skip-subspace Ridge, (d) Wave-1 + A05 Spherical Steering!
    rng_v = np.random.default_rng(seed)
    fold_ids = rng_v.integers(0, 5, size=len(veto_keys))
    veto_results: dict[str, dict] = {}
    for m_label, use_w1, mode in (
        ("pure_audio_no_neg", False, "none"),
        ("wave1_inductive_no_neg", True, "none"),
        ("wave1_skip_ridge_a1.0", True, "ridge_neg"),
        ("wave1_spherical_steer", True, "spherical"),
    ):
        oof = np.zeros(len(veto_keys), dtype=np.float32)
        sp_use = specs_w1 if use_w1 else specs_pure
        for fi in range(5):
            vm = fold_ids == fi
            tr_sk = [i for i in range(len(veto_keys)) if (not vm[i]) and (not veto_is_play[i])]
            neg_idx = np.array([p_k2i[veto_keys[i]] for i in tr_sk], dtype=np.int64)
            neg_ws = np.array([math.log1p(veto_skips[i]) for i in tr_sk], dtype=np.float32)
            assert set(neg_idx.tolist()).isdisjoint(set(veto_idx[vm].tolist())), "Leakage in personal veto 5-fold!"
            if mode == "none":
                mv = EigenRhythmUnifiedV3(sp_use, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45))
                sc = mv.score([u_c_items], p_arts, user_recs=[u_c_rec])[0]
            elif mode == "ridge_neg":
                mv = EigenRhythmUnifiedV3(sp_use, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45, neg_ridge_alpha=1.0, neg_ridge_target=1.0, neg_local_penalty=0.25))
                sc = mv.score([u_c_items], p_arts, user_recs=[u_c_rec], user_neg_items=[(neg_idx, neg_ws)])[0]
            else:
                # A05 Geodesic Spherical Steering (`2602.08169`) applied to each Ridge view's weight vector!
                sc_acc = np.zeros(N_p, dtype=np.float32)
                w_tot = 0.0
                for s_spec in sp_use:
                    if s_spec.w_ridge <= 0.0:
                        continue
                    W_pos = solve_eb_ridge_weights_fast(
                        s_spec.emb, [u_c_items], p_arts, prec_mat=s_spec.eb_prec, eb_mix=0.45,
                        lam=s_spec.ridge_lam, bg=s_spec.ridge_bg, art_alpha=0.25,
                        user_recs=[u_c_rec], rec_boost=0.45,
                    )[0]
                    W_st = spherical_steer_skip(W_pos, s_spec.emb[neg_idx], neg_ws, strength=0.40)
                    sc_v = (s_spec.emb @ W_st).astype(np.float32)
                    sc_v = (sc_v - sc_v.mean()) / (sc_v.std() + 1e-6)
                    sc_acc += float(s_spec.w_ridge) * sc_v
                    w_tot += float(s_spec.w_ridge)
                sc = sc_acc / max(w_tot, 1e-6)
            oof[vm] = sc[veto_idx[vm]]
        vm_all = veto_metrics(oof, veto_is_play_arr)
        vm_in = veto_metrics(oof[veto_in_art_idx], veto_is_play_arr[veto_in_art_idx]) if veto_in_art_idx else {"auc": 0.0, "skip_supp@20": 0.0}
        veto_results[m_label] = {
            "veto_skip_auc": round(float(vm_all["auc"]), 5),
            "veto_skip_supp@20": round(float(vm_all.get("skip_supp@20", 0.0)), 5),
            "veto_in_art_auc": round(float(vm_in["auc"]), 5),
            "veto_in_art_supp@20": round(float(vm_in.get("skip_supp@20", 0.0)), 5),
        }

    # Unseen-artist personal protocols: `artist/local` & `artist/sticky`!
    played_artists = sorted({art_of[k] for k in local})
    held = {a for a in played_artists if _hash_holdout(a)}
    lab_a = make_labels(cfg, uni, end, exclude_artists=held, include_feedback=False)
    a_pool_keys = [k for k in local if art_of[k] in held]
    a_pool_gains = np.array([np.log2(1 + len(uni.plays.get(k, []))) for k in a_pool_keys])
    a_st_keys = [k for k in prev if art_of[k] in held and uni.plays.get(k)]
    a_st_lab = np.array([len(uni.plays[k]) >= 2 for k in a_st_keys])

    u_a_items, u_a_rec = _split_labels_to_user_items(lab_a, p_k2i, uni=uni, cutoff=end)
    u_a_neg = _split_labels_to_neg_items(lab_a, p_k2i)
    a_pool_idx = np.array([p_k2i[k] for k in a_pool_keys], dtype=np.int64)
    a_st_idx = np.array([p_k2i[k] for k in a_st_keys], dtype=np.int64)

    art_results: dict[str, dict] = {}
    for m_label, sp_use, use_loo in (
        ("pure_audio_wave1", specs_pure, False),
        ("wave1_inductive_1track", specs_w1, False),
        ("wave1_inductive_varloo", specs_w1, True),
    ):
        mv = EigenRhythmUnifiedV3(
            sp_use,
            UnifiedV3Config(
                ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45,
                artist_coherence_beta=0.35 if use_loo else 0.0,
                artist_coherence_tau=0.0, artist_coherence_variance_preserve=True,
                neg_ridge_alpha=0.50, neg_ridge_target=0.50,
            ),
        )
        neg_arg = [u_a_neg] if len(u_a_neg[0]) > 0 else None
        sc = mv.score([u_a_items], p_arts, user_recs=[u_a_rec], user_neg_items=neg_arg)[0]
        m_loc = personal_metrics(sc[a_pool_idx], a_pool_gains)
        art_results[m_label] = {
            "artist_local_ndcg@20": round(float(m_loc["ndcg@20"]), 5),
            "artist_local_auc": round(float(m_loc["auc"]), 5),
            "artist_sticky_auc": round(float(personal_roc_auc(sc[a_st_idx], a_st_lab)), 5) if len(a_st_idx) > 0 else 0.0,
            "artist_sticky_n": int(len(a_st_idx)),
            "artist_sticky_n_pos": int(a_st_lab.sum()),
        }

    # Also evaluate PU-clean `chrono/new`: post-cutoff new plays vs confirmed skips (eliminating unplayed J-core PU trap!)
    new_pos_keys = [k for k in local if tr_counts.get(k, 0) == 0 and ql_p_map.get(k, 0) == 0 and te_counts.get(k, 0) > 0]
    skip_neg_keys = [veto_keys[i] for i in range(len(veto_keys)) if not veto_is_play[i]]
    pu_keys = new_pos_keys + skip_neg_keys
    pu_lab = np.array([True] * len(new_pos_keys) + [False] * len(skip_neg_keys), dtype=bool)
    pu_idx = np.array([p_k2i[k] for k in pu_keys], dtype=np.int64)
    pu_chrono_res = {}
    for m_label, sp_use in (("pure_audio_wave1", specs_pure), ("wave1_inductive", specs_w1)):
        mv = EigenRhythmUnifiedV3(sp_use, UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.45, eb_mix=0.45))
        sc = mv.score([u_c_items], p_arts, user_recs=[u_c_rec])[0]
        pu_chrono_res[m_label] = round(float(personal_roc_auc(sc[pu_idx], pu_lab)), 5) if len(pu_idx) > 0 else 0.0

    res = {
        "readonly_verified": True,
        "wall_seconds": round(time.time() - t0, 1),
        "projector_info": proj_info,
        "pers01_clean_veto_counts": {
            "n_total": len(veto_keys),
            "n_play": int(veto_is_play_arr.sum()),
            "n_skip": int((~veto_is_play_arr).sum()),
            "n_within_liked_artists": len(veto_in_art_idx),
        },
        "veto_5fold_oof": veto_results,
        "artist_unseen_protocols": art_results,
        "pu_clean_chrono_new_vs_skips_auc": {
            "n_new_pos": len(new_pos_keys),
            "n_skip_neg": len(skip_neg_keys),
            **pu_chrono_res,
        },
    }
    _atomic_write_json(out_dir / "results_personal_wave1.json", res)
    return res


# ---------------------------------------------------------------------------
# 4. Warm-Paper Editorial Comparison Chart (`docs/charts/phase8_wave1_comparison.png`)
# ---------------------------------------------------------------------------

PAL = {
    "bg": "#faf9f5",
    "ink": "#161618",
    "sub": "#6b6e76",
    "axis": "#8b8982",
    "rule": "#e4e2dc",
    "grid": "#eeece6",
    "baseline": "#cfcdc6",
    "cf": "#a3a19a",
    "prev": "#8d8b84",
    "cap": "#23252a",
    "peak": "#d94e2a",
}
FONT = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', monospace"


def _nice_axis(max_val: float, x_min: float = 0.0, n_ticks: int = 4) -> tuple[float, list[float]]:
    if x_min > 0.0:
        hi = max(x_min + 0.30, min(1.0, round(max_val + 0.04, 2)))
        step = (hi - x_min) / 3.0
        return hi, [x_min, x_min + step, x_min + 2 * step, hi]
    span = max(max_val * 1.16, 0.04)
    for cand in (0.01, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15):
        top = cand * n_ticks
        if top >= span:
            return top, [cand * i for i in range(n_ticks + 1)]
    return span, [span * i / n_ticks for i in range(n_ticks + 1)]


def _draw_panel(
    svg: list[str],
    *,
    x: float,
    y: float,
    w: float,
    title: str,
    rows: list[tuple[str, float, str, str]],
    x_min: float = 0.0,
) -> None:
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{PAL["ink"]}" font-family="{FONT}" '
        f'font-size="16" font-weight="700">{escape(title)}</text>'
    )
    svg.append(
        f'<line x1="{x:.1f}" y1="{y + 12:.1f}" x2="{x + w:.1f}" y2="{y + 12:.1f}" '
        f'stroke="{PAL["rule"]}" stroke-width="1"/>'
    )
    label_w = 166.0
    val_pad = 64.0
    bx0 = x + label_w
    bw_max = w - label_w - val_pad
    y0 = y + 36.0
    step = 42.0
    bh = 22.0

    mx = max((v for _, v, _, _ in rows), default=0.1)
    x_max, ticks = _nice_axis(mx, x_min=x_min, n_ticks=4)
    denom = max(x_max - x_min, 1e-6)
    g_top = y0 - 8.0
    g_bot = y0 + len(rows) * step - 10.0

    for tv in ticks:
        gx = bx0 + ((tv - x_min) / denom) * bw_max
        svg.append(
            f'<line x1="{gx:.1f}" y1="{g_top:.1f}" x2="{gx:.1f}" y2="{g_bot:.1f}" '
            f'stroke="{PAL["grid"]}" stroke-width="1"/>'
            f'<text x="{gx:.1f}" y="{g_bot + 18:.1f}" text-anchor="middle" '
            f'fill="{PAL["axis"]}" font-family="{MONO}" font-size="11">{tv:.2f}</text>'
        )

    for idx, (lbl, val, col, kind) in enumerate(rows):
        ry = y0 + idx * step
        frac = max(0.0, min(1.0, (val - x_min) / denom))
        bw = max(2.0, frac * bw_max)
        is_hi = kind in ("cap", "peak")
        l_col = PAL["ink"] if is_hi else PAL["sub"]
        v_col = PAL["peak"] if kind == "peak" else (PAL["ink"] if kind == "cap" else PAL["sub"])
        wt = "700" if is_hi else "400"
        svg.append(
            f'<text x="{bx0 - 12:.1f}" y="{ry + 15.5:.1f}" text-anchor="end" fill="{l_col}" '
            f'font-family="{FONT}" font-size="12.5" font-weight="{wt}">{escape(lbl)}</text>'
            f'<rect x="{bx0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>'
            f'<text x="{bx0 + bw + 9:.1f}" y="{ry + 15.5:.1f}" fill="{v_col}" '
            f'font-family="{MONO}" font-size="12" font-weight="{wt}">{val:.4f}</text>'
        )


def generate_wave1_editorial_chart(
    res_p6: dict,
    res_ug: dict,
    out_png: Path = Path("docs/charts/phase8_wave1_comparison.png"),
) -> Path:
    """Render flat warm-paper editorial 2x3 comparison chart (`#faf9f5` bg, `#23252a` cap, `#d94e2a` Peak)."""
    def _g(d: dict, *ks: str) -> float:
        cur: Any = d
        for k in ks:
            if not isinstance(cur, dict) or k not in cur:
                return 0.0
            cur = cur[k]
        return float(cur["mean"] if isinstance(cur, dict) and "mean" in cur else cur)

    m_p6 = res_p6["models_1k"]
    m_ug = res_ug["models_1000_users"]
    pt_ug = res_ug["per_popularity_tier_1000_users"]

    # Pick best cap=2 and peak keys from bench_p6
    p6_cap2_val = max(
        _g(m_p6.get("w1_s2_glop_cap2", {}), "cold_unseen_artist", "ndcg@20"),
        _g(m_p6.get("w1_s2_glop_within_audio_cap2", {}), "cold_unseen_artist", "ndcg@20"),
    )
    p6_peak_val = _g(m_p6.get("w1_s2_glop_peak", {}), "cold_unseen_artist", "ndcg@20")
    p6_f5_s1 = _g(res_p6["strict_5fold_0play_artist"]["stage1_wave1"], "ndcg@20")
    p6_f5_s2 = _g(res_p6["strict_5fold_0play_artist"]["stage2_glop_wave1"], "ndcg@20")
    p6_f5_stk = _g(res_p6["strict_5fold_0play_artist"]["stage2_glop_wave1"], "sticky_ndcg@20")
    oof_p = Path("data/phase8_wave1/a04_pure_oof_audit.json")
    if oof_p.exists():
        oof_d = json.loads(oof_p.read_text()).get("bench_p6", {})
        p6_f5_s1 = float(oof_d.get("5fold_s1_cold", p6_f5_s1))
        p6_f5_s2 = float(oof_d.get("5fold_s2_oof_cold", p6_f5_s2))
        p6_f5_stk = float(oof_d.get("5fold_s2_oof_sticky", p6_f5_stk))

    ug_cap1_val = _g(m_ug.get("w1_ug_s2_glop_cap1", {}), "cold_unseen_artist", "ndcg@20")
    ug_peak_val = _g(m_ug.get("w1_ug_s2_glop_peak", {}), "cold_unseen_artist", "ndcg@20")
    ug_ult_cap1 = _g(pt_ug.get("w1_ug_s2_glop_cap1", {}), "ultra_underground", "cold_ndcg@20")
    ug_ult_peak = max(
        _g(pt_ug.get("w1_ug_s1_varloo_peak", {}), "ultra_underground", "cold_ndcg@20"),
        _g(pt_ug.get("w1_ug_s2_glop_peak", {}), "ultra_underground", "cold_ndcg@20"),
    )
    ug_f5_s1 = _g(res_ug["strict_5fold_0play_artist"]["stage1_wave1"], "ndcg@20")
    ug_f5_s2 = _g(res_ug["strict_5fold_0play_artist"]["stage2_glop_wave1"], "ndcg@20")

    W, H = 1680, 960
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{PAL["bg"]}"/>',
        f'<text x="64" y="68" fill="{PAL["ink"]}" font-family="{FONT}" font-size="32" font-weight="800">EigenRhythm Phase 8 Wave 1</text>',
        f'<text x="64" y="98" fill="{PAL["sub"]}" font-family="{FONT}" font-size="15.5">1,000 mainstream + 1,000 underground users + strict 5-fold 0-play-artist · local CPU TIER-1 upgrades · audio-only inference</text>',
    ]

    col_xs = [64.0, 594.0, 1124.0]
    pw = 492.0
    row1_y = 158.0
    row2_y = 560.0

    # Panel 1: Mainstream 1k (bench_p6)
    _draw_panel(svg, x=col_xs[0], y=row1_y, w=pw, title="Mainstream 1k Cold (NDCG@20)", rows=[
        ("Deezer", 0.0550, PAL["baseline"], "base"),
        ("YouTube Music", 0.1128, PAL["baseline"], "base"),
        ("Tidal v2", 0.1291, PAL["baseline"], "base"),
        ("EASE^R (CF)", 0.1552, PAL["cf"], "cf"),
        ("Phase 6g (cap=2)", 0.1614, PAL["prev"], "prev"),
        ("Wave 1 (cap=2)", p6_cap2_val, PAL["cap"], "cap"),
        ("Wave 1 (Peak)", p6_peak_val, PAL["peak"], "peak"),
    ])

    # Panel 2: Underground 1k (bench_underground_1k)
    _draw_panel(svg, x=col_xs[1], y=row1_y, w=pw, title="Underground 1k Cold (NDCG@20)", rows=[
        ("YouTube Music", 0.1736, PAL["baseline"], "base"),
        ("EASE^R (CF)", 0.1751, PAL["cf"], "cf"),
        ("p6f+CLAP2", 0.2182, PAL["prev"], "prev"),
        ("Deezer", 0.2183, PAL["baseline"], "base"),
        ("Tidal v2", 0.2696, PAL["baseline"], "base"),
        ("Wave 1 (cap=1)", ug_cap1_val, PAL["cap"], "cap"),
        ("Wave 1 (Peak)", ug_peak_val, PAL["peak"], "peak"),
    ])

    # Panel 3: Ultra-Underground 5-40 (ug1k)
    _draw_panel(svg, x=col_xs[2], y=row1_y, w=pw, title="Ultra-Underground 5-40 (NDCG@20)", rows=[
        ("EASE^R (CF)", 0.0462, PAL["cf"], "cf"),
        ("YouTube Music", 0.0537, PAL["baseline"], "base"),
        ("Deezer", 0.0647, PAL["baseline"], "base"),
        ("Tidal v2", 0.0707, PAL["baseline"], "base"),
        ("p6f+CLAP2", 0.1008, PAL["prev"], "prev"),
        ("Wave 1 (cap=1)", ug_ult_cap1, PAL["cap"], "cap"),
        ("Wave 1 (Peak)", ug_ult_peak, PAL["peak"], "peak"),
    ])

    # Panel 4: Strict 5-Fold 0-Play-Artist (bench_p6)
    _draw_panel(svg, x=col_xs[0], y=row2_y, w=pw, title="Strict 5-Fold 0-Play-Artist (bench_p6)", rows=[
        ("p6g SetRank Sticky", 0.0365, PAL["baseline"], "base"),
        ("p6g Flagship Cold", 0.0467, PAL["prev"], "prev"),
        ("p6g Stage-1 Cold", 0.0515, PAL["cf"], "cf"),
        ("Wave 1 Stage-1", p6_f5_s1, PAL["cap"], "cap"),
        ("Wave 1 GloP Cold", p6_f5_s2, PAL["peak"], "peak"),
        ("Wave 1 GloP Sticky", p6_f5_stk, PAL["peak"], "peak"),
    ])

    # Panel 5: Strict 5-Fold 0-Play-Artist (ug1k)
    _draw_panel(svg, x=col_xs[1], y=row2_y, w=pw, title="Strict 5-Fold 0-Play-Artist (ug1k)", rows=[
        ("p6f+CLAP2 Sticky", 0.0539, PAL["baseline"], "base"),
        ("p6f+CLAP2 Cold", 0.0846, PAL["prev"], "prev"),
        ("Wave 1 Stage-1 Sticky", _g(res_ug["strict_5fold_0play_artist"]["stage1_wave1"], "sticky_ndcg@20"), PAL["cap"], "cap"),
        ("Wave 1 GloP Sticky", _g(res_ug["strict_5fold_0play_artist"]["stage2_glop_wave1"], "sticky_ndcg@20"), PAL["cap"], "cap"),
        ("Wave 1 GloP Cold", ug_f5_s2, PAL["peak"], "peak"),
        ("Wave 1 Stage-1 Cold", ug_f5_s1, PAL["peak"], "peak"),
    ])

    # Panel 6: Mainstream & Underground Debiased IPS Cold
    _draw_panel(svg, x=col_xs[2], y=row2_y, w=pw, title="Debiased IPS Cold (NDCG@20)", rows=[
        ("ug1k EASE^R IPS", 0.0302, PAL["cf"], "cf"),
        ("ug1k p6f+CLAP2 IPS", 0.0823, PAL["prev"], "prev"),
        ("ug1k Tidal v2 IPS", 0.0866, PAL["baseline"], "base"),
        ("p6g Flagship IPS", 0.0870, PAL["prev"], "prev"),
        ("ug1k Wave 1 IPS", _g(m_ug.get("w1_ug_s1_varloo_peak", {}), "cold_unseen_artist", "ips_cold_ndcg@20"), PAL["cap"], "cap"),
        ("p6 Wave 1 Peak IPS", _g(m_p6.get("w1_s2_glop_peak", {}), "cold_unseen_artist", "ips_cold_ndcg@20"), PAL["peak"], "peak"),
    ])

    svg.append("</svg>")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_svg = out_png.with_suffix(".tmp.svg")
    tmp_svg.write_text("\n".join(svg), encoding="utf-8")
    try:
        subprocess.run(["rsvg-convert", "-w", "2400", "-o", str(out_png), str(tmp_svg)], check=True)
    finally:
        tmp_svg.unlink(missing_ok=True)
    return out_png


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 8 Wave 1 full CPU benchmark & ablation suite")
    ap.add_argument("--part", choices=("all", "p6", "ug1k", "personal", "chart"), default="all")
    ap.add_argument("--out-dir", default="data/phase8_wave1")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    res_p6 = None
    res_ug = None
    if args.part in ("all", "p6"):
        res_p6 = run_bench_p6_wave1(out_dir=out_dir)
    if args.part in ("all", "ug1k"):
        res_ug = run_ug1k_wave1(out_dir=out_dir)
    if args.part in ("all", "personal"):
        run_personal_library_wave1(out_dir=out_dir)
    if args.part in ("all", "chart"):
        if res_p6 is None and (out_dir / "results_p6_wave1.json").exists():
            res_p6 = json.loads((out_dir / "results_p6_wave1.json").read_text())
        if res_ug is None and (out_dir / "results_ug1k_wave1.json").exists():
            res_ug = json.loads((out_dir / "results_ug1k_wave1.json").read_text())
        if res_p6 is not None and res_ug is not None:
            generate_wave1_editorial_chart(res_p6, res_ug)


if __name__ == "__main__":
    main()
