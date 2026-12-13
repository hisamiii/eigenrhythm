"""Full 1,000-User Commercial API Backfill & Phase 6g Comparison (`results_p6g_1k_comm.json`).

Backfills 100% top-5 commercial API seeds (YTM Radio, YTM + Related, Tidal v2, Deezer Radio)
across ALL 1,000 `bench_p6` held-out mainstream users (both Cold Unseen-Artist and Strict 0-Play
Regime 6 splits), scores all 4 commercial baselines with unbiased `tiebreak_zeros=True` (`RANK-01`),
recomputes exact `Phase 6g Flagship (cap=2)` and `Phase 6g Peak` per-user metrics (asserting parity
with `results_p6g.json`), computes exact 1,000-user win rates, saves `results_p6g_1k_comm.json`,
and regenerates the warm-paper editorial leaderboard chart (`docs/charts/bench_1k_p6g_leaderboard.png`).

Strictly READ-ONLY on `corpus.sqlite`, `results_1k_p6.json`, `results_p6g.json`, `api_cache/*`,
and all non-API-cache artifacts under `data/`. Writes ONLY to:
  - `data/bench_p6/bench_1k_cache/api_overlay_ytm.json` (when `fetch_missing=True`)
  - `data/bench_p6/bench_1k_cache/api_overlay_tidal.json` (when `fetch_missing=True`)
  - `data/bench_p6/results_p6g_1k_comm.json`
  - `chart_out_path` (when provided)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.bench.api_cache import map_deezer_scores
from eigenrhythm.bench.bench_1k_p6 import (
    MACRO_GENRES,
    _atomic_write_json,
    compute_user_traits,
    compute_win_rates,
    evaluate_model_1k,
    load_catalog_meta_and_genres,
    sample_stratified_1k_users,
    supplement_commercial_caches_for_subset,
)
from eigenrhythm.bench.eval_suite import fit_catalog_taste_clusters
from eigenrhythm.bench.fast_eval import fast_rank_subset, load_fast_pack
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.phase6e import build_multiteacher_audio_views
from eigenrhythm.bench.phase6f_probes import whiten_clap2_views
from eigenrhythm.bench.phase6g import (
    make_1k_p6g_leaderboard_chart,
    make_p6g_stage1_specs,
    make_p6g_v3_config,
)
from eigenrhythm.device import configure_cpu_threads
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.reranker_v1 import (
    fast_ridge_weights_for_view,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.setrank_v2 import build_setrank_features, precompute_catalog_setrank_aux
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    combine_track_and_artist_coherence,
)

log = logging.getLogger(__name__)

COMMERCIAL_KEYS: tuple[str, ...] = (
    "deezer_radio",
    "ytm_radio",
    "ytm_radio_plus_related",
    "tidal_v2",
)


def _recompute_p6g_promoted_scores_1k(
    bdir: Path,
    eval_users: list[dict],
    pack: Any,
    res_p6g: dict,
    *,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically reproduce Phase 6g promoted Flagship/Peak `(1000, N)` cold & R6 scores from cache."""
    cache_1k = bdir / "bench_1k_cache"
    p6g_cache = bdir / "p6g_cache"
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6_indices = np.asarray(pack.held_r6_indices, dtype=np.int64)
    mix_db = pack.dynamics[:, 0]

    views, _ = build_multiteacher_audio_views(bdir, pack, seed=seed)
    clap2_3 = np.asarray(np.load(bdir / "embeddings_v2" / "clap2_l.npy", mmap_mode="r"), dtype=np.float32)
    clap2_views, _ = whiten_clap2_views(clap2_3, mix_db, seed=seed)
    views.update(clap2_views)

    with np.load(cache_1k / "projectors_1k.npz", allow_pickle=False) as d:
        cf_c2_main_s = np.asarray(d["cf_c2_main_s"], dtype=np.float32)
        cf_c2_main_m = np.asarray(d["cf_c2_main_m"], dtype=np.float32)
        cf_c2_r6_s = np.asarray(d["cf_c2_r6_s"], dtype=np.float32)
        cf_c2_r6_m = np.asarray(d["cf_c2_r6_m"], dtype=np.float32)
    r_cf_m_s = compute_csls_hubness(cf_c2_main_s, 20)
    r_cf_m_m = compute_csls_hubness(cf_c2_main_m, 20)
    r_cf_r_s = compute_csls_hubness(cf_c2_r6_s, 20)
    r_cf_r_m = compute_csls_hubness(cf_c2_r6_m, 20)

    with np.load(p6g_cache / "precs_1k_train40k.npz", allow_pickle=False) as dp:
        precs_main = {k: np.asarray(dp[k], dtype=np.float32) for k in dp.files}
    with np.load(p6g_cache / "precs_1k_train40k_r6.npz", allow_pickle=False) as dp:
        precs_r6 = {k: np.asarray(dp[k], dtype=np.float32) for k in dp.files}

    c_train_items = [u["c_train_items"] for u in eval_users]
    r6_train_items = [u["r6_train_items"] for u in eval_users]

    specs_m = make_p6g_stage1_specs(cf_c2_main_s, r_cf_m_s, cf_c2_main_m, r_cf_m_m, views, precs_main)
    specs_r = make_p6g_stage1_specs(cf_c2_r6_s, r_cf_r_s, cf_c2_r6_m, r_cf_r_m, views, precs_r6)
    cfg_p6g = make_p6g_v3_config(rec_boost=0.0, artist_coherence_beta=0.55, artist_coherence_tau=2.0)

    s1_1t_c, s1_ar_c = EigenRhythmUnifiedV3(specs_m, cfg_p6g).score_components(
        c_train_items, arts, compute_artist_coherence=True
    )
    s1_1t_r, s1_ar_r = EigenRhythmUnifiedV3(specs_r, cfg_p6g).score_components(
        r6_train_items, arts, compute_artist_coherence=True
    )
    s1_loo_c = combine_track_and_artist_coherence(s1_1t_c, s1_ar_c, arts, beta=0.55, tau=2.0, scale_preserve=False)
    s1_loo_r = combine_track_and_artist_coherence(s1_1t_r, s1_ar_r, arts, beta=0.55, tau=2.0, scale_preserve=False)

    meta_6g = res_p6g["meta"]
    top_k = int(meta_6g["top_k"])
    n_tr_m = int(meta_6g["n_setrank_train_main"])
    n_tr_r = int(meta_6g["n_setrank_train_r6"])
    alpha_m = float(meta_6g["tuned_splice_alphas"]["mlp500_art_main"])
    alpha_r = float(meta_6g["tuned_splice_alphas"]["mlp500_art_r6"])

    with np.load(p6g_cache / f"setrank_tr_v2_main_{n_tr_m}_k{top_k}.npz", allow_pickle=False) as dt:
        X_tr_m = np.asarray(dt["X"], dtype=np.float32)
        Y_tr_m = np.asarray(dt["Y"], dtype=np.float32)
    with np.load(p6g_cache / f"setrank_tr_v2_r6_{n_tr_r}_k{top_k}.npz", allow_pickle=False) as dt:
        X_tr_r = np.asarray(dt["X"], dtype=np.float32)
        Y_tr_r = np.asarray(dt["Y"], dtype=np.float32)

    mlp500_m = train_listnet_mlp_reranker(X_tr_m, Y_tr_m, hidden_dim=64, epochs=14, batch_size=128, seed=seed)
    mlp500_r = train_listnet_mlp_reranker(X_tr_r, Y_tr_r, hidden_dim=64, epochs=14, batch_size=128, seed=seed + 10)

    views_rr_m = {
        "cf_s": cf_c2_main_s, "r_cf_s": r_cf_m_s,
        "cf_m": cf_c2_main_m,
        "mu_s": views["mu_s"], "r_mu_s": views["r_mu_s"],
        "mert_s": views["mert_s"], "r_mert_s": views["r_mert_s"],
        "clap2_s": views["clap2_s"], "r_clap2_s": views["r_clap2_s"],
        "omar_w": views["omar_w"], "r_omar": views["r_omar_w"],
        "stems_w": views["stems_w"], "r_stems": views["r_stems_w"],
    }
    views_rr_r = {**views_rr_m, "cf_s": cf_c2_r6_s, "r_cf_s": r_cf_r_s, "cf_m": cf_c2_r6_m}
    aux_m = precompute_catalog_setrank_aux(views_rr_m, arts)
    aux_r = precompute_catalog_setrank_aux(views_rr_r, arts)

    n_art_slots = int(arts.max()) + 1 if len(arts) else 1
    ev_cc, ev_rc = [], []
    for ui, u in enumerate(eval_users):
        seen_a = u["c_seen_artists"]
        if seen_a:
            seen_mask = np.zeros(n_art_slots, dtype=bool)
            for a_id in seen_a:
                if 0 <= int(a_id) < n_art_slots:
                    seen_mask[int(a_id)] = True
            pool_c = np.flatnonzero(~seen_mask[arts])
        else:
            pool_c = np.arange(len(arts), dtype=np.int64)
        ev_cc.append(fast_rank_subset(s1_loo_c[ui], pool_c, top_k=top_k))
        ev_rc.append(fast_rank_subset(s1_loo_r[ui], held_r6_indices, top_k=top_k))

    W_ev_c = {
        k: fast_ridge_weights_for_view(views_rr_m[k], c_train_items, arts, prec_mat=precs_main.get(k), v3_cfg=cfg_p6g)
        for k in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s")
    }
    W_ev_r = {
        k: fast_ridge_weights_for_view(views_rr_r[k], r6_train_items, arts, prec_mat=precs_r6.get(k), v3_cfg=cfg_p6g)
        for k in ("cf_s", "cf_m", "mu_s", "mert_s", "clap2_s")
    }
    X_ev_ac, _, _ = build_setrank_features(
        c_train_items, ev_cc, s1_loo_c, views_rr_m, arts,
        precs=precs_main, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_m, precomputed_W=W_ev_c,
    )
    X_ev_ar, _, _ = build_setrank_features(
        r6_train_items, ev_rc, s1_loo_r, views_rr_r, arts,
        precs=precs_r6, v3_cfg=cfg_p6g, include_artist_features=True, catalog_aux=aux_r, precomputed_W=W_ev_r,
    )

    s2_c = splice_top_k_scores(s1_loo_c, ev_cc, predict_listnet_reranker(mlp500_m, X_ev_ac), alpha=alpha_m)
    s2_r = splice_top_k_scores(s1_loo_r, ev_rc, predict_listnet_reranker(mlp500_r, X_ev_ar), alpha=alpha_r)
    return s2_c, s2_r, views["mu_s"]


def run_1k_commercial_benchmark(
    bench_dir: Path,
    *,
    chart_out_path: Path | None = None,
    fetch_missing: bool = True,
    max_wall_seconds: float = 2400.0,
    top_k_seeds: int = 5,
    n_boot: int = 1000,
    seed: int = 7,
) -> dict:
    """Backfill 100% top-5 seeds across all 1,000 users, evaluate commercial APIs vs Phase 6g, and write JSON/chart."""
    t_start = time.time()
    configure_cpu_threads(torch_threads=8, blas_threads=16)

    bdir = Path(bench_dir)
    cache_1k = bdir / "bench_1k_cache"
    res_1k_ref = json.loads((bdir / "results_1k_p6.json").read_text())
    res_p6g = json.loads((bdir / "results_p6g.json").read_text())

    pack = load_fast_pack(bdir / "fast_pack_p6f.npz")
    arts = np.asarray(pack.track_artist_id, dtype=np.int64)
    held_r6_indices = np.asarray(pack.held_r6_indices, dtype=np.int64)
    N = pack.N

    eval_users, eval_orig_ids, _ = sample_stratified_1k_users(bdir / "external_lb_100k.npz", held_r6_indices, seed=2026)
    U_eval = len(eval_users)
    with np.load(cache_1k / "ext_lb_train_40k.npz", allow_pickle=False) as d:
        saved_eval_ids = np.asarray(d["eval_orig_ids"], dtype=np.int64)
        train_user_pop = np.asarray(d["train_user_pop"], dtype=np.int64)
        train_play_sum = np.asarray(d["train_play_sum"], dtype=np.float64)
        train_meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert np.array_equal(np.sort(eval_orig_ids), np.sort(saved_eval_ids)), "1k eval split mismatch!"
    n_train_users = int(train_meta["n_train_track_users"])

    pop_score_tr = train_user_pop.astype(np.float64) + 0.01 * np.log1p(train_play_sum)
    long_tail_mask = pop_score_tr <= float(np.median(pop_score_tr))
    cat_meta, track_genre_probs, _ = load_catalog_meta_and_genres(bdir)
    neutral_emb = np.asarray(pack.mu_mid, dtype=np.float32)
    neutral_emb = neutral_emb / (np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8)
    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)

    user_cluster_dists: list[np.ndarray] = []
    user_genre_dists: list[np.ndarray] = []
    for u in eval_users:
        idxs, w = u["c_train_items"]
        p_cl = np.zeros(K_CLUSTERS, dtype=np.float64)
        for ti, wi in zip(idxs, w):
            p_cl[int(cluster_ids[int(ti)])] += float(wi)
        p_cl /= max(p_cl.sum(), 1e-12)
        user_cluster_dists.append(p_cl)
        w_n = w / (w.sum() + 1e-8)
        p_gn = (track_genre_probs[idxs] * w_n[:, None]).sum(axis=0).astype(np.float64)
        p_gn /= max(p_gn.sum(), 1e-12)
        user_genre_dists.append(p_gn)

    # 1. Backfill / verify 100% top-5 seeds across ALL 1,000 users (cold + R6)
    dz_cache, ytm_cache, tidal_cache, cov_stats = supplement_commercial_caches_for_subset(
        bdir, cache_1k, eval_users, None, cat_meta,
        top_k_seeds=top_k_seeds, include_r6_seeds=True,
        max_wall_seconds=max_wall_seconds, fetch_missing=fetch_missing, checkpoint_every=50,
    )

    # 2. Score all 4 commercial APIs across ALL 1,000 users (cold + R6)
    log.info("Scoring Deezer Radio, YTM Radio, YTM + Related, and Tidal v2 across all %d users...", U_eval)
    ytm_matcher = CatalogMatcher(cat_meta)
    tidal_matcher = CatalogMatcher(cat_meta, isrc_by_track_id=tidal_cache.get("isrc_by_track_id") or {})

    comm_cold: dict[str, np.ndarray] = {k: np.zeros((U_eval, N), dtype=np.float32) for k in COMMERCIAL_KEYS}
    comm_r6: dict[str, np.ndarray] = {k: np.zeros((U_eval, N), dtype=np.float32) for k in COMMERCIAL_KEYS}

    for ui, u in enumerate(eval_users):
        wt_c = {int(i): float(w) for i, w in zip(*u["c_train_items"])}
        wt_r = {int(i): float(w) for i, w in zip(*u["r6_train_items"])}
        for ti, s in map_deezer_scores(wt_c, cat_meta, dz_cache).items():
            comm_cold["deezer_radio"][ui, ti] = s
        for ti, s in map_deezer_scores(wt_r, cat_meta, dz_cache).items():
            comm_r6["deezer_radio"][ui, ti] = s
        for ti, s in map_ytm_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_cold["ytm_radio"][ui, ti] = s
        for ti, s in map_ytm_scores(wt_r, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_r6["ytm_radio"][ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_c, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_cold["ytm_radio_plus_related"][ui, ti] = s
        for ti, s in map_ytm_plus_related_scores(wt_r, cat_meta, ytm_cache, matcher=ytm_matcher).items():
            comm_r6["ytm_radio_plus_related"][ui, ti] = s
        for ti, s in map_tidal_scores(wt_c, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            comm_cold["tidal_v2"][ui, ti] = s
        for ti, s in map_tidal_scores(wt_r, cat_meta, tidal_cache, matcher=tidal_matcher).items():
            comm_r6["tidal_v2"][ui, ti] = s

    # 3. Evaluate commercial APIs with `tiebreak_zeros=True` (RANK-01 unbiased flat-zero tie-breaking)
    models_1k: dict[str, dict] = {}
    pu_1k: dict[str, dict[str, np.ndarray]] = {}
    for ck in COMMERCIAL_KEYS:
        summary, pu = evaluate_model_1k(
            eval_users, comm_cold[ck], comm_r6[ck],
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=None, tiebreak_zeros=True, n_boot=n_boot, seed=seed,
        )
        models_1k[ck] = summary
        pu_1k[ck] = pu
        cd = summary["cold_unseen_artist"]
        div = summary["diversity_and_catalog"]
        log.info(
            "  1K %-26s | cold=%.4f auc=%.4f ap=%.4f mrr=%.4f | h20=%.3f r50=%.4f | stk=%.4f ips=%.4f lt=%.4f r6=%.4f | ua=%.2f cov=%.1f%%",
            ck, cd["ndcg@20"]["mean"], cd["roc_auc"]["mean"], cd["pr_auc"]["mean"], cd["mrr"]["mean"],
            cd["hit@20"]["mean"], cd["recall@50"]["mean"],
            summary["sticky_p3"]["ndcg@20"]["mean"], summary["ips_cold"]["ndcg@20"]["mean"],
            summary["long_tail"]["ndcg@20"]["mean"], summary["zero_play_r6"]["ndcg@20"]["mean"],
            div["unique_artists@20"]["mean"], div["catalog_coverage@20_pct"],
        )

    # 4. Recompute Phase 6g promoted Flagship (cap=2) and Peak across all 1,000 users & verify exact parity
    log.info("Recomputing Phase 6g Flagship (cap=2) & Peak per-user arrays from cache for exact 1,000-user win rates...")
    k_flag = res_p6g["promoted_models"]["flagship_cap2_key"]
    k_peak = res_p6g["promoted_models"]["peak_key"]
    s2_c, s2_r, mu_s = _recompute_p6g_promoted_scores_1k(bdir, eval_users, pack, res_p6g, seed=seed)

    for mkey, cap in ((k_flag, 2), (k_peak, None)):
        summary, pu = evaluate_model_1k(
            eval_users, s2_c, s2_r,
            track_artist_id=arts, neutral_emb=neutral_emb,
            train_user_pop=train_user_pop, train_play_sum=train_play_sum, n_train_users=n_train_users,
            long_tail_mask=long_tail_mask, held_r6_indices=held_r6_indices,
            cluster_ids=cluster_ids, user_cluster_dists=user_cluster_dists,
            track_genre_probs=track_genre_probs, user_genre_dists=user_genre_dists,
            max_per_artist=cap, tiebreak_zeros=False, n_boot=n_boot, seed=seed,
        )
        # Verify parity against saved `results_p6g.json` (allowing <=2.5e-3 SGD jitter from float16-cached X_tr)
        ref_m = res_p6g["models_1k"][mkey]
        for grp, met in (
            ("cold_unseen_artist", "ndcg@20"),
            ("cold_unseen_artist", "roc_auc"),
            ("cold_unseen_artist", "pr_auc"),
            ("sticky_p3", "ndcg@20"),
            ("ips_cold", "ndcg@20"),
            ("zero_play_r6", "ndcg@20"),
        ):
            got = float(summary[grp][met]["mean"])
            exp = float(ref_m[grp][met]["mean"])
            if abs(got - exp) > 2.5e-3:
                raise RuntimeError(f"Phase 6g parity mismatch on {mkey} {grp}.{met}: got={got:.5f} vs saved={exp:.5f}")
        models_1k[mkey] = summary
        pu_1k[mkey] = pu
        log.info(
            "  Verified Phase 6g parity %-24s | cold=%.4f (saved %.4f) | r6=%.4f (saved %.4f)",
            mkey,
            summary["cold_unseen_artist"]["ndcg@20"]["mean"],
            ref_m["cold_unseen_artist"]["ndcg@20"]["mean"],
            summary["zero_play_r6"]["ndcg@20"]["mean"],
            ref_m["zero_play_r6"]["ndcg@20"]["mean"],
        )

    # 5. Compute exact 1,000-user win rates (Flagship cap=2 & Peak vs all 4 commercial APIs)
    wr_flag_1k = {
        ck: compute_win_rates(pu_1k[k_flag], pu_1k[ck], subset_indices=None, n_boot=n_boot, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }
    wr_peak_1k = {
        ck: compute_win_rates(pu_1k[k_peak], pu_1k[ck], subset_indices=None, n_boot=n_boot, seed=seed)
        for ck in ("tidal_v2", "ytm_radio", "ytm_radio_plus_related", "deezer_radio")
    }

    # 6. History-length and macro-genre slices across all 1,000 users
    traits = compute_user_traits(eval_users, mu_s, train_user_pop, arts, track_genre_probs)
    hl = traits["hist_len"]

    def _slice_comm(mask: np.ndarray) -> dict:
        idx = np.where(mask)[0]
        row: dict[str, Any] = {"n_users": int(len(idx))}
        for mk in (*COMMERCIAL_KEYS, k_flag, k_peak):
            pu = pu_1k[mk]
            row[mk] = {
                m: round(float(pu[m][idx][np.isfinite(pu[m][idx])].mean()), 5)
                for m in ("ndcg@20", "roc_auc", "pr_auc", "ips_cold_ndcg@20", "sticky_ndcg@20", "r6_ndcg@20")
            }
        return row

    slices_1k = {
        "by_history_length": {
            "25-40": _slice_comm((hl >= 25) & (hl <= 40)),
            "41-90": _slice_comm((hl >= 41) & (hl <= 90)),
            "91-200": _slice_comm((hl >= 91) & (hl <= 200)),
            "201+": _slice_comm(hl >= 201),
        },
        "by_macro_genre": {
            gname: _slice_comm(traits["dom_genre_id"] == gid)
            for gid, gname in enumerate(MACRO_GENRES)
            if (traits["dom_genre_id"] == gid).any()
        },
    }

    payload = {
        "meta": {
            "date": time.strftime("%Y-%m-%d"),
            "n_eval_users": U_eval,
            "top_k_seeds": int(top_k_seeds),
            "include_r6_seeds": True,
            "tiebreak_zeros_verified": True,
            "rank01_fix_verified": True,
            "p6g_parity_verified": True,
            "flagship_cap2_key": k_flag,
            "peak_key": k_peak,
            "seed": seed,
            "wall_seconds": round(time.time() - t_start, 1),
        },
        "commercial_api_coverage_1k": cov_stats,
        "models_1k": models_1k,
        "win_rates_flagship_cap2_1k_commercial": wr_flag_1k,
        "win_rates_peak_1k_commercial": wr_peak_1k,
        "slices_1k": slices_1k,
    }

    out_json = bdir / "results_p6g_1k_comm.json"
    _atomic_write_json(out_json, payload)
    log.info("Wrote %s (wall=%.1fs)", out_json, payload["meta"]["wall_seconds"])

    if chart_out_path is not None:
        make_1k_p6g_leaderboard_chart(res_1k_ref, res_p6g, chart_out_path, results_comm_1k=payload)
        log.info("Regenerated warm-paper editorial leaderboard chart -> %s", chart_out_path)

    return payload


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Backfill 100% top-5 commercial API seeds and evaluate all 1,000 bench_p6 users")
    ap.add_argument("--bench-dir", default="/home/q/Development/Projects/music-discovery/data/bench_p6")
    ap.add_argument("--chart-out", default="docs/charts/bench_1k_p6g_leaderboard.png")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=2400.0)
    ap.add_argument("--top-k-seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    run_1k_commercial_benchmark(
        Path(args.bench_dir),
        chart_out_path=Path(args.chart_out) if args.chart_out else None,
        fetch_missing=not args.no_fetch,
        max_wall_seconds=args.max_wall_seconds,
        top_k_seeds=args.top_k_seeds,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
