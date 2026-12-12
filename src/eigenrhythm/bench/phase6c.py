"""Phase 6c leak-free 258-user, 5-regime ablation & head-duel benchmark runner.

Strictly READ-ONLY on shared Phase 6 artifacts (`corpus.sqlite`, `embeddings_v2/*`, `results.json`).
Writes ONLY to isolated `p6c_*` cache files and `results_p6c.json`.

Guarantees:
  - Exact same 258 users, temporal splits, cold-unseen-artist splits, session transitions,
    long-tail mask, neutral ILD/Calibration-KL audio space, and 95% bootstrap CIs as Phase 6.
  - Strictly unsupervised catalog PCA whitening (zero user labels).
  - Strict 5-fold user CV for ALL cross-user models (`WhitenedCFProjector` and `Head C`):
      * On `temporal`: fold `f` trains strictly on `train_users`' pre-cutoff interactions.
      * On `cold_unseen_artist`: fold `f` strips EVERY artist in
        `union(c_splits[u].held_out_artists for u in fold_f)` from ALL training users'
        histories, co-occurrence pairs, targets, and negative pools!
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.baselines import (
    build_cooccurrence_pairs,
    score_exp_centroid_session,
)
from eigenrhythm.bench.dynamicity import compute_dynamicity_features
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    diversity_and_calibration_metrics,
    fast_roc_auc,
    fit_catalog_taste_clusters,
    load_benchmark_corpus,
    make_cold_artist_split,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
    rank_subset,
)
from eigenrhythm.model.heads_v2 import (
    compute_csls_hubness,
    score_concave_dynamicity_ridge,
    score_multiview_ridge_kernel,
    train_eval_xuser_transformer_5fold,
    train_score_lean_maxsim_v2,
    train_whitened_cf_projector,
    zscore_rows,
)
from eigenrhythm.model.whitening import PCAWhitener

log = logging.getLogger(__name__)


def make_stratified_user_folds(users: list, n_folds: int = 5, seed: int = 7) -> list[list[int]]:
    """Deterministic macro-genre stratified K-fold user split."""
    rng = np.random.default_rng(seed)
    by_g: dict[str, list[int]] = {}
    for ui, u in enumerate(users):
        by_g.setdefault(u.genre_bucket, []).append(ui)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for g in sorted(by_g.keys()):
        arr = list(by_g[g])
        rng.shuffle(arr)
        for k, ui in enumerate(arr):
            folds[k % n_folds].append(ui)
    return [sorted(f) for f in folds]


def load_or_build_whitened_views(bench_dir: Path, data: dict, seed: int = 7) -> dict[str, np.ndarray]:
    """Load or build strictly unsupervised catalog PCA-whitened views & fixed dynamicity_v2."""
    cache_p = bench_dir / "p6c_whitened_views.npz"
    if cache_p.exists():
        with np.load(cache_p) as d:
            if d["mu_sharp"].shape[0] == data["N"]:
                log.info("loaded cached unsupervised whitened views from %s", cache_p)
                return {k: np.array(d[k]) for k in d.files}

    t0 = time.time()
    N = data["N"]
    mulan_raw = np.asarray(data["mulan"], dtype=np.float32)
    mulan_mean = mulan_raw.mean(axis=1)

    mu_sharp = PCAWhitener.fit(mulan_mean, k=384, lam=5e-5, seed=seed).transform(mulan_mean, l2_norm=True)
    mu_mid = PCAWhitener.fit(mulan_mean, k=384, lam=5e-4, seed=seed).transform(mulan_mean, l2_norm=True)
    mu_smooth = PCAWhitener.fit(mulan_mean, k=384, lam=3e-3, seed=seed).transform(mulan_mean, l2_norm=True)
    mu_chunks = PCAWhitener.fit(
        mulan_raw.reshape(-1, mulan_raw.shape[-1]), k=256, lam=3e-4, max_samples=12000, seed=seed
    ).transform(mulan_raw, l2_norm=True)

    omar_raw = np.asarray(data["omar"], dtype=np.float32)
    om_parts = []
    for g in range(omar_raw.shape[2]):
        og = omar_raw[:, :, g, :].mean(axis=1)
        xc = og.astype(np.float64) - og.astype(np.float64).mean(axis=0, keepdims=True)
        eigs = np.sort(np.linalg.eigvalsh((xc.T @ xc) / max(N, 1)))[::-1]
        lam_g = float(max(0.05 * eigs[min(1, len(eigs) - 1)], 1e-4))
        om_parts.append(PCAWhitener.fit(og, k=128, lam=lam_g, seed=seed + g).transform(og, l2_norm=True))
    omar_w = np.concatenate(om_parts, axis=1)
    omar_w /= np.linalg.norm(omar_w, axis=1, keepdims=True) + 1e-8

    stems_raw = np.asarray(data["omar_stems"], dtype=np.float32)
    act_raw = np.asarray(data["stem_active"], dtype=bool)
    st_parts = []
    for s in range(stems_raw.shape[2]):
        a_s = act_raw[:, :, s : s + 1]
        st_s = stems_raw[:, :, s, :, :].mean(axis=2)
        pooled_s = (st_s * a_s).sum(axis=1) / np.maximum(a_s.sum(axis=1), 1.0)
        pres = a_s.sum(axis=1)[:, 0] > 0
        W_s = np.zeros((N, 96), dtype=np.float32)
        if pres.sum() >= 16:
            W_s[pres] = PCAWhitener.fit(pooled_s[pres], k=96, lam=0.005, seed=seed + 20 + s).transform(
                pooled_s[pres], l2_norm=True
            )
        st_parts.append(W_s)
    stems_w = np.concatenate(st_parts, axis=1)
    stems_w /= np.linalg.norm(stems_w, axis=1, keepdims=True) + 1e-8

    dyn_raw = np.asarray(data["dynamics"], dtype=np.float32).mean(axis=1)
    dynamics_w = np.clip(
        (dyn_raw - dyn_raw.mean(axis=0, keepdims=True)) / (dyn_raw.std(axis=0, keepdims=True) + 1e-6), -4.0, 4.0
    ).astype(np.float32)

    dynamicity_v2 = compute_dynamicity_features(
        data["omar_temporal"],
        data["omar_stems"],
        data["stem_active"],
        data["dynamics"],
        mulan=data["mulan"],
        whiten_omar=True,
        bounded_transform=True,
        seed=seed,
    )

    views = {
        "mu_sharp": mu_sharp,
        "mu_mid": mu_mid,
        "mu_smooth": mu_smooth,
        "mu_chunks": mu_chunks,
        "omar_w": omar_w.astype(np.float32),
        "stems_w": stems_w.astype(np.float32),
        "dynamics_w": dynamics_w,
        "dynamicity_v2": dynamicity_v2,
        "r_sharp": compute_csls_hubness(mu_sharp, 20),
        "r_mid": compute_csls_hubness(mu_mid, 20),
        "r_smooth": compute_csls_hubness(mu_smooth, 20),
        "r_omar": compute_csls_hubness(omar_w, 20),
        "r_stems": compute_csls_hubness(stems_w, 20),
    }
    np.savez(cache_p, **views)
    log.info("built and cached whitened views in %.1fs -> %s", time.time() - t0, cache_p)
    return views


def _pack_split_items(splits: list) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Extract per-user (idxs, log1p_counts) and (idxs, log1p_counts, recency_01) strictly from train_events."""
    items_only = []
    items_with_rec = []
    for sp in splits:
        ct: dict[int, int] = {}
        last_ts: dict[int, int] = {}
        t_max = max((ts for ts, _ in sp.train_events), default=1)
        t_min = min((ts for ts, _ in sp.train_events), default=0)
        span = max(float(t_max - t_min), 1.0)
        for ts, idx in sp.train_events:
            ct[idx] = ct.get(idx, 0) + 1
            last_ts[idx] = ts
        idxs = np.array(sorted(ct.keys()), dtype=np.int64)
        w = np.array([math.log1p(ct[int(i)]) for i in idxs], dtype=np.float32)
        rec = np.array([(last_ts[int(i)] - t_min) / span for i in idxs], dtype=np.float32)
        items_only.append((idxs, w))
        items_with_rec.append((idxs, w, rec))
    return items_only, items_with_rec


def _score_weighted_centroid(emb: np.ndarray, user_items: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    U = len(user_items)
    D = emb.shape[1]
    C = np.zeros((U, D), dtype=np.float32)
    for ui, (idxs, w) in enumerate(user_items):
        if len(idxs) == 0:
            continue
        c = (emb[idxs] * w[:, None]).sum(axis=0)
        C[ui] = c / (np.linalg.norm(c) + 1e-8)
    return (C @ emb.T).astype(np.float32)


def run_phase6c_benchmark(bench_dir: Path, *, seed: int = 7) -> dict:
    """Run the full 258-user 5-regime Phase 6c ablation & head-duel suite -> results_p6c.json."""
    t_start = time.time()
    torch.set_num_threads(max(1, min(12, (os.cpu_count() or 8) // 2)))

    data = load_benchmark_corpus(bench_dir)
    N: int = data["N"]
    users = data["users"]
    U = len(users)
    track_artist_id: np.ndarray = data["track_artist_id"]
    log.info("Phase 6c benchmark: U=%d users, N=%d tracks, A=%d artists", U, N, int(track_artist_id.max() + 1))

    # 1. Exact Phase 6 splits (identical zero-leakage protocol)
    t_splits = [make_temporal_split(u.listens, train_frac=0.80) for u in users]
    c_splits = [make_cold_artist_split(u.listens, track_artist_id, holdout_frac=0.20, seed=42 + i) for i, u in enumerate(users)]
    sess_cases = [
        make_session_samples(u.listens, t_splits[i].cutoff_ts, track_artist_id, max_len=12, session_gap_s=1800)
        for i, u in enumerate(users)
    ]

    for ui in range(U):
        tsp, csp = t_splits[ui], c_splits[ui]
        if tsp.train_events and tsp.test_events:
            assert max(t for t, _ in tsp.train_events) < min(t for t, _ in tsp.test_events)
        assert tsp.new_test_tracks.isdisjoint(tsp.train_tracks)
        assert csp.seen_artists.isdisjoint(csp.held_out_artists)

    ut_items, ut_rec = _pack_split_items(t_splits)
    uc_items, uc_rec = _pack_split_items(c_splits)

    X_temp = np.zeros((U, N), dtype=np.float32)
    X_cold = np.zeros((U, N), dtype=np.float32)
    train_user_pop = np.zeros(N, dtype=np.int64)
    train_play_pop = np.zeros(N, dtype=np.float32)
    for ui in range(U):
        idxs_t, w_t = ut_items[ui]
        X_temp[ui, idxs_t] = w_t
        train_user_pop[idxs_t] += 1
        train_play_pop[idxs_t] += w_t
        idxs_c, w_c = uc_items[ui]
        X_cold[ui, idxs_c] = w_c

    pop_score = train_user_pop.astype(np.float32) + 0.01 * train_play_pop
    pop_median = float(np.median(pop_score))
    long_tail_mask = pop_score <= pop_median
    all_indices = np.arange(N, dtype=np.int64)

    # Exact Phase 6 neutral frozen audio space for ILD@20 & Calibration KL@20 (100% apples-to-apples!)
    om_raw_p = np.asarray(data["omar_temporal"], dtype=np.float32).mean(axis=(1, 2, 3))
    om_raw_n = (om_raw_p - om_raw_p.mean(axis=0, keepdims=True)) / (om_raw_p.std(axis=0, keepdims=True) + 1e-6)
    om_raw_n /= np.linalg.norm(om_raw_n, axis=1, keepdims=True) + 1e-8
    mu_raw_p = np.asarray(data["mulan"], dtype=np.float32).mean(axis=1)
    mu_raw_n = mu_raw_p / (np.linalg.norm(mu_raw_p, axis=1, keepdims=True) + 1e-8)
    neutral_emb = np.concatenate([om_raw_n, mu_raw_n], axis=1)
    neutral_emb /= np.linalg.norm(neutral_emb, axis=1, keepdims=True) + 1e-8
    neutral_emb = neutral_emb.astype(np.float32)
    del om_raw_p, om_raw_n, mu_raw_p, mu_raw_n

    K_CLUSTERS = 16
    cluster_ids = fit_catalog_taste_clusters(neutral_emb, k_clusters=K_CLUSTERS, seed=seed)
    user_cluster_dists: list[np.ndarray] = []
    for ui in range(U):
        p = np.zeros(K_CLUSTERS, dtype=np.float64)
        for _, idx in t_splits[ui].train_events:
            p[int(cluster_ids[idx])] += 1.0
        p /= max(p.sum(), 1.0)
        user_cluster_dists.append(p)

    # 2. Load/build strictly unsupervised whitened views
    views = load_or_build_whitened_views(bench_dir, data, seed=seed)
    mu_sharp = views["mu_sharp"]
    mu_mid = views["mu_mid"]
    mu_smooth = views["mu_smooth"]
    omar_w = views["omar_w"]
    stems_w = views["stems_w"]
    dyn_w = views["dynamics_w"]
    dyn_v2 = views["dynamicity_v2"]
    r_sharp = views["r_sharp"]
    r_mid = views["r_mid"]
    r_smooth = views["r_smooth"]
    r_omar = views["r_omar"]
    r_stems = views["r_stems"]

    # 3. Stratified 5-fold user CV for strict zero-leakage CF projector & Head C
    folds = make_stratified_user_folds(users, n_folds=5, seed=seed)
    user_to_fold = [0] * U
    for fi, f_users in enumerate(folds):
        for ui in f_users:
            user_to_fold[ui] = fi

    fold_held_artists: list[set[int]] = []
    for fi, f_users in enumerate(folds):
        held = set()
        for ui in f_users:
            held |= c_splits[ui].held_out_artists
        fold_held_artists.append(held)

    # Train or load cached 5-fold WhitenedCFProjector (temporal & cold_unseen_artist!)
    cf_cache_p = bench_dir / "p6c_cf_folds.npz"
    if cf_cache_p.exists():
        with np.load(cf_cache_p) as d:
            cf_t_folds = [np.array(d[f"cf_t_{fi}"]) for fi in range(5)]
            cf_c_folds = [np.array(d[f"cf_c_{fi}"]) for fi in range(5)]
            r_cf_t_folds = [np.array(d[f"r_cf_t_{fi}"]) for fi in range(5)]
            r_cf_c_folds = [np.array(d[f"r_cf_c_{fi}"]) for fi in range(5)]
            log.info("loaded cached 5-fold WhitenedCFProjector embeddings from %s", cf_cache_p)
    else:
        t_cf = time.time()
        cf_t_folds, cf_c_folds, r_cf_t_folds, r_cf_c_folds = [], [], [], []
        for fi, f_users in enumerate(folds):
            val_set = set(f_users)
            tr_users = [u for u in range(U) if u not in val_set]

            # Temporal fold: strictly train_users' pre-cutoff pairs (zero val user leakage!)
            pairs_t, w_t = build_cooccurrence_pairs(X_temp[tr_users], track_artist_id, min_cooccur=2, seed=seed + fi)
            _, cf_t = train_whitened_cf_projector(
                mu_sharp, mu_smooth, omar_w, stems_w, dyn_w,
                pairs_t, w_t, track_artist_id, steps=420, geo_weight=0.45, seed=seed + fi,
            )
            cf_t_folds.append(cf_t)
            r_cf_t_folds.append(compute_csls_hubness(cf_t, 20))

            # Cold fold: strip EVERY held-out artist of val fold from ALL train users!
            held_f = fold_held_artists[fi]
            allow_mask = np.array([int(a) not in held_f for a in track_artist_id], dtype=bool)
            Xc_tr = X_cold[tr_users].copy()
            Xc_tr[:, ~allow_mask] = 0.0
            pairs_c, w_c = build_cooccurrence_pairs(Xc_tr, track_artist_id, min_cooccur=2, seed=seed + 100 + fi)
            # Hard zero-leakage assertion: ZERO held-out artists of val fold appear in ANY pair!
            if len(pairs_c) > 0:
                p_arts = set(int(a) for a in track_artist_id[pairs_c.ravel()])
                assert p_arts.isdisjoint(held_f), f"cold CF fold {fi} leaked held-out artist!"
            _, cf_c = train_whitened_cf_projector(
                mu_sharp, mu_smooth, omar_w, stems_w, dyn_w,
                pairs_c, w_c, track_artist_id, steps=420, geo_weight=0.45, seed=seed + 100 + fi,
            )
            cf_c_folds.append(cf_c)
            r_cf_c_folds.append(compute_csls_hubness(cf_c, 20))
            log.info("  WhitenedCFProjector fold %d/5 done (pairs_t=%d, pairs_c=%d, held_arts=%d)",
                     fi + 1, len(pairs_t), len(pairs_c), len(held_f))
        save_kw = {}
        for fi in range(5):
            save_kw[f"cf_t_{fi}"] = cf_t_folds[fi]
            save_kw[f"cf_c_{fi}"] = cf_c_folds[fi]
            save_kw[f"r_cf_t_{fi}"] = r_cf_t_folds[fi]
            save_kw[f"r_cf_c_{fi}"] = r_cf_c_folds[fi]
        np.savez(cf_cache_p, **save_kw)
        log.info("5-fold WhitenedCFProjector complete in %.1fs -> %s", time.time() - t_cf, cf_cache_p)

    # Helper to run fold-aware Head A over 5 folds cleanly
    def _run_head_a_5fold(fold_specs: list[list[tuple[str, np.ndarray, np.ndarray | None, float, float]]], u_items):
        out = np.zeros((U, N), dtype=np.float32)
        for fi, f_users in enumerate(folds):
            sub_items = [u_items[ui] for ui in f_users]
            sub_sc = score_multiview_ridge_kernel(fold_specs[fi], sub_items, ridge_lam=10.0, ridge_bg=3.0, vmf_tau=0.14, csls_alpha=0.35)
            for k_i, ui in enumerate(f_users):
                out[ui] = sub_sc[k_i]
        return out

    # 4. Run clean step-by-step ablation ladder across all 258 users!
    temporal_scores: dict[str, np.ndarray] = {}
    cold_scores: dict[str, np.ndarray] = {}

    # Step 1 (Bug #1): PCA-whitened MuQ-MuLan centroid alone (zero training!)
    log.info("scoring Bug #1 & #2 ablations (whitened MuLan + whitened OMAR/stems weights)...")
    temporal_scores["p6c_01_whitened_mulan_centroid"] = _score_weighted_centroid(mu_mid, ut_items)
    cold_scores["p6c_01_whitened_mulan_centroid"] = _score_weighted_centroid(mu_mid, uc_items)

    # Step 2 (Bug #2): Ablate whitened OMAR-RQ + whitened stems down-weight (0.0 vs 0.15 vs 0.30)
    om_st_cat = np.concatenate([omar_w, stems_w], axis=1)
    om_st_cat /= np.linalg.norm(om_st_cat, axis=1, keepdims=True) + 1e-8
    for tag, w_os in [("p6c_02_whitened_mulan_omst_015", 0.15), ("p6c_02b_whitened_mulan_omst_030", 0.30)]:
        comb = np.concatenate([mu_mid, w_os * om_st_cat], axis=1)
        comb /= np.linalg.norm(comb, axis=1, keepdims=True) + 1e-8
        temporal_scores[tag] = _score_weighted_centroid(comb, ut_items)
        cold_scores[tag] = _score_weighted_centroid(comb, uc_items)

    # Step 3 (Bug #3): Upgraded Whitened-Input Residual SigLIP+InfoNCE CF projector alone (Ridge, strict 5-fold!)
    log.info("scoring Bug #3 ablation (WhitenedCFProjector alone)...")
    temporal_scores["p6c_03_whitened_cf_proj"] = _run_head_a_5fold(
        [[("cf", cf_t_folds[f], r_cf_t_folds[f], 0.55, 0.45)] for f in range(5)], ut_items
    )
    cold_scores["p6c_03_whitened_cf_proj"] = _run_head_a_5fold(
        [[("cf", cf_c_folds[f], r_cf_c_folds[f], 0.55, 0.45)] for f in range(5)], uc_items
    )

    # Step 4 (Head A): Multi-View Closed-Form Ridge + vMF/CSLS (Pure Audio vs +cf_distill)
    log.info("scoring Head A (Multi-View Closed-Form Ridge + Kernel: pure audio & +cf_distill)...")
    head_a_audio_spec = [
        ("mu_sharp", mu_sharp, r_sharp, 0.30, 0.35),
        ("mu_smooth", mu_smooth, r_smooth, 0.25, 0.00),
        ("omar_w", omar_w, r_omar, 0.00, 0.05),
        ("stems_w", stems_w, r_stems, 0.00, 0.05),
    ]
    temporal_scores["p6c_04a_head_a_ridge_audio"] = score_multiview_ridge_kernel(head_a_audio_spec, ut_items)
    cold_scores["p6c_04a_head_a_ridge_audio"] = score_multiview_ridge_kernel(head_a_audio_spec, uc_items)

    head_a_cf_t_specs = [
        [
            ("mu_sharp", mu_sharp, r_sharp, 0.20, 0.22),
            ("mu_smooth", mu_smooth, r_smooth, 0.16, 0.00),
            ("cf", cf_t_folds[f], r_cf_t_folds[f], 0.20, 0.16),
            ("omar_w", omar_w, r_omar, 0.00, 0.03),
            ("stems_w", stems_w, r_stems, 0.00, 0.03),
        ]
        for f in range(5)
    ]
    head_a_cf_c_specs = [
        [
            ("mu_sharp", mu_sharp, r_sharp, 0.20, 0.22),
            ("mu_smooth", mu_smooth, r_smooth, 0.16, 0.00),
            ("cf", cf_c_folds[f], r_cf_c_folds[f], 0.20, 0.16),
            ("omar_w", omar_w, r_omar, 0.00, 0.03),
            ("stems_w", stems_w, r_stems, 0.00, 0.03),
        ]
        for f in range(5)
    ]
    temporal_scores["p6c_04b_head_a_ridge_cf"] = _run_head_a_5fold(head_a_cf_t_specs, ut_items)
    cold_scores["p6c_04b_head_a_ridge_cf"] = _run_head_a_5fold(head_a_cf_c_specs, uc_items)

    # Step 5 (Head B): Fixed-Backbone Lean Signed MaxSim v2 (Pure Audio, +cf_distill, & Easy-Neg Ablation!)
    log.info("training & scoring Head B (Fixed-Backbone Lean Signed MaxSim v2: audio, +cf, easy-neg ablation)...")
    t_b = time.time()
    temporal_scores["p6c_05a_head_b_maxsim_v2_audio"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth]] * 5, [r_mid] * 5, user_to_fold, ut_items, track_artist_id,
        hard_neg_mode="mixed", seed=seed,
    )
    cold_scores["p6c_05a_head_b_maxsim_v2_audio"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth]] * 5, [r_mid] * 5, user_to_fold, uc_items, track_artist_id,
        hard_neg_mode="mixed", seed=seed + 1000,
    )
    temporal_scores["p6c_05b_head_b_maxsim_v2_cf"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_t_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, ut_items, track_artist_id,
        hard_neg_mode="mixed", seed=seed,
    )
    cold_scores["p6c_05b_head_b_maxsim_v2_cf"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_c_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, uc_items, track_artist_id,
        hard_neg_mode="mixed", seed=seed + 1000,
    )
    # Direct Bug #5 ablation: identical Head B (+cf) but with Phase 6 easy-only PU negatives (q <= 0.40)!
    temporal_scores["p6c_05c_head_b_easy_neg_ablation"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_t_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, ut_items, track_artist_id,
        hard_neg_mode="easy_only", seed=seed,
    )
    cold_scores["p6c_05c_head_b_easy_neg_ablation"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_c_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, uc_items, track_artist_id,
        hard_neg_mode="easy_only", seed=seed + 1000,
    )
    log.info("Head B variants complete in %.1fs", time.time() - t_b)

    # Step 6 (Head C): Cross-User In-Context Set-to-Query Attention Transformer (Strict 5-Fold User CV!)
    log.info("training & scoring Head C (Cross-User Set-to-Query Transformer: pure audio & +cf_distill)...")
    t_c = time.time()
    temporal_scores["p6c_06a_head_c_xuser_ctx_audio"] = train_eval_xuser_transformer_5fold(
        [[mu_sharp, mu_smooth, omar_w, stems_w]] * 5, folds, ut_rec, track_artist_id, r_sharp,
        fold_excluded_artists=None, steps=140, seed=seed,
    )
    cold_scores["p6c_06a_head_c_xuser_ctx_audio"] = train_eval_xuser_transformer_5fold(
        [[mu_sharp, mu_smooth, omar_w, stems_w]] * 5, folds, uc_rec, track_artist_id, r_sharp,
        fold_excluded_artists=fold_held_artists, steps=140, seed=seed + 1000,
    )
    temporal_scores["p6c_06b_head_c_xuser_ctx_cf"] = train_eval_xuser_transformer_5fold(
        [[mu_sharp, mu_smooth, cf_t_folds[f], omar_w, stems_w] for f in range(5)], folds, ut_rec, track_artist_id, r_sharp,
        fold_excluded_artists=None, steps=140, seed=seed,
    )
    cold_scores["p6c_06b_head_c_xuser_ctx_cf"] = train_eval_xuser_transformer_5fold(
        [[mu_sharp, mu_smooth, cf_c_folds[f], omar_w, stems_w] for f in range(5)], folds, uc_rec, track_artist_id, r_sharp,
        fold_excluded_artists=fold_held_artists, steps=140, seed=seed + 1000,
    )
    log.info("Head C variants complete in %.1fs", time.time() - t_c)

    # Step 7: Clean Head A + Head B Fusion (+cf_distill) combining global/vMF mastery + local hard-neg precision
    temporal_scores["p6c_07_head_ab_fusion_cf"] = (
        0.50 * zscore_rows(temporal_scores["p6c_04b_head_a_ridge_cf"])
        + 0.50 * zscore_rows(temporal_scores["p6c_05b_head_b_maxsim_v2_cf"])
    )
    cold_scores["p6c_07_head_ab_fusion_cf"] = (
        0.50 * zscore_rows(cold_scores["p6c_04b_head_a_ridge_cf"])
        + 0.50 * zscore_rows(cold_scores["p6c_05b_head_b_maxsim_v2_cf"])
    )

    # Step 8 (Bug #4): Honest ablation of FIXED dynamicity (whitened OMAR+MuLan, bounded, strictly concave)
    log.info("ablation Bug #4 (+fixed_dynamicity on Head B and Head A)...")
    temporal_scores["p6c_08a_head_b_cf_+fixed_dyn"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_t_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, ut_items, track_artist_id,
        dynamicity_v2=dyn_v2, hard_neg_mode="mixed", seed=seed,
    )
    cold_scores["p6c_08a_head_b_cf_+fixed_dyn"] = train_score_lean_maxsim_v2(
        [[mu_sharp, mu_smooth, cf_c_folds[f]] for f in range(5)], [r_mid] * 5, user_to_fold, uc_items, track_artist_id,
        dynamicity_v2=dyn_v2, hard_neg_mode="mixed", seed=seed + 1000,
    )
    dyn_bonus_t = score_concave_dynamicity_ridge(dyn_v2, ut_items, lam=8.0, max_bonus=0.20)
    dyn_bonus_c = score_concave_dynamicity_ridge(dyn_v2, uc_items, lam=8.0, max_bonus=0.20)
    temporal_scores["p6c_08b_head_a_cf_+fixed_dyn"] = (
        zscore_rows(temporal_scores["p6c_04b_head_a_ridge_cf"]) + 0.15 * dyn_bonus_t
    )
    cold_scores["p6c_08b_head_a_cf_+fixed_dyn"] = (
        zscore_rows(cold_scores["p6c_04b_head_a_ridge_cf"]) + 0.15 * dyn_bonus_c
    )

    # 5. Evaluate Regimes 1, 2, 3, and 5 across all Phase 6c models (identical to eval_suite.py!)
    model_order = list(temporal_scores.keys())
    genres = sorted({u.genre_bucket for u in users})
    results_by_model: dict[str, dict] = {}
    per_genre_results: dict[str, dict[str, dict]] = {g: {} for g in genres}

    for mname in model_order:
        sc_t_mat = temporal_scores[mname]
        sc_c_mat = cold_scores[mname]

        m_overall: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_new: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "mrr": []}
        m_cold: dict[str, list[float]] = {"ndcg@20": [], "recall@50": [], "roc_auc": []}
        m_lt_div: dict[str, list[float]] = {
            "long_tail_ndcg@20": [],
            "novelty@20": [],
            "ild@20": [],
            "unique_artists@20": [],
            "calibration_kl@20": [],
        }
        g_track: dict[str, dict[str, list[float]]] = {
            g: {"overall_ndcg@20": [], "new_ndcg@20": [], "cold_ndcg@20": [], "cold_auc": [], "lt_ndcg@20": []}
            for g in genres
        }

        for ui, u in enumerate(users):
            g = u.genre_bucket
            tsp = t_splits[ui]
            csp = c_splits[ui]
            sc_t = sc_t_mat[ui]
            sc_c = sc_c_mat[ui]

            if tsp.overall_test_tracks:
                top_ov = rank_subset(sc_t, all_indices, top_k=100)
                rm = rank_metrics_from_top(top_ov, tsp.overall_test_tracks)
                m_overall["ndcg@20"].append(rm["ndcg"])
                m_overall["recall@50"].append(rm["recall"])
                m_overall["mrr"].append(rm["mrr"])
                g_track[g]["overall_ndcg@20"].append(rm["ndcg"])

            unheard_mask = np.ones(N, dtype=bool)
            if tsp.train_tracks:
                unheard_mask[list(tsp.train_tracks)] = False
            unheard_idx = np.where(unheard_mask)[0]
            top_new = rank_subset(sc_t, unheard_idx, top_k=100)

            if tsp.new_test_tracks:
                rm_n = rank_metrics_from_top(top_new, tsp.new_test_tracks)
                m_new["ndcg@20"].append(rm_n["ndcg"])
                m_new["recall@50"].append(rm_n["recall"])
                m_new["mrr"].append(rm_n["mrr"])
                g_track[g]["new_ndcg@20"].append(rm_n["ndcg"])

                lt_targets = {ti for ti in tsp.new_test_tracks if long_tail_mask[ti]}
                if lt_targets:
                    lt_unheard = unheard_idx[long_tail_mask[unheard_idx]]
                    rm_lt = rank_metrics_from_top(rank_subset(sc_t, lt_unheard, top_k=50), lt_targets)
                    m_lt_div["long_tail_ndcg@20"].append(rm_lt["ndcg"])
                    g_track[g]["lt_ndcg@20"].append(rm_lt["ndcg"])

            dc = diversity_and_calibration_metrics(
                top_new[:20], track_artist_id, neutral_emb, train_user_pop, U, cluster_ids, user_cluster_dists[ui]
            )
            m_lt_div["novelty@20"].append(dc["novelty"])
            m_lt_div["ild@20"].append(dc["ild"])
            m_lt_div["unique_artists@20"].append(dc["unique_artists"])
            m_lt_div["calibration_kl@20"].append(dc["calibration_kl"])

            if csp.test_tracks:
                cand_c = np.where(np.array([int(a) not in csp.seen_artists for a in track_artist_id], dtype=bool))[0]
                top_c = rank_subset(sc_c, cand_c, top_k=100)
                rm_c = rank_metrics_from_top(top_c, csp.test_tracks)
                pos_mask_c = np.array([int(idx) in csp.test_tracks for idx in cand_c], dtype=bool)
                auc_c = fast_roc_auc(sc_c[cand_c], pos_mask_c)
                m_cold["ndcg@20"].append(rm_c["ndcg"])
                m_cold["recall@50"].append(rm_c["recall"])
                m_cold["roc_auc"].append(auc_c)
                g_track[g]["cold_ndcg@20"].append(rm_c["ndcg"])
                g_track[g]["cold_auc"].append(auc_c)

        results_by_model[mname] = {
            "overall_chrono": {k: bootstrap_ci(v) for k, v in m_overall.items()},
            "chrono_new": {k: bootstrap_ci(v) for k, v in m_new.items()},
            "cold_unseen_artist": {k: bootstrap_ci(v) for k, v in m_cold.items()},
            "long_tail_and_diversity": {k: bootstrap_ci(v) for k, v in m_lt_div.items()},
        }
        for g in genres:
            per_genre_results[g][mname] = {k: bootstrap_ci(v) for k, v in g_track[g].items()}

    # 6. Regime 4: session_next_cross_artist (247 users, 5,751 transitions)
    log.info("evaluating Regime 4 (session_next_cross_artist)...")
    # Build per-fold whitened session embedding (mu_sharp + cf_t_fold) strictly from fold's temporal CF
    sess_emb_folds = []
    for fi in range(5):
        se = np.concatenate([mu_sharp, cf_t_folds[fi]], axis=1)
        se /= np.linalg.norm(se, axis=1, keepdims=True) + 1e-8
        sess_emb_folds.append(se.astype(np.float32))

    session_models = [
        "p6c_head_a_ridge_cf_static",
        "p6c_head_b_maxsim_v2_cf_static",
        "p6c_head_c_xuser_ctx_cf_static",
        "p6c_head_ab_fusion_cf_static",
        "p6c_head_a_ridge_cf_exp_a020",
        "p6c_head_ab_fusion_cf_exp_a020",
        "p6c_head_ab_fusion_cf_exp_a050",
    ]
    sess_user_hits: dict[str, list[float]] = {m: [] for m in session_models}
    sess_user_mrrs: dict[str, list[float]] = {m: [] for m in session_models}

    for ui, cases in enumerate(sess_cases):
        if not cases:
            continue
        fi = user_to_fold[ui]
        se = sess_emb_folds[fi]
        ha_s = temporal_scores["p6c_04b_head_a_ridge_cf"][ui]
        hb_s = temporal_scores["p6c_05b_head_b_maxsim_v2_cf"][ui]
        hc_s = temporal_scores["p6c_06b_head_c_xuser_ctx_cf"][ui]
        hab_s = temporal_scores["p6c_07_head_ab_fusion_cf"][ui]

        u_hits = {m: [] for m in session_models}
        u_mrrs = {m: [] for m in session_models}
        for case in cases:
            same_prev_art = track_artist_id == case.prev_artist_id
            tgt = case.target_idx
            cand_scores = {
                "p6c_head_a_ridge_cf_static": ha_s,
                "p6c_head_b_maxsim_v2_cf_static": hb_s,
                "p6c_head_c_xuser_ctx_cf_static": hc_s,
                "p6c_head_ab_fusion_cf_static": hab_s,
                "p6c_head_a_ridge_cf_exp_a020": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, se, ha_s, blend_alpha=0.20
                ),
                "p6c_head_ab_fusion_cf_exp_a020": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, se, hab_s, blend_alpha=0.20
                ),
                "p6c_head_ab_fusion_cf_exp_a050": score_exp_centroid_session(
                    case.prefix_events, case.target_ts, se, hab_s, blend_alpha=0.50
                ),
            }
            for m, sc in cand_scores.items():
                tgt_sc = float(sc[tgt])
                rank = int(((sc > tgt_sc) & (~same_prev_art)).sum()) + 1
                u_hits[m].append(1.0 if rank <= 20 else 0.0)
                u_mrrs[m].append(1.0 / rank)
        for m in session_models:
            sess_user_hits[m].append(float(np.mean(u_hits[m])))
            sess_user_mrrs[m].append(float(np.mean(u_mrrs[m])))

    session_results = {
        m: {"hit@20": bootstrap_ci(sess_user_hits[m]), "mrr": bootstrap_ci(sess_user_mrrs[m])}
        for m in session_models
    }

    # Include Phase 6 read-only reference baselines for direct comparison
    ref_p = bench_dir / "results.json"
    p6_ref = json.loads(ref_p.read_text()) if ref_p.exists() else {}

    out = {
        "meta": {
            "phase": "6c",
            "n_users": U,
            "n_catalog_tracks": N,
            "n_catalog_artists": int(track_artist_id.max() + 1),
            "n_folds_cv": 5,
            "cold_fold_held_artist_counts": [len(h) for h in fold_held_artists],
            "n_session_users": sum(1 for sc in sess_cases if sc),
            "n_session_cases": sum(len(sc) for sc in sess_cases),
            "wall_seconds": round(time.time() - t_start, 1),
        },
        "phase6_reference_models": p6_ref.get("models", {}),
        "phase6_reference_session": p6_ref.get("session_next_cross_artist", {}),
        "models": results_by_model,
        "session_next_cross_artist": session_results,
        "per_genre": per_genre_results,
    }
    res_p = bench_dir / "results_p6c.json"
    res_p.write_text(json.dumps(out, indent=2))
    log.info("Phase 6c benchmark complete in %.1fs -> %s", out["meta"]["wall_seconds"], res_p)
    return out


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run Phase 6c 258-user overhaul benchmark suite")
    ap.add_argument("--dir", default="/home/q/Development/Projects/music-discovery/data/bench_p6")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    run_phase6c_benchmark(Path(args.dir), seed=args.seed)


if __name__ == "__main__":
    main()
