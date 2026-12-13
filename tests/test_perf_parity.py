"""Numerical parity and edge-case regression tests for local CPU performance optimizations."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from eigenrhythm.audio.chunks import frame_features
from eigenrhythm.bench.bench_1k_p6 import average_precision_exact, evaluate_model_1k
from eigenrhythm.bench.eval_suite import (
    average_precision_from_sorted_desc,
    fast_roc_auc,
    roc_auc_from_sorted_desc,
)
from eigenrhythm.bench.fast_eval import FastEvalPack, evaluate_scores
from eigenrhythm.bench.frontier_models import pca_whiten_embeddings, pca_whiten_multi_scale
from eigenrhythm.device import configure_cpu_threads, physical_cpu_count
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.reranker_v1 import build_top_k_rerank_features, fast_ridge_weights_for_view
from eigenrhythm.model.setrank_v2 import build_setrank_features, precompute_catalog_setrank_aux
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    solve_eb_ridge_weights_fast,
)


def _ref_pca_whiten_svd(emb: np.ndarray, eps_ratio: float = 0.25, power: float = 0.5) -> np.ndarray:
    X = np.asarray(emb, dtype=np.float64)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    Z = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    eig = (S**2) / max(len(X) - 1, 1)
    eps = max(float(eps_ratio) * float(np.mean(eig)), 1e-6)
    W = (Z @ Vt.T) * ((eig + eps) ** (-float(power)))[None, :]
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    return W.astype(np.float32)


def test_pca_whiten_cov_eigh_and_multiscale_parity() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((160, 24)).astype(np.float32)
    for eps in (0.10, 0.35, 1.0):
        W_ref = _ref_pca_whiten_svd(X, eps_ratio=eps)
        W_new = pca_whiten_embeddings(X, eps_ratio=eps)
        cos_diff = float(np.max(np.abs(W_ref @ W_ref.T - W_new @ W_new.T)))
        assert cos_diff <= 1e-5

    W_ms = pca_whiten_multi_scale(X, [0.10, 0.35, 1.0])
    assert len(W_ms) == 3
    for eps, W_i in zip((0.10, 0.35, 1.0), W_ms):
        W_ref = _ref_pca_whiten_svd(X, eps_ratio=eps)
        assert float(np.max(np.abs(W_ref @ W_ref.T - W_i @ W_i.T))) <= 1e-5


def test_roc_auc_and_ap_tie_parity() -> None:
    rng = np.random.default_rng(7)
    cases = [
        (rng.standard_normal(500), rng.integers(0, 2, size=500).astype(bool)),
        (np.round(rng.standard_normal(500), 1), rng.integers(0, 2, size=500).astype(bool)),
        (np.ones(10, dtype=np.float64), np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=bool)),
        (np.array([0.9, 0.9, 0.1, 0.1, 0.1]), np.array([True, False, True, False, False])),
    ]
    for sc, pm in cases:
        # Exact Mann-Whitney U reference via pairwise comparison
        pos = sc[pm]
        neg = sc[~pm]
        auc_ref = float(
            ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
            / (len(pos) * len(neg))
        )
        ap_ref = float(average_precision_score(pm.astype(np.int8), sc))

        assert abs(fast_roc_auc(sc, pm) - auc_ref) <= 1e-12
        assert abs(average_precision_exact(sc, pm) - ap_ref) <= 1e-12

        order = np.argsort(-sc, kind="mergesort")
        s_desc = sc[order]
        p_desc = pm[order]
        dist = np.flatnonzero(s_desc[1:] != s_desc[:-1])
        assert abs(roc_auc_from_sorted_desc(s_desc, p_desc, distinct_desc=dist) - auc_ref) <= 1e-12
        assert abs(average_precision_from_sorted_desc(s_desc, p_desc, distinct_desc=dist) - ap_ref) <= 1e-12


def test_csls_hubness_parity() -> None:
    rng = np.random.default_rng(11)
    E = rng.standard_normal((80, 16)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    ref = np.sort(S, axis=1)[:, -10:].mean(axis=1).astype(np.float32)
    got = compute_csls_hubness(E, k=10)
    assert float(np.max(np.abs(got - ref))) <= 1e-6


def test_solve_eb_ridge_weights_fast_exact_parity() -> None:
    rng = np.random.default_rng(99)
    N, D = 120, 24
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    arts = rng.integers(0, 20, size=N, dtype=np.int64)
    A_raw = rng.standard_normal((D, D)).astype(np.float32)
    P = (A_raw.T @ A_raw) / D + 0.2 * np.eye(D, dtype=np.float32)
    P *= D / float(np.trace(P))

    # Mix of singleton lengths, shared lengths (c_L >= 2), and L >= D
    lengths = [5, 5, 5, 5, 8, 8, 12, 17, 28]
    u_items = [
        (
            rng.choice(N, size=L, replace=False).astype(np.int64),
            rng.uniform(0.5, 3.0, size=L).astype(np.float32),
        )
        for L in lengths
    ]
    neg_items = [
        (rng.choice(N, size=2, replace=False).astype(np.int64), np.array([1.0, 0.5], dtype=np.float32))
        if i == 0
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
        for i in range(len(u_items))
    ]

    G_all = (E.T @ E) / float(N)
    I_d = np.eye(D, dtype=np.float32)

    for cfg, prec, use_neg in [
        (UnifiedV3Config(eb_mix=0.0, adaptive_shrinkage=False), None, False),
        (UnifiedV3Config(eb_mix=0.5, adaptive_shrinkage=False), P, False),
        (
            UnifiedV3Config(eb_mix=0.5, adaptive_shrinkage=True, lam_light=18.0, lam_heavy=6.0, lam_ref_len=15.0),
            P,
            False,
        ),
        (
            UnifiedV3Config(eb_mix=0.5, adaptive_shrinkage=True, neg_ridge_alpha=0.5, neg_ridge_target=0.5),
            P,
            True,
        ),
    ]:
        W_got = solve_eb_ridge_weights_fast(
            E,
            u_items,
            arts,
            prec_mat=prec,
            eb_mix=cfg.eb_mix,
            v3_cfg=cfg,
            user_neg_items=neg_items if use_neg else None,
        )
        # Direct reference solve
        W_ref = np.zeros_like(W_got)
        for ui, (idxs, y) in enumerate(u_items):
            L = len(idxs)
            from eigenrhythm.model.unified_v3 import compute_adaptive_eb_params

            lam_e, eb_e, art_a = compute_adaptive_eb_params(L, 10.0, cfg)
            w_r = y.astype(np.float64).copy()
            _, inv, cnt = np.unique(arts[idxs], return_inverse=True, return_counts=True)
            w_r *= cnt[inv].astype(np.float64) ** (-art_a)
            wr = (w_r / (w_r.mean() + 1e-8)).astype(np.float32)
            Xp = E[idxs]
            P_reg = ((1.0 - eb_e) * I_d + eb_e * prec) if (prec is not None and eb_e > 0.0) else I_d
            A = (Xp * wr[:, None]).T @ Xp + np.float32(3.0 * L) * G_all + np.float32(lam_e) * P_reg
            b = Xp.T @ wr
            if use_neg and len(neg_items[ui][0]) > 0:
                ni, nw = neg_items[ui]
                nw_n = (nw / (nw.mean() + 1e-8)).astype(np.float32)
                Xn = E[ni]
                A = A + np.float32(cfg.neg_ridge_alpha) * ((Xn * nw_n[:, None]).T @ Xn)
                b = b - np.float32(cfg.neg_ridge_alpha * cfg.neg_ridge_target) * (Xn.T @ nw_n)
            W_ref[ui] = np.linalg.solve(A, b).astype(np.float32)

        assert float(np.max(np.abs(W_got - W_ref))) <= 1e-5


def test_negative_artist_id_bounds_safety() -> None:
    """Ensure -1 unknown artist IDs in seen_artists never alias the highest artist slot."""
    N = 40
    rng = np.random.default_rng(13)
    arts = np.arange(N, dtype=np.int64) % 10
    scores = rng.standard_normal((2, N)).astype(np.float32)
    neutral = rng.standard_normal((N, 8)).astype(np.float32)
    neutral /= np.linalg.norm(neutral, axis=1, keepdims=True)
    # Artist 9 is NOT seen, only -1 (unknown) and 0 are in c_seen_artists!
    eval_users = [
        {
            "c_train_items": (np.array([0, 10], dtype=np.int64), np.array([1.0, 2.0], dtype=np.float32)),
            "c_seen_artists": {-1, 0},
            "c_test_tracks": {9, 19},  # tracks belonging to artist 9 (n_art_max - 1)!
            "c_sticky_test_tracks": {9},
            "c_test_plays": {9: 5.0, 19: 1.0},
            "r6_train_items": (np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float32)),
            "r6_test_tracks": set(),
            "genre_bucket": "rock",
            "history_bucket": "light",
        },
        {
            "c_train_items": (np.array([1], dtype=np.int64), np.array([1.0], dtype=np.float32)),
            "c_seen_artists": {1, 999},  # out-of-range artist ID too!
            "c_test_tracks": {9},
            "c_sticky_test_tracks": {9},
            "c_test_plays": {9: 4.0},
            "r6_train_items": (np.array([1], dtype=np.int64), np.array([1.0], dtype=np.float32)),
            "r6_test_tracks": set(),
            "genre_bucket": "rock",
            "history_bucket": "light",
        },
    ]
    # Tracks 9 and 19 score highest so NDCG@20 must be 1.0 if artist 9 is not masked
    scores[0] = -1.0
    scores[0, 9] = 10.0
    scores[0, 19] = 9.0
    scores[1] = -1.0
    scores[1, 9] = 10.0

    pop = np.ones(N, dtype=np.int64)
    play_sum = np.ones(N, dtype=np.float64)
    lt_mask = np.ones(N, dtype=bool)
    cl_ids = np.zeros(N, dtype=np.int64)
    u_cl = [np.array([1.0]), np.array([1.0])]
    t_gn = np.ones((N, 2), dtype=np.float32) * 0.5
    u_gn = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]

    res, _ = evaluate_model_1k(
        eval_users,
        scores,
        None,
        track_artist_id=arts,
        neutral_emb=neutral,
        train_user_pop=pop,
        train_play_sum=play_sum,
        n_train_users=100,
        long_tail_mask=lt_mask,
        held_r6_indices=np.array([], dtype=np.int64),
        cluster_ids=cl_ids,
        user_cluster_dists=u_cl,
        track_genre_probs=t_gn,
        user_genre_dists=u_gn,
        max_per_artist=2,
        n_boot=10,
    )
    assert abs(res["cold_unseen_artist"]["ndcg@20"]["mean"] - 1.0) <= 1e-12

    # Same bounds check for fast_eval.evaluate_scores
    zeros1d = np.zeros(N, dtype=np.float32)
    pack = FastEvalPack(
        N=N,
        U=2,
        mu_sharp=neutral,
        mu_mid=neutral,
        mu_smooth=neutral,
        omar_w=neutral,
        stems_w=neutral,
        dynamicity_v2=np.zeros((N, 13), dtype=np.float32),
        dynamics=np.zeros((N, 16), dtype=np.float32),
        dynamics_w=np.zeros((N, 16), dtype=np.float32),
        r_sharp=zeros1d,
        r_mid=zeros1d,
        r_smooth=zeros1d,
        r_omar=zeros1d,
        r_stems=zeros1d,
        track_artist_id=arts,
        train_user_pop=pop,
        global_train_plays=pop,
        long_tail_mask=lt_mask,
        held_r6_indices=np.array([], dtype=np.int64),
        user_genres=["rock", "rock"],
        user_folds=np.array([0, 1], dtype=np.int64),
        t_train_items=[(np.array([0], np.int64), np.array([1.0], np.float32))] * 2,
        t_train_rec=[np.array([1.0], np.float32)] * 2,
        t_overall_test=[{9}, {9}],
        t_new_test=[{9}, {9}],
        t_train_set=[{0}, {1}],
        c_train_items=[u["c_train_items"] for u in eval_users],
        c_train_rec=[np.array([1.0, 1.0], np.float32), np.array([1.0], np.float32)],
        c_seen_artists=[{-1, 0}, {1, 999}],
        c_test_tracks=[{9, 19}, {9}],
        c_sticky_test_tracks=[{9}, {9}],
        r6_train_items=[(np.array([0], np.int64), np.array([1.0], np.float32))] * 2,
        r6_test_tracks=[set(), set()],
        reference_scoreboards={},
    )
    fe = evaluate_scores(pack, cold_scores=scores, n_boot=10)
    assert abs(fe["cold_unseen_artist"]["ndcg@20"]["mean"] - 1.0) <= 1e-12


def test_chunks_frame_features_and_thread_config() -> None:
    assert physical_cpu_count() >= 1
    prev = torch.get_num_threads()
    try:
        res_t = configure_cpu_threads(torch_threads=2, blas_threads=2)
        assert res_t == {"blas_threads": 2, "torch_threads": 2}
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(prev)

    rng = np.random.default_rng(5)
    wav = rng.standard_normal(24000 * 5).astype(np.float32) * 0.2
    rms, flux = frame_features(wav, sr=24000)
    assert rms.ndim == 1 and flux.ndim == 1 and len(rms) == len(flux) and len(rms) > 50
    assert np.all(np.isfinite(rms)) and np.all(np.isfinite(flux))


def test_unified_v3_and_rerank_feature_shapes() -> None:
    rng = np.random.default_rng(3)
    N, D = 60, 16
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    arts = rng.integers(0, 15, size=N, dtype=np.int64)
    rh = compute_csls_hubness(E, k=10)
    u_items = [
        (rng.choice(N, size=8, replace=False).astype(np.int64), np.ones(8, dtype=np.float32))
        for _ in range(4)
    ]

    spec = UnifiedViewSpec(name="v", emb=E, r_hub=rh, w_ridge=1.0, w_local=0.5, w_csls=0.5)
    m = EigenRhythmUnifiedV3([spec], UnifiedV3Config(artist_coherence_beta=0.3))
    st, sa = m.score_components(u_items, arts, compute_artist_coherence=True)
    assert st.shape == (4, N) and sa is not None and sa.shape == (4, N)

    views_rr = {
        "cf_s": E, "r_cf_s": rh, "cf_m": E,
        "mu_s": E, "r_mu_s": rh, "mert_s": E, "r_mert_s": rh,
        "clap2_s": E, "r_clap2_s": rh, "omar_w": E, "r_omar": rh, "stems_w": E, "r_stems": rh,
    }
    cands = [np.arange(20, dtype=np.int64) for _ in range(4)]
    aux = precompute_catalog_setrank_aux(views_rr, arts)
    X_sr, A_sr, _ = build_setrank_features(u_items, cands, st, views_rr, arts, catalog_aux=aux)
    X_rr, _ = build_top_k_rerank_features(u_items, cands, st, views_rr, arts)
    W_rr = fast_ridge_weights_for_view(E, u_items, arts)
    assert X_sr.shape[:2] == (4, 20) and A_sr.shape == (4, 20)
    assert X_rr.shape[:2] == (4, 20) and W_rr.shape == (4, D)
