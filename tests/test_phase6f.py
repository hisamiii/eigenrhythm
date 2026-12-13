"""Unit & zero-leakage tests for Phase 6f-CPU components (diversity, RDLAE/Woodbury-FEASE, EB-Ridge, Top-200 Reranker)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_external_rdlae_fease_matrix,
    fit_external_taste_precision,
    sample_external_unseen_artist_users,
)
from eigenrhythm.bench.fast_eval import (
    FastEvalPack,
    compute_top_k_diversity,
    evaluate_scores,
    fast_rank_subset_artist_capped,
)
from eigenrhythm.model.reranker_v1 import (
    SINGLE_TRACK_FEATURE_COUNT,
    build_top_k_rerank_features,
    predict_listnet_reranker,
    splice_top_k_scores,
    train_listnet_mlp_reranker,
)
from eigenrhythm.model.unified_v3 import EigenRhythmUnifiedV3, UnifiedV3Config, UnifiedViewSpec


def _make_synthetic_ext_npz(path: Path, N: int = 80, A: int = 20, U: int = 120, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    track_artist_id = np.repeat(np.arange(A, dtype=np.int32), N // A)
    # Create structured user tastes over 4 genre clusters so RDLAE & EB-Ridge have crisp signal
    t_ptrs = [0]
    t_idxs, t_cnts = [], []
    for u in range(U):
        cl = u % 4
        lo, hi = cl * (N // 4), (cl + 1) * (N // 4)
        # 14..22 tracks mostly from user's cluster + 2 random
        k_in = int(rng.integers(14, 20))
        chosen = sorted(set(rng.choice(np.arange(lo, hi), size=k_in, replace=False).tolist()) | set(rng.choice(N, size=2, replace=False).tolist()))
        cnts = rng.integers(1, 6, size=len(chosen), dtype=np.int32)
        t_idxs.extend(chosen)
        t_cnts.extend(cnts.tolist())
        t_ptrs.append(len(t_idxs))
    meta = {"n_external_users_any_match": U, "excluded_corpus_users": 939}
    np.savez_compressed(
        path,
        t_ptr=np.asarray(t_ptrs, dtype=np.int64),
        t_idx=np.asarray(t_idxs, dtype=np.int32),
        t_cnt=np.asarray(t_cnts, dtype=np.int32),
        a_ptr=np.zeros(1, dtype=np.int64),
        a_idx=np.zeros(0, dtype=np.int32),
        a_cnt=np.zeros(0, dtype=np.int32),
        track_artist_id=track_artist_id,
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    return track_artist_id.astype(np.int64)


def test_artist_cap_and_fast_eval_diversity():
    rng = np.random.default_rng(7)
    N, U, D = 100, 5, 32
    emb = rng.normal(size=(N, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # 25 artists x 4 tracks each
    art = np.repeat(np.arange(25, dtype=np.int64), 4)
    scores = np.arange(N, dtype=np.float32)  # descending order puts 4 tracks of artist 24 first, then 23, etc.
    cands = np.arange(N, dtype=np.int64)

    top_unc = fast_rank_subset_artist_capped(scores, cands, art, top_k=20, max_per_artist=None)
    top_cap2 = fast_rank_subset_artist_capped(scores, cands, art, top_k=20, max_per_artist=2)
    top_cap1 = fast_rank_subset_artist_capped(scores, cands, art, top_k=20, max_per_artist=1)

    ua_unc, _ = compute_top_k_diversity(top_unc, art, emb, k=20)
    ua_cap2, _ = compute_top_k_diversity(top_cap2, art, emb, k=20)
    ua_cap1, ild_cap1 = compute_top_k_diversity(top_cap1, art, emb, k=20)

    assert ua_unc == 5.0
    assert ua_cap2 == 10.0
    assert ua_cap1 == 20.0
    assert 0.0 <= ild_cap1 <= 2.0

    # Verify evaluate_scores always emits diversity & cold_diversity
    plays = np.zeros(N, dtype=np.int64)
    pack = FastEvalPack(
        N=N, U=U, mu_sharp=emb, mu_mid=emb, mu_smooth=emb, omar_w=emb, stems_w=emb,
        dynamicity_v2=np.zeros((N, 13), dtype=np.float32),
        dynamics=np.zeros((N, 16), dtype=np.float32),
        dynamics_w=np.zeros((N, 16), dtype=np.float32),
        r_sharp=np.zeros(N, dtype=np.float32), r_mid=np.zeros(N, dtype=np.float32),
        r_smooth=np.zeros(N, dtype=np.float32), r_omar=np.zeros(N, dtype=np.float32),
        r_stems=np.zeros(N, dtype=np.float32),
        track_artist_id=art, train_user_pop=plays, global_train_plays=plays,
        long_tail_mask=np.ones(N, dtype=bool), held_r6_indices=np.arange(80, 100, dtype=np.int64),
        user_genres=["rock"] * U, user_folds=np.arange(U, dtype=np.int64) % 5,
        t_train_items=[(np.arange(0, 8, dtype=np.int64), np.ones(8, dtype=np.float32)) for _ in range(U)],
        t_train_rec=[np.linspace(0, 1, 8, dtype=np.float32) for _ in range(U)],
        t_overall_test=[{12, 16} for _ in range(U)], t_new_test=[{12, 16} for _ in range(U)],
        t_train_set=[set(range(8)) for _ in range(U)],
        c_train_items=[(np.arange(0, 8, dtype=np.int64), np.ones(8, dtype=np.float32)) for _ in range(U)],
        c_train_rec=[np.linspace(0, 1, 8, dtype=np.float32) for _ in range(U)],
        c_seen_artists=[{0, 1} for _ in range(U)], c_test_tracks=[{40, 44} for _ in range(U)],
        c_sticky_test_tracks=[{40} for _ in range(U)],
        r6_train_items=[(np.arange(0, 8, dtype=np.int64), np.ones(8, dtype=np.float32)) for _ in range(U)],
        r6_test_tracks=[{84, 88} for _ in range(U)], reference_scoreboards={},
    )
    sc_mat = np.broadcast_to(scores[None, :], (U, N)).copy()
    ev = evaluate_scores(pack, temporal_scores=sc_mat, cold_scores=sc_mat, r6_scores=sc_mat, max_per_artist=1, n_boot=30)
    assert math.isclose(ev["diversity"]["unique_artists@20"]["mean"], 20.0, rel_tol=1e-6)
    assert math.isclose(ev["cold_diversity"]["unique_artists@20"]["mean"], 20.0, rel_tol=1e-6)
    assert "ild@20" in ev["diversity"] and "ild@20" in ev["cold_diversity"]


def test_rdlae_and_woodbury_fease_zero_leakage(tmp_path: Path):
    ext_p = tmp_path / "ext_synth.npz"
    track_artist_id = _make_synthetic_ext_npz(ext_p, N=80, A=20, U=120, seed=7)
    rng = np.random.default_rng(11)
    side = rng.normal(size=(80, 16)).astype(np.float32)
    side /= np.linalg.norm(side, axis=1, keepdims=True)

    # 1. Zero-leakage check on excluded tracks (Regime 6)
    excl_t = {0, 1, 15, 33, 79}
    out_r6 = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_p, exclude_track_ids=excl_t, ease_l2=10.0, prop_alpha=0.65, rdlae_xi=0.45, svd_dim=16, seed=7
    )
    assert out_r6["n_pairs"] > 0
    assert set(int(x) for x in out_r6["pairs"].ravel()).isdisjoint(excl_t)
    assert np.all(out_r6["svd_target"][list(excl_t)] == 0.0)
    assert np.all(track_artist_id[out_r6["pairs"][:, 0]] != track_artist_id[out_r6["pairs"][:, 1]])

    # 2. Zero-leakage check on excluded artists (strict 5-fold audit)
    excl_a = {2, 7, 15}
    out_art = build_external_rdlae_fease_cf_pairs_and_svd(
        ext_p, exclude_artist_ids=excl_a, ease_l2=10.0, prop_alpha=0.65, rdlae_xi=0.45, svd_dim=16, seed=7
    )
    assert out_art["n_pairs"] > 0
    assert set(int(track_artist_id[x]) for x in out_art["pairs"].ravel()).isdisjoint(excl_a)

    # 3. Woodbury FEASE runs cleanly, stays finite, and gives non-zero zero-play audio links!
    B_wb, _, _, _ = compute_external_rdlae_fease_matrix(
        ext_p, audio_side_features=side, exclude_track_ids=excl_t,
        ease_l2=10.0, prop_alpha=0.5, rdlae_xi=0.35, fease_gamma=5.0, woodbury_rank=24, seed=7,
    )
    assert B_wb.shape == (80, 80)
    assert np.isfinite(B_wb).all()
    assert np.allclose(np.diag(B_wb), 0.0)
    # Excluded tracks receive exact 0.0 coupling under W1-BUG-3 strict zero-leakage,
    # while allowed tracks receive non-zero FEASE audio + CF couplings
    assert np.allclose(B_wb[list(excl_t)], 0.0)
    assert float(np.abs(B_wb[2]).sum()) > 1e-4


def test_eb_ridge_precision_and_unified_v3_integration(tmp_path: Path):
    ext_p = tmp_path / "ext_eb.npz"
    arts = _make_synthetic_ext_npz(ext_p, N=80, A=20, U=160, seed=13)
    rng = np.random.default_rng(13)
    D = 24
    emb = rng.normal(size=(80, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    prec = fit_external_taste_precision(emb, ext_p, exclude_track_ids={0, 1}, max_users=160, seed=7)
    assert prec.shape == (D, D)
    assert np.isfinite(prec).all()
    assert np.allclose(prec, prec.T, atol=1e-4)
    assert math.isclose(float(np.trace(prec)), float(D), rel_tol=1e-3)
    eigvals = np.linalg.eigvalsh(prec)
    assert float(eigvals.min()) > 0.0

    user_items = [(np.arange(0, 12, dtype=np.int64), np.ones(12, dtype=np.float32))]
    spec = UnifiedViewSpec("v", emb, None, w_ridge=0.6, w_local=0.4, eb_prec=prec)
    u_iso = EigenRhythmUnifiedV3([spec], UnifiedV3Config(eb_mix=0.0))
    u_eb = EigenRhythmUnifiedV3([spec], UnifiedV3Config(eb_mix=0.5))
    s_iso = u_iso.score(user_items, arts)
    s_eb = u_eb.score(user_items, arts)
    assert s_eb.shape == (1, 80) and np.isfinite(s_eb).all()
    assert not np.allclose(s_iso, s_eb)


def test_listnet_reranker_pipeline_1track_and_artist_modes(tmp_path: Path):
    torch.set_num_threads(4)
    ext_p = tmp_path / "ext_rr.npz"
    arts = _make_synthetic_ext_npz(ext_p, N=80, A=20, U=120, seed=21)
    rng = np.random.default_rng(21)
    emb = rng.normal(size=(80, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    r_h = np.zeros(80, dtype=np.float32)
    views = {
        "cf_s": emb, "r_cf_s": r_h,
        "mu_s": emb, "r_mu_s": r_h,
        "mert_s": emb, "r_mert_s": r_h,
        "omar_w": emb, "r_omar": r_h,
        "stems_w": emb, "r_stems": r_h,
    }
    ext_users = sample_external_unseen_artist_users(ext_p, arts, n_users=30, min_tracks=10, min_artists=4, seed=7)
    assert len(ext_users) >= 10
    items = [u["train_items"] for u in ext_users]
    U_s = len(items)
    base_sc = rng.normal(size=(U_s, 80)).astype(np.float32)
    cands = [np.arange(20, dtype=np.int64) for _ in range(U_s)]
    y_tr = np.zeros((U_s, 20), dtype=np.float32)
    y_tr[:, 3] = 2.5
    y_tr[:, 7] = 1.0

    X_1t, names_1t = build_top_k_rerank_features(items, cands, base_sc, views, arts, include_artist_features=False)
    X_art, names_art = build_top_k_rerank_features(items, cands, base_sc, views, arts, include_artist_features=True)
    assert X_1t.shape == (U_s, 20, SINGLE_TRACK_FEATURE_COUNT)
    assert len(names_1t) == SINGLE_TRACK_FEATURE_COUNT
    assert X_art.shape == (U_s, 20, len(names_art))
    assert len(names_art) == SINGLE_TRACK_FEATURE_COUNT + 6
    assert np.isfinite(X_1t).all() and np.isfinite(X_art).all()

    mlp = train_listnet_mlp_reranker(X_1t, y_tr, epochs=4, batch_size=16, seed=7)
    preds = predict_listnet_reranker(mlp, X_1t)
    assert preds.shape == (U_s, 20) and np.isfinite(preds).all()

    spliced = splice_top_k_scores(base_sc, cands, preds, alpha=0.6)
    assert spliced.shape == base_sc.shape and np.isfinite(spliced).all()
    # Non-candidate tracks outside Top-K remain untouched in exact relative order
    assert np.allclose(spliced[:, 20:], (base_sc - base_sc.mean(1, keepdims=True))[:, 20:] / (base_sc.std(1, keepdims=True) + 1e-6), atol=1e-4)
