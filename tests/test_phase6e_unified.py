"""Unit tests & ML guardrail checks for Phase 6e Unified V3 architecture and external LB CF pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import (
    build_external_cf_pairs_and_svd,
    build_external_ease_cf_pairs_and_svd,
)
from eigenrhythm.model.diagnostics import check_embedding_health, check_noise_snr
from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.unified_v3 import (
    AttentiveStatsCFProjector,
    EigenRhythmUnifiedV3,
    MultiQueryAttentiveStatsPool,
    UnifiedV3Config,
    UnifiedViewSpec,
    build_temporal_stats_embedding,
    make_loo_artist_embeddings,
    train_attentive_stats_cf_projector,
)


def test_temporal_stats_embedding_passes_health_gate_with_loudness_confound():
    rng = np.random.default_rng(7)
    N, T, D = 300, 6, 64
    loud = rng.normal(-12.0, 4.0, size=(N,)).astype(np.float32)
    # Inject massive loudness PC1 confound (simulating raw OMAR-RQ)
    v_loud = rng.normal(size=(1, 1, D)).astype(np.float32)
    v_loud /= np.linalg.norm(v_loud) + 1e-8
    seq = rng.normal(0.0, 0.25, size=(N, T, D)).astype(np.float32) + 2.5 * loud[:, None, None] * v_loud

    clean = build_temporal_stats_embedding(seq, k=48, eps_ratio=0.02, drop_pc1=True, seed=7)
    assert clean.shape == (N, 48)
    assert np.isfinite(clean).all()
    assert np.allclose(np.linalg.norm(clean, axis=1), 1.0, atol=1e-4)

    rep = check_embedding_health(clean, raw_loudness=loud)
    assert rep["ok"], f"temporal stats embedding failed health gate: {rep['failures']}"
    assert rep["max_loudness_pc_corr"] < 0.35


def test_make_loo_artist_embeddings_exact_leave_one_out_and_unit_norm():
    # Artist 0 has 3 orthogonal tracks; Artist 1 has 1 track
    emb = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    arts = np.array([0, 0, 0, 1], dtype=np.int64)
    loo, has_multi = make_loo_artist_embeddings(emb, arts)

    assert has_multi.tolist() == [True, True, True, False]
    assert np.allclose(np.linalg.norm(loo, axis=1), 1.0, atol=1e-5)
    # Track 0 LOO centroid must contain ZERO component along track 0 (axis 0)!
    assert abs(float(loo[0, 0])) < 1e-6
    assert np.allclose(loo[0], [0.0, 1 / np.sqrt(2), 1 / np.sqrt(2), 0.0], atol=1e-5)
    # Single-track artist keeps its own unit-norm vector (zero variance/count bias!)
    assert np.allclose(loo[3], emb[3], atol=1e-5)


def test_attentive_stats_cf_projector_forward_snr_and_training():
    rng = np.random.default_rng(11)
    N = 120
    v1 = rng.normal(size=(N, 64)).astype(np.float32)
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8
    v2 = rng.normal(size=(N, 48)).astype(np.float32)
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8
    v3 = rng.normal(size=(N, 16)).astype(np.float32)
    arts = np.arange(N, dtype=np.int64) % 40

    # Verify noise SNR guardrail on calibrated relative jitter (0.12 * std)
    t_sd = float(np.std(v1))
    snr_rep = check_noise_snr(v1, noise_std=0.12 * t_sd, max_ratio=0.25)
    assert snr_rep["ok"]

    pool = MultiQueryAttentiveStatsPool(d_tok=32, n_queries=4)
    out_p = pool(torch.randn(8, 3, 32))
    assert out_p.shape == (8, 2 * 4 * 32)
    assert torch.isfinite(out_p).all()

    # Cross-artist pairs linking cluster-aligned items + synthetic SVD target
    pairs = []
    for i in range(0, N - 1, 2):
        if arts[i] != arts[i + 1]:
            pairs.append((i, i + 1))
    pairs_arr = np.array(pairs, dtype=np.int64)
    weights = np.ones(len(pairs_arr), dtype=np.float32)
    svd_tgt = rng.normal(size=(N, 32)).astype(np.float32)
    svd_tgt /= np.linalg.norm(svd_tgt, axis=1, keepdims=True) + 1e-8
    svd_mask = np.ones(N, dtype=bool)
    svd_mask[:10] = False  # Simulate held-out 0-play tracks with zero SVD supervision!
    svd_tgt[:10] = 0.0

    model, cf = train_attentive_stats_cf_projector(
        [v1, v2, v3],
        pairs_arr,
        weights,
        arts,
        anchor_indices=(0, 1),
        svd_target=svd_tgt,
        svd_mask=svd_mask,
        proj_dim=48,
        steps=25,
        batch_size=32,
        noise_std=0.12,
        seed=7,
    )
    assert isinstance(model, AttentiveStatsCFProjector)
    assert cf.shape == (N, 48)
    assert np.isfinite(cf).all()
    assert np.allclose(np.linalg.norm(cf, axis=1), 1.0, atol=1e-4)
    # Held-out 0-play tracks still receive valid finite unit-norm audio-only projections!
    assert np.allclose(np.linalg.norm(cf[:10], axis=1), 1.0, atol=1e-4)


def test_unified_v3_recovers_multimodal_taste_and_loo_coherence():
    rng = np.random.default_rng(19)
    N, D = 200, 32
    # Create 4 well-separated acoustic clusters (50 tracks each, 10 artists per cluster)
    centers = rng.normal(size=(4, D)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8
    emb = np.zeros((N, D), dtype=np.float32)
    arts = np.zeros(N, dtype=np.int64)
    for c in range(4):
        sl = slice(c * 50, (c + 1) * 50)
        x = centers[c][None, :] + 0.25 * rng.normal(size=(50, D)).astype(np.float32)
        emb[sl] = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        arts[sl] = c * 10 + (np.arange(50) % 10)

    r_hub = compute_csls_hubness(emb, k=10)
    # Multi-modal user liking clusters 0 and 2 (artists 0..4 and 20..24)
    u_idxs = np.concatenate([np.arange(0, 25), np.arange(100, 125)]).astype(np.int64)
    u_w = np.ones(len(u_idxs), dtype=np.float32)
    u_rec = np.linspace(0.0, 1.0, len(u_idxs), dtype=np.float32)

    spec = UnifiedViewSpec("primary", emb, r_hub, w_ridge=0.45, w_local=0.25, w_csls=0.30, knn_ks=(3, 8))
    u_single = EigenRhythmUnifiedV3([spec], UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.4, artist_coherence_beta=0.0))
    sc_single = u_single.score([(u_idxs, u_w)], arts, user_recs=[u_rec])
    sc_coh = u_single.score([(u_idxs, u_w)], arts, user_recs=[u_rec], artist_coherence_beta=0.35)

    assert sc_single.shape == (1, N) and np.isfinite(sc_single).all()
    assert sc_coh.shape == (1, N) and np.isfinite(sc_coh).all()

    # Held-out tracks in clusters 0 & 2 must outscore clusters 1 & 3 decisively!
    pos_eval = np.concatenate([np.arange(25, 50), np.arange(125, 150)])
    neg_eval = np.concatenate([np.arange(50, 100), np.arange(150, 200)])
    assert float(sc_single[0, pos_eval].mean()) > float(sc_single[0, neg_eval].mean()) + 1.0
    assert float(sc_coh[0, pos_eval].mean()) > float(sc_coh[0, neg_eval].mean()) + 1.0

    sess_e = u_single.build_session_embedding()
    assert sess_e.shape == (N, D)
    assert np.allclose(np.linalg.norm(sess_e, axis=1), 1.0, atol=1e-4)


def test_external_lb_cf_strict_zero_leakage_exclusions(tmp_path: Path):
    # Synthetic external user-track & user-artist CSR cache
    N, A = 60, 15
    track_artist_id = (np.arange(N, dtype=np.int32) % A)
    rng = np.random.default_rng(42)

    t_ptrs = [0]
    t_idxs, t_cnts = [], []
    a_ptrs = [0]
    a_idxs, a_cnts = [], []
    for _ in range(80):
        # Pick 6 random tracks from 2 clusters
        base = 0 if rng.random() < 0.5 else 30
        ts = np.sort(rng.choice(np.arange(base, base + 30), size=6, replace=False)).astype(np.int32)
        t_idxs.append(ts)
        t_cnts.append(np.ones(len(ts), dtype=np.int32))
        t_ptrs.append(t_ptrs[-1] + len(ts))

        ua = np.unique(track_artist_id[ts])
        a_idxs.append(ua.astype(np.int32))
        a_cnts.append(np.ones(len(ua), dtype=np.int32))
        a_ptrs.append(a_ptrs[-1] + len(ua))

    npz_p = tmp_path / "ext_lb.npz"
    np.savez(
        npz_p,
        t_ptr=np.array(t_ptrs, dtype=np.int64),
        t_idx=np.concatenate(t_idxs),
        t_cnt=np.concatenate(t_cnts),
        a_ptr=np.array(a_ptrs, dtype=np.int64),
        a_idx=np.concatenate(a_idxs),
        a_cnt=np.concatenate(a_cnts),
        track_artist_id=track_artist_id,
        meta_json=np.frombuffer(json.dumps({"synthetic": True}).encode("utf-8"), dtype=np.uint8),
    )

    excl_tracks = {0, 1, 2, 3, 4, 30, 31, 32}
    excl_artists = {2, 7}
    out = build_external_cf_pairs_and_svd(
        npz_p,
        exclude_track_ids=excl_tracks,
        exclude_artist_ids=excl_artists,
        use_artist_pairs=True,
        svd_dim=16,
        seed=7,
    )
    pairs = out["pairs"]
    svd_t = out["svd_target"]
    assert len(pairs) > 0
    # Zero excluded tracks or artists anywhere in pairs!
    assert set(int(x) for x in pairs.ravel()).isdisjoint(excl_tracks)
    assert set(int(track_artist_id[x]) for x in pairs.ravel()).isdisjoint(excl_artists)
    # Zero same-artist pairs!
    assert np.all(track_artist_id[pairs[:, 0]] != track_artist_id[pairs[:, 1]])
    # Excluded tracks have exact zero SVD targets!
    assert np.all(svd_t[list(excl_tracks)] == 0.0)
    for ti in range(N):
        if int(track_artist_id[ti]) in excl_artists:
            assert np.all(svd_t[ti] == 0.0)

    # Also verify EASE^R precision pair/SVD builder enforces identical zero-leakage guarantees!
    out_ease = build_external_ease_cf_pairs_and_svd(
        npz_p,
        exclude_track_ids=excl_tracks,
        exclude_artist_ids=excl_artists,
        ease_l2=5.0,
        top_k_per_track=10,
        svd_dim=16,
        seed=7,
    )
    p_e = out_ease["pairs"]
    svd_e = out_ease["svd_target"]
    assert len(p_e) > 0
    assert set(int(x) for x in p_e.ravel()).isdisjoint(excl_tracks)
    assert set(int(track_artist_id[x]) for x in p_e.ravel()).isdisjoint(excl_artists)
    assert np.all(track_artist_id[p_e[:, 0]] != track_artist_id[p_e[:, 1]])
    assert np.all(svd_e[list(excl_tracks)] == 0.0)
    for ti in range(N):
        if int(track_artist_id[ti]) in excl_artists:
            assert np.all(svd_e[ti] == 0.0)
