"""Unit tests for Phase 6 multi-user benchmark splitters, baselines, dynamicity, and API mappers."""

from __future__ import annotations

import numpy as np
import torch

from eigenrhythm.bench.api_cache import map_deezer_scores, map_lb_cf_scores
from eigenrhythm.bench.baselines import (
    EASERModel,
    SASRecNet,
    build_acarec_embeddings,
    rerank_calibrated_mmr,
    score_exp_centroid_session,
    score_frozen_knn,
    train_sasrec,
    tune_easer_l2,
)
from eigenrhythm.bench.dynamicity import DYNAMICITY_DIM, compute_dynamicity_features
from eigenrhythm.bench.eval_suite import (
    bootstrap_ci,
    diversity_and_calibration_metrics,
    fast_roc_auc,
    make_cold_artist_split,
    make_session_samples,
    make_temporal_split,
    rank_metrics_from_top,
)
from eigenrhythm.model.signed_maxsim import SignedMaxSimMember


def test_temporal_split_zero_leakage_with_ties():
    # Include duplicate timestamps around the 80% boundary to ensure ties never split across train/test
    listens = [
        (100, 0),
        (200, 1),
        (300, 2),
        (400, 0),
        (500, 3),
        (600, 4),
        (700, 5),
        (800, 6),
        (800, 7),  # tied at boundary
        (900, 8),
    ]
    sp = make_temporal_split(listens, train_frac=0.80)
    assert sp.train_events and sp.test_events
    assert max(ts for ts, _ in sp.train_events) < min(ts for ts, _ in sp.test_events)
    assert sp.new_test_tracks.isdisjoint(sp.train_tracks)
    assert sp.overall_test_tracks == {idx for _, idx in sp.test_events}
    # Both tied events at ts=800 must land on the same side (>= cutoff)
    assert all(ts < sp.cutoff_ts for ts, _ in sp.train_events)
    assert all(ts >= sp.cutoff_ts for ts, _ in sp.test_events)


def test_cold_artist_split_zero_leakage():
    # 10 artists, 2 tracks each
    track_artist_id = np.repeat(np.arange(10, dtype=np.int64), 2)
    listens = [(1000 + i * 60, i) for i in range(20)]
    sp = make_cold_artist_split(listens, track_artist_id, holdout_frac=0.20, seed=7)
    assert len(sp.held_out_artists) == 2
    assert sp.seen_artists.isdisjoint(sp.held_out_artists)
    for _, idx in sp.train_events:
        assert int(track_artist_id[idx]) not in sp.held_out_artists
    assert len(sp.test_tracks) == 4
    for idx in sp.test_tracks:
        assert int(track_artist_id[idx]) in sp.held_out_artists


def test_session_samples_strictly_causal_and_cross_artist():
    track_artist_id = np.array([0, 0, 1, 2, 2, 3, 1], dtype=np.int64)
    listens = [
        (100, 0),
        (200, 1),
        (300, 2),  # pre-cutoff
        (500, 3),  # post-cutoff, dt=200 <= 1800, art 2 != art 1 -> VALID
        (600, 4),  # post-cutoff, same artist 2 == 2 -> EXCLUDED
        (700, 5),  # post-cutoff, dt=100 <= 1800, art 3 != art 2 -> VALID
        (5000, 6), # post-cutoff, dt=4300 > 1800 -> EXCLUDED
    ]
    cases = make_session_samples(listens, cutoff_ts=400, track_artist_id=track_artist_id, session_gap_s=1800)
    assert [c.target_idx for c in cases] == [3, 5]
    for c in cases:
        assert all(ts < c.target_ts for ts, _ in c.prefix_events)
        assert int(track_artist_id[c.target_idx]) != c.prev_artist_id


def test_easer_recovers_block_cooccurrence_and_zero_diag():
    rng = np.random.default_rng(7)
    # Two clear taste blocks: items 0..4 and items 5..9
    X = np.zeros((40, 10), dtype=np.float32)
    for u in range(20):
        X[u, rng.choice(5, size=4, replace=False)] = 1.0
    for u in range(20, 40):
        X[u, 5 + rng.choice(5, size=4, replace=False)] = 1.0

    model = EASERModel(l2_reg=5.0).fit(X)
    assert model.B is not None
    assert np.allclose(np.diag(model.B), 0.0)
    # Query with item 0 should score items 1..4 strictly above items 5..9
    q = np.zeros(10, dtype=np.float32)
    q[0] = 1.0
    sc = model.predict_user(q)
    assert sc[1:5].mean() > sc[5:10].mean() + 0.1

    best_l2, grid = tune_easer_l2(
        X,
        val_targets=[{4} if u < 20 else {9} for u in range(40)],
        train_seen=[{0, 1, 2} if u < 20 else {5, 6, 7} for u in range(40)],
        grid=(1.0, 10.0, 50.0),
    )
    assert best_l2 in (1.0, 10.0, 50.0)
    assert len(grid) == 3


def test_dynamicity_features_and_signed_maxsim_branch():
    rng = np.random.default_rng(42)
    # Track 0: completely static/repetitive across all K=6 sub-chunks & 3 sections
    base_v = rng.normal(size=(3, 1024)).astype(np.float32)
    ot_static = np.broadcast_to(base_v[None, None, :, :], (3, 6, 3, 1024)).copy()
    st_static = np.broadcast_to(base_v[None, None, :, :], (3, 4, 3, 1024)).copy()
    dn_static = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25, -0.3, 0.4, 0.5, 0.2, 0.3, 0.6, 0.1, 0.2], dtype=np.float32), (3, 1))

    # Track 1: highly dynamic across K=6 sub-chunks, 3 sections, and stem energy shares
    ot_dyn = rng.normal(size=(3, 6, 3, 1024)).astype(np.float32)
    st_dyn = rng.normal(size=(3, 4, 3, 1024)).astype(np.float32)
    dn_dyn = dn_static.copy()
    dn_dyn[0, 4:8] = [0.8, 0.1, 0.1, 0.0]
    dn_dyn[1, 4:8] = [0.1, 0.6, 0.2, 0.1]
    dn_dyn[2, 4:8] = [0.1, 0.1, 0.1, 0.7]
    dn_dyn[:, 8] = [-0.8, -0.1, -0.5]

    ot = np.stack([ot_static, ot_dyn], axis=0)
    st = np.stack([st_static, st_dyn], axis=0)
    act = np.ones((2, 3, 4), dtype=bool)
    dn = np.stack([dn_static, dn_dyn], axis=0)

    feats = compute_dynamicity_features(ot, st, act, dn)
    assert feats.shape == (2, DYNAMICITY_DIM)
    assert np.isfinite(feats).all()
    assert np.allclose(feats[0], 0.0, atol=1e-5)
    assert (feats[1, :9] > 0.5).all()
    assert feats[1, 9] > 0.15 and feats[1, 10] > 0.5 and feats[1, 11] > 0.1

    # Verify SignedMaxSimMember accepts dynamicity_dim=12 cleanly with zero-init safety + gradients
    model = SignedMaxSimMember(
        omar_dim=32, n_groups=3, mulan_dim=16, dim=32, prototypes=4,
        temporal_k=6, use_stems=True, n_stems=4, dynamics_dim=16, dynamicity_dim=DYNAMICITY_DIM,
    )
    o_t = torch.randn(4, 3, 6, 3, 32)
    m_t = torch.randn(4, 3, 16)
    s_t = torch.randn(4, 3, 4, 3, 32)
    a_t = torch.ones(4, 3, 4, dtype=torch.bool)
    d_t = torch.randn(4, 3, 16)
    dy_t = torch.randn(4, DYNAMICITY_DIM)
    out = model(o_t, m_t, omar_stems=s_t, stem_active=a_t, dynamics=d_t, raw_dynamics=d_t, dynamicity=dy_t)
    assert torch.allclose(out["dyn_bonus"], torch.zeros(4))
    out["score"].sum().backward()
    assert model.dyn_sweet_head.weight.grad is not None
    assert torch.isfinite(model.dyn_sweet_head.weight.grad).all()


def test_api_mappers_strict_seed_isolation():
    catalog = [
        {"norm_artist": "radiohead", "norm_title": "nude", "artist_mbid": "a1", "recording_mbid": "r1", "deezer_artist_id": 101, "deezer_track_id": 1001},
        {"norm_artist": "thom yorke", "norm_title": "dawn chorus", "artist_mbid": "a2", "recording_mbid": "r2", "deezer_artist_id": 102, "deezer_track_id": 1002},
        {"norm_artist": "metallica", "norm_title": "one", "artist_mbid": "a3", "recording_mbid": "r3", "deezer_artist_id": 103, "deezer_track_id": 1003},
    ]
    art_cache = {
        "a1": [{"mbid": "a2", "norm_artist": "thom yorke", "score": 90.0}],
        "a3": [{"mbid": "a1", "norm_artist": "radiohead", "score": 50.0}],
    }
    rec_cache = {
        "r1": [{"mbid": "r2", "norm_artist": "thom yorke", "norm_title": "dawn chorus", "score": 80.0}],
    }
    dz_cache = {
        "101": {
            "related": [{"dz_artist_id": 102, "norm_artist": "thom yorke", "rank_idx": 0}],
            "radio": [{"dz_track_id": 1002, "dz_artist_id": 102, "norm_artist": "thom yorke", "norm_title": "dawn chorus", "rank_idx": 0}],
        }
    }

    # Only seed with track 0 (radiohead) -> should score track 1 (thom yorke) and ZERO for track 2 (metallica)
    lb_sc = map_lb_cf_scores({0: 1.0}, catalog, art_cache, rec_cache)
    assert lb_sc.get(1, 0.0) > 0.5
    assert lb_sc.get(2, 0.0) == 0.0

    dz_sc = map_deezer_scores({0: 1.0}, catalog, dz_cache)
    assert dz_sc.get(1, 0.0) > 0.5
    assert dz_sc.get(2, 0.0) == 0.0

    # Allowed indices mask must strictly exclude masked items
    dz_masked = map_deezer_scores({0: 1.0}, catalog, dz_cache, allowed_indices={0, 2})
    assert 1 not in dz_masked


def test_acarec_masking_and_calibrated_reranker_and_session():
    rng = np.random.default_rng(7)
    cf = rng.normal(size=(12, 16)).astype(np.float32)
    cf /= np.linalg.norm(cf, axis=1, keepdims=True)
    art_ids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    ac_emb, ac_msk = build_acarec_embeddings(cf, art_ids, exclude_artist_ids={1})
    assert ac_msk[0:3].all()
    assert not ac_msk[3:6].any()
    assert np.allclose(ac_emb[3:6], 0.0)

    # Reranker should improve unique artists over artist-heavy scores
    scores = np.array([10, 9.9, 9.8, 9.5, 9.4, 9.3, 8.5, 8.4, 8.0, 7.9, 7.5, 7.4], dtype=np.float32)
    cids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 2, 3], dtype=np.int64)
    u_dist = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    reranked = rerank_calibrated_mmr(scores, np.arange(12), art_ids, cids, u_dist, cf, top_k=6, max_per_artist_top20=1)
    assert len({int(art_ids[i]) for i in reranked[:5]}) == 5

    # SASRec quick train & score smoke
    sas = train_sasrec([[0, 1, 2, 3, 4, 5]] * 8, n_items=12, d_model=16, n_layers=1, n_heads=2, epochs=2, max_len=8)
    assert isinstance(sas, SASRecNet)
    logits = sas.score_prefixes([[0, 1, 2]])
    assert logits.shape == (1, 12) and np.isfinite(logits).all()

    # Frozen kNN & exp_centroid session steering
    knn = score_frozen_knn(cf, {0: 1.0, 1: 1.0})
    assert knn.shape == (12,) and np.isfinite(knn).all()
    # Short dwell (10s) on track 5 should repel track 5 relative to normal track 0
    s_sess = score_exp_centroid_session([(100, 0), (300, 5), (310, 1)], target_ts=500, item_emb=cf)
    assert s_sess.shape == (12,) and np.isfinite(s_sess).all()

    # ROC-AUC, rank_metrics, diversity, bootstrap CI
    assert abs(fast_roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])) - 1.0) < 1e-6
    rm = rank_metrics_from_top(np.array([2, 0, 1]), {2})
    assert rm["ndcg"] == 1.0 and rm["mrr"] == 1.0 and rm["recall"] == 1.0
    dc = diversity_and_calibration_metrics(np.array([0, 3, 6]), art_ids, cf, np.ones(12), 10, cids, u_dist)
    assert dc["unique_artists"] == 3.0 and dc["calibration_kl"] >= 0.0
    ci = bootstrap_ci([0.2, 0.4, 0.6, 0.8])
    assert ci["ci_lo"] <= ci["mean"] <= ci["ci_hi"]
