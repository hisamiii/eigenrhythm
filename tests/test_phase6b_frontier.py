"""Unit tests for Phase 6b frontier baselines, API mappers, Multimodal HSTU, and Regime 6 cold-start."""

from __future__ import annotations

import numpy as np
import torch

from eigenrhythm.bench.baselines import EASERModel
from eigenrhythm.bench.eval_p6b import evaluate_zero_play_cold_start, rank_subset_tiebreak
from eigenrhythm.bench.eval_suite import UserData, fast_roc_auc
from eigenrhythm.bench.frontier_apis import (
    CatalogMatcher,
    load_tidal_credentials,
    make_zero_play_holdout,
    map_tidal_scores,
    map_ytm_plus_related_scores,
    map_ytm_scores,
)
from eigenrhythm.bench.frontier_models import (
    HybridAudioEASER,
    HybridAudioEASERConfig,
    MultimodalHSTUNet,
    compute_time_buckets,
    pca_whiten_embeddings,
    train_multimodal_hstu,
    tune_hybrid_audio_easer,
)


def test_zero_play_holdout_deterministic_and_exact_fraction():
    h1 = make_zero_play_holdout(100, holdout_frac=0.20, seed=7)
    h2 = make_zero_play_holdout(100, holdout_frac=0.20, seed=7)
    assert h1 == h2
    assert len(h1) == 20
    assert all(0 <= i < 100 for i in h1)


def test_pca_whitening_reduces_anisotropy_and_normalizes():
    rng = np.random.default_rng(7)
    # Create strongly anisotropic embeddings clustered around a shared mean cone
    cone = np.zeros(32, dtype=np.float32)
    cone[0] = 6.0
    cone[1] = 3.0
    raw = cone[None, :] + 0.3 * rng.normal(size=(200, 32)).astype(np.float32)
    raw_n = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    raw_mean_cos = float((raw_n @ raw_n.T).mean())

    whitened = pca_whiten_embeddings(raw, eps_ratio=0.05, power=0.5)
    assert whitened.shape == (200, 32)
    assert np.isfinite(whitened).all()
    assert np.allclose(np.linalg.norm(whitened, axis=1), 1.0, atol=1e-4)
    w_mean_cos = float((whitened @ whitened.T).mean())
    assert raw_mean_cos > 0.85
    assert w_mean_cos < 0.15


def test_hybrid_audio_easer_warm_and_zero_play_cold_start():
    rng = np.random.default_rng(7)
    # 2 audio clusters: items 0..14 (cluster A) and items 15..29 (cluster B)
    # Hold out items 12..14 and 27..29 as strictly 0-play tracks!
    N, D, U = 30, 16, 40
    cA = np.zeros(D, dtype=np.float32)
    cA[:8] = 1.0
    cB = np.zeros(D, dtype=np.float32)
    cB[8:] = 1.0

    E = np.zeros((N, D), dtype=np.float32)
    for i in range(15):
        E[i] = cA + 0.15 * rng.normal(size=D)
    for i in range(15, 30):
        E[i] = cB + 0.15 * rng.normal(size=D)
    E_w = pca_whiten_embeddings(E, eps_ratio=0.05)

    X = np.zeros((U, N), dtype=np.float32)
    for u in range(20):
        X[u, rng.choice(12, size=6, replace=False)] = 1.5
    for u in range(20, 40):
        X[u, 15 + rng.choice(12, size=6, replace=False)] = 1.5
    # Verify items 12..14 and 27..29 have strictly 0 plays across all users
    cold_idx = np.array([12, 13, 14, 27, 28, 29], dtype=np.int64)
    assert (X[:, cold_idx] == 0.0).all()

    easer_sc = EASERModel(l2_reg=5.0).fit(X).predict_all(X)
    assert np.allclose(easer_sc[:, cold_idx], 0.0)

    cfg = HybridAudioEASERConfig(easer_l2=5.0, ridge_l2=2.0, w_cf=0.60, w_ridge=0.25, w_knn=0.15)
    hyb_sc = HybridAudioEASER(cfg).fit_predict(X, E_w, precomputed_cf_scores=easer_sc)
    assert hyb_sc.shape == (U, N) and np.isfinite(hyb_sc).all()

    # For cluster-A users, cold items 12..14 must strictly outscore cold items 27..29
    pos_a = np.array([True, True, True, False, False, False])
    aucs = [fast_roc_auc(hyb_sc[u, cold_idx], pos_a) for u in range(20)]
    assert float(np.mean(aucs)) > 0.95

    # Internal tuner smoke test
    tuned_cfg, info = tune_hybrid_audio_easer(
        X, E_w,
        val_targets=[{11} if u < 20 else {26} for u in range(U)],
        train_seen=[{0, 1, 2} if u < 20 else {15, 16, 17} for u in range(U)],
        easer_l2=5.0,
    )
    assert tuned_cfg.w_cf > 0.0 and tuned_cfg.w_ridge > 0.0
    assert "best_weights" in info


def test_multimodal_hstu_causal_zero_play_and_time_buckets():
    rng = np.random.default_rng(7)
    N, D = 16, 12
    audio = rng.normal(size=(N, D)).astype(np.float32)
    audio /= np.linalg.norm(audio, axis=1, keepdims=True)

    # Check time buckets monotonicity and bounds
    ts = torch.tensor([[100, 160, 460, 100000]], dtype=torch.long)
    tb = compute_time_buckets(ts, n_buckets=16)
    assert tb.shape == (1, 4, 4)
    assert tb.min().item() >= 0 and tb.max().item() < 16
    assert tb[0, 3, 0].item() > tb[0, 2, 1].item() >= tb[0, 1, 0].item()

    # Verify strict causality: altering future item & timestamp at index 3 must NOT change hidden state at index 1
    net = MultimodalHSTUNet(audio, d_model=16, n_layers=2, n_heads=2, max_len=8, dropout=0.0)
    net.eval()
    seq_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ts_a = torch.tensor([[100, 200, 300, 400]], dtype=torch.long)
    seq_b = torch.tensor([[1, 2, 11, 12]], dtype=torch.long)
    ts_b = torch.tensor([[100, 200, 9000, 99000]], dtype=torch.long)
    with torch.no_grad():
        ha = net.encode(seq_a, ts_a, drop_id=False)
        hb = net.encode(seq_b, ts_b, drop_id=False)
    assert torch.allclose(ha[:, :2, :], hb[:, :2, :], atol=1e-5)

    # Train on sequences that NEVER contain items 12..15 -> residual IDs for 12..15 must remain strictly 0!
    seqs = [
        [(1000 + i * 200, i % 10) for i in range(12)]
        for _ in range(10)
    ]
    trained = train_multimodal_hstu(
        seqs, audio, d_model=16, n_layers=1, n_heads=2, max_len=10, epochs=2, batch_size=8, seed=7,
    )
    assert not trained.warm_mask[13:].any()
    assert torch.allclose(trained.res_id_emb.weight[13:], torch.zeros_like(trained.res_id_emb.weight[13:]))

    scores = trained.score_event_prefixes([[(100, 0), (300, 1), (500, 2)]])
    assert scores.shape == (1, N) and np.isfinite(scores).all()


def test_catalog_matcher_ytm_and_tidal_mappers_and_env_loader(tmp_path):
    catalog = [
        {"track_id": 1, "norm_artist": "radiohead", "norm_title": "nude", "title": "Nude", "artist": "Radiohead"},
        {"track_id": 2, "norm_artist": "thom yorke", "norm_title": "dawn chorus", "title": "Dawn Chorus", "artist": "Thom Yorke"},
        {"track_id": 3, "norm_artist": "thom yorke", "norm_title": "dawn chorus", "title": "Dawn Chorus (Live)", "artist": "Thom Yorke"},
        {"track_id": 4, "norm_artist": "metallica", "norm_title": "one", "title": "One", "artist": "Metallica"},
    ]
    matcher = CatalogMatcher(catalog, isrc_by_track_id={"2": "USXL11900001"})

    # 1. Exact ISRC takes priority over mismatched title
    assert matcher.match_track(isrc="usxl11900001", na="wrong", nt="wrong") == [1]
    # 2. Fuzzy title match respects version_tokens (studio vs live)
    assert matcher.match_track(na="thom yorke", nt="dawn chors", raw_title="Dawn Chors") == [1]
    assert matcher.match_track(na="thom yorke", nt="dawn chors", raw_title="Dawn Chors (Live)") == [2]

    # 3. YTM mapper strict seed isolation
    ytm_cache = {
        "1": {
            "seed_video_id": "abc",
            "radio": [
                {"norm_artist": "thom yorke", "norm_title": "dawn chorus", "title": "Dawn Chorus", "rank_idx": 0},
            ],
        },
        "4": {
            "seed_video_id": "xyz",
            "radio": [
                {"norm_artist": "radiohead", "norm_title": "nude", "title": "Nude", "rank_idx": 0},
            ],
        },
    }
    ytm_sc = map_ytm_scores({0: 1.5}, catalog, ytm_cache)
    assert ytm_sc.get(1, 0.0) > 0.5
    assert ytm_sc.get(3, 0.0) == 0.0
    assert 1 not in map_ytm_scores({0: 1.5}, catalog, ytm_cache, allowed_indices={0, 3})

    # 3b. YTM radio + related artists adds related artist signal without mutating track-only radio
    ytm_cache_rel = {
        **ytm_cache,
        "related_artists": {
            "radiohead": {
                "browse_id": "UC_rh",
                "related": [{"norm_artist": "thom yorke", "name": "Thom Yorke", "rank_idx": 0}],
            },
            "metallica": {
                "browse_id": "UC_met",
                "related": [{"norm_artist": "radiohead", "name": "Radiohead", "rank_idx": 0}],
            },
        },
    }
    assert map_ytm_scores({0: 1.5}, catalog, ytm_cache_rel) == ytm_sc
    ytm_rel_sc = map_ytm_plus_related_scores({0: 1.5}, catalog, ytm_cache_rel)
    # Thom Yorke has 2 tracks in catalog (indices 1 & 2); related artist boost = 1.5 * 0.45 / (1 + 0.25*2) = 0.45
    assert ytm_rel_sc[1] > ytm_sc[1] + 0.44
    assert ytm_rel_sc[2] > ytm_sc[2] + 0.44
    assert ytm_rel_sc.get(3, 0.0) == 0.0
    assert 1 not in map_ytm_plus_related_scores({0: 1.5}, catalog, ytm_cache_rel, allowed_indices={0, 3})
    # Uncached seed track (index 1 -> track_id "2" not in ytm_cache_rel) must NOT trigger related_artists
    assert map_ytm_plus_related_scores({1: 2.0}, catalog, ytm_cache_rel) == {}

    # 4. Tidal mapper uses ISRC + similarTracks + similarArtists cleanly
    tidal_cache = {
        "isrc_by_track_id": {"2": "USXL11900001"},
        "track_by_track_id": {"1": {"tidal_track_id": "T1", "tidal_artist_ids": ["A1"], "isrc": "GB123"}},
        "similar_tracks": {
            "T1": [
                {"tidal_track_id": "T2", "isrc": "USXL11900001", "norm_artist": "thom yorke", "norm_title": "dawn chorus", "title": "Dawn Chorus", "rank_idx": 0},
            ],
        },
        "similar_artists": {
            "A1": [{"tidal_artist_id": "A2", "norm_artist": "thom yorke", "rank_idx": 0}],
        },
    }
    td_sc = map_tidal_scores({0: 1.0}, catalog, tidal_cache)
    assert td_sc.get(1, 0.0) > 0.6
    assert td_sc.get(3, 0.0) == 0.0

    # 5. Credential loader reads env file cleanly
    env_f = tmp_path / "tidal.env"
    env_f.write_text('TIDAL_CLIENT_ID="dummy_id"\nTIDAL_CLIENT_SECRET=dummy_sec\n')
    cid, csec = load_tidal_credentials(env_f)
    assert cid == "dummy_id" and csec == "dummy_sec"


def test_evaluate_zero_play_cold_start_schema():
    users = [
        UserData("u0", "electronic", [(1, 0), (2, 2)]),
        UserData("u1", "pop", [(1, 1), (2, 3)]),
    ]
    held = np.array([2, 3], dtype=np.int64)
    r6_scores = {
        "in_corpus": np.array([[0.0, 0.0, 0.9, 0.1], [0.0, 0.0, 0.1, 0.9]], dtype=np.float32),
        "ext_api": np.array([[0.0, 0.0, 0.9, 0.1], [0.0, 0.0, 0.1, 0.9]], dtype=np.float32),
    }
    res, pg = evaluate_zero_play_cold_start(r6_scores, [{2}, {3}], held, users, {"ext_api"})
    assert res["in_corpus"]["roc_auc"]["mean"] == 1.0
    assert res["in_corpus"]["uses_external_play_history"] is False
    assert res["ext_api"]["uses_external_play_history"] is True
    assert "electronic" in pg and "pop" in pg


def test_rank_subset_tiebreak_does_not_leak_index_order():
    zeros = np.zeros(1000, dtype=np.float32)
    cands = np.arange(1000, dtype=np.int64)
    top20 = rank_subset_tiebreak(zeros, cands, top_k=20, seed=7)
    # Must NOT return [0, 1, 2, ..., 19]
    assert float(top20.mean()) > 200.0
    # Strict score ordering is preserved
    sc = np.zeros(100, dtype=np.float32)
    sc[77] = 5.0
    sc[42] = 3.0
    top5 = rank_subset_tiebreak(sc, np.arange(100, dtype=np.int64), top_k=5, seed=7)
    assert list(top5[:2]) == [77, 42]
