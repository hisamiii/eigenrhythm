"""Unit tests for Phase 6g Stage-1 + Stage-2 upgrades (`UnifiedV3` + `SetRankV2`)."""

from __future__ import annotations

import numpy as np
import torch

from eigenrhythm.model.heads_v2 import compute_csls_hubness
from eigenrhythm.model.setrank_v2 import (
    SETRANK_ALL_FEATURES,
    SETRANK_SINGLE_TRACK_FEATURE_COUNT,
    SetRankTrainConfig,
    SetRankV2,
    build_setrank_features,
    predict_setrank_v2,
    setrank_listwise_loss,
    train_setrank_v2,
)
from eigenrhythm.model.unified_v3 import (
    EigenRhythmUnifiedV3,
    UnifiedV3Config,
    UnifiedViewSpec,
    combine_track_and_artist_coherence,
    compute_adaptive_eb_params,
    compute_artist_other_counts,
    compute_known_artist_log_plays,
    compute_known_track_log_plays,
)


def _make_unit_emb(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    x = rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x


def test_adaptive_eb_shrinkage_monotone_and_backward_compat():
    cfg_fixed = UnifiedV3Config(ridge_art_alpha=0.25, eb_mix=0.50, adaptive_shrinkage=False)
    assert compute_adaptive_eb_params(15, 10.0, cfg_fixed) == (10.0, 0.50, 0.25)
    assert compute_adaptive_eb_params(300, 10.0, cfg_fixed) == (10.0, 0.50, 0.25)

    cfg_ad = UnifiedV3Config(
        ridge_art_alpha=0.25,
        adaptive_shrinkage=True,
        lam_light=18.0,
        lam_heavy=8.0,
        lam_ref_len=60.0,
        eb_mix_light=0.95,
        eb_mix_heavy=0.80,
    )
    lam_s, eb_s, _ = compute_adaptive_eb_params(20, 10.0, cfg_ad)
    lam_m, eb_m, _ = compute_adaptive_eb_params(60, 10.0, cfg_ad)
    lam_l, eb_l, _ = compute_adaptive_eb_params(250, 10.0, cfg_ad)

    assert lam_s > lam_m > lam_l > 8.0
    assert eb_s > eb_m > eb_l > 0.80
    assert abs(lam_m - 13.0) < 1e-5
    assert abs(eb_m - 0.875) < 1e-5


def test_depth_shrunk_loo_artist_coherence_zero_self_duplication():
    rng = np.random.default_rng(7)
    # Artist 0: 1 track (n_other=0), Artist 1: 2 tracks (n_other=1), Artist 2: 6 tracks (n_other=5)
    arts = np.array([0, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int64)
    n_other = compute_artist_other_counts(arts)
    assert np.array_equal(n_other, np.array([0, 1, 1, 5, 5, 5, 5, 5, 5], dtype=np.float32))

    tr = rng.standard_normal((4, len(arts))).astype(np.float32)
    ar = rng.standard_normal((4, len(arts))).astype(np.float32)
    comb = combine_track_and_artist_coherence(tr, ar, arts, beta=0.60, tau=2.5, scale_preserve=False)

    # 1-track artist (index 0) must receive beta_eff(0) == 0.0 -> exact zscored track score!
    tz = (tr - tr.mean(axis=1, keepdims=True)) / (tr.std(axis=1, keepdims=True) + 1e-6)
    assert np.allclose(comb[:, 0], tz[:, 0], atol=1e-6)
    # Deep artist gets stronger LOO weight than 2-track artist
    az = (ar - ar.mean(axis=1, keepdims=True)) / (ar.std(axis=1, keepdims=True) + 1e-6)
    w_thin = (comb[:, 1] - tz[:, 1]) / np.where(np.abs(az[:, 1]) > 1e-4, az[:, 1], 1.0)
    w_deep = (comb[:, 3] - tz[:, 3]) / np.where(np.abs(az[:, 3]) > 1e-4, az[:, 3], 1.0)
    assert np.all(w_deep > w_thin)


def test_known_artist_and_track_boost_exact_zero_delta_on_unseen_artists():
    rng = np.random.default_rng(11)
    N, D = 80, 32
    emb = _make_unit_emb(rng, N, D)
    arts = np.arange(N, dtype=np.int64) // 4  # 20 artists, 4 tracks each
    # User 0 heard tracks from artists 0..4; artists 5..19 are strictly unseen!
    u0_idxs = np.array([0, 1, 4, 8, 12, 16], dtype=np.int64)
    u0_y = np.log1p(np.array([5.0, 2.0, 3.0, 1.0, 4.0, 2.0], dtype=np.float32))
    # User 1 heard tracks from artists 10..14; artists 0..9 and 15..19 are unseen!
    u1_idxs = np.array([40, 44, 48, 52, 56], dtype=np.int64)
    u1_y = np.log1p(np.array([3.0, 1.0, 2.0, 6.0, 1.0], dtype=np.float32))
    user_items = [(u0_idxs, u0_y), (u1_idxs, u1_y)]

    # Verify log plays helper directly
    ka = compute_known_artist_log_plays(user_items, arts)
    kt = compute_known_track_log_plays(user_items, N)
    assert np.all(ka[0, arts >= 5] == 0.0)
    assert np.all(ka[0, arts < 5] > 0.0)
    assert np.all(kt[0, ~np.isin(np.arange(N), u0_idxs)] == 0.0)
    assert np.all(kt[0, u0_idxs] > 0.0)

    specs = [UnifiedViewSpec("v0", emb, None, w_ridge=1.0, ridge_lam=10.0)]
    cfg = UnifiedV3Config(ridge_art_alpha=0.25, rec_boost=0.0, artist_coherence_beta=0.50, artist_coherence_tau=2.5)
    model = EigenRhythmUnifiedV3(specs, cfg)

    s_base = model.score(user_items, arts, known_artist_boost=0.0, known_track_boost=0.0)
    s_boost = model.score(user_items, arts, known_artist_boost=0.75, known_track_boost=3.5)

    # HARD INVARIANT: EXACT 0.0 bitwise delta on EVERY unseen-artist track!
    for ui, (idxs, _) in enumerate(user_items):
        seen_a = np.unique(arts[idxs])
        unseen_mask = ~np.isin(arts, seen_a)
        assert np.array_equal(s_boost[ui, unseen_mask], s_base[ui, unseen_mask])
        assert float(np.max(np.abs(s_boost[ui, unseen_mask] - s_base[ui, unseen_mask]))) == 0.0

        # Seen-artist tracks receive strictly positive boost!
        seen_mask = np.isin(arts, seen_a)
        assert np.all(s_boost[ui, seen_mask] > s_base[ui, seen_mask])

        # Unheard tracks receive exact 0.0 delta from known_track_boost alone!
        s_kt_only = model.score(user_items, arts, known_artist_boost=0.0, known_track_boost=3.5)
        unheard_mask = ~np.isin(np.arange(N), idxs)
        assert np.array_equal(s_kt_only[ui, unheard_mask], s_base[ui, unheard_mask])


def test_closed_form_negative_skip_subspace_carves_out_skipped_direction():
    rng = np.random.default_rng(23)
    N, D = 100, 16
    emb = _make_unit_emb(rng, N, D)
    # Create clean orthogonal directions e0 (liked) and e1 (skipped), even within the SAME artist!
    e0 = np.zeros(D, dtype=np.float32); e0[0] = 1.0
    e1 = np.zeros(D, dtype=np.float32); e1[1] = 1.0
    # Tracks 0..4: liked around e0; tracks 5..9: skipped around e1; tracks 10, 11: test probes
    for i in range(5):
        v = 0.92 * e0 + 0.08 * emb[i]
        emb[i] = v / np.linalg.norm(v)
    for i in range(5, 10):
        v = 0.92 * e1 + 0.08 * emb[i]
        emb[i] = v / np.linalg.norm(v)
    emb[10] = e0  # unseen probe matching liked direction
    emb[11] = e1  # unseen probe matching skipped direction (same artist as liked!)
    arts = np.arange(N, dtype=np.int64)
    arts[:12] = 0  # ALL share artist 0 (within-liked-artist skip test!)

    pos_items = [(np.array([0, 1, 2, 3, 4], dtype=np.int64), np.ones(5, dtype=np.float32))]
    neg_items = [(np.array([5, 6, 7, 8, 9], dtype=np.int64), np.ones(5, dtype=np.float32))]
    empty_neg = [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))]

    spec = [UnifiedViewSpec("v0", emb, compute_csls_hubness(emb, 10), w_ridge=0.8, w_csls=0.2)]
    cfg = UnifiedV3Config(neg_ridge_alpha=0.80, neg_ridge_target=0.80, neg_local_penalty=0.25)
    model = EigenRhythmUnifiedV3(spec, cfg)

    s_no_neg = model.score(pos_items, arts, user_neg_items=None)
    s_empty_neg = model.score(pos_items, arts, user_neg_items=empty_neg)
    assert np.allclose(s_no_neg, s_empty_neg, atol=1e-7)

    s_with_neg = model.score(pos_items, arts, user_neg_items=neg_items)
    assert np.isfinite(s_with_neg).all()
    # Skipped probe (11) must drop substantially relative to liked probe (10)
    gap_before = float(s_no_neg[0, 10] - s_no_neg[0, 11])
    gap_after = float(s_with_neg[0, 10] - s_with_neg[0, 11])
    assert gap_after > gap_before + 0.5
    assert s_with_neg[0, 11] < s_no_neg[0, 11]


def test_setrank_v2_features_equivariance_and_training():
    rng = np.random.default_rng(31)
    N, D = 120, 24
    arts = np.repeat(np.arange(30, dtype=np.int64), 4)
    arts[0] = 999  # Make track 0 a 1-track artist (n_other == 0)
    views = {
        "cf_s": _make_unit_emb(rng, N, D),
        "cf_m": _make_unit_emb(rng, N, D),
        "mu_s": _make_unit_emb(rng, N, D),
        "mert_s": _make_unit_emb(rng, N, D),
        "clap2_s": _make_unit_emb(rng, N, D),
        "omar_w": _make_unit_emb(rng, N, D),
        "stems_w": _make_unit_emb(rng, N, D),
    }
    for k, rk in (("cf_s", "r_cf_s"), ("mu_s", "r_mu_s"), ("mert_s", "r_mert_s"), ("clap2_s", "r_clap2_s"), ("omar_w", "r_omar"), ("stems_w", "r_stems")):
        views[rk] = compute_csls_hubness(views[k], 10)

    U, K = 16, 40
    user_items = [
        (rng.choice(N, size=10, replace=False).astype(np.int64), np.log1p(rng.integers(1, 6, size=10).astype(np.float32)))
        for _ in range(U)
    ]
    base_sc = rng.standard_normal((U, N)).astype(np.float32)
    cands = [np.argsort(-base_sc[u])[:K].astype(np.int64) for u in range(U)]

    X_1t, _, names_1t = build_setrank_features(user_items, cands, base_sc, views, arts, include_artist_features=False)
    X_art, A_art, names_art = build_setrank_features(user_items, cands, base_sc, views, arts, include_artist_features=True)
    assert X_1t.shape == (U, K, SETRANK_SINGLE_TRACK_FEATURE_COUNT)
    assert len(names_1t) == SETRANK_SINGLE_TRACK_FEATURE_COUNT
    assert X_art.shape == (U, K, len(SETRANK_ALL_FEATURES))
    assert len(names_art) == len(SETRANK_ALL_FEATURES)
    assert np.isfinite(X_1t).all() and np.isfinite(X_art).all()

    # Check parameter budget (60K-120K) and exact permutation equivariance for both ISAB and full attention!
    for n_ind in (16, 0):
        model = SetRankV2(X_art.shape[2], d_model=64, n_heads=4, n_layers=2, ffn_mult=2, n_inducing=n_ind, dropout=0.0)
        n_params = model.num_parameters()
        assert 60_000 <= n_params <= 120_000, f"Unexpected param count {n_params} for n_inducing={n_ind}"
        model.eval()
        xt = torch.from_numpy(X_art[:4])
        at = torch.from_numpy(A_art[:4])
        perm = torch.randperm(K)
        with torch.no_grad():
            o1 = model(xt, cand_artist_ids=at)
            o2 = model(xt[:, perm, :], cand_artist_ids=at[:, perm])
        assert torch.allclose(o1[:, perm], o2, atol=1e-4)

    # Synthetic graded training test: model learns to rank sticky(3.0) > regular(1.0) > neg(0.0)
    y = np.zeros((U, K), dtype=np.float32)
    X_syn = rng.standard_normal((U, K, 47)).astype(np.float32) * 0.2
    for u in range(U):
        y[u, 0] = 3.0
        y[u, 1:4] = 1.0
        X_syn[u, 0, 0] += 2.5
        X_syn[u, 1:4, 0] += 1.2
    loss0 = float(setrank_listwise_loss(torch.zeros(U, K), torch.from_numpy(y)).item())
    assert loss0 > 0.0

    cfg = SetRankTrainConfig(d_model=64, n_heads=4, n_layers=2, n_inducing=8, epochs=4, batch_size=8, lr=3e-3, seed=7)
    trained, meta = train_setrank_v2(X_syn[:12], y[:12], A_art[:12], X_val=X_syn[12:], y_val=y[12:], cand_arts_val=A_art[12:], use_artist_bias=False, cfg=cfg)
    preds = predict_setrank_v2(trained, X_syn[12:])
    assert preds.shape == (4, K)
    assert np.isfinite(preds).all()
    assert meta["n_train_users"] == 12
    # Sticky item (idx 0) should outscore negative mean on held-out synthetic users
    assert float(preds[:, 0].mean()) > float(preds[:, 5:].mean()) + 1.0
