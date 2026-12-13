"""Unit tests for Phase 8 Wave 1 local CPU TIER-1 ML upgrades (`A02`, `A03`, `A04`, `A05`, `A08`, `A27`, `A28`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
)
from eigenrhythm.model.bandit import EBRidgeLinTS, impression_fatigue_penalty
from eigenrhythm.model.phase8_wave1 import (
    AnchorBankDBSN,
    GloPMLP500,
    HistoryCalibrator,
    InductiveLowRankCFProjector,
    LHFUserRouter,
    SplitConformalPoolSizer,
    XViewRankFuser,
    build_wave1_stage2_features,
    cap_feasible_lambdarank_loss,
    compute_ece,
    compute_ridge_posterior_std,
    compute_whitened_atypicality,
    decoupled_within_artist_pick,
    extract_user_router_features,
    measure_hubness_stats,
    mode_coverage_map_dpp_select,
    predict_glop_mlp500,
    spherical_steer_skip,
    train_glop_mlp500,
    train_inductive_cf_projector,
    whiten_spectral_decay,
)
from eigenrhythm.model.unified_v3 import (
    UnifiedV3Config,
    combine_track_and_artist_coherence,
    solve_eb_ridge_weights_fast,
)


def _make_synthetic_ext_npz(path: Path, n_tracks: int = 80, n_artists: int = 20, n_users: int = 120, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arts = np.arange(n_tracks, dtype=np.int32) % n_artists
    t_ptr = [0]
    t_idx, t_cnt = [], []
    a_ptr = [0]
    a_idx, a_cnt = [], []
    for u in range(n_users):
        # Cluster users into 4 scenes so co-listening has real structure
        scene = u % 4
        scene_tracks = np.where((arts % 4) == scene)[0]
        k = int(rng.integers(5, 14))
        picks = rng.choice(scene_tracks, size=min(k, len(scene_tracks)), replace=False)
        cnts = rng.integers(1, 6, size=len(picks))
        t_idx.extend(picks.tolist())
        t_cnt.extend(cnts.tolist())
        t_ptr.append(len(t_idx))

        u_arts = np.unique(arts[picks])
        a_idx.extend(u_arts.tolist())
        a_cnt.extend(rng.integers(1, 8, size=len(u_arts)).tolist())
        a_ptr.append(len(a_idx))

    meta = {"n_tracks": n_tracks, "n_artists": n_artists, "overlap_with_bench_users": 0}
    np.savez(
        path,
        t_ptr=np.array(t_ptr, dtype=np.int64),
        t_idx=np.array(t_idx, dtype=np.int32),
        t_cnt=np.array(t_cnt, dtype=np.int32),
        a_ptr=np.array(a_ptr, dtype=np.int64),
        a_idx=np.array(a_idx, dtype=np.int32),
        a_cnt=np.array(a_cnt, dtype=np.int32),
        track_artist_id=arts,
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    return arts.astype(np.int64)


def test_a02_deql_l3ae_artist_graph_zero_leakage(tmp_path: Path) -> None:
    npz_p = tmp_path / "ext.npz"
    arts = _make_synthetic_ext_npz(npz_p, n_tracks=80, n_artists=20, n_users=140, seed=7)
    rng = np.random.default_rng(7)
    aud = rng.standard_normal((80, 32)).astype(np.float32)
    aud /= np.linalg.norm(aud, axis=1, keepdims=True) + 1e-8

    excl_artists = {0, 5, 11}
    excl_tracks = {2, 17}
    out = build_external_rdlae_fease_cf_pairs_and_svd(
        npz_p,
        audio_side_features=aud,
        exclude_track_ids=excl_tracks,
        exclude_artist_ids=excl_artists,
        ease_l2=10.0,
        deql_b=0.25,
        fease_gamma=0.25,
        l3ae_support_c0=5.0,
        use_artist_graph=True,
        artist_graph_weight=0.45,
        woodbury_rank=16,
        top_k_per_track=10,
        svd_dim=16,
        preserve_negative_edges=True,
        neg_top_k_per_track=5,
        neg_audio_priority_emb=aud,
        seed=7,
    )
    assert out["n_pairs"] > 0
    flat_pos = out["pairs"].ravel()
    assert set(int(x) for x in flat_pos).isdisjoint(excl_tracks)
    assert set(int(arts[x]) for x in flat_pos).isdisjoint(excl_artists)
    assert np.all(arts[out["pairs"][:, 0]] != arts[out["pairs"][:, 1]])
    assert np.all(out["svd_target"][list(excl_tracks)] == 0.0)
    if out["n_neg_pairs"] > 0:
        flat_neg = out["neg_pairs"].ravel()
        assert set(int(x) for x in flat_neg).isdisjoint(excl_tracks)
        assert set(int(arts[x]) for x in flat_neg).isdisjoint(excl_artists)


def test_a02_inductive_lowrank_projector_and_spectral_decay(tmp_path: Path) -> None:
    npz_p = tmp_path / "ext.npz"
    arts = _make_synthetic_ext_npz(npz_p, n_tracks=80, n_artists=20, n_users=140, seed=11)
    rng = np.random.default_rng(11)
    v1 = rng.standard_normal((80, 64)).astype(np.float32)
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
    v2 = rng.standard_normal((80, 64)).astype(np.float32)
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True)
    out = build_external_rdlae_fease_cf_pairs_and_svd(
        npz_p, ease_l2=10.0, deql_b=0.2, preserve_negative_edges=True, svd_dim=16, seed=11
    )
    model, emb, info = train_inductive_cf_projector(
        [v1, v2],
        out["pairs"],
        out["weights"],
        arts,
        neg_pairs=out.get("neg_pairs"),
        neg_weights=out.get("neg_weights"),
        anchor_indices=(0, 1),
        svd_target=out["svd_target"],
        svd_mask=out["svd_mask"],
        proj_dim=64,
        rank=16,
        max_steps=40,
        eval_every=20,
        batch_size=32,
        seed=11,
    )
    assert isinstance(model, InductiveLowRankCFProjector)
    assert emb.shape == (80, 64)
    assert np.all(np.isfinite(emb))
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    assert info["n_params"] < 200_000

    w_emb, atyp, _ = whiten_spectral_decay(emb, k=32, eps_ratio=0.05, power=0.25, seed=11)
    assert w_emb.shape == (80, 32)
    assert atyp.shape == (80,)
    assert np.all(np.isfinite(w_emb)) and np.all(np.isfinite(atyp))


def test_a03_debiased_precision_gpop_and_variance_preserving_loo(tmp_path: Path) -> None:
    npz_p = tmp_path / "ext.npz"
    arts = _make_synthetic_ext_npz(npz_p, n_tracks=80, n_artists=20, n_users=140, seed=13)
    rng = np.random.default_rng(13)
    E = rng.standard_normal((80, 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)

    P = fit_debiased_taste_precision(E, npz_p, ips_gamma=0.45, n_clusters=4, cond_max=8.0, seed=13)
    assert P.shape == (32, 32)
    assert np.allclose(P, P.T, atol=1e-5)
    ev = np.linalg.eigvalsh(P)
    assert ev.min() > 0.0
    assert (ev.max() / ev.min()) <= 8.05
    assert math.isclose(float(np.trace(P)), 32.0, rel_tol=1e-3)

    pop = rng.integers(1, 50, size=80).astype(np.float64)
    G_pop = compute_exposure_background_gram(E, pop, eta=0.5)
    assert G_pop.shape == (32, 32)
    assert np.allclose(G_pop, G_pop.T, atol=1e-5)

    # Verify solve_eb_ridge_weights_fast accepts bg_gram cleanly
    u_items = [(np.array([0, 1, 2, 3, 4], dtype=np.int64), np.ones(5, dtype=np.float32))]
    W = solve_eb_ridge_weights_fast(E, u_items, arts, prec_mat=P, eb_mix=0.5, bg_gram=G_pop)
    assert W.shape == (1, 32) and np.all(np.isfinite(W))

    # Variance-preserving LOO preserves unit-scale parity between 1-track and multi-track artists
    arts_mix = np.array([0] * 30 + list(range(1, 51)), dtype=np.int64)
    tr = rng.standard_normal((20, 80)).astype(np.float32)
    ar = rng.standard_normal((20, 80)).astype(np.float32)
    comb = combine_track_and_artist_coherence(tr, ar, arts_mix, beta=0.55, tau=0.0, variance_preserve=True)
    std_deep = float(comb[:, :30].std())
    std_single = float(comb[:, 30:].std())
    assert abs(std_deep - std_single) < 0.20


def test_a08_atypicality_dbsn_and_a28_xviewrank() -> None:
    rng = np.random.default_rng(19)
    # Construct anisotropic matrix with a clear hub vector + outliers
    X = rng.standard_normal((240, 32)).astype(np.float32)
    hub_dir = np.ones(32, dtype=np.float32) / math.sqrt(32.0)
    X[:20] = X[:20] * 0.15 + hub_dir[None, :]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mix_db = np.full(240, -14.0, dtype=np.float32)
    mix_db[0] = -70.0  # silent track gated to median

    atyp, _ = compute_whitened_atypicality(X, mix_db=mix_db, k=16, eps_ratio=0.01, seed=19)
    assert atyp.shape == (240,)
    assert np.all(np.isfinite(atyp))
    assert abs(float(atyp[0])) < 1.0  # silent track gated cleanly!

    raw_h = measure_hubness_stats(X, k=10)
    dbsn = AnchorBankDBSN.fit(X, n_anchors=120, tau=0.10, n_iters=12, seed=19)
    db_h = measure_hubness_stats(X, k=10, dbsn=dbsn)
    assert db_h["max_hub"] <= raw_h["max_hub"]
    assert db_h["k10_skew"] < raw_h["k10_skew"] + 0.5

    # XViewRank / RidgeRank fit & fuse
    U, N = 24, 100
    v1 = rng.standard_normal((U, N)).astype(np.float32)
    v2 = rng.standard_normal((U, N)).astype(np.float32)
    tgts = [{0, 1, 2} for _ in range(U)]
    # Make view 1 informative on targets {0, 1, 2}
    v1[:, :3] += 3.0
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    fuser = XViewRankFuser.fit([v1, v2], tgts, pools, k_overlap=20, k_sample=40, l2_reg=10.0)
    assert fuser.base_weights[0] > fuser.base_weights[1]
    fused = fuser.fuse([v1, v2], bonus_scale=0.5)
    assert fused.shape == (U, N) and np.all(np.isfinite(fused))

    # LHFUserRouter
    u_items = [(np.array([0, 1, 2, 3, 4], dtype=np.int64), np.ones(5, dtype=np.float32)) for _ in range(6)]
    uf = extract_user_router_features(u_items, X, atyp)
    assert uf.shape == (6, 4)
    router = LHFUserRouter(4, 3, hidden=8)
    w_r = router(torch.from_numpy(uf))
    assert w_r.shape == (6, 3)
    assert torch.allclose(w_r.sum(dim=-1), torch.ones(6), atol=1e-5)


def test_a04_cap_feasible_lambdarank_glop_and_within_artist_pick() -> None:
    rng = np.random.default_rng(23)
    B, K, F = 8, 30, 43
    X = rng.standard_normal((B, K, F)).astype(np.float32)
    y = np.zeros((B, K), dtype=np.float32)
    y[:, :3] = 3.0
    arts = np.tile(np.arange(K, dtype=np.int64) // 3, (B, 1))
    pa = rng.standard_normal((B, K)).astype(np.float32)
    ips = np.ones((B, K), dtype=np.float32)

    logits = torch.randn(B, K, requires_grad=True)
    loss = cap_feasible_lambdarank_loss(
        logits, torch.from_numpy(y), torch.from_numpy(arts), ips_weights=torch.from_numpy(ips), cap=2
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))

    model, info = train_glop_mlp500(
        X, y, arts, pure_aud_tr=pa, ips_weights_tr=ips,
        X_val=X[:4], y_val=y[:4], cand_arts_val=arts[:4],
        cf_dropout_prob=0.35, cap=2, audio_corr_penalty=0.25, epochs=4, batch_size=4, seed=23,
    )
    assert isinstance(model, GloPMLP500)
    assert info["n_params"] < 15_000
    preds = predict_glop_mlp500(model, X)
    assert preds.shape == (B, K) and np.all(np.isfinite(preds))

    # Decoupled within-artist track picking with remaster dedup
    N = 12
    disc = np.array([5.0, 4.9, 4.8, 4.7, 4.0, 3.9, 3.0, 2.9, 2.0, 1.9, 1.0, 0.9], dtype=np.float32)
    pure_a = np.array([0.1, 0.2, 5.0, 4.5, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    a_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    a_str = ["David Bowie"] * 4 + ["New Order"] * 2 + [f"Art {i}" for i in range(6)]
    t_str = [
        "Starman",
        "Starman - 2012 Remaster",
        "Moonage Daydream",
        "Ziggy Stardust",
        "Blue Monday",
        "Bizarre Love Triangle",
        "T1", "T2", "T3", "T4", "T5", "T6",
    ]
    picked = decoupled_within_artist_pick(
        disc, pure_a, np.arange(N, dtype=np.int64), a_ids,
        top_k=6, max_per_artist=2, w_within_audio=0.60,
        artists_str=a_str, titles_str=t_str,
    )
    assert len(picked) == 6
    # Artist 0 should NOT pick both Starman (0) and Starman 2012 Remaster (1)!
    assert not (0 in picked and 1 in picked)
    # Artist 0 should pick Moonage Daydream (2) due to strong pure_audio fit!
    assert 2 in picked[:3]


def test_a04_stage2_feature_builder_no_art_log_depth() -> None:
    rng = np.random.default_rng(29)
    N, D = 60, 32
    def _u() -> np.ndarray:
        m = rng.standard_normal((N, D)).astype(np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    views = {
        "cf_s": _u(), "cf_m": _u(), "mu_s": _u(), "mert_s": _u(), "clap2_s": _u(),
        "omar_w": _u(), "stems_w": _u(),
        "r_cf_s": rng.random(N).astype(np.float32),
        "r_mu_s": rng.random(N).astype(np.float32),
        "r_mert_s": rng.random(N).astype(np.float32),
        "r_clap2_s": rng.random(N).astype(np.float32),
        "r_omar_w": rng.random(N).astype(np.float32),
        "r_stems_w": rng.random(N).astype(np.float32),
    }
    arts = np.arange(N, dtype=np.int64) % 15
    u_items = [(np.array([0, 1, 2, 3, 4], dtype=np.int64), np.array([1.0, 2.0, 1.5, 3.0, 1.0], dtype=np.float32)) for _ in range(4)]
    cands = [np.arange(10, 35, dtype=np.int64) for _ in range(4)]
    base_sc = rng.standard_normal((4, N)).astype(np.float32)
    atyp = rng.standard_normal(N).astype(np.float32)
    feats, c_arts, pa_mat, f_names = build_wave1_stage2_features(
        u_items, cands, base_sc, views, arts, atyp_clap2=atyp, atyp_mulan=atyp, v3_cfg=UnifiedV3Config()
    )
    assert feats.shape == (4, 25, len(f_names))
    assert c_arts.shape == (4, 25)
    assert pa_mat.shape == (4, 25)
    assert "art_log_depth" not in f_names
    assert "art_topk_freq" not in f_names
    assert "atyp_clap2_z" in f_names
    assert "within_art_audio_delta" in f_names
    assert np.all(np.isfinite(feats))


def test_a05_posterior_calibration_conformal_dpp_spherical_and_lints() -> None:
    rng = np.random.default_rng(31)
    N, D = 100, 24
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    arts = np.arange(N, dtype=np.int64) % 25
    u_items = [(rng.choice(N, size=10, replace=False), np.ones(10, dtype=np.float32)) for _ in range(6)]
    cands = [np.arange(20, dtype=np.int64) for _ in range(6)]

    # 1. Exact Ridge posterior std
    sig = compute_ridge_posterior_std(E, u_items, cands, arts)
    assert sig.shape == (6, 20)
    assert np.all(sig > 0.0) and np.all(np.isfinite(sig))

    # 2. HistoryCalibrator & ECE
    n_cal = 200
    z_s = rng.standard_normal(n_cal)
    pt = z_s + 0.5 * rng.standard_normal(n_cal)
    ll = rng.uniform(3.0, 6.0, size=n_cal)
    ent = rng.uniform(0.2, 0.7, size=n_cal)
    y_h = (z_s + 0.5 * (ll - 4.5) > 0.8).astype(np.float32)
    cal = HistoryCalibrator.fit(z_s, pt, ll, ent, y_h)
    probs = cal.predict_proba(z_s, pt, ll, ent)
    assert probs.shape == (n_cal,)
    assert compute_ece(probs, y_h) < 0.15

    # 3. SplitConformalPoolSizer
    uf = rng.standard_normal((40, 2))
    ranks = [rng.integers(5, 400, size=8) for _ in range(40)]
    sizer = SplitConformalPoolSizer.fit(uf, ranks, k_min=150, k_max=1200, k_budget=500)
    ks = sizer.predict_k(uf)
    assert ks.min() >= 150 and ks.max() <= 1200
    assert abs(float(ks.mean()) - 500.0) < 25.0

    # 4. Mode-Coverage MAP-DPP selection
    sc = rng.standard_normal(N).astype(np.float32)
    sel = mode_coverage_map_dpp_select(
        sc, np.arange(N, dtype=np.int64), E, arts,
        user_history_emb=E[:15], top_k=20, max_per_artist=2,
        dpp_gamma=0.12, artist_decay=0.10, mode_cov_weight=0.15,
    )
    assert len(sel) == 20
    assert len(set(sel.tolist())) == 20
    # Artist cap=2 strictly respected
    _, cnts = np.unique(arts[sel], return_counts=True)
    assert int(cnts.max()) <= 2

    # 5. Geodesic Spherical Steering moves vector strictly away from skipped direction while preserving norm
    w_pos = rng.standard_normal(D).astype(np.float32)
    neg_e = (w_pos[None, :] / np.linalg.norm(w_pos) + 0.2 * rng.standard_normal((3, D))).astype(np.float32)
    w_st = spherical_steer_skip(w_pos, neg_e, strength=0.4)
    assert math.isclose(float(np.linalg.norm(w_st)), float(np.linalg.norm(w_pos)), rel_tol=1e-4)
    neg_mean = neg_e.mean(axis=0)
    assert float(w_st @ neg_mean) < float(w_pos @ neg_mean)

    # 6. EBRidgeLinTS exact Sherman-Morrison parity + impression fatigue
    A = (E[:10].T @ E[:10]) + 5.0 * np.eye(D, dtype=np.float32)
    b = E[:10].sum(axis=0)
    ts = EBRidgeLinTS(A, b)
    x_skip = E[25]
    w_updated = ts.update_feedback(x_skip, reward=-1.0, weight=2.0)
    A_ref = A.astype(np.float64) + 2.0 * np.outer(x_skip, x_skip)
    b_ref = b.astype(np.float64) - 2.0 * x_skip
    w_ref = np.linalg.solve(A_ref, b_ref)
    assert np.allclose(w_updated, w_ref, atol=1e-4)
    assert float(w_updated @ x_skip) < float((np.linalg.solve(A, b)) @ x_skip)

    fat = impression_fatigue_penalty(np.array([0, 3, 3]), np.array([0.0, 1000.0, 999999.0]), now_ts=1000000.0, gamma=0.3, cool_hours=48.0)
    assert fat[0] == 0.0
    assert fat[2] > fat[1] >= 0.0
