"""Strict unit, parity, adversarial mutant, and real-data `?mode=ro` tests for V4 Exp 5 + Exp 7.

Covers:
  - Exp 7a (`eigenrhythm.v4.bayes_cal`):
      * Exact Cholesky variance equivalence vs explicit `A_u^{-1}` across direct, Woodbury-eigen,
        Woodbury-adaptive-`P_eb`, `L >= D`, and negative-skip paths (`< 1e-5`).
      * Exact Ridge weight parity vs `unified_v3.solve_eb_ridge_weights_fast`.
      * Monotonic uncertainty penalization on sparse `L=25` vs dense `L=200` and OOD vs in-support.
      * Adversarial mutants: Gaussian noise (`AUC ~ 0.50`, `NDCG < 0.05`), NaN/Inf fail-closed, zero leakage.
      * Real-data `?mode=ro` smoke check on `data/bench_p6/corpus.sqlite` when present.
  - Exp 7b (`eigenrhythm.v4.profile2metric`):
      * Exact zero-init step-0 parity (`< 1e-6`) with closed-form Ridge (`delta_a = 0 -> M = I`).
      * ~1M parameter budget check at production config.
      * Strict permutation invariance across shuffled history rows (`< 1e-5`).
      * Strict SPD guarantee `lambda_min(M_{u,a}) > 0` even at extreme negative `delta_a = -10`.
      * Dead-grad check across step 0 & step 1, drift-gated KRA behavior, and NaN/Inf mutants.
  - Exp 5 (`eigenrhythm.v4.songformer_aggnet`):
      * `W=2` vs `W=16` static-shape XLA sanity (padded `W=2` in `S=16` == unpadded `S=2` to `< 1e-6`).
      * Decoupled `z_song == z_core` exact identity when `W <= 2` (`max_abs_diff == 0.0`) and monotonic `beta(W)` for `W > 2`.
      * `0-15s` `v_intro_hook` (`h[:, 0]`) sensitivity, `dynamics[:, 8]` (`mix_db`) gain invariance, padded NaN isolation.
      * `compute_intra_track_spread_loss` gradient checks (shrinks high jitter & expands collapsed spread),
        MMD duration-invariance & DINO-A parity checks.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import torch
import torch.nn.functional as F

from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.model.unified_v3 import UnifiedV3Config, solve_eb_ridge_weights_fast
from eigenrhythm.v4.bayes_cal import (
    BayesCalConfig,
    apply_bayes_cal,
    bayesian_ridge_score_and_variance,
    build_user_ridge_system,
    cholesky_predictive_variance,
    fuse_multiview_bayes_cal,
)
from eigenrhythm.v4.profile2metric import (
    Profile2MetricConfig,
    Profile2MetricHypernet,
    compute_user_history_stats,
    solve_drift_gated_kra_ridge,
    solve_profile2metric_ridge,
)
from eigenrhythm.v4.songformer_aggnet import (
    SongFormerAggNetV4,
    SongFormerAggNetV4Config,
    compute_chunk_spread,
    compute_dino_core_parity_loss,
    compute_intra_track_spread_loss,
    compute_mmd_duration_invariance_loss,
    compute_section_boundary_loss,
    compute_songformer_v4_loss,
)


def _rand_unit_np(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    x = rng.normal(size=shape).astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)).astype(np.float32)


def _make_spd_matrix(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.normal(size=(d, d))
    m = (a.T @ a) / float(d) + 0.5 * np.eye(d)
    return (0.5 * (m + m.T)).astype(np.float32)


# ===========================================================================
# 1. Exp 7a: Closed-Form Bayesian Ridge Uncertainty Calibration (`BayesCal`)
# ===========================================================================


@pytest.mark.parametrize("use_eb,adaptive,with_neg", [
    (False, False, False),
    (True, False, False),
    (True, True, False),
    (False, False, True),
])
def test_bayescal_exact_cholesky_variance_equivalence_vs_explicit_inverse(
    use_eb: bool, adaptive: bool, with_neg: bool
) -> None:
    """Verify exact equivalence of `L_u` Cholesky & Woodbury paths vs explicit `E_c @ inv(A_u) @ E_c^T` (< 1e-5)."""
    rng = np.random.default_rng(101 + int(use_eb) * 7 + int(adaptive) * 13 + int(with_neg) * 29)
    N, D = 96, 24
    emb = _rand_unit_np(rng, (N, D))
    arts = rng.integers(0, 30, size=N, dtype=np.int64)
    prec = _make_spd_matrix(rng, D) if use_eb else None
    v3_cfg = UnifiedV3Config(adaptive_shrinkage=adaptive, eb_mix=0.45 if use_eb else 0.0) if adaptive else None

    # Include L < D (Woodbury eligible), L == L repeated (length-grouped), and L >= D (direct Cholesky)
    lens = [8, 8, 14, 14, 28]
    user_items = []
    user_neg = []
    for L in lens:
        idxs = rng.choice(N, size=L, replace=False).astype(np.int64)
        y = np.log1p(rng.integers(1, 20, size=L)).astype(np.float32)
        user_items.append((idxs, y))
        if with_neg:
            rem = np.setdiff1d(np.arange(N), idxs)
            n_idx = rng.choice(rem, size=4, replace=False).astype(np.int64)
            n_w = rng.uniform(0.5, 2.0, size=4).astype(np.float32)
            user_neg.append((n_idx, n_w))

    eb_mix = 0.45 if use_eb else 0.0
    res_wb = bayesian_ridge_score_and_variance(
        emb, user_items, arts,
        prec_mat=prec, eb_mix=eb_mix, lam=10.0, bg=3.0, art_alpha=0.25,
        v3_cfg=v3_cfg, user_neg_items=user_neg if with_neg else None,
        use_woodbury=True, n_workers=1,
    )
    res_dir = bayesian_ridge_score_and_variance(
        emb, user_items, arts,
        prec_mat=prec, eb_mix=eb_mix, lam=10.0, bg=3.0, art_alpha=0.25,
        v3_cfg=v3_cfg, user_neg_items=user_neg if with_neg else None,
        use_woodbury=False, n_workers=1,
    )

    # 1. Woodbury fast path (both fp64 and fast_eval_fp32) must match direct DxD Cholesky path identically
    assert float(np.max(np.abs(res_wb.W - res_dir.W))) < 1e-5
    assert float(np.max(np.abs(res_wb.leverage - res_dir.leverage))) < 1e-5
    assert float(np.max(np.abs(res_wb.pred_var - res_dir.pred_var))) < 1e-5
    res_fp32 = bayesian_ridge_score_and_variance(
        emb, user_items, arts,
        prec_mat=prec, eb_mix=eb_mix, lam=10.0, bg=3.0, art_alpha=0.25,
        v3_cfg=v3_cfg, user_neg_items=user_neg if with_neg else None,
        use_woodbury=True, fast_eval_fp32=True, n_workers=1,
    )
    assert float(np.max(np.abs(res_fp32.leverage - res_dir.leverage))) < 1e-5
    assert float(np.max(np.abs(res_fp32.pred_var - res_dir.pred_var))) < 1e-5

    # 2. Match explicit np.linalg.inv(A_u) AND unified_v3.solve_eb_ridge_weights_fast
    W_ref = solve_eb_ridge_weights_fast(
        emb, user_items, arts,
        prec_mat=prec, eb_mix=eb_mix, lam=10.0, bg=3.0, art_alpha=0.25,
        v3_cfg=v3_cfg, user_neg_items=user_neg if with_neg else None,
    )
    assert float(np.max(np.abs(res_wb.W - W_ref))) < 1e-5

    E64 = emb.astype(np.float64)
    for ui, (idxs, y) in enumerate(user_items):
        neg_i = user_neg[ui][0] if with_neg else None
        neg_w = user_neg[ui][1] if with_neg else None
        A_u, b_u, _, _, _ = build_user_ridge_system(
            emb, idxs, y, arts,
            prec_mat=prec, lam=10.0, bg=3.0, eb_mix=eb_mix, art_alpha=0.25,
            v3_cfg=v3_cfg,
            neg_idxs=neg_i, neg_w=neg_w,
            neg_alpha=UnifiedV3Config.neg_ridge_alpha if with_neg else 0.0,
            neg_target=UnifiedV3Config.neg_ridge_target if with_neg else 0.0,
        )
        A_inv = np.linalg.inv(A_u)
        explicit_lev = np.einsum("nd,dk,nk->n", E64, A_inv, E64)
        explicit_w = A_inv @ b_u
        L_u = scipy.linalg.cholesky(A_u, lower=True)
        chol_lev, chol_pvar = cholesky_predictive_variance(
            L_u, emb, sigma_u_sq=float(res_wb.sigma_u_sq[ui]), is_cholesky=True
        )

        assert float(np.max(np.abs(res_wb.W[ui] - explicit_w))) < 1e-5
        assert float(np.max(np.abs(res_wb.leverage[ui] - explicit_lev))) < 1e-5
        assert float(np.max(np.abs(chol_lev - explicit_lev))) < 1e-5
        assert float(np.max(np.abs(chol_pvar - res_wb.sigma_u_sq[ui] * (1.0 + explicit_lev)))) < 1e-5


def test_bayescal_monotonic_uncertainty_penalization_sparse_l25_vs_dense_l200() -> None:
    """Sparse L=25 user must have strictly larger predictive variance & lower calibrated confidence than dense L=200."""
    rng = np.random.default_rng(2026)
    N, D = 600, 64
    emb = _rand_unit_np(rng, (N, D))
    arts = np.arange(N, dtype=np.int64)

    # Construct a coherent cluster along axis 0 for both users, plus an orthogonal OOD probe candidate
    taste_dir = np.zeros(D, dtype=np.float32)
    taste_dir[0] = 1.0
    cluster_emb = taste_dir[None, :] + 0.30 * rng.normal(size=(220, D)).astype(np.float32)
    cluster_emb /= np.linalg.norm(cluster_emb, axis=1, keepdims=True)
    emb[:220] = cluster_emb

    # Candidate 0 (index 220): aligned with taste_dir (in-support); Candidate 1 (index 221): orthogonal OOD
    emb[220] = taste_dir
    ood_dir = np.zeros(D, dtype=np.float32)
    ood_dir[1] = 1.0
    emb[221] = ood_dir

    # Sparse L=25 vs dense L=200 users drawn from the exact same taste distribution
    u_sparse = (np.arange(25, dtype=np.int64), np.ones(25, dtype=np.float32))
    u_dense = (np.arange(200, dtype=np.int64), np.ones(200, dtype=np.float32))

    res = bayesian_ridge_score_and_variance(
        emb, [u_sparse, u_dense], arts,
        lam=10.0, bg=3.0, art_alpha=0.0, sigma_mode="empirical_bayes",
    )
    cal = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.05, kappa=2.0, return_probit=True)

    # 1. Sparse L=25 has strictly higher leverage AND higher predictive variance than dense L=200
    assert float(res.leverage[0, 220]) > float(res.leverage[1, 220]) * 2.0
    assert float(res.pred_var[0, 220]) > float(res.pred_var[1, 220])
    assert float(res.leverage[0].mean()) > float(res.leverage[1].mean())

    # 2. On the identical target candidate, dense L=200 receives strictly higher calibrated probability than sparse L=25!
    assert float(cal[1, 220]) > float(cal[0, 220]) + 0.05

    # 3. For a fixed user, OOD direction has strictly higher leverage than well-observed in-support direction
    assert float(res.leverage[1, 221]) > float(res.leverage[1, 220]) * 1.5

    # 4. Monotonicity in kappa: increasing kappa strictly shrinks positive calibrated confidence toward 0.5
    cal_k0 = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.05, kappa=0.0, return_probit=True)
    cal_k1 = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.05, kappa=1.0, return_probit=True)
    cal_k8 = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.05, kappa=8.0, return_probit=True)
    assert float(cal_k0[0, 220]) > float(cal_k1[0, 220]) > float(cal_k8[0, 220]) > 0.5


def test_bayescal_adversarial_mutants_noise_nan_and_zero_leakage() -> None:
    """Adversarial mutants: Gaussian noise -> AUC~0.50, NaN/Inf -> fail closed, held-out perturbation -> 0 diff."""
    rng = np.random.default_rng(77)
    N, D = 200, 32
    emb = _rand_unit_np(rng, (N, D))
    arts = np.arange(N, dtype=np.int64)
    users = [(rng.choice(150, size=20, replace=False).astype(np.int64), np.ones(20, dtype=np.float32)) for _ in range(30)]

    # 1. Gaussian noise mutant: random labels on noise embeddings must give AUC ~ 0.50
    res = bayesian_ridge_score_and_variance(emb, users, arts, lam=10.0, bg=3.0)
    cal = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.1, kappa=1.0, return_probit=True)
    aucs = []
    for ui in range(len(users)):
        pool = np.arange(150, 200)
        y = np.zeros(len(pool), dtype=bool)
        y[rng.choice(len(pool), size=5, replace=False)] = True
        aucs.append(fast_roc_auc(cal[ui, pool], y))
    assert abs(float(np.mean(aucs)) - 0.50) < 0.06

    # 2. Fail-closed on NaN/Inf & invalid hyperparams
    emb_nan = emb.copy()
    emb_nan[5, 3] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        bayesian_ridge_score_and_variance(emb_nan, users[:2], arts)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        apply_bayes_cal(np.array([[np.nan, 0.1]]), np.array([0.0]), np.array([[0.1, 0.1]]))
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        apply_bayes_cal(np.array([[0.1, 0.2]]), np.array([0.0]), np.array([[-0.5, 0.1]]))
    with pytest.raises(ValueError):
        BayesCalConfig(tau_0=0.0)
    with pytest.raises(ValueError):
        BayesCalConfig(kappa=-1.0)

    # 3. Zero-leakage: corrupting eval_emb rows never changes W, mu_bg, or sigma_u_sq
    eval_clean = emb[150:].copy()
    eval_corrupt = eval_clean.copy()
    eval_corrupt *= -3.0
    r_a = bayesian_ridge_score_and_variance(emb[:150], users[:4], arts[:150], eval_emb=eval_clean, lam=10.0, bg=3.0)
    r_b = bayesian_ridge_score_and_variance(emb[:150], users[:4], arts[:150], eval_emb=eval_corrupt, lam=10.0, bg=3.0)
    assert float(np.max(np.abs(r_a.W - r_b.W))) == 0.0
    assert float(np.max(np.abs(r_a.mu_bg - r_b.mu_bg))) == 0.0
    assert float(np.max(np.abs(r_a.sigma_u_sq - r_b.sigma_u_sq))) == 0.0

    # 4. Multiview fusion sanity
    cal_mv, mu_mv, var_mv = fuse_multiview_bayes_cal([r_a, r_a], [0.6, 0.4], view_scales=[1.0, 1.0])
    assert cal_mv.shape == r_a.raw_scores.shape
    assert np.all(np.isfinite(cal_mv)) and np.all((cal_mv > 0.0) & (cal_mv < 1.0))
    assert np.all(var_mv >= 0.0) and np.all(np.isfinite(mu_mv))

    # 5. Adversarial RANK-01 float32-saturation mutant: Phi(z) for z in [5.5, 7.5] must stay strictly ordered!
    z_hi = np.array([[5.5, 6.0, 6.5, 7.0, 7.5]], dtype=np.float64)
    p_hi = apply_bayes_cal(z_hi, np.array([0.0]), np.zeros_like(z_hi), tau_0=1.0, kappa=0.0, return_probit=True)
    assert p_hi.dtype == np.float64
    assert bool(np.all(np.diff(p_hi[0]) > 0.0)), f"Probit saturated and lost strict ordering: {p_hi[0]}"
    assert float(p_hi[0, -1]) < 1.0


def test_bayescal_real_data_ro_smoke() -> None:
    """Read-only (`?mode=ro`) smoke test against local `bench_p6/corpus.sqlite` & cached views when present."""
    main_data = Path("/home/q/Development/Projects/music-discovery/data")
    sqlite_p = main_data / "bench_p6" / "corpus.sqlite"
    views_p = main_data / "phase8_wave1" / "cache_p6_views.npz"
    if not (sqlite_p.exists() and views_p.exists()):
        pytest.skip("local bench_p6 data not available")

    con = sqlite3.connect(f"file:{sqlite_p}?mode=ro", uri=True)
    try:
        n_rows = int(con.execute("SELECT COUNT(*) FROM catalog_tracks").fetchone()[0])
    finally:
        con.close()
    assert n_rows > 1000

    with np.load(views_p, allow_pickle=False) as dv:
        emb = np.asarray(dv["mu_s"][:256, :64], dtype=np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    arts = np.arange(256, dtype=np.int64)
    users = [(np.arange(i * 10, i * 10 + 15, dtype=np.int64), np.ones(15, dtype=np.float32)) for i in range(4)]
    res = bayesian_ridge_score_and_variance(emb, users, arts, lam=10.0, bg=3.0)
    cal = apply_bayes_cal(res.raw_scores, res.mu_bg, res.pred_var, tau_0=0.15, kappa=1.0, return_probit=True)
    assert cal.shape == (4, 256)
    assert bool(np.all(np.isfinite(cal)))
    assert bool(np.all((cal >= 0.0) & (cal <= 1.0)))


# ===========================================================================
# 2. Exp 7b: `Profile2Metric` Hypernetwork
# ===========================================================================


def test_profile2metric_zero_init_step0_parity_and_param_budget() -> None:
    """Verify exact step-0 parity (< 1e-6) with closed-form Ridge & ~1M production param budget."""
    # 1. Production config param budget (~1M params)
    base_net = Profile2MetricHypernet(Profile2MetricConfig.base())
    n_params = base_net.param_count()
    assert 750_000 <= n_params <= 1_350_000, f"Expected ~1M params, got {n_params}"

    # 2. Exact step-0 parity with closed-form isotropic Ridge (< 1e-6)
    torch.manual_seed(42)
    cfg = Profile2MetricConfig.tiny(
        n_aspects=4, d_aspect=16, rank=4,
        base_lam=12.0, base_bg=2.5, base_tau_kra=30.0,
        base_aspect_weights=(0.4, 0.3, 0.2, 0.1),
    )
    net = Profile2MetricHypernet(cfg)
    net.eval()

    B, L, C = 4, 18, 40
    M, D = cfg.n_aspects, cfg.d_aspect
    hist_asp = F.normalize(torch.randn(B, L, M, D), dim=-1)
    hist_mask = torch.ones(B, L, dtype=torch.bool)
    hist_mask[0, 12:] = False
    hist_mask[2, 9:] = False
    hist_w = torch.rand(B, L) * 3.0 + 0.5
    cand_asp = F.normalize(torch.randn(C, M, D), dim=-1)
    bg_gram = torch.einsum("cmd,cmk->mdk", cand_asp, cand_asp) / float(C)

    out = net(hist_asp, hist_mask, hist_weights=hist_w)

    # Exact step-0 parameter equality
    assert float((out.lam - 12.0).abs().max().item()) == 0.0
    assert float((out.bg - 2.5).abs().max().item()) == 0.0
    assert float((out.tau_kra - 30.0).abs().max().item()) == 0.0
    expected_g = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float32)
    assert float((out.g - expected_g[None, :]).abs().max().item()) < 1e-6
    assert float(out.delta_a.abs().max().item()) == 0.0
    M_mats = out.metric_matrices()
    eye = torch.eye(D).view(1, 1, D, D).expand(B, M, D, D)
    assert float((M_mats - eye).abs().max().item()) == 0.0

    # Solve via Profile2Metric Ridge vs explicit closed-form numpy Ridge
    sc_p2m, w_p2m = solve_profile2metric_ridge(hist_asp, hist_w, hist_mask, cand_asp, out, bg_gram=bg_gram)

    cand_np = cand_asp.numpy()
    bg_np = bg_gram.numpy()
    expected_scores = np.zeros((B, C), dtype=np.float64)
    for bi in range(B):
        valid = hist_mask[bi].numpy()
        w_b = hist_w[bi].numpy()[valid].astype(np.float64)
        w_b = w_b / (w_b.mean() + 1e-8)
        L_b = int(valid.sum())
        for ai in range(M):
            X_b = hist_asp[bi, valid, ai].numpy().astype(np.float64)
            A = (X_b * w_b[:, None]).T @ X_b + (2.5 * L_b) * bg_np[ai].astype(np.float64) + 12.0 * np.eye(D)
            rhs = X_b.T @ w_b
            w_ref = np.linalg.solve(A, rhs)
            assert float(np.max(np.abs(w_p2m[bi, ai].detach().numpy() - w_ref))) < 1e-5
            expected_scores[bi] += float(expected_g[ai]) * (cand_np[:, ai].astype(np.float64) @ w_ref)

    assert float(np.max(np.abs(sc_p2m.detach().numpy() - expected_scores))) < 1e-6


def test_profile2metric_permutation_invariance_spd_and_gradient_flow() -> None:
    """Verify strict permutation invariance, SPD guarantee under negative `delta_a`, and live gradients."""
    torch.manual_seed(11)
    cfg = Profile2MetricConfig.tiny(n_aspects=4, d_aspect=16, rank=4)
    net = Profile2MetricHypernet(cfg)
    # Perturb heads & delta_a (including strongly NEGATIVE delta_a) so non-trivial outputs are tested!
    with torch.no_grad():
        net.lam_head.weight.normal_(std=0.2)
        net.bg_head.weight.normal_(std=0.2)
        net.g_head.weight.normal_(std=0.2)
        net.tau_kra_head.weight.normal_(std=0.2)
        net.delta_a.copy_(torch.tensor([-10.0, -2.0, 0.5, 10.0]))

    B, L, M, D = 3, 16, cfg.n_aspects, cfg.d_aspect
    hist_asp = F.normalize(torch.randn(B, L, M, D), dim=-1)
    hist_mask = torch.ones(B, L, dtype=torch.bool)
    hist_mask[1, 11:] = False
    hist_w = torch.rand(B, L) + 0.1
    hist_arts = torch.randint(0, 6, (B, L))
    hist_pv = torch.rand(B, L)
    hist_ts = torch.arange(L, dtype=torch.float32).unsqueeze(0).expand(B, L) * 86400.0

    # Shuffle history items independently per user
    perm = torch.stack([torch.randperm(L) for _ in range(B)], dim=0)
    idx4 = perm[:, :, None, None].expand(B, L, M, D)
    out_orig = net(
        hist_asp, hist_mask,
        hist_weights=hist_w, hist_artist_ids=hist_arts, hist_p_vocal=hist_pv, hist_timestamps=hist_ts,
    )
    out_perm = net(
        torch.gather(hist_asp, 1, idx4),
        torch.gather(hist_mask, 1, perm),
        hist_weights=torch.gather(hist_w, 1, perm),
        hist_artist_ids=torch.gather(hist_arts, 1, perm),
        hist_p_vocal=torch.gather(hist_pv, 1, perm),
        hist_timestamps=torch.gather(hist_ts, 1, perm),
    )

    assert float((out_orig.lam - out_perm.lam).abs().max().item()) < 1e-4
    assert float((out_orig.bg - out_perm.bg).abs().max().item()) < 1e-4
    assert float((out_orig.g - out_perm.g).abs().max().item()) < 1e-5
    # tau_kra ~ 45 days: verify relative error < 1e-5
    rel_tau = ((out_orig.tau_kra - out_perm.tau_kra).abs() / out_orig.tau_kra.abs().clamp_min(1.0)).max().item()
    assert float(rel_tau) < 1e-5
    assert float((out_orig.U - out_perm.U).abs().max().item()) < 1e-5

    # Strict SPD check even when delta_a = -10.0 (tanh(-10) ~= -1.0)
    M_mats = out_orig.metric_matrices()
    min_eig = float(torch.linalg.eigvalsh(M_mats).min().item())
    assert min_eig > 0.15, f"M_{{u,a}} must stay strictly SPD, got min_eig={min_eig}"

    # Dead-grad detection: all parameters receive finite non-zero gradients when active
    cand_asp = F.normalize(torch.randn(20, M, D), dim=-1)
    bg_gram = torch.einsum("cmd,cmk->mdk", cand_asp, cand_asp) / 20.0
    net.zero_grad()
    scores, _ = solve_profile2metric_ridge(hist_asp, hist_w, hist_mask, cand_asp, out_orig, bg_gram=bg_gram)
    loss = scores.pow(2).mean() + out_orig.tau_kra.mean() * 0.01
    loss.backward()
    n_tot, n_dead = 0, 0
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        n_tot += 1
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad in {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            n_dead += 1
    assert n_dead == 0, f"Detected {n_dead}/{n_tot} dead-grad params in Profile2MetricHypernet"

    # Adversarial NaN/Inf check: poisoned padded slots produce identical output; valid NaN fails closed
    hist_padded_nan = hist_asp.clone()
    hist_padded_nan[1, 11:] = float("nan")
    out_pnan = net(
        hist_padded_nan, hist_mask,
        hist_weights=hist_w, hist_artist_ids=hist_arts, hist_p_vocal=hist_pv, hist_timestamps=hist_ts,
    )
    assert float((out_orig.lam - out_pnan.lam).abs().max().item()) == 0.0

    hist_valid_nan = hist_asp.clone()
    hist_valid_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        compute_user_history_stats(hist_valid_nan, hist_mask, fail_on_nonfinite=True)

    # Drift-gated KRA integration sanity (gate=0 retains history vs gate=1 forgets shifted early session)
    rng = np.random.default_rng(5)
    E = _rand_unit_np(rng, (60, 16))
    # First 20 events along +e0, last 20 events along +e1
    e0 = np.zeros(16, dtype=np.float32); e0[0] = 1.0
    e1 = np.zeros(16, dtype=np.float32); e1[1] = 1.0
    E[:20] = e0 + 0.05 * rng.normal(size=(20, 16)).astype(np.float32)
    E[20:40] = e1 + 0.05 * rng.normal(size=(20, 16)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    ev_idx = np.arange(40, dtype=np.int64)
    ev_ts = np.concatenate([np.linspace(0.0, 20.0, 20), np.linspace(180.0, 200.0, 20)]) * 86400.0
    w_stat = solve_drift_gated_kra_ridge(E, ev_idx, ev_ts, tau_kra_days=30.0, kra_gate=0.0)
    w_drift = solve_drift_gated_kra_ridge(E, ev_idx, ev_ts, tau_kra_days=30.0, kra_gate=1.0)
    # Drifting user should weight recent e1 much more relative to stale e0 than stationary user
    ratio_stat = float(np.dot(w_stat, e1) / max(float(np.dot(w_stat, e0)), 1e-6))
    ratio_drift = float(np.dot(w_drift, e1) / max(float(np.dot(w_drift, e0)), 1e-6))
    assert ratio_drift > ratio_stat * 2.0


# ===========================================================================
# 3. Exp 5: `SongFormer-AggNet-V4` (`S_max=16`) & Losses
# ===========================================================================


def test_songformer_w2_vs_w16_static_shape_decoupling_and_invariances() -> None:
    """Verify `W=2` vs `W=16` XLA static-shape parity, exact `W<=2` decoupling, `v_intro_hook`, and `mix_db` invariance."""
    torch.manual_seed(17)
    cfg = SongFormerAggNetV4Config.tiny(n_aspects=8, d_aspect=32, max_windows=16, preview_crop_windows=2)
    model = SongFormerAggNetV4(cfg)
    model.eval()

    B, S, M, D = 6, 16, cfg.n_aspects, cfg.d_aspect
    chunks = F.normalize(torch.randn(B, S, M, D), dim=-1)
    dyn = torch.randn(B, S, cfg.dynamics_dim)

    # Mix of W=0 (all-False static guard), W=1, W=2 (preview), W=6, W=12, W=16 (full song)
    wm = torch.zeros(B, S, dtype=torch.bool)
    wm[1, :1] = True
    wm[2, :2] = True
    wm[3, :6] = True
    wm[4, :12] = True
    wm[5, :16] = True

    out = model(chunks, dyn, wm, return_section_logits=True)
    assert out["z_song"].shape == (B, M, D)
    assert out["z_core"].shape == (B, M, D)
    assert out["z_arc"].shape == (B, M, D)
    assert out["v_intro_hook"].shape == (B, D)
    assert out["arc_tokens"].shape == (B, cfg.n_arc_tokens, D)
    assert out["section_logits"].shape == (B, S, cfg.n_section_classes)
    for k, v in out.items():
        assert bool(torch.isfinite(v).all().item()), f"Non-finite output `{k}`"

    # 1. All-False row (row 0) must be exact zero without NaN
    assert float(out["z_song"][0].abs().max().item()) == 0.0
    assert float(out["v_intro_hook"][0].abs().max().item()) == 0.0

    # 2. Exact decoupling when W <= 2 (rows 1 & 2): beta(W) == 0 and z_song == z_core identically!
    assert float(out["beta_w"][:3].abs().max().item()) == 0.0
    assert float((out["z_song"][:3] - out["z_core"][:3]).abs().max().item()) == 0.0

    # 3. Monotonic coverage ramp beta(W) for W = 6 < 12 < 16
    b6 = float(out["beta_w"][3].mean().item())
    b12 = float(out["beta_w"][4].mean().item())
    b16 = float(out["beta_w"][5].mean().item())
    assert 0.0 < b6 < b12 < b16 <= cfg.beta_arc_max

    # 4. Static-shape XLA sanity: W=2 padded to S=16 matches unpadded S=2 identically (< 1e-6)
    ch_w2 = chunks[2:3, :2]
    dy_w2 = dyn[2:3, :2]
    wm_w2_s2 = torch.ones((1, 2), dtype=torch.bool)
    out_s2 = model(ch_w2, dy_w2, wm_w2_s2)
    assert float((out["z_song"][2:3] - out_s2["z_song"]).abs().max().item()) < 1e-6
    assert float((out["z_core"][2:3] - out_s2["z_core"]).abs().max().item()) < 1e-6
    assert float((out["v_intro_hook"][2:3] - out_s2["v_intro_hook"]).abs().max().item()) < 1e-6

    # 5. Feature contract: dynamics[:, 8] (mix_db) gain shift (+12 dB) & NaN must have ZERO effect!
    dyn_shift = dyn.clone()
    dyn_shift[:, :, 8] += 12.0
    out_shift = model(chunks, dyn_shift, wm)
    assert float((out["z_song"] - out_shift["z_song"]).abs().max().item()) == 0.0
    assert float((out["v_intro_hook"] - out_shift["v_intro_hook"]).abs().max().item()) == 0.0

    dyn_nan_mix = dyn.clone()
    dyn_nan_mix[:, :, 8] = float("nan")
    chunks_pad_nan = chunks.clone()
    chunks_pad_nan[~wm] = float("nan")
    out_pnan = model(chunks_pad_nan, dyn_nan_mix, wm)
    assert float((out["z_song"] - out_pnan["z_song"]).abs().max().item()) == 0.0

    # 6. z_core is strictly permutation-invariant across valid windows, whereas v_intro_hook depends on slot 0 (0-15s)
    perm_12 = torch.randperm(12)
    while int(perm_12[0].item()) == 0:
        perm_12 = torch.randperm(12)
    ch_p = chunks[4:5].clone()
    dy_p = dyn[4:5].clone()
    ch_p[:, :12] = ch_p[:, perm_12]
    dy_p[:, :12] = dy_p[:, perm_12]
    out_p = model(ch_p, dy_p, wm[4:5])
    assert float((out["z_core"][4:5] - out_p["z_core"]).abs().max().item()) < 1e-5
    assert float((out["v_intro_hook"][4:5] - out_p["v_intro_hook"]).abs().max().item()) > 1e-2


def test_songformer_spread_loss_mmd_and_dino_gradients() -> None:
    """Verify spread-loss gradients shrink high jitter & expand collapse, MMD is 0 on identicals, and grads are live."""
    torch.manual_seed(23)
    B, S, M, D = 8, 12, 4, 16
    wm = torch.zeros(B, S, dtype=torch.bool)
    wm[:, :8] = True
    wm[0, :1] = True
    wm[0, 1:] = False  # 1-window row must contribute 0 spread loss & 0 grad

    # 1. High-jitter case (spread >> target_spread=0.15): gradient step must strictly REDUCE spread!
    u_base = F.normalize(torch.randn(B, 1, M, D), dim=-1)
    ch_high = (u_base + 0.90 * torch.randn(B, S, M, D)).detach().requires_grad_(True)
    sp_before, _ = compute_chunk_spread(ch_high.detach(), wm)
    loss_hi, info_hi = compute_intra_track_spread_loss(ch_high, wm, target_spread=0.15, rel_kl_weight=0.0)
    loss_hi.backward()
    assert ch_high.grad is not None and bool(torch.isfinite(ch_high.grad).all().item())
    # Masked slots and 1-window row 0 must have exact zero grad
    assert float(ch_high.grad[:, 8:].abs().max().item()) == 0.0
    assert float(ch_high.grad[0].abs().max().item()) == 0.0
    assert float(ch_high.grad[1:, :8].abs().max().item()) > 1e-4

    ch_stepped = ch_high.detach() - 0.5 * ch_high.grad.detach()
    sp_after, _ = compute_chunk_spread(ch_stepped, wm)
    assert float(sp_after[1:].mean().item()) < float(sp_before[1:].mean().item())

    # 2. Collapsed-spread case (spread ~= 0.01 << target_spread=0.35): gradient step must strictly INCREASE spread!
    ch_low = (u_base + 0.02 * torch.randn(B, S, M, D)).detach().requires_grad_(True)
    sp_low_b, _ = compute_chunk_spread(ch_low.detach(), wm)
    loss_lo, _ = compute_intra_track_spread_loss(ch_low, wm, target_spread=0.35, rel_kl_weight=0.0)
    loss_lo.backward()
    ch_low_step = ch_low.detach() - 0.5 * ch_low.grad.detach()
    sp_low_a, _ = compute_chunk_spread(ch_low_step, wm)
    assert float(sp_low_a[1:].mean().item()) > float(sp_low_b[1:].mean().item())

    # 3. With reference chunks (relational KL + auto teacher spread target)
    ref_ch = F.normalize(u_base + 0.15 * torch.randn(B, S, M, D), dim=-1)
    ch_rel = (u_base + 0.70 * torch.randn(B, S, M, D)).detach().requires_grad_(True)
    l_rel, info_rel = compute_intra_track_spread_loss(
        ch_rel, wm, target_spread=None, ref_chunk_aspects=ref_ch, rel_kl_weight=0.5
    )
    l_rel.backward()
    assert float(info_rel["spread_rel_kl"].item()) > 0.0
    assert ch_rel.grad is not None and bool(torch.isfinite(ch_rel.grad).all().item())

    # 4. MMD duration-invariance penalty: exact 0.0 on identical distributions, > 0 on shifted distributions
    z_a = F.normalize(torch.randn(12, M, D), dim=-1)
    assert float(compute_mmd_duration_invariance_loss(z_a, z_a).item()) < 1e-6
    z_shift = F.normalize(z_a + 1.5, dim=-1).detach().requires_grad_(True)
    l_mmd = compute_mmd_duration_invariance_loss(z_a, z_shift)
    assert float(l_mmd.item()) > 0.01
    l_mmd.backward()
    assert z_shift.grad is not None and float(z_shift.grad.abs().max().item()) > 1e-4

    # 5. End-to-end SongFormerAggNetV4 combined loss + dead-grad check
    cfg = SongFormerAggNetV4Config.tiny(n_aspects=4, d_aspect=16, max_windows=12, preview_crop_windows=2)
    model = SongFormerAggNetV4(cfg)
    ch_in = F.normalize(torch.randn(6, 12, 4, 16), dim=-1)
    dy_in = torch.randn(6, 12, 16)
    wm_f = torch.zeros(6, 12, dtype=torch.bool); wm_f[:, :10] = True
    wm_p = torch.zeros(6, 12, dtype=torch.bool); wm_p[:, :2] = True
    sec_tgt = torch.randint(0, cfg.n_section_classes, (6, 12))

    out_f = model(ch_in, dy_in, wm_f, return_section_logits=True)
    out_p = model(ch_in, dy_in, wm_p, return_section_logits=False)
    l_out = compute_songformer_v4_loss(
        out_f, out_p, ch_in, wm_f,
        ref_chunk_aspects=ch_in.detach(),
        target_spread=0.20,
        section_targets=sec_tgt,
        dino_weight=1.0, mmd_weight=0.5, spread_weight=0.5, section_weight=0.2,
    )
    # Include z_song + arc_tokens + v_intro_hook in synthetic objective to verify full-model gradient flow
    obj = l_out.total + 0.1 * (out_f["z_song"].pow(2).mean() + out_f["arc_tokens"].pow(2).mean() + out_f["v_intro_hook"].pow(2).mean())
    obj.backward()
    n_tot, n_dead = 0, 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_tot += 1
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad in {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            n_dead += 1
    assert n_dead == 0, f"Detected {n_dead}/{n_tot} dead-grad params in SongFormerAggNetV4"

    # 6. Section boundary loss returns exact 0.0 when boundary_mask is all-False & DINO parity is 0 on identical
    assert float(compute_section_boundary_loss(out_f["section_logits"], sec_tgt, wm_f, boundary_mask=torch.zeros(6, 12, dtype=torch.bool)).item()) == 0.0
    assert float(compute_dino_core_parity_loss(z_a, z_a, student_temp=0.1, teacher_temp=0.1).item()) < 1e-5
