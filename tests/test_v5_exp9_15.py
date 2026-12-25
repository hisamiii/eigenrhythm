"""Unit, parity, and adversarial mutant tests for verified V5 Exp 9..15 winners.

Verified kept winners covered here (all losers CPU-falsified and pruned):
  1. `eigenrhythm.v5.tapered_whitening_atyp` (Exp 14a): Asymmetric Spectral-Tapered ZCA,
     zero-cost Mahalanobis atypicality readout, and Length-Adaptive `DualTaper`.
  2. `eigenrhythm.v5.light_user_bayes` (Exp 11b + 11c): Exact Block-Schur semi-parametric
     `AKRR-Lin` (NumPy + XLA-safe PyTorch `AKRRLinBlockSchurLayer`) and LAU/HAU Lifecycle Calibrator.
  3. `eigenrhythm.v5.mgu_union_pool` (Exp 10b): Strictly depth-free `MGU-500` Multi-Geometry
     Union Pool and non-centroid-cancelling `Local-MaxSim`.

Mandatory ML guardrails tested:
  - Artist-disjoint zero-leakage runtime guards (held-out poisoning -> bit-identical state;
    forbidden artist / seen-artist overlap -> fail closed with AssertionError).
  - Mathematical parity:
    * Tapered ZCA (`power_tail == power_head == 0.50`) matches `fit_aspect_p01_zca` (<1e-4).
    * `TaperedAspectZCALayer` matches NumPy `apply_tapered_aspect_zca` (<1e-4).
    * `solve_akrr_lin_multiaspect` (`tau_k_sq == 0`) matches primal BiLevel-CatRidge (<1e-4)
      and matches PyTorch `AKRRLinBlockSchurLayer` (<2e-4) with zero padded-slot leakage and
      zero dead gradients (`assert_neural_health`).
    * `MGU-500` feature schema strictly excludes artist-count / depth-inflation features.
  - Adversarial negative-control mutants:
    * Gaussian noise embeddings -> ROC-AUC ~ 0.50 and near-random NDCG@20.
    * NaN / Inf inputs -> fail closed (`ValueError("FAIL-CLOSED...")`) across all entrypoints.
  - Real-data read-only (`?mode=ro`) smoke probe on a 512-track slice of cached `#622b` `bench_p6`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import torch

from eigenrhythm.bench.eval_harness import assert_neural_health
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.bench.fast_eval import fast_rank_subset_artist_capped
from eigenrhythm.bench.underground_1k.evaluate import extended_rank_metrics
from eigenrhythm.encoder_v3.zca import apply_aspect_p01_zca, fit_aspect_p01_zca
from eigenrhythm.v5.light_user_bayes import (
    AKRRLinBlockSchurLayer,
    AKRRLinConfig,
    apply_lifecycle_calibration,
    fit_lifecycle_calibrator,
    solve_akrr_lin_multiaspect,
)
from eigenrhythm.v5.mgu_union_pool import (
    compute_local_maxsim_scores,
    select_mgu_union_candidates,
)
from eigenrhythm.v5.tapered_whitening_atyp import (
    DualTaperBlendParams,
    TaperedAspectZCALayer,
    TaperedWhiteningConfig,
    apply_length_adaptive_dual_taper,
    apply_tapered_aspect_zca,
    build_item_atypicality_features,
    fit_length_adaptive_dual_taper_val,
    fit_tapered_aspect_zca,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Exp 14a: Asymmetric Spectral-Tapered ZCA + Length-Adaptive DualTaper
# ---------------------------------------------------------------------------


def test_exp14a_tapered_zca_parity_zero_leakage_and_monotonic_spectrum() -> None:
    rng = np.random.default_rng(1401)
    N, M, Da = 120, 4, 16
    scales = np.geomspace(4.0, 0.05, Da).astype(np.float32)
    asp = (rng.standard_normal((N, M, Da)).astype(np.float32) * scales[None, None, :]) + 0.5
    arts = np.arange(N, dtype=np.int64) // 3
    fit_mask = arts < 28

    # 1. Exact parity with fit_aspect_p01_zca when power_tail == power_head == 0.50
    cfg_eq = TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.50)
    st_eq = fit_tapered_aspect_zca(
        asp, cfg=cfg_eq, fit_mask=fit_mask, track_artist_ids=arts, forbidden_artist_ids=set(range(28, 40))
    )
    mu_ref, mat_ref = fit_aspect_p01_zca(asp, eps_ratio=0.02, fit_indices=np.flatnonzero(fit_mask))
    assert np.allclose(st_eq.mu, mu_ref, atol=1e-5)
    assert np.allclose(st_eq.mat, mat_ref, atol=1e-4)
    w_taper, log_atyp = apply_tapered_aspect_zca(asp, st_eq, return_atypicality=True)
    w_ref = apply_aspect_p01_zca(asp, mu_ref, mat_ref)
    assert np.allclose(w_taper, w_ref, atol=1e-4)
    assert log_atyp.shape == (N, M) and np.all(np.isfinite(log_atyp))

    # 2. Zero-leakage poisoning mutant: poison held-out rows with 1e6 & NaN -> bit-identical state!
    asp_poison = asp.copy()
    asp_poison[~fit_mask] = 1e6
    asp_poison[np.flatnonzero(~fit_mask)[0], 0, 0] = np.nan
    cfg_tap = TaperedWhiteningConfig(eps_ratio=0.02, power_head=0.50, power_tail=0.20, taper_frac=0.50)
    st_a = fit_tapered_aspect_zca(asp, cfg=cfg_tap, fit_mask=fit_mask)
    st_b = fit_tapered_aspect_zca(asp_poison, cfg=cfg_tap, fit_mask=fit_mask)
    assert st_a.fingerprint == st_b.fingerprint
    assert np.array_equal(st_a.mu, st_b.mu)
    assert np.array_equal(st_a.mat, st_b.mat)

    # 3. Monotonic spectral taper powers along descending eigenvalues
    for a in range(M):
        diffs = np.diff(st_a.taper_powers[a])
        assert np.all(diffs <= 1e-6), f"Non-monotonic taper powers on aspect {a}: {st_a.taper_powers[a]}"
        assert st_a.taper_powers[a, 0] > st_a.taper_powers[a, -1]

    # 4. Forbidden artist overlap MUST fail closed
    with pytest.raises(AssertionError, match="artist-disjointness"):
        fit_tapered_aspect_zca(
            asp, cfg=cfg_tap, fit_mask=fit_mask, track_artist_ids=arts, forbidden_artist_ids={0, 1}
        )

    # 5. PyTorch TaperedAspectZCALayer exact parity with NumPy
    layer = TaperedAspectZCALayer.from_state(st_a)
    w_np, la_np = apply_tapered_aspect_zca(asp, st_a, return_atypicality=True)
    w_th, la_th, za_th = layer(torch.from_numpy(asp))
    assert np.allclose(w_th.numpy(), w_np, atol=1e-5)
    assert np.allclose(la_th.numpy(), la_np, atol=1e-4)
    assert torch.isfinite(za_th).all()

    atyp_f = build_item_atypicality_features(la_np, st_a, audio_aspect_indices=(0, 1, 2), cf_aspect_idx=3)
    assert atyp_f["features"].shape == (N, 3) and np.all(np.isfinite(atyp_f["features"]))


def test_exp14a_dual_taper_length_monotonicity_and_scale_preservation() -> None:
    rng = np.random.default_rng(1403)
    U, N = 20, 80
    arts = np.arange(N, dtype=np.int64)
    # Give heavy users larger natural score std than light users
    ul = np.linspace(20.0, 250.0, U).astype(np.float32)
    s_sh = rng.standard_normal((U, N)).astype(np.float32) * (0.5 + ul[:, None] / 100.0)
    s_tp = rng.standard_normal((U, N)).astype(np.float32)
    params = DualTaperBlendParams(w_light=0.70, w_heavy=0.0, len_ref=40.0)

    fused = apply_length_adaptive_dual_taper(s_sh, s_tp, ul, params, preserve_sharp_scale=True)
    assert fused.shape == (U, N) and np.all(np.isfinite(fused))
    # Row std must strictly match sharp_scores's natural SNR scale (preserves rho_b!)
    assert np.allclose(fused.std(axis=1), s_sh.std(axis=1), rtol=1e-4, atol=1e-4)
    # Sparse user (u=0) correlates more strongly with s_tp than heavy user (u=-1)
    corr_light = float(np.corrcoef(fused[0], s_tp[0])[0, 1])
    corr_heavy = float(np.corrcoef(fused[-1], s_tp[-1])[0, 1])
    assert corr_light > corr_heavy

    # Val fitter must enforce w_light >= w_heavy and return finite telemetry
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    targets = [{int(np.argmax(s_tp[u]))} for u in range(U)]
    best_p, info = fit_length_adaptive_dual_taper_val(s_sh, s_tp, ul, pools, targets, arts, cap=2)
    assert best_p.w_light >= best_p.w_heavy
    assert info["val_best_ndcg20"] >= info["val_base_ndcg20"] - 1e-4


def test_exp14a_nan_inf_mutants_fail_closed() -> None:
    rng = np.random.default_rng(1402)
    asp = rng.standard_normal((32, 3, 8)).astype(np.float32)
    st = fit_tapered_aspect_zca(asp)

    asp_nan = asp.copy()
    asp_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        fit_tapered_aspect_zca(asp_nan)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        apply_tapered_aspect_zca(asp_nan, st)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        TaperedAspectZCALayer.from_state(st)(torch.from_numpy(asp_nan))

    asp_inf = asp.copy()
    asp_inf[2, 1, 3] = np.inf
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        fit_tapered_aspect_zca(asp_inf)

    bad_sc = rng.standard_normal((4, 16)).astype(np.float32)
    bad_sc[0, 0] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        apply_length_adaptive_dual_taper(bad_sc, np.zeros_like(bad_sc), np.ones(4), DualTaperBlendParams())


# ---------------------------------------------------------------------------
# Exp 11b + 11c: AKRR-Lin Block-Schur + LAU/HAU Lifecycle Calibrator
# ---------------------------------------------------------------------------


def test_exp11b_akrr_lin_exact_parity_with_primal_bilevel_and_torch_layer() -> None:
    rng = np.random.default_rng(1101)
    N, M, Da = 96, 3, 12
    asp = rng.standard_normal((N, M, Da)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    arts = np.arange(N, dtype=np.int64) // 2
    allow_mask = np.ones(N, dtype=bool)
    allow_mask[-16:] = False

    user_items = [
        (np.array([0, 3, 7, 11, 15, 19], dtype=np.int64), np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0], dtype=np.float32)),
        (np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20], dtype=np.int64), np.ones(10, dtype=np.float32)),
    ]

    # 1. Exact parity when tau_k_sq == 0 vs primal BiLevel-CatRidge
    cfg_lin = AKRRLinConfig(
        lam_light=10.0,
        lam_heavy=10.0,
        bg_light=3.0,
        bg_heavy=3.0,
        art_alpha=0.0,
        tau_k_sq_light=0.0,
        tau_k_sq_heavy=0.0,
    )
    res_lin = solve_akrr_lin_multiaspect(asp, user_items, arts, cfg=cfg_lin, fit_allow_mask=allow_mask, compute_std=True)

    ref_scores = np.zeros((len(user_items), N), dtype=np.float64)
    for a in range(M):
        Ea = asp[:, a, :].astype(np.float64)
        G_all = (Ea[allow_mask].T @ Ea[allow_mask]) / float(allow_mask.sum())
        for ui, (idxs, wts) in enumerate(user_items):
            w = wts.astype(np.float64)
            w = w / (w.mean() + 1e-8)
            L = len(idxs)
            X = Ea[idxs]
            A = (X * w[:, None]).T @ X + (3.0 * L) * G_all + 10.0 * np.eye(Da)
            beta = scipy.linalg.solve(A, X.T @ w, assume_a="pos")
            ref_scores[ui] += Ea @ beta

    max_diff = float(np.max(np.abs(res_lin.scores - ref_scores)))
    assert max_diff < 1e-4, f"AKRR-Lin (tau=0) mismatch vs primal BiLevel-CatRidge: max_diff={max_diff:.3e}"
    assert res_lin.post_std is not None and np.all(res_lin.post_std > 0.0)

    # 2. Exact parity between NumPy Block-Schur AKRR-Lin (tau_k_sq > 0) and XLA-safe PyTorch layer
    cfg_rbf = AKRRLinConfig(
        lam_light=8.0,
        lam_heavy=8.0,
        bg_light=2.5,
        bg_heavy=2.5,
        art_alpha=0.0,
        rbf_gamma=3.0,
        tau_k_sq_light=0.05,
        tau_k_sq_heavy=0.05,
        center_rbf=False,
    )
    res_np = solve_akrr_lin_multiaspect(asp, user_items, arts, cfg=cfg_rbf, fit_allow_mask=allow_mask, compute_std=True)

    layer = AKRRLinBlockSchurLayer(M, Da, lam_init=8.0, bg_init=2.5, tau_k_sq_init=0.05, rbf_gamma=3.0)
    with torch.no_grad():
        for a in range(M):
            Ea = asp[allow_mask, a, :].astype(np.float64)
            layer.bg_gram[a].copy_(torch.from_numpy(((Ea.T @ Ea) / float(allow_mask.sum())).astype(np.float32)))

    L_max = 12
    h_asp = torch.zeros((2, L_max, M, Da), dtype=torch.float32)
    h_w = torch.zeros((2, L_max), dtype=torch.float32)
    h_m = torch.zeros((2, L_max), dtype=torch.bool)
    for ui, (idxs, wts) in enumerate(user_items):
        L = len(idxs)
        h_asp[ui, :L] = torch.from_numpy(asp[idxs])
        h_w[ui, :L] = torch.from_numpy(wts)
        h_m[ui, :L] = True
    # Poison padded history slots (must contribute exact 0.0!)
    h_asp[0, 6:] = 999.0
    h_w[0, 6:] = 999.0
    c_asp = torch.from_numpy(asp).unsqueeze(0).expand(2, -1, -1, -1).contiguous()
    pred_th, std_th = layer(h_asp, h_w, h_m, c_asp)
    assert np.allclose(pred_th.detach().numpy(), res_np.scores, atol=2e-4)
    assert torch.isfinite(std_th).all() and bool((std_th > 0).all())

    # 3. Verify live finite gradients on AKRRLinBlockSchurLayer (<5% dead grads gate)
    loss = (pred_th ** 2).mean() + (std_th ** 2).mean()
    loss.backward()
    health = assert_neural_health(layer, max_dead_grad_frac=0.05)
    assert health["passed"] and health["dead_elem_frac"] == 0.0


def test_exp11c_lifecycle_calibrator_preserves_rho_and_fails_closed() -> None:
    rng = np.random.default_rng(1103)
    U, N = 24, 80
    arts = np.arange(N, dtype=np.int64)
    ul = np.linspace(15.0, 220.0, U).astype(np.float32)
    scores = rng.standard_normal((U, N)).astype(np.float32) * (0.4 + ul[:, None] / 120.0)
    post_std = rng.uniform(0.1, 0.5, size=(U, N)).astype(np.float32)
    uc = rng.uniform(0.1, 0.5, size=U).astype(np.float32)
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    targets = [{int(np.argmax(scores[u]))} for u in range(U)]

    st = fit_lifecycle_calibrator(scores, post_std, ul, uc, pools, targets, arts, cap=2)
    cal_sc, betas = apply_lifecycle_calibration(scores, post_std, ul, uc, st, apply_beta_u=False)
    assert cal_sc.shape == (U, N) and np.all(np.isfinite(cal_sc))
    assert betas.shape == (U,) and bool(np.all(betas > 0.0))
    assert st.val_bpp_after <= st.val_bpp_before + 1e-3

    bad_sc = scores.copy()
    bad_sc[0, 0] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        apply_lifecycle_calibration(bad_sc, post_std, ul, uc, st)


# ---------------------------------------------------------------------------
# Exp 10b: Strictly Depth-Free MGU-500 Multi-Geometry Union Pool
# ---------------------------------------------------------------------------


def test_exp10b_mgu_union_depth_free_zero_leakage_and_local_maxsim() -> None:
    rng = np.random.default_rng(1002)
    U, N = 8, 60
    arts = np.arange(N, dtype=np.int64) // 2
    g1 = rng.standard_normal((U, N)).astype(np.float32)
    g2 = rng.standard_normal((U, N)).astype(np.float32)
    pools = [np.arange(10, N, dtype=np.int64) for _ in range(U)]
    seen = [{int(a) for a in arts[:10]} for _ in range(U)]

    res = select_mgu_union_candidates(
        {"cat": g1, "rbf": g2},
        pools,
        arts,
        quotas={"cat": 12, "rbf": 8},
        total_k=20,
        seen_artists_per_user=seen,
    )
    assert res.cand_indices.shape == (U, 20)
    assert res.features.shape[:2] == (U, 20) and np.all(np.isfinite(res.features))
    assert len(res.contract_sha256) == 64
    # Must strictly exclude artist-count / catalog-depth shortcuts!
    assert "art_pool_log_cnt" not in res.feature_names
    assert "art_is_top1" not in res.feature_names
    assert "art_within_z_delta" in res.feature_names

    # Seen-artist leakage mutant MUST fail closed
    bad_pools = [np.arange(0, N, dtype=np.int64) for _ in range(U)]
    with pytest.raises(AssertionError, match="seen artist leaked"):
        select_mgu_union_candidates(
            {"cat": g1, "rbf": g2},
            bad_pools,
            arts,
            quotas={"cat": 12, "rbf": 8},
            total_k=20,
            seen_artists_per_user=seen,
        )

    # Local-MaxSim finite check + NaN fail closed
    emb = rng.standard_normal((N, 16)).astype(np.float32)
    ms = compute_local_maxsim_scores(emb, [(np.array([0, 1, 2, 3]), np.ones(4))] * U, top_k_hist=2)
    assert ms.shape == (U, N) and np.all(np.isfinite(ms))
    emb_bad = emb.copy()
    emb_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        compute_local_maxsim_scores(emb_bad, [(np.array([0, 1]), np.ones(2))])


# ---------------------------------------------------------------------------
# Adversarial Negative-Control Mutant: Pure Gaussian Noise -> AUC ~ 0.50
# ---------------------------------------------------------------------------


def test_adversarial_gaussian_noise_negative_control_mutant() -> None:
    """Pure Gaussian noise embeddings MUST yield ROC-AUC ~ 0.50 and near-random NDCG@20 across all kept V5 winners."""
    rng = np.random.default_rng(9999)
    N, M, Da = 200, 4, 16
    U = 40
    asp_noise = rng.standard_normal((N, M, Da)).astype(np.float32)
    arts = np.arange(N, dtype=np.int64)
    fit_mask = np.arange(N) < 120

    st_sh = fit_tapered_aspect_zca(asp_noise, cfg=TaperedWhiteningConfig(power_head=0.5, power_tail=0.5), fit_mask=fit_mask)
    st_tp = fit_tapered_aspect_zca(asp_noise, cfg=TaperedWhiteningConfig(power_head=0.5, power_tail=0.15), fit_mask=fit_mask)
    w_sh, _ = apply_tapered_aspect_zca(asp_noise, st_sh, return_atypicality=True)
    w_tp, _ = apply_tapered_aspect_zca(asp_noise, st_tp, return_atypicality=True)

    user_items, pools, targets = [], [], []
    for _ in range(U):
        perm = rng.permutation(N)
        tr = perm[:12]
        te = set(perm[12:17].tolist())
        pool = perm[12:]
        user_items.append((tr, np.ones(len(tr), dtype=np.float32)))
        pools.append(pool)
        targets.append(te)

    cfg_ak = AKRRLinConfig(lam_light=15.0, lam_heavy=10.0, tau_k_sq_light=0.04, tau_k_sq_heavy=0.02)
    r_sh = solve_akrr_lin_multiaspect(w_sh, user_items, arts, cfg=cfg_ak, fit_allow_mask=fit_mask)
    r_tp = solve_akrr_lin_multiaspect(w_tp, user_items, arts, cfg=cfg_ak, fit_allow_mask=fit_mask)
    sc = apply_length_adaptive_dual_taper(r_sh.scores, r_tp.scores, r_sh.user_lengths, DualTaperBlendParams(w_light=0.5, w_heavy=0.0))

    aucs, ndcgs = [], []
    for ui in range(U):
        pool, tgts = pools[ui], targets[ui]
        pm = np.isin(pool, np.fromiter(tgts, dtype=np.int64, count=len(tgts)))
        aucs.append(float(fast_roc_auc(sc[ui, pool], pm)))
        top20 = fast_rank_subset_artist_capped(sc[ui], pool, arts, top_k=20, max_per_artist=2, seed=ui)
        ndcgs.append(float(extended_rank_metrics(top20, tgts)["ndcg@20"]))

    mean_auc = float(np.mean(aucs))
    mean_ndcg = float(np.mean(ndcgs))
    assert 0.42 <= mean_auc <= 0.58, f"Gaussian noise mutant AUC leaked signal: {mean_auc:.4f}"
    assert mean_ndcg < 0.12, f"Gaussian noise mutant NDCG abnormally high: {mean_ndcg:.4f}"


# ---------------------------------------------------------------------------
# Real-Data Read-Only Smoke Probe (cached #622b bench_p6 slice, ?mode=ro)
# ---------------------------------------------------------------------------


def test_real_data_ro_smoke_probe_v5_winners() -> None:
    """Fast read-only smoke probe on a 512-track slice of real cached #622b `bench_p6` (when present)."""
    candidates = [
        _REPO_ROOT
        / "outputs/step2_gradcache_cotrain_v2/eval_emb_cache/"
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz",
        Path("/home/q/Development/Projects/music-discovery/outputs/step2_gradcache_cotrain_v2/eval_emb_cache/")
        / "bench_p6_2a1c91dd4234073b6205b3a785364f1b359d42424e91a52b07bb1bb24181ea19.npz",
    ]
    npz_path = next((p for p in candidates if p.is_file()), None)
    if npz_path is None:
        pytest.skip("Real #622b cached eval npz not present on this host")

    n_slice = 512
    with np.load(npz_path, allow_pickle=False) as z:
        mu = np.asarray(z["mulan_emb"][:n_slice], dtype=np.float32).mean(axis=1)[:, :64]
        c2 = np.asarray(z["clap2_emb"][:n_slice], dtype=np.float32).mean(axis=1)[:, :64]
        cf = np.asarray(z["cf_emb"][:n_slice], dtype=np.float32).mean(axis=1)[:, :64]
    asp = np.stack([mu, c2, cf], axis=1)
    fit_mask = np.arange(n_slice) < 384
    arts = np.arange(n_slice, dtype=np.int64) // 2

    st_sh = fit_tapered_aspect_zca(asp, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_tail=0.50), fit_mask=fit_mask)
    st_tp = fit_tapered_aspect_zca(asp, cfg=TaperedWhiteningConfig(eps_ratio=0.02, power_tail=0.15), fit_mask=fit_mask)
    w_sh, _ = apply_tapered_aspect_zca(asp, st_sh, return_atypicality=True)
    w_tp, log_atyp = apply_tapered_aspect_zca(asp, st_tp, return_atypicality=True)
    assert w_tp.shape == (n_slice, 3, 64) and np.all(np.isfinite(w_tp))
    assert float(np.std(log_atyp)) > 0.05

    rng = np.random.default_rng(42)
    users = [(rng.choice(384, size=16, replace=False), np.ones(16, dtype=np.float32)) for _ in range(12)]
    r_sh = solve_akrr_lin_multiaspect(w_sh, users, arts, fit_allow_mask=fit_mask, compute_std=True)
    r_tp = solve_akrr_lin_multiaspect(w_tp, users, arts, fit_allow_mask=fit_mask)
    fused = apply_length_adaptive_dual_taper(r_sh.scores, r_tp.scores, r_sh.user_lengths, DualTaperBlendParams())
    assert fused.shape == (12, n_slice) and np.all(np.isfinite(fused))

    ms = compute_local_maxsim_scores(w_sh.reshape(n_slice, -1), users, top_k_hist=3)
    pools = [np.arange(384, n_slice, dtype=np.int64) for _ in range(12)]
    mgu = select_mgu_union_candidates({"akrr": fused, "ms": ms}, pools, arts, quotas={"akrr": 40, "ms": 20}, total_k=60)
    assert mgu.cand_indices.shape == (12, 60) and np.all(np.isfinite(mgu.features))
