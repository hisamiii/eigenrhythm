"""Unit and adversarial mutant tests for `scripts/eval_731_v3_hstu.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "eval_731_v3_hstu.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_731_v3_hstu", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mutant_gaussian_noise_scores_near_chance() -> None:
    """Adversarial mutant: random Gaussian scores must yield roc_auc ~ 0.50 and ndcg@20 < 0.015."""
    mod = _load_eval_module()
    rng = np.random.default_rng(123)
    N = 2000
    U = 100
    arts = np.arange(N, dtype=np.int64) // 2  # 1000 artists, 2 tracks each

    eval_users = []
    for u in range(U):
        seen_a = set(range(u * 3, u * 3 + 5))
        test_t = {int(rng.integers(500, N)) for _ in range(5)}
        test_t = {t for t in test_t if int(arts[t]) not in seen_a}
        eval_users.append(
            {
                "c_seen_artists": seen_a,
                "c_train_items": (np.array([u * 6], dtype=np.int64), np.array([1.0], dtype=np.float32)),
                "c_train_counts": np.array([3.0], dtype=np.float32),
                "c_test_tracks": test_t,
            }
        )

    noise_scores = rng.standard_normal((U, N)).astype(np.float32)
    res = mod.eval_scores_bench_p6(noise_scores, eval_users, arts, verify_leakage=True)
    assert 0.45 <= res["cold_roc_auc"] <= 0.55, f"Expected chance AUC, got {res['cold_roc_auc']}"
    assert res["cap2_ndcg@20"] < 0.015, f"Expected near-zero NDCG@20 on noise, got {res['cap2_ndcg@20']}"
    assert res["peak_ndcg@20"] < 0.015


def test_mutant_nan_inf_scores_fail_closed() -> None:
    """Adversarial mutant: NaN or Inf in scores MUST raise ValueError (never silently pass or AUC=1.0)."""
    mod = _load_eval_module()
    arts = np.arange(20, dtype=np.int64)
    eval_users = [
        {
            "c_seen_artists": {0, 1},
            "c_train_items": (np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32)),
            "c_train_counts": np.array([1.0, 2.0], dtype=np.float32),
            "c_test_tracks": {5, 6},
        }
    ]
    for bad_val in (np.nan, np.inf, -np.inf):
        sc = np.zeros((1, 20), dtype=np.float32)
        sc[0, 5] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            mod.eval_scores_bench_p6(sc, eval_users, arts)


def test_zero_artist_and_train_item_leakage_guard() -> None:
    """Zero-leakage assertion must fail closed if a seen artist or train item enters candidate pool."""
    mod = _load_eval_module()
    arts = np.array([0, 0, 1, 2, 3], dtype=np.int64)
    mod.assert_zero_artist_leakage(np.array([2, 3, 4]), {0}, arts, train_items=np.array([0, 1]))
    with pytest.raises(AssertionError, match="seen artist"):
        mod.assert_zero_artist_leakage(np.array([1, 2, 3]), {0}, arts, train_items=np.array([0]))
    with pytest.raises(AssertionError, match="train item"):
        mod.assert_zero_artist_leakage(np.array([2, 3, 4]), {0}, arts, train_items=np.array([2]))


def test_zca_whiten_preserves_frame_and_unit_norm() -> None:
    """ZCA whitening preserves positive cosine alignment with original axes and outputs finite unit norms."""
    mod = _load_eval_module()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((128, 8, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    xw = mod.zca_whiten_aspects_preserve_frame(x, eps_ratio=0.02, power=0.5)
    assert xw.shape == x.shape
    assert np.all(np.isfinite(xw))
    norms = np.linalg.norm(xw, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Frame preservation: positive mean diagonal cosine with original centered vectors
    mean_cos = float(np.sum(x * xw, axis=-1).mean())
    assert mean_cos > 0.5, f"ZCA should preserve coordinate frame, got mean_cos={mean_cos}"


def test_ug1k_and_p6_history_builders_causal_and_finite() -> None:
    """History batch builders produce strictly causal play counts, valid tiers, and finite tensors."""
    mod = _load_eval_module()
    sp = SimpleNamespace(
        train_events=[(100, 5), (200, 7), (2500, 5), (2600, 5)],
        seen_artists={1, 2},
        test_tracks={9},
    )
    ub = mod.build_hstu_user_batches_ug1k([sp], l_fast=8, l_slow=4)
    assert list(ub["h_plays"][0, :4]) == [1.0, 1.0, 2.0, 3.0]
    assert list(ub["h_sess"][0, :4]) == [0, 0, 1, 1]
    assert int(ub["h_tier"][0, 3]) == 2  # 3rd play -> sticky
    assert int(ub["h_tier"][0, 0]) == 1  # 1st play -> exploratory
    assert float(ub["s_sticky"][0, 0]) == 1.0  # track 5 has 3 plays


def test_mutant_collapse_geometry_detector_flags_collapsed_vs_diverse() -> None:
    """Adversarial mutant: identical user scores/queries must yield xcorr=1.0 & within_cos=1.0; random -> near 0."""
    mod = _load_eval_module()
    rng = np.random.default_rng(42)
    U, N, K, M, D = 32, 500, 8, 8, 16

    # Collapsed mutant: every user receives identical score vector & identical query prototype
    s_one = rng.standard_normal((1, N)).astype(np.float32)
    s_col = np.repeat(s_one, U, axis=0)
    q_one = rng.standard_normal((1, 1, M, D)).astype(np.float32)
    q_one /= np.linalg.norm(q_one, axis=-1, keepdims=True)
    q_col = np.broadcast_to(q_one, (U, K, M, D)).copy()
    g_dead = np.zeros((U, M), dtype=np.float32)
    g_dead[:, 7] = 1.0
    c_asp = rng.standard_normal((N, M, D)).astype(np.float32)
    c_asp /= np.linalg.norm(c_asp, axis=-1, keepdims=True)

    res_col = mod.compute_hstu_collapse_geometry(s_col, q_col, g_dead, c_asp)
    assert res_col["cross_user_score_corr"] > 0.999
    assert res_col["within_user_proto_cos"] > 0.999
    assert res_col["g_u_eff"] < 1.01
    assert res_col["g_u_min"] == 0.0

    # Diverse healthy mutant
    s_div = rng.standard_normal((U, N)).astype(np.float32)
    q_div = rng.standard_normal((U, K, M, D)).astype(np.float32)
    q_div /= np.linalg.norm(q_div, axis=-1, keepdims=True)
    g_unif = np.full((U, M), 1.0 / M, dtype=np.float32)
    res_div = mod.compute_hstu_collapse_geometry(s_div, q_div, g_unif, c_asp)
    assert abs(res_div["cross_user_score_corr"]) < 0.05
    assert abs(res_div["within_user_proto_cos"]) < 0.10
    assert res_div["g_u_eff"] > 7.99


def test_audit8_p0_2_prepare_eval_aspects_phase1_and_phase2_no_double_zca() -> None:
    """Audit-8 P0-2: Phase-1 applies exact saved aspect_zca_state; Phase-2 NEVER double-ZCAs; NaN fails closed."""
    import torch

    from eigenrhythm.encoder_v3 import apply_aspect_p01_zca, fit_aspect_p01_zca

    mod = _load_eval_module()
    rng = np.random.default_rng(731)
    asp_raw = rng.standard_normal((64, 8, 16)).astype(np.float32)
    asp_raw /= np.linalg.norm(asp_raw, axis=-1, keepdims=True)
    mu, mat = fit_aspect_p01_zca(asp_raw, eps_ratio=0.02)
    expected_zca = apply_aspect_p01_zca(asp_raw, mu, mat)

    # 1. Phase-1 checkpoint with saved aspect_zca_state -> applies exact saved (mu, mat)
    ck_p1 = {"aspect_zca_state": {"mu": torch.from_numpy(mu), "mat": torch.from_numpy(mat), "enabled": True}}
    got_p1, mode_p1, already_p1 = mod.prepare_eval_aspects_for_hstu(
        asp_raw, ck_p1, is_phase2_encoder_npz=False, npz_aspect_zca_enabled=False, fallback_apply_p01_zca=False
    )
    assert mode_p1 == "ckpt_aspect_zca_state" and already_p1 is True
    assert float(np.max(np.abs(got_p1 - expected_zca))) < 1e-6

    # 2. Phase-2 checkpoint with ZCA baked into EncoderV3.agg_net -> NEVER double-ZCA even if fallback=True
    ck_p2 = {
        "encoder_state": {"agg_net.aspect_zca_enabled": torch.tensor(True)},
        "aspect_zca_state": {"mu": torch.from_numpy(mu), "mat": torch.from_numpy(mat), "enabled": True},
    }
    got_p2, mode_p2, already_p2 = mod.prepare_eval_aspects_for_hstu(
        expected_zca, ck_p2, is_phase2_encoder_npz=True, npz_aspect_zca_enabled=False, fallback_apply_p01_zca=True
    )
    assert mode_p2 == "encoder_baked_zca" and already_p2 is True
    assert float(np.max(np.abs(got_p2 - expected_zca))) == 0.0

    # 3. NPZ metadata flag aspect_zca_enabled=True also prevents double-ZCA even without ckpt encoder_state
    got_npz, mode_npz, already_npz = mod.prepare_eval_aspects_for_hstu(
        expected_zca, {}, is_phase2_encoder_npz=False, npz_aspect_zca_enabled=True, fallback_apply_p01_zca=True
    )
    assert mode_npz == "encoder_baked_zca" and already_npz is True
    assert float(np.max(np.abs(got_npz - expected_zca))) == 0.0

    # 4. Adversarial mutant: NaN in saved aspect_zca_state must fail closed
    bad_mat = mat.copy()
    bad_mat[0, 0, 0] = np.nan
    ck_bad = {"aspect_zca_state": {"mu": torch.from_numpy(mu), "mat": torch.from_numpy(bad_mat), "enabled": True}}
    with pytest.raises(ValueError, match="non-finite"):
        mod.prepare_eval_aspects_for_hstu(asp_raw, ck_bad, is_phase2_encoder_npz=False)
