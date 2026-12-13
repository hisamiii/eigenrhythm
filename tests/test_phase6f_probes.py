"""Unit tests for Phase 6f-Probes extractor guardrails, health/bias audits, feature builders, and promote/kill gates."""

from __future__ import annotations

import numpy as np
import pytest

from eigenrhythm.bench.extract_teachers_p6f_probes import (
    DEFAULT_ACCEL_ORDER,
    validate_accel_order,
)
from eigenrhythm.bench.phase6f_probes import (
    audit_audiobox_aesthetics,
    build_audiobox_rerank_features,
    build_clap2_extra_rerank_features,
    compute_audiobox_v3_match_scores,
    evaluate_promote_kill_gates,
    standardize_audiobox_track,
    whiten_clap2_views,
)


def test_validate_accel_order_rejects_l4_and_t4():
    plan = validate_accel_order(DEFAULT_ACCEL_ORDER)
    assert plan == [("gpu", "H100"), ("gpu", "G4"), ("gpu", "A100"), ("tpu", "V6E1")]
    for bad in ("L4", "T4", "V5E1", "CPU"):
        with pytest.raises(ValueError, match="disallowed accelerator"):
            validate_accel_order(("H100", bad))


def test_whiten_clap2_views_drops_loudness_pc1_and_passes_health():
    rng = np.random.default_rng(7)
    N, D = 200, 64
    mix_db = rng.normal(-12.0, 3.0, size=N).astype(np.float32)
    # Inject strong signed loudness PC1 into synthetic CLAP2 embeddings
    pc1_dir = rng.normal(size=(1, 1, D)).astype(np.float32)
    pc1_dir /= np.linalg.norm(pc1_dir)
    base = rng.normal(size=(N, 3, D)).astype(np.float32) * 0.15
    clap2_3 = base + ((mix_db - mix_db.mean())[:, None, None] * 0.8) * pc1_dir

    views, health = whiten_clap2_views(clap2_3, mix_db, seed=7)
    assert health["clap2_raw"]["max_loudness_pc_corr"] > 0.70
    for key in ("clap2_s", "clap2_m", "clap2_st"):
        assert health[key]["ok"], f"{key} failed health: {health[key]}"
        assert health[key]["max_loudness_pc_corr"] <= 0.50
        assert health[key]["pc1_var_ratio"] <= 0.25
        assert np.isfinite(views[key]).all()
    assert views["r_clap2_s"].shape == (N,)
    assert views["r_clap2_m"].shape == (N,)


def test_audit_audiobox_aesthetics_correlations():
    rng = np.random.default_rng(11)
    N = 150
    plays = rng.integers(0, 500, size=N).astype(np.float64)
    log_p = np.log1p(plays)
    mix_db = rng.normal(-14.0, 4.0, size=N).astype(np.float64)

    aes_3 = rng.normal(5.0, 0.5, size=(N, 3, 4)).astype(np.float32)
    # Make CE strongly correlated with log_pop, PQ strongly correlated with mix_db
    aes_3[:, :, 0] += (0.8 * log_p)[:, None]
    aes_3[:, :, 3] += (0.5 * mix_db)[:, None]

    rep = audit_audiobox_aesthetics(aes_3, mix_db, plays, ext_plays=plays * 2.0)
    assert rep["n_tracks"] == N
    assert rep["zero_nan_inf"] is True
    assert rep["axes"]["CE"]["pearson_log_pop_corpus"] > 0.60
    assert rep["axes"]["PQ"]["pearson_mix_db"] > 0.60
    assert rep["pop_corr_below_025"] is False


def test_audiobox_and_clap2_rerank_features():
    rng = np.random.default_rng(19)
    N, D = 60, 24
    arts = np.repeat(np.arange(15, dtype=np.int64), 4)
    emb = rng.normal(size=(N, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    r_h = np.zeros(N, dtype=np.float32)

    aes_3 = np.zeros((N, 3, 4), dtype=np.float32)
    aes_3[:30] = 2.0  # lo-fi / raw cluster
    aes_3[30:] = 8.0  # glossy cluster
    aes_3 += rng.normal(0.0, 0.1, size=aes_3.shape).astype(np.float32)
    aes_z = standardize_audiobox_track(aes_3)

    # User 0 loves lo-fi (tracks 0..7); User 1 loves glossy (tracks 30..37)
    user_items = [
        (np.arange(0, 8, dtype=np.int64), np.ones(8, dtype=np.float32)),
        (np.arange(30, 38, dtype=np.int64), np.ones(8, dtype=np.float32)),
    ]
    cands = [np.array([10, 40, 12, 42], dtype=np.int64), np.array([10, 40, 12, 42], dtype=np.int64)]

    X_aes, names_aes = build_audiobox_rerank_features(user_items, cands, aes_z)
    assert X_aes.shape == (2, 4, 10)
    assert len(names_aes) == 10
    assert np.isfinite(X_aes).all()
    # User 0 should have higher aes_neg_l2 (index 8) for lo-fi track 10 (pos 0) than glossy track 40 (pos 1)
    assert X_aes[0, 0, 8] > X_aes[0, 1, 8]
    # User 1 should prefer glossy track 40 (pos 1) over lo-fi track 10 (pos 0)
    assert X_aes[1, 1, 8] > X_aes[1, 0, 8]

    v3_match = compute_audiobox_v3_match_scores(user_items, aes_z)
    assert v3_match.shape == (2, N) and np.isfinite(v3_match).all()
    assert v3_match[0, 10] > v3_match[0, 40]
    assert v3_match[1, 40] > v3_match[1, 10]

    X_c2_1t, n1 = build_clap2_extra_rerank_features(user_items, cands, emb, r_h, emb, arts, include_artist_features=False)
    X_c2_art, na = build_clap2_extra_rerank_features(user_items, cands, emb, r_h, emb, arts, include_artist_features=True)
    assert X_c2_1t.shape == (2, 4, 3) and len(n1) == 3
    assert X_c2_art.shape == (2, 4, 5) and len(na) == 5
    assert np.isfinite(X_c2_1t).all() and np.isfinite(X_c2_art).all()


def test_evaluate_promote_kill_gates_strict():
    def _mk(cold, sticky, ips, r6, ild):
        return {
            "cold_unseen_artist": {"ndcg@20": {"mean": cold}, "roc_auc": {"mean": 0.84}},
            "cold_sticky_adoption_p3": {"ndcg@20": {"mean": sticky}},
            "cold_ips_debiased": {"ips_ndcg@20": {"mean": ips}},
            "zero_play_cold_start": {"ndcg@20": {"mean": r6}},
            "long_tail_and_diversity": {"ild@20": {"mean": ild}},
        }

    base = {
        "p6f_v3_eb_+rerank_1track": _mk(0.1150, 0.0870, 0.0890, 0.3080, 0.5290),
        "p6f_flagship_+art_coh_+rerank_cap2": _mk(0.1140, 0.0870, 0.0880, 0.3520, 0.5890),
    }
    # Case 1: CLAP2 lifts Cold by +0.0025 with no regressions -> PROMOTE; Aes lifts IPS & Sticky with low pop corr -> PROMOTE
    c2_ok = {
        "p6f_+clap2_v3_eb_+rerank_1track": _mk(0.1175, 0.0875, 0.0895, 0.3085, 0.5300),
        "p6f_+clap2_flagship_+art_coh_+rerank_cap2": _mk(0.1150, 0.0870, 0.0880, 0.3520, 0.5890),
    }
    aes_ok = {
        "p6f_+aes_v3_eb_+rerank_1track": _mk(0.1170, 0.0890, 0.0910, 0.3080, 0.5290),
    }
    v_ok = evaluate_promote_kill_gates(
        base, c2_ok, aes_ok, {"max_abs_pearson_log_pop": 0.12}, {"p6f_+aes_v3_eb_+rerank_1track": 0.10}
    )
    assert v_ok["clap2_l"]["verdict"] == "PROMOTE"
    assert v_ok["audiobox_aesthetics"]["verdict"] == "PROMOTE"

    # Case 2: CLAP2 lifts Cold by +0.0030 BUT regresses R6 by -0.0050 -> KILL; Aes has pop corr 0.30 -> KILL
    c2_reg = {
        "p6f_+clap2_v3_eb_+rerank_1track": _mk(0.1180, 0.0880, 0.0900, 0.3030, 0.5300),
    }
    v_kill = evaluate_promote_kill_gates(
        base, c2_reg, aes_ok, {"max_abs_pearson_log_pop": 0.30}, {"p6f_+aes_v3_eb_+rerank_1track": 0.10}
    )
    assert v_kill["clap2_l"]["verdict"] == "KILL"
    assert v_kill["audiobox_aesthetics"]["verdict"] == "KILL"
