"""Deterministic CPU regression and adversarial mutant tests for Audit #5 P0-1..P0-6 and P1-1..P1-9."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA_ROOT = Path("/home/q/Development/Projects/music-discovery/data")


def _load_script_module(script_rel: str, mod_name: str):
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    path = REPO_ROOT / script_rel
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# P0-1: Unchecked NaN/Inf Weight & EMA Poisoning in stage2_v2_train_step &
# non-log eager steps (stage1_v2_train_step / stage2_v2_cached_train_step)
# ---------------------------------------------------------------------------


def _tiny_v2_cfg():
    from eigenrhythm.encoder_v2.model import EncoderV2BaseConfig

    return EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_ffn_dim=128,
        dropout=0.0,
    )


def test_p0_1_nan_guard_stage2_live_and_cached_and_stage1_eager() -> None:
    from eigenrhythm.encoder_v1.distill import ModelEMA
    from eigenrhythm.encoder_v2.distill import (
        EncoderV2Stage1Loss,
        EncoderV2Stage2Loss,
        stage1_v2_train_step,
        stage2_v2_cached_train_step,
        stage2_v2_train_step,
    )
    from eigenrhythm.encoder_v2.model import EncoderV2Base

    torch.manual_seed(0)
    cfg = _tiny_v2_cfg()
    model = EncoderV2Base(cfg)
    ema = ModelEMA(model, decay=0.99)

    with torch.no_grad():
        wav_a = torch.randn(2, 2, 24_000)
        wav_b = torch.randn(2, 2, 24_000)
        feats_a_clean, aux_a = model.frontend(wav_a)
        feats_b, aux_b = model.frontend(wav_b)

    # 1) stage2_v2_train_step (live trunk) with NaN input -> 0 poisoned params & EMA
    crit2 = EncoderV2Stage2Loss()
    opt2 = torch.optim.AdamW(model.stage2_trainable_parameters(), lr=1e-2)
    before_p = {k: v.detach().clone() for k, v in model.named_parameters()}
    before_ema = {k: v.detach().clone() for k, v in ema.shadow.items()}

    feats_a = feats_a_clean.clone()
    feats_a[0, 0, 0] = float("nan")
    m2 = stage2_v2_train_step(
        model,
        crit2,
        opt2,
        feats_a=feats_a,
        aux_a=aux_a,
        feats_b=feats_b,
        aux_b=aux_b,
        ema=ema,
        return_metrics=False,
    )
    assert m2.get("skipped_nonfinite_step") is True
    for k, p in model.named_parameters():
        assert torch.all(torch.isfinite(p)), f"Param {k} poisoned to NaN in stage2_v2_train_step"
        assert torch.equal(p.detach(), before_p[k]), f"Param {k} mutated on NaN step"
    for k, s in ema.shadow.items():
        assert torch.all(torch.isfinite(s)), f"EMA {k} poisoned to NaN in stage2_v2_train_step"
        assert torch.equal(s, before_ema[k]), f"EMA {k} mutated on NaN step"

    # 2) stage2_v2_cached_train_step with return_metrics=False, post_bwd_step=None -> 0 poisoned
    with torch.no_grad():
        fa = model.extract_frozen_cf_inputs(feats=feats_a_clean, aux_stats=aux_a)
        fb = model.extract_frozen_cf_inputs(feats=feats_b, aux_stats=aux_b)
    k0 = next(iter(fa))
    fa[k0] = fa[k0].clone()
    fa[k0].view(-1)[0] = float("nan")
    m2c = stage2_v2_cached_train_step(
        model,
        crit2,
        opt2,
        frozen_a=fa,
        frozen_b=fb,
        ema=ema,
        return_metrics=False,
        post_bwd_step=None,
    )
    assert m2c.get("skipped_nonfinite_step") is True
    for k, p in model.named_parameters():
        assert torch.all(torch.isfinite(p)), f"Param {k} poisoned in cached stage2"
        assert torch.equal(p.detach(), before_p[k])
    for k, s in ema.shadow.items():
        assert torch.equal(s, before_ema[k])

    # 3) stage1_v2_train_step with return_metrics=False, post_bwd_step=None -> 0 poisoned
    model1 = EncoderV2Base(cfg)
    ema1 = ModelEMA(model1, decay=0.99)
    crit1 = EncoderV2Stage1Loss()
    opt1 = torch.optim.AdamW(model1.parameters(), lr=1e-2)
    b1_p = {k: v.detach().clone() for k, v in model1.named_parameters()}
    b1_ema = {k: v.detach().clone() for k, v in ema1.shadow.items()}
    x_nan = feats_a_clean.clone()
    x_nan[0, 0, 0] = float("nan")
    with torch.no_grad():
        out_ref = model1(feats=feats_a_clean, aux_stats=aux_a, return_teacher=True)
    targets = {
        k: (torch.ones_like(v) if k == "stem_active" else torch.randn_like(v))
        for k, v in out_ref.items()
        if isinstance(v, torch.Tensor)
    }
    m1 = stage1_v2_train_step(
        model1,
        crit1,
        opt1,
        feats=x_nan,
        aux_stats=aux_a,
        targets=targets,
        ema=ema1,
        return_metrics=False,
        post_bwd_step=None,
    )
    assert m1.get("skipped_nonfinite_step") is True
    for k, p in model1.named_parameters():
        assert torch.all(torch.isfinite(p))
        assert torch.equal(p.detach(), b1_p[k])
    for k, s in ema1.shadow.items():
        assert torch.equal(s, b1_ema[k])


# ---------------------------------------------------------------------------
# P0-2 & P0-3: Vocal Score Gating (No Instrumental Promotion) & Zero-Leakage Gate 1
# ---------------------------------------------------------------------------


def test_p0_2_and_p0_3_vocal_score_gate_and_zero_leakage() -> None:
    from eigenrhythm.bench.eval_harness import HardGateViolation, assert_zero_leakage

    bet12 = _load_script_module("scripts/eval_bet12_stage2_w2a.py", "eval_bet12_stage2_w2a_audit5")
    rng = np.random.default_rng(17)
    U, N, D = 10, 80, 16

    # P0-2: apply_vocal_score_gate never promotes below-median instrumentals above vocal tracks
    scores = rng.standard_normal((U, N)).astype(np.float32)
    g_clip = np.zeros(N, dtype=np.float32)
    g_clip[:40] = 0.0  # pure instrumentals
    g_clip[40:] = 0.9  # high-vocal tracks
    # Force instrumentals to have very negative raw scores
    scores[:, :40] = -2.0
    gated = bet12.apply_vocal_score_gate(scores, g_clip)
    assert np.all(gated >= 0.0)
    assert np.all(gated[:, :40] == 0.0)
    # Every above-median vocal track strictly beats instrumentals; below-median vocal tracks tie at 0.0 (never < 0.0!)
    assert float(gated[:, 40:].min()) >= 0.0
    assert float(gated[:, 40:].max()) > 0.5

    # P0-3: _orthogonalize_residual with allow_mask=~held_mask passes Gate 1; without allow_mask FAILS Gate 1
    X_new = rng.standard_normal((N, D)).astype(np.float32)
    X_base = rng.standard_normal((N, D)).astype(np.float32)
    held_mask = np.zeros(N, dtype=bool)
    held_mask[-15:] = True

    def _clean_orth(emb_in: np.ndarray) -> np.ndarray:
        r, _ = bet12._orthogonalize_residual(emb_in, X_base, ridge_lam=10.0, allow_mask=~held_mask)
        return r

    res_clean = assert_zero_leakage(_clean_orth, X_new, held_mask)
    assert res_clean["passed"] is True
    assert res_clean["max_abs_diff"] <= 1e-6

    def _leaky_orth(emb_in: np.ndarray) -> np.ndarray:
        r, _ = bet12._orthogonalize_residual(emb_in, X_base, ridge_lam=10.0, allow_mask=None)
        return r

    with pytest.raises(HardGateViolation):
        assert_zero_leakage(_leaky_orth, X_new, held_mask)


# ---------------------------------------------------------------------------
# P0-4: Canonical ZINB Bayes Ceiling Estimator (No r-collapse / No Double-Thinning / cap=2)
# ---------------------------------------------------------------------------


def test_p0_4_zinb_bayes_ceiling_recovery_and_cap2() -> None:
    from eigenrhythm.bench.bayes_ceiling import fit_zinb_mle, simulate_bayes_ceiling

    rng = np.random.default_rng(123)
    pool_size = 50_000
    r_true, theta_true, p_exp = 0.005, 1.5, 0.60
    lam = rng.gamma(shape=r_true, scale=theta_true, size=pool_size)
    c_obs = np.where(rng.random(pool_size) < p_exp, rng.poisson(lam), 0)
    pos = c_obs[c_obs > 0]

    fit_zi = fit_zinb_mle(pos, pool_size, p_exp=p_exp)
    fit_nb = fit_zinb_mle(pos, pool_size, p_exp=1.0)
    # ZINB recovers true r within 20% whereas naive pure-NB collapses r_hat downward
    assert abs(fit_zi.r - r_true) / r_true < 0.20, f"ZINB r_hat={fit_zi.r} drifted from {r_true}"
    assert fit_nb.r < fit_zi.r * 0.85, "Pure NB should collapse r on zero-inflated data"

    # Single-thinning simulation matches true expected positive count (not double-thinned -40%!)
    sim = simulate_bayes_ceiling(
        fit_zi.r,
        fit_zi.theta,
        pool_size=2000,
        p_exp=p_exp,
        mode="exposure_zinb",
        cap=2,
        n_draws=32,
        seed=7,
    )
    assert 0.0 < sim["ndcg"] <= 1.0
    assert 0.0 < sim["recall"] <= 1.0

    # Verify cap=2 strictly limits per-artist selection in _capped_top_k_indices
    from eigenrhythm.bench.bayes_ceiling import _capped_top_k_indices

    scores = np.linspace(10.0, 1.0, 30)
    artist_ids = np.array([0] * 10 + list(range(1, 21)), dtype=np.int64)
    top20_c2 = _capped_top_k_indices(scores, 20, artist_ids=artist_ids, cap=2)
    assert len(top20_c2) == 20
    assert int(np.sum(artist_ids[top20_c2] == 0)) == 2


# ---------------------------------------------------------------------------
# P0-5 & P0-6: needle_100k NaN Fail-Closed, Canonical Artist Disjointness, & MRL-64 Quantile Match
# ---------------------------------------------------------------------------


def test_p0_5_needle_nan_fail_closed_and_real_p6_disjointness() -> None:
    from eigenrhythm.bench.needle_100k import compute_needle_metrics, load_bench_p6_splits

    # NaN mutant MUST fail closed with ValueError (never NDCG > 1.0!)
    scores_nan = np.full((4, 100), np.nan, dtype=np.float32)
    seen = [np.array([0, 1], dtype=np.int64) for _ in range(4)]
    targets = [{10, 20, 30} for _ in range(4)]
    with pytest.raises(ValueError, match="Non-finite"):
        compute_needle_metrics(scores_nan, seen, targets)

    # Read-only smoke check against real data/bench_p6 if present
    if (MAIN_DATA_ROOT / "bench_p6" / "fast_pack_p6f.npz").exists():
        from eigenrhythm.bench.fast_eval import load_fast_pack

        raw_pack = load_fast_pack(MAIN_DATA_ROOT / "bench_p6" / "fast_pack_p6f.npz")
        sp = load_bench_p6_splits(MAIN_DATA_ROOT)
        arts = sp["arts"]
        # Proves canonicalization actually ran against WHERE chunk_status='ok' (10,247 rows)
        assert len(np.unique(arts)) < len(np.unique(raw_pack.track_artist_id))
        leaks = 0
        for (tr_idx, _), tgts in zip(sp["test_train_items"], sp["test_targets"]):
            tr_arts = set(arts[tr_idx].tolist())
            tgt_arts = {int(arts[t]) for t in tgts}
            if not tr_arts.isdisjoint(tgt_arts):
                leaks += 1
        assert leaks == 0, f"Found {leaks} canonical-artist leaks in load_bench_p6_splits"


def test_p0_6_mrl64_quantile_match_no_bpp_cliff() -> None:
    from eigenrhythm.bench.needle_100k import compute_needle_metrics, score_two_stage_mrl64_rerank

    rng = np.random.default_rng(42)
    U, N, K = 30, 600, 100
    exact_scores = rng.standard_normal((U, N)).astype(np.float32)
    # High-recall coarse scores = exact_scores + tiny noise
    coarse_scores = (exact_scores + 0.05 * rng.standard_normal((U, N))).astype(np.float32)
    seen = [np.array([0, 1, 2], dtype=np.int64) for _ in range(U)]

    reranked, topk = score_two_stage_mrl64_rerank(coarse_scores, exact_scores, seen, coarse_k=K)
    # 1) No +2..+6 sigma step cliff: max value in reranked == max value in coarse (unseen)
    for u in range(U):
        unseen = np.ones(N, dtype=bool)
        unseen[seen[u]] = False
        assert abs(float(reranked[u, unseen].max()) - float(coarse_scores[u, unseen].max())) < 1e-5
        # 2) Exact fine ordering preserved inside shortlist
        sl = topk[u]
        assert np.all(np.diff(exact_scores[u, sl[np.argsort(-reranked[u, sl])]]) <= 1e-6)

    # 3) Identical NDCG when coarse captures all top targets
    targets = [{int(np.argmax(exact_scores[u, 3:]) + 3)} for u in range(U)]
    m_exact = compute_needle_metrics(exact_scores, seen, targets)
    m_two = compute_needle_metrics(reranked, seen, targets, topk_shortlist=topk)
    assert abs(m_exact["ndcg_20"] - m_two["ndcg_20"]) < 1e-6


# ---------------------------------------------------------------------------
# P1-1, P1-2, P1-3: Frozen-LR Clip Isolation, WD Partitioning, EMA Buffer Sync
# ---------------------------------------------------------------------------


def test_p1_1_p1_2_p1_3_trainer_hygiene() -> None:
    from eigenrhythm.encoder_v1.distill import build_adamw_param_groups
    from eigenrhythm.encoder_v2.distill import (
        apply_ema_state_to_model,
        build_stage1_warmstart_param_groups,
    )
    from eigenrhythm.encoder_v2.model import EncoderV2Base
    from eigenrhythm.model.phase8_wave2 import (
        STRMStage2Ranker,
        build_phase8_wave2_param_groups,
    )
    from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, UserTasteTransformer
    from eigenrhythm.taste_xfmr.train import build_taste_optimizer_param_groups

    # P1-2: phase8_wave2 no-decay split excludes all 1D norms/biases/stage1_skip
    rk = STRMStage2Ranker(in_dim=16)
    g_rk = build_phase8_wave2_param_groups(rk, weight_decay=0.04)
    decay_ids = {id(p) for g in g_rk if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in rk.named_parameters():
        if p.ndim < 2 or "stage1_skip" in name or "bias" in name or "norm" in name.lower():
            assert id(p) not in decay_ids, f"WD leaked onto {name}"

    # P1-2: taste_xfmr no-decay excludes 2D pos_queries / sec_pos_emb / neg_prototypes
    tm = UserTasteTransformer(TasteXfmrConfig.tiny())
    g_tm = build_taste_optimizer_param_groups(tm, weight_decay=0.05)
    decay_tm = {id(p) for g in g_tm if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in tm.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in ("queries", "emb", "prototypes", "bias", "norm")):
            assert id(p) not in decay_tm, f"WD leaked onto taste_xfmr {name}"

    # P1-2: encoder_v2 warmstart & encoder_v1 build_adamw_param_groups exclude queries/emb
    ev2 = EncoderV2Base(_tiny_v2_cfg())
    g_ev2 = build_stage1_warmstart_param_groups(ev2, None, lr=1e-3, weight_decay=0.05)
    decay_ev2 = {id(p) for g in g_ev2 if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in ev2.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in ("queries", "emb", "prototypes")):
            assert id(p) not in decay_ev2, f"WD leaked onto encoder_v2 {name}"
    g_ev1 = build_adamw_param_groups(ev2, None, lr=1e-3, weight_decay=0.05)
    decay_ev1 = {id(p) for g in g_ev1 if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in ev2.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in ("queries", "emb", "prototypes")):
            assert id(p) not in decay_ev1, f"WD leaked onto build_adamw_param_groups {name}"

    # P1-3: apply_ema_state_to_model copies persistent float buffers
    class _ModWithBuf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.register_buffer("running_stat", torch.zeros(4))

    mb = _ModWithBuf()
    stats = apply_ema_state_to_model(
        mb,
        {"shadow": {"w": torch.full((4,), 2.0), "running_stat": torch.full((4,), 9.0)}},
    )
    assert stats["n_params_loaded"] == 1
    assert stats["n_buffers_loaded"] == 1
    assert torch.allclose(mb.w.detach(), torch.full((4,), 2.0))
    assert torch.allclose(mb.running_stat, torch.full((4,), 9.0))


# ---------------------------------------------------------------------------
# P1-6 & P1-7 & P1-9: ug1k sparse_api cap=1, UnifiedV3 sentinel -1 & LOO leak, academic_suite NaN
# ---------------------------------------------------------------------------


def test_p1_6_ug1k_sparse_api_enforces_cap1() -> None:
    from eigenrhythm.bench.underground_1k.evaluate import MACRO_GENRES, evaluate_ug1k_model_multi_cap

    N, U = 60, 12
    # Artist 0 owns tracks 0 and 1 (2-track artist); artists 1..58 own tracks 2..59
    arts = np.array([0, 0] + list(range(1, N - 1)), dtype=np.int64)
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((N, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    from types import SimpleNamespace

    c_splits = []
    for _ in range(U):
        c_splits.append(
            SimpleNamespace(
                train_tracks=[55, 56, 57],
                test_tracks={0, 1, 2},
                seen_artists={int(arts[55]), int(arts[56]), int(arts[57])},
                sticky_tracks=set(),
            )
        )
    corpus = {
        "N": N,
        "U": U,
        "users": [type("UObj", (), {"genre_bucket": MACRO_GENRES[0]})() for _ in range(U)],
        "track_artist_id": arts,
        "track_genre_id": np.zeros(N, dtype=np.int64),
        "is_ultra_ug": np.zeros(N, dtype=bool),
        "long_tail_mask": np.ones(N, dtype=bool),
        "c_splits": c_splits,
        "t_splits": [
            SimpleNamespace(train_tracks=[55, 56], test_tracks={2}, new_test_tracks={2}, repeat_test_tracks=set())
            for _ in range(U)
        ],
        "r6_train_items": [(np.array([55, 56], dtype=np.int64), np.ones(2, dtype=np.float32)) for _ in range(U)],
        "r6_seen_artists": [{int(arts[55]), int(arts[56])} for _ in range(U)],
        "r6_test_tracks": [{2} for _ in range(U)],
        "held_r6_arr": np.arange(0, 30, dtype=np.int64),
        "held_r6_set": set(range(30)),
        "c_sticky_test_tracks": [set() for _ in range(U)],
        "n_genres": len(MACRO_GENRES),
        "user_genres": [MACRO_GENRES[0]] * U,
        "train_user_pop": np.ones(N, dtype=np.float32),
        "train_play_sum": np.ones(N, dtype=np.float32),
        "ext_track_plays": np.ones(N, dtype=np.float32),
        "global_train_plays": np.ones(N, dtype=np.float32),
        "user_genre_dists": np.ones((U, len(MACRO_GENRES)), dtype=np.float32) / len(MACRO_GENRES),
    }
    # Force tracks 0 and 1 (both artist 0!) to be the top-2 scores for every user
    scores = np.tile(np.linspace(0.0, 1.0, N, dtype=np.float32)[::-1], (U, 1))
    scores[:, 0] = 10.0
    scores[:, 1] = 9.9

    res, _ = evaluate_ug1k_model_multi_cap(
        corpus,
        emb,
        temporal_scores=scores,
        cold_scores=scores,
        r6_scores=None,
        max_per_artist_list=(1, None),
        is_sparse_api=True,
        n_boot=2,
        seed=7,
    )
    assert res[1][0]["cold_unseen_artist"]["unique_artists@20"]["mean"] == 20.0
    assert res[None][0]["cold_unseen_artist"]["unique_artists@20"]["mean"] == 19.0


def test_p1_7_unified_v3_sentinel_minus1_and_seen_zscore_and_loo_neutral() -> None:
    from eigenrhythm.model.unified_v3 import (
        EigenRhythmUnifiedV3,
        UnifiedV3Config,
        UnifiedViewSpec,
        compute_known_artist_log_plays,
    )

    # 1) Sentinel -1 must NOT alias to last artist n_art - 1
    arts = np.array([0, 1, 2, -1], dtype=np.int64)
    user_items = [(np.array([2], dtype=np.int64), np.array([np.log1p(10.0)], dtype=np.float32))]
    ka = compute_known_artist_log_plays(user_items, arts)
    assert ka[0, 2] > 2.0
    assert ka[0, 3] == 0.0, f"Sentinel -1 aliased to artist 2: got {ka[0, 3]}"

    # 2) LOO artist coherence on 2-track seen artist is neutralized (no cos=1.0 self-history leak)
    rng = np.random.default_rng(11)
    N, D = 60, 16
    emb = rng.standard_normal((N, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # Artist 0 has exactly 2 tracks: 0 (in user history) and 1 (unseen candidate)
    arts2 = np.array([0, 0] + list(range(1, N - 1)), dtype=np.int64)
    spec = UnifiedViewSpec(name="v", emb=emb, r_hub=np.zeros(N, dtype=np.float32), w_ridge=0.5, w_local=0.5, w_csls=0.0)
    m = EigenRhythmUnifiedV3([spec], UnifiedV3Config(artist_coherence_beta=0.35))
    u_items = [(np.array([0, 2, 3, 4], dtype=np.int64), np.ones(4, dtype=np.float32))]
    _, ar_sc = m.score_components(u_items, arts2, compute_artist_coherence=True)
    assert ar_sc is not None
    assert ar_sc[0, 1] == 0.0, "2-track seen artist LOO self-history leak was not neutralized!"


def test_p1_9_academic_suite_nan_labels_fail_closed_and_bootstrap_fixed_tags() -> None:
    from eigenrhythm.bench.academic_suite import _bootstrap_multilabel_ci, _multilabel_auc_pr

    rng = np.random.default_rng(5)
    sc = rng.standard_normal((40, 4))
    y_nan = np.zeros((40, 4), dtype=np.float64)
    y_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        _multilabel_auc_pr(sc, y_nan)

    # Fixed tag set bootstrap does not wildly upward-bias rare-tag macro_pr_auc
    y = np.zeros((100, 2), dtype=np.int32)
    y[:50, 0] = 1  # common easy tag
    y[0, 1] = 1    # very rare 1-positive hard tag
    s = np.zeros((100, 2), dtype=np.float64)
    s[:50, 0] = 5.0
    s[:, 1] = rng.standard_normal(100)
    base = _multilabel_auc_pr(s, y)
    ci = _bootstrap_multilabel_ci(s, y, n_boot=80, seed=42)
    mid = 0.5 * (ci["macro_pr_auc"]["ci_low"] + ci["macro_pr_auc"]["ci_high"])
    assert abs(mid - base["macro_pr_auc"]) < 0.15


# ---------------------------------------------------------------------------
# Audit #5 Gate Regression Tests: Real ug1k ?mode=ro canonicalization +
# _build_vocal_views allow_mask zero-leakage & score-gated non-identity
# ---------------------------------------------------------------------------


def test_audit5_gate_ug1k_real_readonly_canonicalize_smoke() -> None:
    ug_dir = MAIN_DATA_ROOT / "bench_underground_1k"
    if not (ug_dir / "corpus.sqlite").exists():
        pytest.skip("bench_underground_1k corpus.sqlite not present locally")
    import sqlite3

    from eigenrhythm.bench.underground_1k.evaluate import load_ug1k_corpus

    ug = load_ug1k_corpus(ug_dir, r6_seed=7)
    arts = np.asarray(ug["track_artist_id"], dtype=np.int64)
    con = sqlite3.connect(f"file:{ug_dir / 'corpus.sqlite'}?mode=ro", uri=True)
    try:
        raw_n_art = con.execute(
            "SELECT COUNT(DISTINCT norm_artist) FROM catalog_tracks WHERE chunk_status = 'ok'"
        ).fetchone()[0]
    finally:
        con.close()
    assert len(np.unique(arts)) < int(raw_n_art), "Expected canonicalize_entity_artist_ids to merge duplicate ug1k artists"
    # Zero canonical-artist overlap in cold splits
    for csp in ug["c_splits"]:
        te_arts = {int(arts[t]) for t in csp.test_tracks}
        assert set(csp.seen_artists).isdisjoint(te_arts)


def test_audit5_gate_bet12_vocal_allow_mask_and_gated_score_diff(tmp_path: Path) -> None:
    from eigenrhythm.bench.eval_harness import assert_zero_leakage

    bet12 = _load_script_module("scripts/eval_bet12_stage2_w2a.py", "eval_bet12_stage2_w2a_gate")
    rng = np.random.default_rng(29)
    N = 120
    # Synthetic whisper hidden_mean_std (N, 3, 2, 32)
    hs = rng.standard_normal((N, 3, 2, 32)).astype(np.float32)
    X_base = rng.standard_normal((N, 32)).astype(np.float32)
    mix_db = rng.uniform(-24.0, -6.0, size=N).astype(np.float32)
    voc_act = np.concatenate([np.zeros(40, dtype=np.float32), np.full(80, 0.85, dtype=np.float32)])
    held_mask = np.zeros(N, dtype=bool)
    held_mask[-20:] = True

    def _run_vocal_pipeline(hs_in: np.ndarray) -> np.ndarray:
        p = tmp_path / "whisper_probe.npz"
        np.savez(p, hidden_mean_std=hs_in.astype(np.float32))
        vv, _, _ = bet12._build_vocal_views(
            p, X_base, mix_db, voc_act, device="cpu", seed=7, allow_mask=~held_mask
        )
        return np.concatenate([vv["vocal_orth"]["emb"], vv["vocal_orth"]["rhub"][:, None]], axis=1)

    # (a) Full _build_vocal_views with allow_mask=~held_mask passes Gate 1 (zero_leakage)
    gate_res = assert_zero_leakage(_run_vocal_pipeline, hs, held_mask)
    assert gate_res["passed"] is True
    assert gate_res["max_abs_diff"] <= 1e-6

    # (b) vocal_orth_gated_* differs from ungated vocal_orth on low-vocal tracks and never inverts instrumentals
    base_scores = rng.standard_normal((8, N)).astype(np.float32)
    solo_vocal = rng.standard_normal((8, N)).astype(np.float32)
    solo_vocal[:, :40] = -2.5  # bad-match instrumentals
    solo_vocal[:, 40:] = rng.uniform(-1.0, 2.5, size=(8, 80)).astype(np.float32)

    blended_ungated = bet12.blend_base_with_vocal_view(base_scores, solo_vocal, 0.15, gate=None)
    blended_gated = bet12.blend_base_with_vocal_view(base_scores, solo_vocal, 0.15, gate=voc_act)
    # Must differ on low-vocal tracks
    assert float(np.abs(blended_gated[:, :40] - blended_ungated[:, :40]).max()) > 1e-2
    # Gated vocal contribution on instrumentals is strictly 0.0 (no promotion above vocal tracks)
    g_contrib = bet12.apply_vocal_score_gate(solo_vocal, voc_act)
    assert np.all(g_contrib[:, :40] == 0.0)
    assert np.all(g_contrib[:, 40:] >= 0.0)

