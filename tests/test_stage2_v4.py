"""Unit, leakage-gate, adversarial mutant & read-only real-data tests for `eigenrhythm.stage2_v4`."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_harness import (
    assert_beats_placebo_and_null,
    assert_depth_variance_flat,
    assert_neural_health,
    assert_zero_leakage,
)
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.model.heads_v2 import zscore_rows
from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.stage2_v4 import (
    BANNED_LEAK_FEATURE_NAMES,
    STAGE2_V4_CF_FEATURE_INDICES,
    STAGE2_V4_FEATURE_NAMES,
    BiLevelRidgeConfig,
    CapAwareRerankConfig,
    InductivePosteriorCalibrator,
    Stage2V4FeatureConfig,
    Stage2V4Plugin,
    Stage2V4TrainConfig,
    V4SetRankVerifier,
    apply_cf_feature_dropout,
    assert_no_banned_features,
    bayescal_probit_scores,
    build_oof_inductive_cf_embeddings,
    build_oof_stage2_features,
    compare_against_greedy_cap2,
    compute_cap_aware_metrics,
    drpo_smooth_ndcg_loss,
    evaluate_cross_user_calibration,
    fit_inductive_ridge_cf_projector,
    make_artist_disjoint_folds,
    predict_v4_setrank,
    rerank_cap_aware_batch,
    rerank_cap_aware_single,
    solve_bilevel_ridge_with_posterior,
    solve_multiaspect_bilevel_ridge,
    v4_cap_feasible_listwise_loss,
)
from eigenrhythm.taste_xfmr.stage1_contract import compute_stage1_fingerprint


# ---------------------------------------------------------------------------
# (a) Strict Artist-Disjoint OOF Feature Generation & Zero-Leakage Gates
# ---------------------------------------------------------------------------


def test_artist_disjoint_folds_strict_invariants() -> None:
    rng = np.random.default_rng(101)
    # 40 canonical artists with varying catalog depths + 5 unknown (-1) sentinel tracks
    arts = np.concatenate([rng.integers(0, 40, size=220, dtype=np.int64), np.full(5, -1, dtype=np.int64)])
    split = make_artist_disjoint_folds(arts, n_folds=5, seed=2026)
    stats = split.verify_artist_disjointness(arts)
    assert stats["cross_fold_artist_overlaps"] == 0
    assert stats["n_tracks"] == len(arts)
    assert stats["n_folds"] == 5

    # Every canonical artist must appear in strictly 1 fold
    for a_id in range(40):
        f_vals = set(split.track_fold[arts == a_id].tolist())
        assert len(f_vals) <= 1

    # Balance sanity: no empty fold
    counts = np.bincount(split.track_fold, minlength=5)
    assert int(counts.min()) > 20

    # Fail closed if fewer unique artists than folds
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        make_artist_disjoint_folds(np.array([0, 0, 1, 1], dtype=np.int64), n_folds=5)


def test_oof_inductive_cf_zero_target_artist_leakage() -> None:
    rng = np.random.default_rng(7)
    N, D_aud, D_cf = 180, 24, 16
    arts = np.repeat(np.arange(30, dtype=np.int64), 6)
    audio = rng.standard_normal((N, D_aud)).astype(np.float32)
    audio /= np.linalg.norm(audio, axis=1, keepdims=True) + 1e-8
    W_true = rng.standard_normal((D_aud, D_cf)).astype(np.float32)
    cf_target = (audio @ W_true + 0.15 * rng.standard_normal((N, D_cf))).astype(np.float32)

    split = make_artist_disjoint_folds(arts, n_folds=5, seed=11)
    oof_clean, _, meta = build_oof_inductive_cf_embeddings(audio, cf_target, arts, folds=split, lam=2.0)
    assert meta["artist_disjoint_verified"] is True
    assert meta["cross_fold_artist_overlaps"] == 0
    assert np.all(np.isfinite(oof_clean))

    # Direct OOF target-leakage test: corrupting cf_target for ALL tracks of fold 0
    # must produce EXACT 0.0 change in fold 0's predicted OOF CF embeddings!
    fold0_mask = split.track_fold == 0
    cf_corrupt = cf_target.copy()
    cf_corrupt[fold0_mask] = -999.0 * cf_corrupt[fold0_mask] + 42.0
    oof_pert, _, _ = build_oof_inductive_cf_embeddings(audio, cf_corrupt, arts, folds=split, lam=2.0)
    diff_fold0 = float(np.max(np.abs(oof_clean[fold0_mask] - oof_pert[fold0_mask])))
    assert diff_fold0 == 0.0, f"target-artist leakage detected in fold 0: max_abs_diff={diff_fold0}"

    # Eval-harness Gate 1 (`assert_zero_leakage`) on held-out eval artists:
    # corrupting BOTH audio and cf_target of held-out artists must produce 0.0 diff on train artifacts!
    held_mask = np.isin(arts, np.array([0, 1, 2, 3, 4], dtype=np.int64))
    clean_bundle = {"audio": audio, "cf_target": cf_target}

    def _fit_train_artifact(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        proj = fit_inductive_ridge_cf_projector(data["audio"], data["cf_target"], ~held_mask, lam=2.0)
        oof_tr, _, _ = build_oof_inductive_cf_embeddings(
            data["audio"], data["cf_target"], arts, folds=split, lam=2.0, eval_holdout_mask=held_mask,
        )
        return {"weight": proj.weight, "x_mean": proj.x_mean, "y_mean": proj.y_mean, "oof_tr": oof_tr}

    gate1 = assert_zero_leakage(_fit_train_artifact, clean_bundle, held_mask, atol=0.0, seed=19)
    assert gate1["passed"] is True
    assert gate1["max_abs_diff"] == 0.0


def test_oof_stage2_features_contract_banned_and_cf_dropout() -> None:
    assert_no_banned_features(STAGE2_V4_FEATURE_NAMES)
    for banned in ("art_log_depth", "art_topk_freq", "stage1_rank_pct"):
        assert banned in BANNED_LEAK_FEATURE_NAMES
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            assert_no_banned_features([*STAGE2_V4_FEATURE_NAMES, banned])

    rng = np.random.default_rng(23)
    N, D, U, K = 120, 16, 8, 24
    arts = np.repeat(np.arange(24, dtype=np.int64), 5)
    aud = rng.standard_normal((N, D)).astype(np.float32)
    aud /= np.linalg.norm(aud, axis=1, keepdims=True) + 1e-8
    cf = rng.standard_normal((N, D)).astype(np.float32)
    cf /= np.linalg.norm(cf, axis=1, keepdims=True) + 1e-8
    oof_cf, _, _ = build_oof_inductive_cf_embeddings(aud, cf, arts, n_folds=4, lam=2.0, seed=5)
    voc = rng.uniform(0.0, 1.0, size=N).astype(np.float32)

    user_items: list[tuple[np.ndarray, np.ndarray]] = []
    cand_lists: list[np.ndarray] = []
    for u in range(U):
        tr_arts = np.array([u, (u + 1) % 24], dtype=np.int64)
        tr_idx = np.flatnonzero(np.isin(arts, tr_arts))[:8]
        tr_y = rng.uniform(1.0, 3.0, size=len(tr_idx)).astype(np.float32)
        unseen = np.flatnonzero(~np.isin(arts, tr_arts))
        cands = rng.choice(unseen, size=K, replace=False).astype(np.int64)
        user_items.append((tr_idx, tr_y))
        cand_lists.append(cands)

    s1_scores = rng.standard_normal((U, N)).astype(np.float32)
    fcfg = Stage2V4FeatureConfig(require_unseen_artist_candidates=True)
    feats, cand_arts, pure_aud, f_names, meta = build_oof_stage2_features(
        user_items,
        cand_lists,
        s1_scores,
        oof_cf_emb=oof_cf,
        pure_audio_emb=aud,
        track_artist_id=arts,
        vocal_activity=voc,
        cfg=fcfg,
    )
    assert feats.shape == (U, K, len(STAGE2_V4_FEATURE_NAMES))
    assert cand_arts.shape == (U, K)
    assert pure_aud.shape == (U, K)
    assert f_names == list(STAGE2_V4_FEATURE_NAMES)
    assert np.all(np.isfinite(feats))

    # Stage-1 SHA-256 contract verification
    expected_sha, _ = compute_stage1_fingerprint(
        s1_scores,
        {"contract": fcfg.stage1_contract_name, "lam": fcfg.lam, "bg": fcfg.bg, "eb_mix": fcfg.eb_mix},
    )
    assert meta["score_sha256"] == expected_sha

    # Fail closed if a seen training artist leaks into candidate pool
    bad_cands = list(cand_lists)
    bad_cands[0] = np.concatenate([cand_lists[0][:-1], np.array([user_items[0][0][0]], dtype=np.int64)])
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        build_oof_stage2_features(
            user_items, bad_cands, s1_scores, oof_cf_emb=oof_cf, pure_audio_emb=aud, track_artist_id=arts, cfg=fcfg,
        )

    # Complete CF-feature dropout invariance: when drop_prob=1.0, corrupting ALL CF cols & Stage-1
    # anchor cols yields EXACT 0.0 diff in dropped features!
    x_t = torch.from_numpy(feats)
    pa_t = torch.from_numpy(pure_aud)
    x_corrupt = x_t.clone()
    for ci in set(STAGE2_V4_CF_FEATURE_INDICES) | {0, 1, 2}:
        x_corrupt[:, :, ci] = 1234.5 * x_corrupt[:, :, ci] - 77.0
    x_drop1, mask1 = apply_cf_feature_dropout(x_t, pa_t, drop_prob=1.0)
    x_drop2, mask2 = apply_cf_feature_dropout(x_corrupt, pa_t, drop_prob=1.0)
    assert bool(mask1.all()) and bool(mask2.all())
    assert float((x_drop1 - x_drop2).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# (b) SetRank Permutation Equivariance, Listwise/DRPO Gradients & Mutants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_inducing", [8, 0])
def test_setrank_permutation_equivariance_and_history_invariance(n_inducing: int) -> None:
    torch.manual_seed(42)
    B, K, F_dim, L_h, D_h = 3, 25, len(STAGE2_V4_FEATURE_NAMES), 10, 16
    model = V4SetRankVerifier(
        F_dim,
        d_model=32,
        n_heads=4,
        n_layers=2,
        n_inducing=n_inducing,
        dropout=0.1,
        use_artist_peers=True,
        hist_dim=D_h,
    )
    model.eval()

    x = torch.randn(B, K, F_dim)
    # Deliberately create multi-track artist collisions AND padding slots (-1)
    arts = torch.randint(0, 7, (B, K), dtype=torch.long)
    arts[:, -3:] = -1
    vm = arts >= 0
    ht = torch.randn(B, L_h, D_h)
    hm = torch.ones(B, L_h, dtype=torch.bool)
    hm[:, -2:] = False

    with torch.no_grad():
        out_base = model(x, cand_arts=arts, valid_mask=vm, hist_tokens=ht, hist_mask=hm)

        # Candidate permutation equivariance
        perm = torch.randperm(K)
        out_perm = model(
            x[:, perm],
            cand_arts=arts[:, perm],
            valid_mask=vm[:, perm],
            hist_tokens=ht,
            hist_mask=hm,
        )
        max_diff = float((out_perm - out_base[:, perm]).abs().max().item())
        assert max_diff < 1e-5, f"permutation equivariance violated (n_inducing={n_inducing}): diff={max_diff}"

        # History token permutation invariance
        h_perm = torch.randperm(L_h)
        out_hperm = model(
            x,
            cand_arts=arts,
            valid_mask=vm,
            hist_tokens=ht[:, h_perm],
            hist_mask=hm[:, h_perm],
        )
        h_diff = float((out_hperm - out_base).abs().max().item())
        assert h_diff < 1e-5, f"history invariance violated: diff={h_diff}"


def test_setrank_listwise_drpo_gradient_sanity_and_neural_health() -> None:
    torch.manual_seed(7)
    B, K, F_dim, L_h, D_h = 6, 32, len(STAGE2_V4_FEATURE_NAMES), 8, 12
    model = V4SetRankVerifier(
        F_dim, d_model=32, n_heads=4, n_layers=2, n_inducing=8, use_artist_peers=True, hist_dim=D_h,
    )
    model.train()

    x = torch.randn(B, K, F_dim)
    # Include multi-track artist collisions so same-artist peer branches receive gradients
    arts = torch.randint(0, 8, (B, K), dtype=torch.long)
    vm = torch.ones(B, K, dtype=torch.bool)
    ht = torch.randn(B, L_h, D_h)
    hm = torch.ones(B, L_h, dtype=torch.bool)
    pa = torch.randn(B, K)
    y = torch.zeros(B, K)
    y[:, :4] = torch.tensor([3.0, 2.0, 1.0, 1.0])

    logits = model(x, cand_arts=arts, valid_mask=vm, hist_tokens=ht, hist_mask=hm)
    loss = v4_cap_feasible_listwise_loss(
        logits, y, arts, valid_mask=vm, pure_audio=pa, cap=2,
        listnet_weight=0.35, lambdarank_weight=0.45, drpo_weight=0.20,
    )
    assert torch.isfinite(loss)
    loss.backward()

    # Gate 4 (`assert_neural_health`): < 5% dead gradients, zero NaN/Inf grads!
    health = assert_neural_health(model, max_dead_grad_frac=0.05)
    assert health["passed"] is True
    assert health["dead_elem_frac"] < 0.05

    # Exact gradient direction sanity on DRPO smooth NDCG + cap-feasible loss:
    # Positive ranked below negative MUST receive negative d(loss)/d(logit) (pushed UP)!
    raw_logits = torch.tensor([[-0.5, 1.0, 0.8, 0.5, 0.2, 0.0]], requires_grad=True)
    y_dir = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    arts_dir = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long)
    l_drpo = drpo_smooth_ndcg_loss(raw_logits, y_dir, arts_dir, cap=2, tau=0.5)
    l_drpo.backward()
    assert raw_logits.grad is not None
    assert float(raw_logits.grad[0, 0].item()) < -1e-2, "positive logit must be pushed UP"
    assert float(raw_logits.grad[0, 1].item()) > 1e-3, "higher-scoring negative must be pushed DOWN"

    # Cap-2 gradient conservation: a 3rd positive of the same artist with lower logit gets 0 DRPO push
    l_cap = torch.tensor([[2.0, 1.8, 0.5, 1.0, 0.9, 0.8]], requires_grad=True)
    y_cap = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    arts_cap = torch.tensor([[7, 7, 7, 1, 2, 3]], dtype=torch.long)
    loss_cap = drpo_smooth_ndcg_loss(l_cap, y_cap, arts_cap, cap=2, tau=0.5)
    loss_cap.backward()
    assert l_cap.grad is not None
    # The 3rd positive (index 2, capped out under cap=2) must NOT be pulled upward by DRPO!
    assert float(l_cap.grad[0, 2].item()) >= 0.0


def test_setrank_adversarial_mutants_noise_nan_and_training_parity() -> None:
    rng = np.random.default_rng(31)
    F_dim = len(STAGE2_V4_FEATURE_NAMES)
    model = V4SetRankVerifier(F_dim, d_model=24, n_heads=4, n_layers=1, n_inducing=8)

    # Mutant 1: NaN / Inf inputs MUST fail closed everywhere!
    x_nan = torch.randn(2, 10, F_dim)
    x_nan[0, 3, 0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        model(x_nan)

    logits_inf = torch.randn(2, 10)
    logits_inf[1, 2] = float("inf")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        v4_cap_feasible_listwise_loss(logits_inf, torch.ones(2, 10))

    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        drpo_smooth_ndcg_loss(logits_inf, torch.ones(2, 10))

    # Mutant 2: Gaussian noise -> AUC ~ 0.50 & NDCG at chance!
    U_n, K_n = 40, 200
    X_noise = rng.standard_normal((U_n, K_n, F_dim)).astype(np.float32)
    A_noise = rng.integers(0, 60, size=(U_n, K_n), dtype=np.int64)
    Y_noise = np.zeros((U_n, K_n), dtype=np.float32)
    for u in range(U_n):
        Y_noise[u, rng.choice(K_n, size=3, replace=False)] = 1.0

    # Verify training-mode parity & deterministic eval output
    model.train()
    assert model.training is True
    preds_1 = predict_v4_setrank(model, X_noise, cand_arts=A_noise)
    assert model.training is True  # restored prior mode
    preds_2 = predict_v4_setrank(model, X_noise, cand_arts=A_noise)
    assert np.array_equal(preds_1, preds_2)

    aucs = [fast_roc_auc(preds_1[u], Y_noise[u] > 0) for u in range(U_n)]
    mean_auc = float(np.mean(aucs))
    assert 0.42 <= mean_auc <= 0.58, f"Gaussian noise AUC out of chance band: {mean_auc:.4f}"

    # Mutant 3: Structured signal task beats Stage-1 baseline AND label-shuffle null (Gate 3)
    U_tr, U_va, K_s = 64, 32, 40
    X_all = rng.standard_normal((U_tr + U_va, K_s, F_dim)).astype(np.float32)
    A_all = rng.integers(0, 15, size=(U_tr + U_va, K_s), dtype=np.int64)
    # True relevance combines Stage-1 (col 0) + nonlinear interaction of pure audio (col 4) & vocal (col 13)
    true_u = 0.25 * X_all[:, :, 0] + 1.4 * X_all[:, :, 4] + 1.1 * (X_all[:, :, 5] * np.tanh(X_all[:, :, 13]))
    Y_all = np.zeros((U_tr + U_va, K_s), dtype=np.float32)
    for u in range(U_tr + U_va):
        top_pos = np.argsort(-true_u[u])[:4]
        Y_all[u, top_pos] = np.array([3.0, 2.0, 1.0, 1.0], dtype=np.float32)
    PA_all = X_all[:, :, 4].copy()

    plugin = Stage2V4Plugin(
        "v4_setrank_test",
        V4SetRankVerifier(F_dim, d_model=24, n_heads=4, n_layers=1, n_inducing=8, dropout=0.05),
        train_cfg=Stage2V4TrainConfig(epochs=10, batch_size=32, lr=4e-3, patience=5, cf_dropout_prob=0.25, seed=7),
        feature_names=STAGE2_V4_FEATURE_NAMES,
    )
    plugin.fit({
        "X_tr": X_all[:U_tr],
        "y_tr": Y_all[:U_tr],
        "cand_arts_tr": A_all[:U_tr],
        "pure_aud_tr": PA_all[:U_tr],
        "X_val": X_all[U_tr:],
        "y_val": Y_all[U_tr:],
        "cand_arts_val": A_all[U_tr:],
    })
    eval_ctx = {"X": X_all[U_tr:], "cand_arts": A_all[U_tr:]}
    sc_v4 = plugin.score(eval_ctx)
    lat = plugin.latency_ms(eval_ctx)
    assert lat > 0.0 and np.isfinite(lat)

    def _ndcg20(sc_mat: np.ndarray, y_mat: np.ndarray) -> float:
        sel = np.argsort(-sc_mat, axis=1)[:, :20]
        return compute_cap_aware_metrics(sel, y_mat, A_all[U_tr:], top_k=20, max_per_artist=20)["ndcg_at_k"]

    cand_nd = _ndcg20(sc_v4, Y_all[U_tr:])
    base_nd = _ndcg20(X_all[U_tr:, :, 0], Y_all[U_tr:])
    null_nds = [_ndcg20(sc_v4, Y_all[U_tr:][:, rng.permutation(K_s)]) for _ in range(5)]
    gate3 = assert_beats_placebo_and_null(
        candidate_score=cand_nd,
        baseline_score=base_nd,
        null_scores=null_nds,
        min_delta=0.05,
    )
    assert gate3["passed"] is True


# ---------------------------------------------------------------------------
# (c) Cap-2-Aware Reranker Strictly Beats Greedy `cap=2` Eviction
# ---------------------------------------------------------------------------


def test_cap2_aware_rerank_beats_greedy_on_remaster_and_artist_collisions() -> None:
    # Scenario 1: Exact multi-track artist collision with remaster clone consuming slot 2 under greedy cap=2!
    # Artist 0 has 4 tracks:
    #   pos 0: original hit (score 5.0, emb=[1, 0, 0, 0])
    #   pos 1: 2012 Remaster acoustic clone of pos 0 (score 4.9, emb=[0.999, 0.04, 0, 0], miss!)
    #   pos 2: distinct song by Artist 0 (score 4.4, emb=[0, 1, 0, 0], HIT! high pure audio)
    #   pos 3: filler track by Artist 0 (score 3.0, emb=[0, 0, 1, 0], miss)
    # Plus 20 distinct other artists with descending scores 4.2..1.0.
    M = 24
    scores = np.zeros(M, dtype=np.float32)
    pure_aud = np.zeros(M, dtype=np.float32)
    arts = np.zeros(M, dtype=np.int64)
    y = np.zeros(M, dtype=np.float32)
    emb = np.zeros((M, 4), dtype=np.float32)
    titles = [f"Track {i}" for i in range(M)]
    artist_names = [f"Artist {i}" for i in range(M)]

    scores[:4] = [5.0, 4.9, 4.4, 3.0]
    pure_aud[:4] = [4.8, 4.2, 5.2, 2.5]
    arts[:4] = 0
    y[:4] = [3.0, 0.0, 3.0, 0.0]
    emb[0] = [1.0, 0.0, 0.0, 0.0]
    emb[1] = [0.999, 0.044, 0.0, 0.0]  # cos > 0.99 clone!
    emb[2] = [0.0, 1.0, 0.0, 0.0]      # distinct facet!
    emb[3] = [0.0, 0.0, 1.0, 0.0]
    titles[0] = "Starman"
    titles[1] = "Starman - 2012 Remaster"
    titles[2] = "Moonage Daydream"
    titles[3] = "Soul Love"
    for i in range(4):
        artist_names[i] = "David Bowie"

    for i in range(4, M):
        scores[i] = 4.2 - 0.15 * (i - 4)
        pure_aud[i] = scores[i]
        arts[i] = i
        emb[i] = [0.0, 0.0, 0.0, 1.0]
        if i == 10:
            y[i] = 1.0

    sel_cap, eff_sc = rerank_cap_aware_single(
        scores,
        arts,
        pure_audio_scores=pure_aud,
        cand_emb=emb,
        artists_str=artist_names,
        titles_str=titles,
        cfg=CapAwareRerankConfig(top_k=10, max_per_artist=2, soft_artist_decay=0.15),
    )
    assert 0 in sel_cap and 2 in sel_cap, "distinct Artist-0 hit (pos 2) must be kept!"
    assert 1 not in sel_cap, "remaster clone (pos 1) must be suppressed!"
    assert np.all(np.isfinite(eff_sc))

    # Scenario 2: Batched benchmark (40 users) with correlated false-positive artist clusters +
    # within-artist remaster/clone collisions where greedy cap=2 evicts genuine hits!
    rng = np.random.default_rng(123)
    U, K_pool, D = 40, 80, 16
    S_b = np.zeros((U, K_pool), dtype=np.float32)
    PA_b = np.zeros((U, K_pool), dtype=np.float32)
    A_b = np.zeros((U, K_pool), dtype=np.int64)
    Y_b = np.zeros((U, K_pool), dtype=np.float32)
    E_b = np.zeros((U, K_pool, D), dtype=np.float32)

    for u in range(U):
        # 12 noisy false-positive artists each with 3 tracks (2 correlated high-score clones + 1 filler)
        # that greedily consume 2 slots each (24 slots!), pushing true 1st-slot hits past Top-20!
        pos = 0
        for a in range(12):
            base_v = rng.standard_normal(D).astype(np.float32)
            base_v /= np.linalg.norm(base_v) + 1e-8
            base_sc = 2.6 - 0.07 * a + rng.normal(0.0, 0.03)
            for j in range(3):
                A_b[u, pos] = a
                S_b[u, pos] = base_sc - 0.02 * j
                PA_b[u, pos] = base_sc - 0.4 * j
                # Track 0 & 1 are near-clones (cos > 0.98); Track 2 is distinct filler
                noise = 0.02 if j < 2 else 0.8
                v = base_v + noise * rng.standard_normal(D).astype(np.float32)
                E_b[u, pos] = v / (np.linalg.norm(v) + 1e-8)
                Y_b[u, pos] = 0.0
                pos += 1

        # 8 multi-track TRUE hit artists where track 0 is a hit, track 1 is a clone miss, and
        # track 2 is a distinct HIT with strong pure-audio superiority!
        for k_i in range(8):
            a = 12 + k_i
            v1 = rng.standard_normal(D).astype(np.float32)
            v1 /= np.linalg.norm(v1) + 1e-8
            v2 = rng.standard_normal(D).astype(np.float32)
            v2 /= np.linalg.norm(v2) + 1e-8
            s_hi = 1.95 - 0.04 * k_i
            # track 0: hit
            A_b[u, pos], S_b[u, pos], PA_b[u, pos], Y_b[u, pos], E_b[u, pos] = a, s_hi, s_hi + 0.5, 2.0, v1
            pos += 1
            # track 1: clone miss slightly higher Stage-1 than track 2
            v_cl = v1 + 0.015 * rng.standard_normal(D).astype(np.float32)
            v_cl /= np.linalg.norm(v_cl) + 1e-8
            A_b[u, pos], S_b[u, pos], PA_b[u, pos], Y_b[u, pos], E_b[u, pos] = a, s_hi - 0.05, s_hi - 0.4, 0.0, v_cl
            pos += 1
            # track 2: distinct hit with strong pure audio
            A_b[u, pos], S_b[u, pos], PA_b[u, pos], Y_b[u, pos], E_b[u, pos] = a, s_hi - 0.12, s_hi + 1.2, 2.0, v2
            pos += 1

        # Remaining distinct singleton artists (including several true hits just below the FP wall)
        while pos < K_pool:
            a = 100 + pos
            A_b[u, pos] = a
            is_hit = pos < 66
            S_b[u, pos] = (1.75 if is_hit else 0.5) + rng.normal(0.0, 0.08)
            PA_b[u, pos] = S_b[u, pos]
            Y_b[u, pos] = 1.0 if is_hit else 0.0
            v = rng.standard_normal(D).astype(np.float32)
            E_b[u, pos] = v / (np.linalg.norm(v) + 1e-8)
            pos += 1

    cmp = compare_against_greedy_cap2(
        S_b,
        Y_b,
        A_b,
        pure_audio_scores=PA_b,
        cand_emb=E_b,
        cfg=CapAwareRerankConfig(
            top_k=20,
            max_per_artist=2,
            soft_artist_decay=0.55,
            within_art_audio_boost=0.35,
            within_art_diversity_weight=0.35,
            hard_dup_cos_thresh=0.94,
        ),
    )
    assert cmp["cap_aware"]["cap_violations"] == 0.0
    assert cmp["cap_aware"]["max_tracks_per_artist"] <= 2.0
    assert cmp["delta_ndcg_bps"] > 500.0, f"expected cap-aware to strictly beat greedy cap=2, got {cmp}"
    assert cmp["delta_cap_feasible_ndcg_bps"] > 500.0
    assert cmp["delta_unique_artists"] > 0.0

    # Fail closed on non-finite score input
    bad_s = scores.copy()
    bad_s[0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        rerank_cap_aware_single(bad_s, arts)


# ---------------------------------------------------------------------------
# (d) Ridge Posterior Uncertainty Fixes `light_25_40` vs `heavy_201p` Inversion
# ---------------------------------------------------------------------------


def test_bilevel_ridge_posterior_fixes_cross_user_calibration_inversion() -> None:
    """Prove `zscore_rows` inverts `light_25_40` vs `heavy_201p` and Ridge `BayesCal` fixes it."""
    rng = np.random.default_rng(2026)
    # Create 40 latent sonic scenes so light users concentrate narrowly (1/40 = 2.5% of catalog ->
    # high kurtosis & inflated top1_z) while heavy users span 12/40 = 30% of catalog (broad bulk std
    # -> lower top1_z despite much higher P@1), reproducing exact bench_p6 FM-7 physics!
    N, D = 1600, 96
    arts = np.repeat(np.arange(320, dtype=np.int64), 5)
    n_scenes = 40
    scene_centers = rng.standard_normal((n_scenes, D)).astype(np.float32)
    scene_centers /= np.linalg.norm(scene_centers, axis=1, keepdims=True) + 1e-8
    track_scene = np.arange(N) % n_scenes
    emb = 0.84 * scene_centers[track_scene] + 0.54 * rng.standard_normal((N, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8

    # Generate 160 users across all 4 canonical history-length buckets (80 train / 80 eval)
    bucket_lengths = (
        [int(x) for x in rng.integers(25, 40, size=40)]
        + [int(x) for x in rng.integers(45, 88, size=40)]
        + [int(x) for x in rng.integers(95, 195, size=40)]
        + [int(x) for x in rng.integers(205, 290, size=40)]
    )
    U_tot = len(bucket_lengths)
    K_cand = 320

    user_items: list[tuple[np.ndarray, np.ndarray]] = []
    cand_lists: list[np.ndarray] = []
    Y_cand = np.zeros((U_tot, K_cand), dtype=np.float32)
    user_entropies = np.zeros(U_tot, dtype=np.float32)

    for u, L in enumerate(bucket_lengths):
        base_s = int(u % n_scenes)
        all_a = np.arange(320)
        rng.shuffle(all_a)
        seen_a = set(all_a[:220].tolist())
        seen_mask = np.array([int(a) in seen_a for a in arts], dtype=bool)

        if L <= 40:
            u_scenes = [base_s]
            hit_prob = 0.15
        elif L <= 90:
            u_scenes = [(base_s + k) % n_scenes for k in range(3)]
            hit_prob = 0.40
        elif L <= 200:
            u_scenes = [(base_s + k) % n_scenes for k in range(6)]
            hit_prob = 0.65
        else:
            u_scenes = [(base_s + k) % n_scenes for k in range(12)]
            hit_prob = 0.90

        in_sc = np.isin(track_scene, u_scenes)
        sig_pool = np.flatnonzero(seen_mask & in_sc)
        noi_pool = np.flatnonzero(seen_mask & (~in_sc))
        n_sig = min(int(0.80 * L), len(sig_pool))
        n_noi = min(L - n_sig, len(noi_pool))
        tr_sig = rng.choice(sig_pool, size=n_sig, replace=False)
        tr_noi = rng.choice(noi_pool, size=n_noi, replace=False)
        tr_idx = np.concatenate([tr_sig, tr_noi]).astype(np.int64)
        tr_y = rng.uniform(1.0, 2.5, size=len(tr_idx)).astype(np.float32)
        user_items.append((tr_idx, tr_y))

        h_m = emb[tr_idx].mean(axis=0)
        h_m /= np.linalg.norm(h_m) + 1e-8
        user_entropies[u] = float(1.0 - np.mean(emb[tr_idx] @ h_m))

        unseen_pool = np.flatnonzero(~seen_mask)
        cands = rng.choice(unseen_pool, size=K_cand, replace=False).astype(np.int64)
        cand_in_sc = np.isin(track_scene[cands], u_scenes)
        y_u = np.where(cand_in_sc & (rng.random(K_cand) < hit_prob), 1.0, 0.0).astype(np.float32)
        cand_lists.append(cands)
        Y_cand[u] = y_u

    ulens = np.asarray(bucket_lengths, dtype=np.float32)
    res = solve_bilevel_ridge_with_posterior(
        emb,
        user_items,
        cand_lists,
        arts,
        cfg=BiLevelRidgeConfig(lam=10.0, bg=3.0, adaptive_shrinkage=True, tau0_sq=0.01, var_scale=1.0),
    )

    # Verify core Bayesian physics: light_25_40 has STRICTLY larger epistemic variance than heavy_201p!
    light_m = ulens <= 40
    heavy_m = ulens >= 201
    assert float(res["epist_var"][light_m].mean()) > 2.5 * float(res["epist_var"][heavy_m].mean())
    assert float(res["eff_df"][heavy_m].mean()) > float(res["eff_df"][light_m].mean())

    # Split strictly disjoint train (even indices) vs eval (odd indices) users across all 4 buckets
    tr_u = np.arange(0, U_tot, 2)
    ev_u = np.arange(1, U_tot, 2)

    z_sc = zscore_rows(res["raw_scores"])
    cal_z = evaluate_cross_user_calibration(z_sc[ev_u], Y_cand[ev_u], ulens[ev_u], is_probability=False)
    # Naive zscore_rows must exhibit the FM-7 cross-user inversion (light top1_z > heavy top1_z, negative Spearman!)
    assert cal_z["buckets"]["light_25_40"]["mean_top1_score"] > cal_z["buckets"]["heavy_201p"]["mean_top1_score"]
    assert cal_z["buckets"]["heavy_201p"]["empirical_p1"] > cal_z["buckets"]["light_25_40"]["empirical_p1"]
    assert cal_z["bucket_spearman_top1_vs_p1"] < 0.0, f"expected zscore inversion, got {cal_z}"

    # 1. Zero-training analytical Bayesian probit score fixes the inversion!
    p_probit = bayescal_probit_scores(
        res["raw_scores"], res["post_std"] ** 2, bg_mean=res["bg_mean"], tau0_sq=0.01, kappa=1.0,
    )
    cal_probit = evaluate_cross_user_calibration(p_probit[ev_u], Y_cand[ev_u], ulens[ev_u], is_probability=True)
    assert cal_probit["buckets"]["heavy_201p"]["mean_top1_score"] > cal_probit["buckets"]["light_25_40"]["mean_top1_score"]
    assert cal_probit["bucket_spearman_top1_vs_p1"] >= 0.80

    # 2. InductivePosteriorCalibrator fit strictly on disjoint `tr_u` fixes inversion & calibrates probs!
    calibrator = InductivePosteriorCalibrator.fit(
        z_sc[tr_u], res["bayes_t"][tr_u], res["post_std"][tr_u], ulens[tr_u], Y_cand[tr_u],
        user_entropies=user_entropies[tr_u], balance_length_buckets=True,
    )
    p_cal = calibrator.predict_proba(
        z_sc[ev_u], res["bayes_t"][ev_u], res["post_std"][ev_u], ulens[ev_u],
        user_entropies=user_entropies[ev_u],
    )
    cal_ind = evaluate_cross_user_calibration(p_cal, Y_cand[ev_u], ulens[ev_u], is_probability=True)
    assert cal_ind["buckets"]["heavy_201p"]["mean_top1_score"] > cal_ind["buckets"]["light_25_40"]["mean_top1_score"]
    assert cal_ind["bucket_spearman_top1_vs_p1"] >= 0.80
    assert cal_ind["user_spearman_top1_vs_p1"] > 0.20
    assert cal_ind["top1_ece"] < 0.25

    # Gate 1 (`assert_zero_leakage`) on calibrator fit: corrupting held-out eval users produces 0.0 diff!
    held_u_mask = np.zeros(U_tot, dtype=bool)
    held_u_mask[ev_u] = True

    def _fit_cal_only_tr(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        c = InductivePosteriorCalibrator.fit(
            d["z"][~held_u_mask], d["bt"][~held_u_mask], d["ps"][~held_u_mask],
            d["ul"][~held_u_mask], d["y"][~held_u_mask], balance_length_buckets=True,
        )
        return {"coef": c.coef, "intercept": np.array([c.intercept]), "mu": c.feat_mean, "sd": c.feat_std}

    gate1_cal = assert_zero_leakage(
        _fit_cal_only_tr,
        {"z": z_sc, "bt": res["bayes_t"], "ps": res["post_std"], "ul": ulens, "y": Y_cand},
        held_u_mask,
        atol=0.0,
    )
    assert gate1_cal["passed"] is True


def test_multiaspect_bilevel_ridge_preserves_snr_without_l2_norm_collapse() -> None:
    rng = np.random.default_rng(55)
    N, D = 320, 96
    arts = np.arange(N, dtype=np.int64)
    # Signal aspect: clean 8-scene geometry; Noise aspect: pure isotropic Gaussian noise
    n_sc = 8
    c_sig = rng.standard_normal((n_sc, D)).astype(np.float32)
    c_sig /= np.linalg.norm(c_sig, axis=1, keepdims=True)
    cls_id = np.arange(N) % n_sc
    E_sig = 0.85 * c_sig[cls_id] + (0.52 / np.sqrt(D)) * rng.standard_normal((N, D)).astype(np.float32)
    E_sig /= np.linalg.norm(E_sig, axis=1, keepdims=True) + 1e-8
    E_noi = rng.standard_normal((N, D)).astype(np.float32)
    E_noi /= np.linalg.norm(E_noi, axis=1, keepdims=True) + 1e-8

    tr_idx = np.flatnonzero(cls_id == 0)[:20]
    cands = np.setdiff1d(np.arange(N, dtype=np.int64), tr_idx)
    user_items = [(tr_idx, np.ones(len(tr_idx), dtype=np.float32))]

    ma = solve_multiaspect_bilevel_ridge(
        {"signal": E_sig, "noise": E_noi},
        user_items,
        [cands],
        arts,
        aspect_weights={"signal": 0.5, "noise": 0.5},
    )
    # Without blind L2-normalization, signal aspect keeps higher weight norm AND much larger
    # class separation SNR than isotropic noise aspect!
    pos_m = cls_id[cands] == 0
    w_sig_norm = float(np.linalg.norm(ma["per_aspect"]["signal"]["weights"][0]))
    w_noi_norm = float(np.linalg.norm(ma["per_aspect"]["noise"]["weights"][0]))
    sc_sig = ma["per_aspect"]["signal"]["raw_scores"][0]
    sc_noi = ma["per_aspect"]["noise"]["raw_scores"][0]
    gap_sig = float(sc_sig[pos_m].mean() - sc_sig[~pos_m].mean())
    gap_noi = abs(float(sc_noi[pos_m].mean() - sc_noi[~pos_m].mean()))
    assert w_sig_norm > w_noi_norm
    assert gap_sig > 5.0 * max(gap_noi, 1e-4)
    auc_ma = fast_roc_auc(ma["bayes_t"][0], pos_m)
    assert auc_ma > 0.95


# ---------------------------------------------------------------------------
# (e) Read-Only (`?mode=ro`) Real-Data Smoke Check on Local Dev Caches
# ---------------------------------------------------------------------------


def test_readonly_real_data_dev_smoke() -> None:
    """Fast read-only (`?mode=ro`) smoke probe on a tiny real dev slice (NEVER `final_test`)."""
    data_dir = resolve_data_dir()
    db_path = data_dir / "bench_p6" / "corpus.sqlite"
    s2_path = data_dir / "phase8_wave2" / "p6_s2_cache.npz"
    if not (db_path.is_file() and s2_path.is_file()):
        pytest.skip("local read-only dev caches not present")

    # 1. Read-only SQLite probe (`?mode=ro` strictly) for real canonical artist IDs
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT DISTINCT deezer_artist_id FROM catalog_tracks WHERE deezer_artist_id IS NOT NULL LIMIT 100"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) >= 20
    # Construct real-artist track slice and verify OOF fold disjointness
    real_arts = np.repeat(np.array([int(r[0]) for r in rows[:40]], dtype=np.int64), 3)
    split = make_artist_disjoint_folds(real_arts, n_folds=5, seed=2026)
    assert split.verify_artist_disjointness(real_arts)["cross_fold_artist_overlaps"] == 0

    # 2. Tiny 24-user read-only dev slice from `p6_s2_cache.npz` (`X_val` / `Y_val`, NEVER final_test!)
    with np.load(s2_path, allow_pickle=False) as z:
        X_sub = np.asarray(z["X_val"][:24], dtype=np.float32)
        A_sub = np.asarray(z["A_val"][:24], dtype=np.int64)
        PA_sub = np.asarray(z["PA_val"][:24], dtype=np.float32)
        Y_sub = np.asarray(z["Y_val"][:24], dtype=np.float32)

    # SetRank verifier smoke + finite outputs
    model = V4SetRankVerifier(X_sub.shape[-1], d_model=24, n_heads=4, n_layers=1, n_inducing=8)
    preds = predict_v4_setrank(model, X_sub, cand_arts=A_sub)
    assert preds.shape == (24, 500)
    assert np.all(np.isfinite(preds))

    # Cap-2-aware rerank smoke + zero cap violations
    sel, eff = rerank_cap_aware_batch(
        X_sub[:, :, 0], A_sub, pure_audio_scores=PA_sub, cfg=CapAwareRerankConfig(top_k=20, max_per_artist=2),
    )
    m = compute_cap_aware_metrics(sel, Y_sub, A_sub, top_k=20, max_per_artist=2)
    assert m["cap_violations"] == 0.0
    assert m["max_tracks_per_artist"] <= 2.0
    assert np.all(np.isfinite(eff))

    # Gate 2 depth-variance check on flat synthetic catalog with Stage-2 outputs
    rng = np.random.default_rng(77)
    N_g = 300
    g_arts = np.concatenate([np.arange(100, dtype=np.int64), np.repeat(np.arange(100, 110, dtype=np.int64), 20)])
    g_sc = rng.standard_normal((16, N_g)).astype(np.float32)
    g2 = assert_depth_variance_flat(g_sc, g_arts, max_ratio=1.25)
    assert g2["passed"] is True
