"""Mechanical ML bug-gate invariant tests for Phase 8 Wave 1 (master b0acce7).

Verifies both classes of silent ML bugs:
  1. Zero-leakage invariance: corrupting/permuting held-out artists changes train outputs by 0.0.
  2. Shuffled-target null tests: randomizing targets drops RidgeRank, GloPMLP500, and Spherical
     Steering to chance (~0.50 AUC / uniform weights).
  3. 1-batch overfit and gradient-flow health for InductiveLowRankCFProjector and GloPMLP500.
  4. Strict xfail(strict=True) executable reproducers for confirmed Wave-1 bugs (FEASE c0=0 leak,
     A02b 1.5-Entmax dead gradients, A28b XViewRank cell-0 sampling bias, A04a CF-dropout unmasked
     CF proxies, A04b 2-track artist swap degeneracy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.bench.external_lb_cf import (
    build_external_rdlae_fease_cf_pairs_and_svd,
    compute_exposure_background_gram,
    fit_debiased_taste_precision,
)
from eigenrhythm.model.phase8_wave1 import (
    WAVE1_CF_FEATURE_INDICES,
    WAVE1_S2_CLEAN_FEATURES,
    AnchorBankDBSN,
    GloPMLP500,
    InductiveLowRankCFProjector,
    XViewRankFuser,
    _entmax15,
    cap_feasible_lambdarank_loss,
    decoupled_within_artist_pick,
    measure_hubness_stats,
    predict_glop_mlp500,
    spherical_steer_skip,
    train_glop_mlp500,
    train_inductive_cf_projector,
)


def _make_ext_npz_pair_corrupt_held(
    clean_path: Path,
    corrupt_path: Path,
    *,
    n_tracks: int = 80,
    n_artists: int = 20,
    n_users: int = 140,
    excl_artists: set[int] | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, set[int], np.ndarray]:
    """Create two external LB NPZs identical on allowed artists but wildly corrupted on held artists."""
    rng = np.random.default_rng(seed)
    arts = np.arange(n_tracks, dtype=np.int32) % n_artists
    excl_a = excl_artists if excl_artists is not None else {0, 5, 11}
    held_m = np.isin(arts, list(excl_a))

    t_ptr1, t_idx1, t_cnt1 = [0], [], []
    a_ptr1, a_idx1, a_cnt1 = [0], [], []
    t_ptr2, t_idx2, t_cnt2 = [0], [], []
    a_ptr2, a_idx2, a_cnt2 = [0], [], []

    for u in range(n_users):
        scene = u % 4
        scene_tracks = np.where((arts % 4) == scene)[0]
        picks = np.sort(rng.choice(scene_tracks, size=10, replace=False))
        cnts = rng.integers(1, 6, size=len(picks))
        t_idx1.extend(picks.tolist())
        t_cnt1.extend(cnts.tolist())
        t_ptr1.append(len(t_idx1))

        ua = np.unique(arts[picks])
        ac = rng.integers(1, 6, size=len(ua))
        a_idx1.extend(ua.tolist())
        a_cnt1.extend(ac.tolist())
        a_ptr1.append(len(a_idx1))

        # Corrupt ONLY held-out artists/tracks while keeping allowed interactions bit-identical.
        keep_t = ~held_m[picks]
        held_extra = np.where(held_m)[0][rng.choice(int(held_m.sum()), size=6, replace=False)]
        p2_t = np.concatenate([picks[keep_t], held_extra])
        c2_t = np.concatenate([cnts[keep_t], np.full(len(held_extra), 777, dtype=cnts.dtype)])
        ord2 = np.argsort(p2_t)
        t_idx2.extend(p2_t[ord2].tolist())
        t_cnt2.extend(c2_t[ord2].tolist())
        t_ptr2.append(len(t_idx2))

        keep_a = ~np.isin(ua, list(excl_a))
        p2_a = np.concatenate([ua[keep_a], np.array(sorted(excl_a), dtype=ua.dtype)])
        c2_a = np.concatenate([ac[keep_a], np.full(len(excl_a), 777, dtype=ac.dtype)])
        ord2a = np.argsort(p2_a)
        a_idx2.extend(p2_a[ord2a].tolist())
        a_cnt2.extend(c2_a[ord2a].tolist())
        a_ptr2.append(len(a_idx2))

    meta_bytes = np.frombuffer(json.dumps({"n_tracks": n_tracks}).encode("utf-8"), dtype=np.uint8)
    for p, tp, ti, tc, ap, ai, ac in [
        (clean_path, t_ptr1, t_idx1, t_cnt1, a_ptr1, a_idx1, a_cnt1),
        (corrupt_path, t_ptr2, t_idx2, t_cnt2, a_ptr2, a_idx2, a_cnt2),
    ]:
        np.savez(
            p,
            t_ptr=np.array(tp, dtype=np.int64),
            t_idx=np.array(ti, dtype=np.int32),
            t_cnt=np.array(tc, dtype=np.int32),
            a_ptr=np.array(ap, dtype=np.int64),
            a_idx=np.array(ai, dtype=np.int32),
            a_cnt=np.array(ac, dtype=np.int32),
            track_artist_id=arts,
            meta_json=meta_bytes,
        )
    return arts.astype(np.int64), excl_a, held_m


def test_zero_leakage_deql_l3ae_artgraph_precision_gpop_and_projector(tmp_path: Path) -> None:
    """Corrupting held-out artists' listens and audio must produce 0.0 diff on allowed tracks."""
    p_clean = tmp_path / "clean.npz"
    p_corrupt = tmp_path / "corrupt.npz"
    arts, excl_a, held_m = _make_ext_npz_pair_corrupt_held(p_clean, p_corrupt, seed=7)

    rng = np.random.default_rng(7)
    aud = rng.standard_normal((80, 32)).astype(np.float32)
    aud /= np.linalg.norm(aud, axis=1, keepdims=True)
    aud_corrupt = aud.copy()
    aud_corrupt[held_m] = -aud_corrupt[held_m] * 5.0 + 3.0

    # 1. DEQL + L^3AE (l3ae_support_c0 > 0) + Artist Graph + Signed Negatives
    o1 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_clean,
        audio_side_features=aud,
        exclude_artist_ids=excl_a,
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
        neg_audio_priority_emb=aud,
        seed=7,
    )
    o2 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_corrupt,
        audio_side_features=aud_corrupt,
        exclude_artist_ids=excl_a,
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
        neg_audio_priority_emb=aud_corrupt,
        seed=7,
    )
    assert np.array_equal(o1["pairs"], o2["pairs"])
    assert float(np.max(np.abs(o1["weights"] - o2["weights"]))) < 1e-5
    assert np.array_equal(o1["neg_pairs"], o2["neg_pairs"])
    # SVD columns are unique up to +-1 sign flip under BLAS thread-order rounding.
    assert float(np.max(np.abs(o1["svd_target"] @ o1["svd_target"].T - o2["svd_target"] @ o2["svd_target"].T))) < 1e-4
    col_signs = np.where((o1["svd_target"] * o2["svd_target"]).sum(axis=0) >= 0.0, 1.0, -1.0).astype(np.float32)
    svd2_aligned = o2["svd_target"] * col_signs
    assert float(np.max(np.abs(o1["svd_target"] - svd2_aligned))) < 1e-4

    # 2. Debiased P_eb precision matrix
    p1 = fit_debiased_taste_precision(aud, p_clean, exclude_artist_ids=excl_a, n_clusters=4, seed=7)
    p2 = fit_debiased_taste_precision(aud_corrupt, p_corrupt, exclude_artist_ids=excl_a, n_clusters=4, seed=7)
    assert float(np.max(np.abs(p1 - p2))) < 1e-6

    # 3. Exposure background Gram G_pop with allow_mask
    pop1 = np.ones(80, dtype=np.float64)
    pop2 = pop1.copy()
    pop2[held_m] = 9999.0
    g1 = compute_exposure_background_gram(aud, pop1, eta=0.5, allow_mask=~held_m)
    g2 = compute_exposure_background_gram(aud_corrupt, pop2, eta=0.5, allow_mask=~held_m)
    assert float(np.max(np.abs(g1 - g2))) == 0.0

    # 4. InductiveLowRankCFProjector outputs on train tracks
    _, emb1, _ = train_inductive_cf_projector(
        [aud],
        o1["pairs"],
        o1["weights"],
        arts,
        neg_pairs=o1["neg_pairs"],
        neg_weights=o1["neg_weights"],
        svd_target=o1["svd_target"],
        svd_mask=o1["svd_mask"],
        proj_dim=32,
        rank=8,
        max_steps=25,
        batch_size=32,
        seed=7,
    )
    _, emb2, _ = train_inductive_cf_projector(
        [aud_corrupt],
        o2["pairs"],
        o2["weights"],
        arts,
        neg_pairs=o2["neg_pairs"],
        neg_weights=o2["neg_weights"],
        svd_target=svd2_aligned,
        svd_mask=o2["svd_mask"],
        proj_dim=32,
        rank=8,
        max_steps=25,
        batch_size=32,
        seed=7,
    )
    assert float(np.max(np.abs(emb1[~held_m] - emb2[~held_m]))) < 1e-5


def test_shuffled_target_null_ridgerank_glop_and_spherical_steering() -> None:
    """Shuffling targets must drive RidgeRank, GloPMLP500, and Spherical Steering to chance."""
    rng = np.random.default_rng(13)

    # 1. RidgeRank on random targets collapses to uniform or near-chance AUC (~0.50)
    U, N = 60, 120
    v1 = rng.standard_normal((U, N)).astype(np.float32)
    v2 = rng.standard_normal((U, N)).astype(np.float32)
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    null_tgts = [set(rng.choice(N, size=4, replace=False).tolist()) for _ in range(U)]
    fuser = XViewRankFuser.fit([v1[:40], v2[:40]], null_tgts[:40], pools[:40], k_overlap=20, k_sample=40, l2_reg=20.0)
    fused_te = fuser.fuse([v1[40:], v2[40:]], bonus_scale=0.0)
    aucs_rr = [
        fast_roc_auc(fused_te[i], np.isin(np.arange(N), list(null_tgts[40 + i])))
        for i in range(20)
    ]
    assert 0.35 <= float(np.mean(aucs_rr)) <= 0.65

    # 2. GloPMLP500 on random targets yields ~0.50 held-out AUC
    X_syn = rng.standard_normal((160, 40, 43)).astype(np.float32)
    Y_syn = np.zeros((160, 40), dtype=np.float32)
    for i in range(160):
        Y_syn[i, rng.choice(40, size=3, replace=False)] = 1.0
    A_syn = np.tile(np.arange(40, dtype=np.int64), (160, 1))
    m_null, _ = train_glop_mlp500(
        X_syn[:120],
        Y_syn[:120],
        A_syn[:120],
        X_val=X_syn[120:],
        y_val=Y_syn[120:],
        cand_arts_val=A_syn[120:],
        epochs=6,
        batch_size=32,
        seed=13,
    )
    p_null = predict_glop_mlp500(m_null, X_syn[120:])
    aucs_glop = [fast_roc_auc(p_null[i], Y_syn[120 + i] > 0) for i in range(40)]
    assert 0.38 <= float(np.mean(aucs_glop)) <= 0.62

    # 3. Spherical Steering 5-fold OOF on random binary labels yields ~0.50 AUC
    E = rng.standard_normal((200, 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    w_pos = rng.standard_normal(32).astype(np.float32)
    w_pos /= np.linalg.norm(w_pos)
    folds = rng.integers(0, 5, size=200)
    aucs_sp = []
    for _ in range(10):
        y_rand = rng.integers(0, 2, size=200).astype(bool)
        oof = np.zeros(200, dtype=np.float32)
        for fi in range(5):
            vm = folds == fi
            neg_e = E[(~vm) & (~y_rand)]
            w_st = spherical_steer_skip(w_pos, neg_e, strength=0.40)
            oof[vm] = E[vm] @ w_st
        aucs_sp.append(fast_roc_auc(oof, y_rand))
    assert 0.42 <= float(np.mean(aucs_sp)) <= 0.58


def test_one_batch_overfit_and_gradient_health_wave1_modules() -> None:
    """Both GloPMLP500 and InductiveLowRankCFProjector must cleanly overfit 1 batch with live grads."""
    torch.manual_seed(7)

    # 1. GloPMLP500 1-batch overfit
    B, K, F_dim = 12, 40, 43
    X = torch.randn(B, K, F_dim)
    Y = torch.zeros(B, K)
    Y[:, :3] = torch.tensor([3.0, 1.0, 1.0])
    A = torch.arange(K, dtype=torch.long).unsqueeze(0).expand(B, -1)
    glop = GloPMLP500(F_dim, hidden_dim=64, dropout=0.0)
    opt_g = torch.optim.AdamW(glop.parameters(), lr=5e-3)
    losses_g = []
    for step in range(25):
        logits = glop(X)
        loss = cap_feasible_lambdarank_loss(logits, Y, A, valid_mask=(A >= 0), cap=2)
        opt_g.zero_grad()
        loss.backward()
        if step == 1:
            for name, p in glop.named_parameters():
                assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"dead grad: {name}"
        opt_g.step()
        losses_g.append(float(loss.item()))
    assert losses_g[-1] < losses_g[0] - 0.5

    # 2. InductiveLowRankCFProjector 1-batch overfit on distinct paired views
    v1_a = torch.nn.functional.normalize(torch.randn(32, 48), dim=-1)
    v2_a = torch.nn.functional.normalize(torch.randn(32, 48), dim=-1)
    v1_b = torch.nn.functional.normalize(torch.randn(32, 48), dim=-1)
    v2_b = torch.nn.functional.normalize(torch.randn(32, 48), dim=-1)
    proj = InductiveLowRankCFProjector([48, 48], anchor_indices=(0, 1), proj_dim=48, rank=16, svd_dim=16, dropout=0.0)
    opt_p = torch.optim.AdamW(proj.parameters(), lr=5e-3)
    losses_p = []
    for step in range(30):
        za, za_pre = proj.forward_with_prenorm([v1_a, v2_a])
        zb, zb_pre = proj.forward_with_prenorm([v1_b, v2_b])
        sim = (za @ zb.T) * proj.logit_scale.exp().clamp(1.0, 30.0)
        tgt = torch.arange(32)
        loss = (
            torch.nn.functional.cross_entropy(sim, tgt)
            + 0.05 * torch.cat([za_pre.norm(dim=-1), zb_pre.norm(dim=-1)]).var(unbiased=False)
        )
        opt_p.zero_grad()
        loss.backward()
        if step == 1:
            for name, p in proj.named_parameters():
                if name in ("logit_bias", "svd_head.weight"):
                    continue
                assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"dead grad: {name}"
        opt_p.step()
        losses_p.append(float(loss.item()))
    assert losses_p[-1] < losses_p[0] - 0.5


def test_dbsn_self_masking_crushes_hubness_without_antihub_explosion() -> None:
    """AnchorBankDBSN with self-masking must reduce hubness without creating >10% antihubs."""
    rng = np.random.default_rng(19)
    X = rng.standard_normal((300, 32)).astype(np.float32)
    hub = np.ones(32, dtype=np.float32) / math.sqrt(32.0)
    X[:25] = X[:25] * 0.15 + hub[None, :]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    raw = measure_hubness_stats(X, k=10)
    db = AnchorBankDBSN.fit(X, n_anchors=150, tau=0.08, n_iters=12, seed=19)
    after = measure_hubness_stats(X, k=10, dbsn=db)
    assert after["max_hub"] < raw["max_hub"]
    assert after["antihub_pct"] < 10.0


@pytest.mark.xfail(
    strict=True,
    reason="Confirmed Wave-1 bug (external_lb_cf.py:924-930): FEASE with l3ae_support_c0=0.0 does not zero F_np[~allow_track]",
)
def test_bug_fease_c0_zero_leaks_held_artist_audio(tmp_path: Path) -> None:
    p_clean = tmp_path / "clean.npz"
    p_corrupt = tmp_path / "corrupt.npz"
    _, excl_a, held_m = _make_ext_npz_pair_corrupt_held(p_clean, p_corrupt, seed=7)
    rng = np.random.default_rng(7)
    aud = rng.standard_normal((80, 32)).astype(np.float32)
    aud /= np.linalg.norm(aud, axis=1, keepdims=True)
    aud_corrupt = aud.copy()
    aud_corrupt[held_m] = -aud_corrupt[held_m] * 5.0 + 3.0

    o1 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_clean, audio_side_features=aud, exclude_artist_ids=excl_a,
        ease_l2=10.0, deql_b=0.25, fease_gamma=0.25, l3ae_support_c0=0.0,
        use_artist_graph=False, woodbury_rank=16, top_k_per_track=10, svd_dim=16, seed=7,
    )
    o2 = build_external_rdlae_fease_cf_pairs_and_svd(
        p_corrupt, audio_side_features=aud_corrupt, exclude_artist_ids=excl_a,
        ease_l2=10.0, deql_b=0.25, fease_gamma=0.25, l3ae_support_c0=0.0,
        use_artist_graph=False, woodbury_rank=16, top_k_per_track=10, svd_dim=16, seed=7,
    )
    assert float(np.max(np.abs(o1["svd_target"] - o2["svd_target"]))) == 0.0


@pytest.mark.xfail(
    strict=True,
    reason="Confirmed Wave-1 false-kill bug (phase8_wave1.py:658): -log(entmax15(z)_y) has >50% zero gradients instead of Fenchel-Young loss",
)
def test_bug_a02b_entmax15_nll_dead_gradients() -> None:
    torch.manual_seed(7)
    B = 384
    za = torch.nn.functional.normalize(torch.randn(B, 384), dim=-1)
    zb = torch.nn.functional.normalize(0.40 * za + math.sqrt(1.0 - 0.16) * torch.randn(B, 384), dim=-1)
    sim = (za @ zb.T) * 14.0
    sim.requires_grad_(True)
    p = _entmax15(sim, dim=1)
    loss = -(p.diagonal().clamp(min=1e-6).log()).mean()
    loss.backward()
    zero_grad_frac = float((sim.grad.diagonal() == 0.0).float().mean().item())
    assert zero_grad_frac < 0.05


@pytest.mark.xfail(
    strict=True,
    reason="Confirmed Wave-1 false-kill bug (phase8_wave1.py:827-875): XViewRank cell-0 positive-only sampling biases all non-zero cells negative under null targets",
)
def test_bug_a28b_xviewrank_cell0_sampling_bias_under_null() -> None:
    rng = np.random.default_rng(7)
    U, N = 80, 600
    views = [rng.standard_normal((U, N)).astype(np.float32) for _ in range(4)]
    pools = [np.arange(N, dtype=np.int64) for _ in range(U)]
    null_tgts = [set(rng.choice(N, size=5, replace=False).tolist()) for _ in range(U)]
    fuser = XViewRankFuser.fit(views, null_tgts, pools, k_overlap=100, k_sample=150, l2_reg=50.0, bonus_shrink=50.0)
    # Under null random targets, overlap bonuses should be near 0.0, NOT uniformly negative!
    assert float(np.mean(fuser.overlap_bonus[1:])) > -0.05


@pytest.mark.xfail(
    strict=True,
    reason="Confirmed Wave-1 bug (phase8_wave1.py:1456): WAVE1_CF_FEATURE_INDICES omits post_t_stat_z (26) and stage1_gap_top1 (2), leaking CF through CF-dropout",
)
def test_bug_a04a_cf_dropout_masks_all_cf_derived_features() -> None:
    masked_names = {WAVE1_S2_CLEAN_FEATURES[i] for i in WAVE1_CF_FEATURE_INDICES}
    assert "post_t_stat_z" in masked_names
    assert "stage1_gap_top1" in masked_names
    assert "post_sigma_z" in masked_names


@pytest.mark.xfail(
    strict=True,
    reason="Confirmed Wave-1 bug (phase8_wave1.py:2094-2096): within-artist z-scoring of 2-track artists makes w_within_audio < 0.50 a mathematical no-op",
)
def test_bug_a04b_within_artist_two_track_zscore_degeneracy() -> None:
    disc = np.array([10.0, 9.99, 5.0, 4.0], dtype=np.float32)
    pure_aud = np.array([-5.0, +5.0, 0.0, 0.0], dtype=np.float32)
    arts = np.array([0, 0, 1, 2], dtype=np.int64)
    picked = decoupled_within_artist_pick(disc, pure_aud, np.arange(4), arts, top_k=2, max_per_artist=1, w_within_audio=0.35)
    # Track 1 has a +10.0 audio advantage vs only -0.01 discovery gap, yet cannot win for any w < 0.50!
    assert int(picked[0]) == 1
