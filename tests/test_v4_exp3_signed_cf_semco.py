"""CPU unit, gradient, XLA static-shape, zero-leakage & adversarial mutant tests for V4 Experiment 3.

Covers:
  1. Signed multi-hop bandpass CF (`external_lb_cf.py`: `neg_pairs`, `apply_bandpass_2hop_augmentation`)
     and conditional negative repulsion in `train_attentive_stats_cf_projector`.
  2. CF whitening (`whiten_with_eps_ratio`, `whiten_cf_embeddings`) and `P_eb` spectral power fix
     (`apply_precision_power`, `precision_condition_number`: `cond 98.5 -> 9.9`).
  3. `SEMCo` sparse alpha-entmax contrastive loss (`v4/semco_loss.py`): closed-form `entmax15`,
     15-iter static bisect, float64 `gradcheck`, `alpha -> 1.0` dense softmax convergence, exact
     zero-gradient sparsity on far negatives, `corrected_logq`, same-artist false-negative masking,
     per-positive hard-neg contrast, pre-L2 norm variance regularizer, bf16/static-shape XLA sanity,
     NaN/Inf fail-closed & padded-NaN safety, dead-grad health, and `ZeroLeakageBlocklist` guard.
  4. Real-data read-only (`?mode=ro`) smoke probe when local `data/` exists.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.bench.external_lb_cf import (
    apply_bandpass_2hop_augmentation,
    build_external_ease_cf_pairs_and_svd,
    build_external_rdlae_fease_cf_pairs_and_svd,
    fit_debiased_taste_precision,
    fit_external_taste_precision,
)
from eigenrhythm.bench.v2_inductive_eval import build_lb_rdlae_pairs_and_svd, fit_whiten_allow_only
from eigenrhythm.model.unified_v3 import train_attentive_stats_cf_projector
from eigenrhythm.model.whitening import (
    apply_precision_power,
    precision_condition_number,
    whiten_cf_embeddings,
    whiten_with_eps_ratio,
)
from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist as DataZeroLeakageBlocklist
from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist
from eigenrhythm.v4.semco_loss import (
    SEMCoContrastiveLoss,
    SEMCoLossConfig,
    build_same_artist_false_neg_mask,
    compute_per_positive_hard_neg_loss,
    compute_pre_l2_norm_var_loss,
    entmax15,
    entmax_alpha,
    entmax_bisect,
    entmax_fenchel_young_loss,
    verify_semco_batch_zero_leakage,
)


def _make_synthetic_ext_lb(tmp_path: Path, *, seed: int = 42, multi_source: bool = False) -> tuple[Path, np.ndarray]:
    """Create a realistic synthetic external LB `.npz` with 3 clusters so RDLAE produces both B>0 and B<0."""
    N, A = 90, 30
    track_artist_id = (np.arange(N, dtype=np.int32) % A)
    rng = np.random.default_rng(seed)

    t_ptrs = [0]
    t_idxs, t_cnts, t_srcs = [], [], []
    for u in range(180):
        # 3 scene clusters of 30 tracks each, plus occasional bridge users connecting clusters 0 & 1
        r = rng.random()
        if r < 0.30:
            pool = np.arange(0, 30)
        elif r < 0.60:
            pool = np.arange(30, 60)
        elif r < 0.90:
            pool = np.arange(60, 90)
        else:
            pool = np.concatenate([np.arange(0, 15), np.arange(30, 45)])
        k_u = int(rng.integers(5, 11))
        ts = np.sort(rng.choice(pool, size=k_u, replace=False)).astype(np.int32)
        t_idxs.append(ts)
        t_cnts.append(rng.integers(1, 5, size=len(ts), dtype=np.int32))
        t_ptrs.append(t_ptrs[-1] + len(ts))
        t_srcs.append(0 if u < 140 else 1)

    npz_p = tmp_path / ("ext_lb_w3.npz" if multi_source else "ext_lb_w2.npz")
    payload = dict(
        t_ptr=np.array(t_ptrs, dtype=np.int64),
        t_idx=np.concatenate(t_idxs),
        t_cnt=np.concatenate(t_cnts),
        track_artist_id=track_artist_id,
        meta_json=np.frombuffer(json.dumps({"synthetic": True, "zero_overlap_verified": True}).encode("utf-8"), dtype=np.uint8),
    )
    if multi_source:
        payload["t_source_id"] = np.array(t_srcs, dtype=np.int16)
    np.savez(npz_p, **payload)
    return npz_p, track_artist_id


# ---------------------------------------------------------------------------
# 1. Signed Multi-Hop Bandpass CF (`external_lb_cf.py` + `unified_v3.py`)
# ---------------------------------------------------------------------------


def test_apply_bandpass_2hop_exact_formula_and_artist_masking() -> None:
    """Verify `B^(2) = B + alpha * D^{-1/2} B^2 D^{-1/2}` matches exact algebra and masks same-artist / disallowed."""
    rng = np.random.default_rng(7)
    N = 16
    arts = np.arange(N, dtype=np.int64) // 2  # 8 artists, 2 tracks each
    allow = np.ones(N, dtype=bool)
    allow[14:] = False

    raw = rng.uniform(0.0, 1.0, size=(N, N)).astype(np.float32)
    B = 0.5 * (raw + raw.T)
    np.fill_diagonal(B, 0.0)
    B[arts[:, None] == arts[None, :]] = 0.0
    B[~allow, :] = 0.0
    B[:, ~allow] = 0.0

    # Reference formula directly in float64
    deg = B.astype(np.float64).sum(axis=1)
    inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    B64 = B.astype(np.float64)
    ref = B64 + 0.25 * ((inv_sqrt[:, None] * (B64 @ B64)) * inv_sqrt[None, :])
    np.fill_diagonal(ref, 0.0)
    ref[arts[:, None] == arts[None, :]] = 0.0
    ref[~allow, :] = 0.0
    ref[:, ~allow] = 0.0

    got = apply_bandpass_2hop_augmentation(B, alpha=0.25, allow_track=allow, track_artist_id=arts, chunk_rows=5)
    assert np.allclose(got, ref.astype(np.float32), atol=1e-5)
    assert np.all(np.diag(got) == 0.0)
    assert np.all(got[arts[:, None] == arts[None, :]] == 0.0)
    assert np.all(got[~allow, :] == 0.0) and np.all(got[:, ~allow] == 0.0)

    # Zero-leakage mutant: corrupting disallowed entries in B BEFORE calling must have 0.0 effect on allowed block
    B_mut = B.copy()
    B_mut[~allow, :] = 123.0
    B_mut[:, ~allow] = 123.0
    got_mut = apply_bandpass_2hop_augmentation(B_mut, alpha=0.25, allow_track=allow, track_artist_id=arts)
    assert np.allclose(got[np.ix_(allow, allow)], got_mut[np.ix_(allow, allow)], atol=0.0)

    # Fail closed on NaN / negative alpha
    B_nan = B.copy()
    B_nan[0, 3] = np.nan
    with pytest.raises(ValueError):
        apply_bandpass_2hop_augmentation(B_nan, alpha=0.25)
    with pytest.raises(ValueError):
        apply_bandpass_2hop_augmentation(B, alpha=-0.1)


@pytest.mark.parametrize("builder", ["ease", "rdlae", "w3"])
def test_signed_cf_and_bandpass_2hop_backward_compat_and_zero_leakage(tmp_path: Path, builder: str) -> None:
    """Opt-in signed B^- + 2-hop bandpass preserves legacy API, emits disjoint neg_pairs, and enforces zero leakage."""
    npz_p, arts = _make_synthetic_ext_lb(tmp_path, seed=19, multi_source=(builder == "w3"))
    excl_t = {0, 1, 2, 30, 31}
    excl_a = {3, 14}

    if builder == "ease":
        fn = build_external_ease_cf_pairs_and_svd
        kw = dict(ease_l2=5.0, top_k_per_track=12, svd_dim=16, seed=7)
    elif builder == "rdlae":
        fn = build_external_rdlae_fease_cf_pairs_and_svd
        kw = dict(ease_l2=5.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=12, svd_dim=16, seed=7)
    else:
        fn = build_lb_rdlae_pairs_and_svd
        kw = dict(ease_l2=5.0, prop_alpha=0.65, rdlae_xi=0.45, top_k_per_track=12, svd_dim=16, use_artist_graph=False, seed=7)

    # Legacy path: no neg_pairs key, exact backward compatibility
    base = fn(npz_p, exclude_track_ids=excl_t, exclude_artist_ids=excl_a, **kw)
    assert "neg_pairs" not in base
    assert "pos_pairs" not in base

    # Signed + 2-hop bandpass path
    signed = fn(
        npz_p,
        exclude_track_ids=excl_t,
        exclude_artist_ids=excl_a,
        preserve_negative_edges=True,
        neg_top_k_per_track=10,
        use_bandpass_2hop=True,
        bandpass_2hop_alpha=0.25,
        **kw,
    )
    assert "pos_pairs" in signed and "neg_pairs" in signed and "neg_weights" in signed
    assert np.array_equal(signed["pos_pairs"], signed["pairs"])
    assert len(signed["neg_pairs"]) > 0, f"{builder} expected negative conditional edges (B_ij < 0)"
    assert np.all(signed["neg_weights"] > 0.0) and np.all(np.isfinite(signed["neg_weights"]))

    # Zero leakage on both pos and neg pairs + zero same-artist pairs
    for k in ("pairs", "neg_pairs"):
        arr = signed[k]
        assert set(int(x) for x in arr.ravel()).isdisjoint(excl_t)
        assert set(int(arts[x]) for x in arr.ravel()).isdisjoint(excl_a)
        assert np.all(arts[arr[:, 0]] != arts[arr[:, 1]])
        assert np.all(arr[:, 0] < arr[:, 1])

    # Positive edges from 1-hop vs negative edges from B_signed < 0 must be disjoint when bandpass is off
    signed_1hop = fn(
        npz_p,
        exclude_track_ids=excl_t,
        exclude_artist_ids=excl_a,
        preserve_negative_edges=True,
        neg_top_k_per_track=10,
        use_bandpass_2hop=False,
        **kw,
    )
    pos_set = {(int(a), int(b)) for a, b in signed_1hop["pairs"]}
    neg_set = {(int(a), int(b)) for a, b in signed_1hop["neg_pairs"]}
    assert pos_set.isdisjoint(neg_set), "pos_pairs (B>0) and neg_pairs (B<0) must be strictly disjoint!"
    # 1-hop positive pairs & SVD must be bit-identical to legacy when use_bandpass_2hop=False
    assert np.array_equal(signed_1hop["pairs"], base["pairs"])
    assert np.allclose(signed_1hop["weights"], base["weights"], atol=0.0)
    assert np.allclose(signed_1hop["svd_target"], base["svd_target"], atol=0.0)

    # Canonicalized artist-ID override: merging artist 0 & 1 into same canonical ID must zero all 0<->1 edges
    merged_arts = arts.copy()
    merged_arts[merged_arts == 1] = 0
    signed_merged = fn(
        npz_p,
        exclude_track_ids=excl_t,
        exclude_artist_ids=excl_a,
        track_artist_id_override=merged_arts,
        preserve_negative_edges=True,
        neg_top_k_per_track=10,
        use_bandpass_2hop=True,
        bandpass_2hop_alpha=0.25,
        **kw,
    )
    for k in ("pairs", "neg_pairs"):
        arr = signed_merged[k]
        assert np.all(merged_arts[arr[:, 0]] != merged_arts[arr[:, 1]]), f"{builder}: override failed on {k}"


def test_cf_projector_negative_pairs_repulsion_and_backward_compat() -> None:
    """`train_attentive_stats_cf_projector` bit-identical when neg_pair_weight=0, repels neg_pairs when >0."""
    rng = np.random.default_rng(13)
    N, D = 80, 32
    arts = np.arange(N, dtype=np.int64) % 40
    v0 = rng.standard_normal((N, D)).astype(np.float32)
    v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
    v1 = rng.standard_normal((N, D)).astype(np.float32)
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
    pos_pairs = np.array([[i, (i + 1) % N] for i in range(0, N, 2) if arts[i] != arts[(i + 1) % N]], dtype=np.int64)
    pos_w = np.ones(len(pos_pairs), dtype=np.float32)
    neg_pairs = np.array([[i, (i + 3) % N] for i in range(0, N, 2) if arts[i] != arts[(i + 3) % N]], dtype=np.int64)
    neg_w = np.ones(len(neg_pairs), dtype=np.float32)

    _, cf_base = train_attentive_stats_cf_projector(
        [v0, v1], pos_pairs, pos_w, arts, anchor_indices=(0, 1), proj_dim=24, steps=20, batch_size=32, seed=7
    )
    _, cf_zero = train_attentive_stats_cf_projector(
        [v0, v1],
        pos_pairs,
        pos_w,
        arts,
        anchor_indices=(0, 1),
        neg_pairs=neg_pairs,
        neg_weights=neg_w,
        neg_pair_weight=0.0,
        proj_dim=24,
        steps=20,
        batch_size=32,
        seed=7,
    )
    assert np.allclose(cf_base, cf_zero, atol=0.0), "neg_pair_weight=0.0 must be bit-identical to legacy!"

    _, cf_neg = train_attentive_stats_cf_projector(
        [v0, v1],
        pos_pairs,
        pos_w,
        arts,
        anchor_indices=(0, 1),
        neg_pairs=neg_pairs,
        neg_weights=neg_w,
        neg_pair_weight=0.35,
        proj_dim=24,
        steps=35,
        batch_size=32,
        seed=7,
    )
    assert np.isfinite(cf_neg).all()
    assert np.allclose(np.linalg.norm(cf_neg, axis=1), 1.0, atol=1e-4)
    cos_base = float((cf_base[neg_pairs[:, 0]] * cf_base[neg_pairs[:, 1]]).sum(axis=1).mean())
    cos_neg = float((cf_neg[neg_pairs[:, 0]] * cf_neg[neg_pairs[:, 1]]).sum(axis=1).mean())
    assert cos_neg < cos_base, f"Expected negative repulsion to lower neg-pair cosine ({cos_neg:.4f} vs {cos_base:.4f})"

    # Fail closed on same-artist neg_pairs
    bad_neg = np.array([[0, 40]], dtype=np.int64)  # arts[0] == arts[40] == 0
    with pytest.raises(ValueError, match="same-artist"):
        train_attentive_stats_cf_projector(
            [v0, v1], pos_pairs, pos_w, arts, neg_pairs=bad_neg, neg_weights=np.ones(1, dtype=np.float32), neg_pair_weight=0.2, steps=2
        )


# ---------------------------------------------------------------------------
# 2. CF Whitening (`cf_whiten_eps_ratio`) & `P_eb` Power Fix (`eb_prec_power`)
# ---------------------------------------------------------------------------


def test_cf_whitening_eps_ratio_monotonicity_and_zero_leakage() -> None:
    """Higher `cf_whiten_eps_ratio` damps trailing eigenvectors (lower PR) with zero allow_mask leakage."""
    rng = np.random.default_rng(29)
    N, D = 200, 48
    # Create an anisotropic spectrum mimicking inductive CF embeddings
    scales = np.geomspace(1.0, 0.05, D).astype(np.float32)
    X = rng.standard_normal((N, D)).astype(np.float32) * scales[None, :]
    allow = np.ones(N, dtype=bool)
    allow[160:] = False

    def _pr(mat: np.ndarray) -> float:
        xc = mat - mat.mean(axis=0, keepdims=True)
        ev = np.maximum(np.linalg.eigvalsh((xc.T @ xc) / len(mat)), 0.0)
        return float((ev.sum() ** 2) / max(float((ev**2).sum()), 1e-12))

    prs = []
    for eps in (0.005, 0.02, 0.03, 0.05):
        W, _ = whiten_cf_embeddings(X, allow_mask=allow, cf_whiten_eps_ratio=eps, seed=7)
        W_alias, _ = fit_whiten_allow_only(X, allow_mask=allow, k=D, eps_ratio=eps, seed=7)
        assert np.allclose(W, W_alias, atol=0.0)
        prs.append(_pr(W[allow]))
    assert prs[0] > prs[1] > prs[2] > prs[3], f"Expected PR to decrease monotonically with eps_ratio, got {prs}"

    # Zero-leakage check
    X_mut = X.copy()
    X_mut[~allow] = 500.0
    W_clean, _ = whiten_cf_embeddings(X, allow_mask=allow, cf_whiten_eps_ratio=0.03, seed=7)
    W_mut, _ = whiten_cf_embeddings(X_mut, allow_mask=allow, cf_whiten_eps_ratio=0.03, seed=7)
    assert np.allclose(W_clean[allow], W_mut[allow], atol=1e-6)

    # Fail closed on NaN in fit rows or negative eps_ratio
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        whiten_with_eps_ratio(X_nan, allow_mask=allow, eps_ratio=0.03)
    with pytest.raises(ValueError):
        whiten_with_eps_ratio(X, allow_mask=allow, eps_ratio=-0.01)


def test_apply_precision_power_cond_compression_and_taste_precision(tmp_path: Path) -> None:
    """`eb_prec_power=0.5` drops cond `98.5 -> 9.92`, preserves trace=D & SPD, and wires into external precisions."""
    rng = np.random.default_rng(31)
    D = 32
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    evals = np.geomspace(98.5, 1.0, D)
    evals = evals * (D / evals.sum())
    P = ((Q * evals[None, :]) @ Q.T).astype(np.float32)

    c1 = precision_condition_number(P)
    assert c1 == pytest.approx(98.5, rel=1e-4)

    P_half = apply_precision_power(P, eb_prec_power=0.5)
    c_half = precision_condition_number(P_half)
    assert c_half == pytest.approx(math.sqrt(98.5), rel=1e-4)  # 9.9247...
    assert float(np.trace(P_half)) == pytest.approx(float(D), rel=1e-4)
    assert float(np.linalg.eigvalsh(P_half).min()) > 0.0

    # Exact identity at power=0.0 and exact copy at power=1.0
    assert np.allclose(apply_precision_power(P, eb_prec_power=0.0), np.eye(D), atol=1e-6)
    assert np.allclose(apply_precision_power(P, eb_prec_power=1.0), P, atol=0.0)

    # Fail closed on NaN / negative power
    P_nan = P.copy()
    P_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        apply_precision_power(P_nan, eb_prec_power=0.5)
    with pytest.raises(ValueError):
        apply_precision_power(P, eb_prec_power=-0.5)

    # Integration with fit_external_taste_precision & fit_debiased_taste_precision
    npz_p, _ = _make_synthetic_ext_lb(tmp_path, seed=33)
    emb = rng.standard_normal((90, 24)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    p_raw_1 = fit_external_taste_precision(emb, npz_p, eb_prec_power=1.0, seed=7)
    p_raw_05 = fit_external_taste_precision(emb, npz_p, eb_prec_power=0.5, seed=7)
    assert precision_condition_number(p_raw_05) == pytest.approx(math.sqrt(precision_condition_number(p_raw_1)), rel=1e-3)

    p_deb_1 = fit_debiased_taste_precision(emb, npz_p, eb_prec_power=1.0, seed=7)
    p_deb_05 = fit_debiased_taste_precision(emb, npz_p, eb_prec_power=0.5, seed=7)
    assert precision_condition_number(p_deb_05) <= precision_condition_number(p_deb_1) + 1e-4


# ---------------------------------------------------------------------------
# 3. SEMCo Sparse alpha-Entmax Contrastive Loss & Norm-Growth Guard
# ---------------------------------------------------------------------------


def test_entmax15_vs_bisect15_parity_and_gradcheck() -> None:
    """Closed-form `entmax15` matches 15-iter bisect at `alpha=1.5`, and float64 `gradcheck` passes."""
    g = torch.Generator().manual_seed(42)
    z = torch.randn(6, 12, dtype=torch.float64, generator=g) * 1.5
    mask = torch.ones(6, 12, dtype=torch.bool)
    mask[0, 8:] = False
    mask[1, 1:] = False  # single valid item

    p_closed = entmax15(z, mask=mask)
    p_bisect = entmax_bisect(z, alpha=1.5, mask=mask, n_iter=15)
    assert torch.allclose(p_closed, p_bisect, atol=1e-6), f"max diff={(p_closed - p_bisect).abs().max().item()}"
    assert torch.allclose(entmax_alpha(z, alpha=1.5, mask=mask), p_closed, atol=0.0)
    assert torch.allclose(entmax_alpha(z, alpha=1.25, mask=mask), entmax_bisect(z, alpha=1.25, mask=mask), atol=0.0)
    p_soft = entmax_alpha(z, alpha=1.0, mask=mask)
    assert torch.allclose(p_soft.sum(dim=-1), torch.ones(6, dtype=torch.float64), atol=1e-6)
    assert (p_soft[~mask] == 0.0).all()
    assert torch.allclose(p_closed.sum(dim=-1), torch.ones(6, dtype=torch.float64), atol=1e-6)
    assert (p_closed[~mask] == 0.0).all()

    # Exact float64 finite-difference gradcheck for entmax15, entmax_bisect(1.25), and Fenchel-Young losses!
    z_gc = (torch.randn(3, 7, dtype=torch.float64, generator=g) * 0.8).requires_grad_(True)
    m_gc = torch.tensor(
        [
            [True, True, True, True, True, False, False],
            [True, True, True, True, True, True, True],
            [True, True, True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    y_gc = torch.tensor(
        [
            [0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    assert torch.autograd.gradcheck(lambda x: entmax15(x, mask=m_gc), (z_gc,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda x: entmax_bisect(x, alpha=1.25, mask=m_gc, n_iter=15), (z_gc,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(
        lambda x: entmax_fenchel_young_loss(x, y_gc, alpha=1.25, cand_mask=m_gc, n_iter=15)[0].sum(),
        (z_gc,),
        eps=1e-6,
        atol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda x: entmax_fenchel_young_loss(x, y_gc, alpha=1.5, cand_mask=m_gc, n_iter=15)[0].sum(),
        (z_gc,),
        eps=1e-6,
        atol=1e-4,
    )


def test_semco_gradient_converges_to_dense_softmax_at_alpha_1() -> None:
    """As `alpha -> 1.0`, `entmax_fenchel_young_loss` loss & gradient converge cleanly to dense softmax CE/KL."""
    g = torch.Generator().manual_seed(77)
    z0 = torch.randn(8, 32, dtype=torch.float64, generator=g)
    tgt_idx = torch.randint(0, 32, (8,), generator=g)
    y = F.one_hot(tgt_idx, num_classes=32).to(dtype=torch.float64)

    z_ce = z0.clone().detach().requires_grad_(True)
    loss_ce = F.cross_entropy(z_ce, tgt_idx)
    loss_ce.backward()

    z_a1 = z0.clone().detach().requires_grad_(True)
    loss_a1 = entmax_fenchel_young_loss(z_a1, y, alpha=1.0)[0].mean()
    loss_a1.backward()
    assert torch.allclose(loss_a1, loss_ce, atol=1e-10)
    assert torch.allclose(z_a1.grad, z_ce.grad, atol=1e-10)

    z_near = z0.clone().detach().requires_grad_(True)
    loss_near = entmax_fenchel_young_loss(z_near, y, alpha=1.001, n_iter=15)[0].mean()
    loss_near.backward()
    assert abs(float(loss_near.item() - loss_ce.item())) < 1e-2
    assert float((z_near.grad - z_ce.grad).abs().max().item()) < 5e-4


def test_semco_sparsity_exact_zero_grad_on_easy_negatives() -> None:
    """At `alpha=1.25` and `alpha=1.5`, easy far-away negatives get EXACT 0.0 probability and EXACT 0.0 gradient."""
    B, C = 4, 128
    g = torch.Generator().manual_seed(101)
    logits = torch.randn(B, C, generator=g) * 0.5
    # Make slot 0 positive, slots 1..4 hard negatives, slots 64..127 easy far negatives (-8.0)
    logits[:, 0] = 3.0
    logits[:, 1:5] = 2.5
    logits[:, 64:] = -8.0
    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_mask[:, 0] = True

    # Dense softmax gives non-zero gradient to EVERY easy negative
    z_dense = logits.clone().requires_grad_(True)
    out_dense = SEMCoContrastiveLoss(SEMCoLossConfig(alpha=1.0, corrected_logq=False))(z_dense, pos_mask)
    out_dense.total.backward()
    assert float(z_dense.grad[:, 64:].abs().min().item()) > 0.0

    # Sparse alpha-entmax (1.25 & 1.5) gives EXACT 0.0 gradient to all easy far negatives!
    for alpha in (1.25, 1.5):
        z_sp = logits.clone().requires_grad_(True)
        out_sp = SEMCoContrastiveLoss(SEMCoLossConfig(alpha=alpha, corrected_logq=False))(z_sp, pos_mask)
        out_sp.total.backward()
        assert float(z_sp.grad[:, 64:].abs().max().item()) == 0.0, f"alpha={alpha}: easy negs leaked non-zero grad!"
        assert float(out_sp.mean_zero_grad_neg_frac.item()) > 0.50
        assert float(out_sp.mean_support_frac.item()) < 0.50
        # Hard negatives near the positive still receive active positive gradient
        assert float(z_sp.grad[:, 1:5].abs().max().item()) > 1e-3


def test_semco_corrected_logq_same_artist_masking_hard_neg_and_norm_var() -> None:
    """Verify `corrected_logq`, same-artist FN masking, per-positive hard-neg, and pre-L2 norm variance guard."""
    torch.manual_seed(123)
    B, C = 4, 40
    logits = torch.randn(B, C, requires_grad=True)
    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_mask[:, 0] = True
    pos_mask[:, 1] = True

    # Candidate 2 shares artist_id=10 with positive candidate 0; candidate 3 shares artist_id=99 with seen history!
    cand_artist_ids = torch.arange(C, dtype=torch.long) + 100
    cand_artist_ids[0] = 10
    cand_artist_ids[2] = 10
    cand_artist_ids[3] = 99
    seen_artist_ids = torch.tensor([[99, 101], [99, 102], [99, 103], [99, 104]], dtype=torch.long)

    fn_mask = build_same_artist_false_neg_mask(cand_artist_ids, pos_mask, seen_artist_ids=seen_artist_ids)
    assert bool(fn_mask[:, 2].all().item()) is True
    assert bool(fn_mask[:, 3].all().item()) is True
    assert bool(fn_mask[:, 0].any().item()) is False  # genuine positive NEVER masked!

    log_q = torch.linspace(-10.0, -2.0, C)
    # Pre-L2 embeddings with varying norms (head track has 5x larger norm than tail track)
    z_pre = torch.randn(B, 8, 16)
    z_pre[0] = z_pre[0] * 5.0
    z_pre = z_pre.detach().requires_grad_(True)

    loss_fn = SEMCoContrastiveLoss(
        SEMCoLossConfig(
            alpha=1.25,
            corrected_logq=True,
            mask_same_artist_negatives=True,
            hard_neg_weight=0.25,
            hard_neg_k=8,
            pre_l2_norm_var_weight=0.10,
        )
    )
    out = loss_fn(
        logits,
        pos_mask,
        log_q_cand=log_q,
        cand_artist_ids=cand_artist_ids,
        seen_artist_ids=seen_artist_ids,
        z_pre=z_pre,
    )
    assert torch.isfinite(out.total)
    assert float(out.hard_neg.item()) > 0.0
    assert float(out.pre_l2_norm_var.item()) > 0.0
    out.total.backward()

    # Same-artist false negatives (slots 2 and 3) receive EXACT 0.0 gradient!
    assert float(logits.grad[:, 2].abs().max().item()) == 0.0
    assert float(logits.grad[:, 3].abs().max().item()) == 0.0
    # Positives and pre-L2 embeddings receive active finite gradients
    assert float(logits.grad[:, 0].abs().mean().item()) > 1e-4
    assert torch.isfinite(z_pre.grad).all() and float(z_pre.grad.abs().mean().item()) > 1e-4

    # Uniform-norm z_pre has exact 0.0 norm-variance penalty
    z_unif = F.normalize(torch.randn(B, 8, 16), dim=-1) * 3.0
    assert float(compute_pre_l2_norm_var_loss(z_unif).item()) < 1e-10

    # Per-positive hard-neg loss must penalize an un-retrieved second positive even if positive #0 has huge score!
    z_hn = torch.tensor([[15.0, -5.0, 2.0, 1.5, 0.0]], dtype=torch.float32, requires_grad=True)
    pm_hn = torch.tensor([[True, True, False, False, False]])
    l_hn = compute_per_positive_hard_neg_loss(z_hn, pm_hn, hard_neg_k=2)
    l_hn.backward()
    # Positive #1 (-5.0 vs hard neg ~2.0) MUST get a strong negative grad (~ -0.5), NOT smeared away by pos #0 (+15.0)!
    assert float(z_hn.grad[0, 1].item()) < -0.45


def test_semco_xla_static_shape_bf16_nan_fail_closed_and_dead_grad_health() -> None:
    """XLA static-shape tracing, bf16 safety, padded-NaN immunity, active-NaN/Inf fail-closed, and <5% dead grads."""
    torch.manual_seed(55)
    loss_fn = SEMCoContrastiveLoss(
        SEMCoLossConfig(alpha=1.25, bisect_iters=15, corrected_logq=True, hard_neg_weight=0.2, pre_l2_norm_var_weight=0.1)
    )

    # 1. Static-shape trace sanity via torch.jit.trace on tensor-only wrapper (verifies zero dynamic control flow)
    class _StaticWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.loss = SEMCoContrastiveLoss(
                SEMCoLossConfig(alpha=1.25, bisect_iters=15, corrected_logq=True, hard_neg_weight=0.2, pre_l2_norm_var_weight=0.1)
            )

        def forward(
            self,
            logits: torch.Tensor,
            pos_mask: torch.Tensor,
            cand_mask: torch.Tensor,
            log_q: torch.Tensor,
            z_pre: torch.Tensor,
        ) -> torch.Tensor:
            return self.loss(logits, pos_mask, cand_mask=cand_mask, log_q_cand=log_q, z_pre=z_pre).total

    wrapper = _StaticWrapper()
    B, C = 4, 32
    ex_l = torch.randn(B, C)
    ex_p = torch.zeros(B, C, dtype=torch.bool)
    ex_p[:, 0] = True
    ex_c = torch.ones(B, C, dtype=torch.bool)
    ex_c[0, 20:] = False
    ex_q = torch.full((C,), -math.log(C))
    ex_z = torch.randn(B, 16)
    traced = torch.jit.trace(wrapper, (ex_l, ex_p, ex_c, ex_q, ex_z), check_trace=True)
    # Run traced graph on a DIFFERENT valid-mask pattern (including an all-False row) -> identical static graph!
    ex_c2 = ex_c.clone()
    ex_c2[1, :] = False
    out_tr = traced(ex_l, ex_p, ex_c2, ex_q, ex_z)
    out_eager = wrapper(ex_l, ex_p, ex_c2, ex_q, ex_z)
    assert torch.allclose(out_tr, out_eager, atol=1e-5)

    # 2. Padded NaN/Inf in masked-out slots MUST NOT poison loss or grads; bf16 autocast stays finite
    l_pad = ex_l.clone()
    l_pad[0, 20:] = float("nan")
    l_pad[1, :] = float("inf")
    l_pad.requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16 = loss_fn(l_pad, ex_p, cand_mask=ex_c2, log_q_cand=ex_q, z_pre=ex_z)
    assert torch.isfinite(out_bf16.total)
    out_bf16.total.backward()
    assert torch.isfinite(l_pad.grad).all()
    assert float(l_pad.grad[0, 20:].abs().max().item()) == 0.0
    assert float(l_pad.grad[1, :].abs().max().item()) == 0.0

    # 3. Active NaN or Inf MUST fail closed (never silently turn into finite 0.0!)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        l_bad = ex_l.clone()
        l_bad[0, 0] = bad_val
        out_bad = loss_fn(l_bad, ex_p, cand_mask=ex_c, log_q_cand=ex_q)
        assert not bool(torch.isfinite(out_bad.total).item()), f"Active {bad_val} must fail closed (non-finite)!"

    # 4. Dead-grad health check (< 5% dead grads on an active projection layer)
    proj = nn.Linear(16, 16)
    u_emb = torch.randn(8, 16)
    c_raw = torch.randn(32, 16)
    z_pre_c = proj(c_raw)
    c_emb = F.normalize(z_pre_c, dim=-1)
    u_n = F.normalize(u_emb, dim=-1)
    scores = (u_n @ c_emb.T) * 8.0
    pm = torch.zeros(8, 32, dtype=torch.bool)
    pm[torch.arange(8), torch.arange(8)] = True
    out_h = loss_fn(scores, pm, z_pre=z_pre_c)
    out_h.total.backward()
    dead_frac = float((proj.weight.grad == 0.0).float().mean().item())
    assert dead_frac < 0.05, f"Dead grad fraction {dead_frac:.3f} >= 0.05!"


def test_semco_zero_leakage_blocklist_guard() -> None:
    """`verify_semco_batch_zero_leakage` blocks eval users/tracks/artists on both blocklist implementations."""
    # 1. taste_xfmr.data_packer.ZeroLeakageBlocklist
    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="eval_user_alpha")
    bl.add_blocked_track(
        artist="Held Out Band",
        title="Held Track",
        rec_mbid="11111111-2222-3333-4444-555555555555",
        art_mbid="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        deezer_track_id="dz999",
    )
    ok = verify_semco_batch_zero_leakage(
        bl,
        usernames=["clean_train_user"],
        artists=["Clean Artist"],
        titles=["Clean Song"],
        recording_mbids=["00000000-0000-0000-0000-000000000001"],
    )
    assert ok["violations"] == 0 and ok["checked_items"] == 1 and ok["checked_users"] == 1

    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_semco_batch_zero_leakage(bl, usernames=["eval_user_alpha"])

    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_semco_batch_zero_leakage(bl, artists=["Held Out Band"], titles=["Any Song"])

    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_semco_batch_zero_leakage(bl, recording_mbids=["11111111-2222-3333-4444-555555555555"])

    # 2. eigenrhythm.data.zero_leakage_blocklist.ZeroLeakageBlocklist
    bl2 = DataZeroLeakageBlocklist()
    bl2.add_blocked_user(username="eval_user_beta")
    bl2.add_blocked_track_meta({"artist": "Sealed Artist", "title": "Sealed Song", "recording_mbid": "99999999-2222-3333-4444-555555555555"})
    ok2 = verify_semco_batch_zero_leakage(bl2, usernames=["clean_u"], artists=["Open Artist"], titles=["Open Song"])
    assert ok2["violations"] == 0
    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_semco_batch_zero_leakage(bl2, usernames=["eval_user_beta"])
    with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
        verify_semco_batch_zero_leakage(bl2, artists=["Sealed Artist"], titles=["Other"])


# ---------------------------------------------------------------------------
# 4. Real-Data Read-Only (`?mode=ro`) Smoke Check (AGENTS.md Guardrail #3)
# ---------------------------------------------------------------------------


def test_real_data_readonly_signed_cf_and_blocklist_smoke() -> None:
    """Fast read-only smoke check on a tiny slice of real local `data/bench_p6` (when present)."""
    candidates = [
        Path(__file__).resolve().parents[1] / "data",
        Path("/home/q/Development/Projects/music-discovery/data"),
    ]
    data_dir = next((p for p in candidates if (p / "bench_p6" / "bench_1k_cache" / "ext_lb_train_40k.npz").exists()), None)
    if data_dir is None:
        pytest.skip("Real local data/bench_p6 not present in environment")

    ext_p = data_dir / "bench_p6" / "bench_1k_cache" / "ext_lb_train_40k.npz"
    with np.load(ext_p, allow_pickle=False) as d:
        t_ptr = np.asarray(d["t_ptr"], dtype=np.int64)
        t_idx = np.asarray(d["t_idx"], dtype=np.int32)
        t_cnt = np.asarray(d["t_cnt"], dtype=np.int32)
        arts = np.asarray(d["track_artist_id"], dtype=np.int64)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
    assert meta.get("zero_overlap_verified") is True

    # Build a tiny 256-track real slice (top 256 active tracks) for <0.5s real-data smoke test
    pop = np.bincount(t_idx, minlength=len(arts))
    top_t = np.argsort(-pop)[:256]
    remap = np.full(len(arts), -1, dtype=np.int32)
    remap[top_t] = np.arange(len(top_t), dtype=np.int32)
    sub_arts = arts[top_t].astype(np.int32)
    # Build tiny CSR from first 2,000 real external users
    u_lim = min(2000, len(t_ptr) - 1)
    p0, p1 = 0, int(t_ptr[u_lim])
    mapped = remap[t_idx[p0:p1]]
    keep = mapped >= 0
    # Reconstruct per-user CSR on tiny slice
    u_ids = np.repeat(np.arange(u_lim, dtype=np.int32), np.diff(t_ptr[: u_lim + 1]))[keep]
    c_ids = mapped[keep]
    vals = np.log1p(t_cnt[p0:p1][keep].astype(np.float32))
    from scipy import sparse

    X = sparse.csr_matrix((vals, (u_ids, c_ids)), shape=(u_lim, len(top_t)), dtype=np.float32)
    G = (X.T @ X).toarray().astype(np.float32)
    G[np.arange(len(top_t)), np.arange(len(top_t))] += 25.0
    P = torch.cholesky_inverse(torch.linalg.cholesky(torch.from_numpy(G)))
    B_signed = (-P / P.diagonal().clamp(min=1e-6).unsqueeze(0)).numpy().astype(np.float32)
    np.fill_diagonal(B_signed, 0.0)
    B_signed = 0.5 * (B_signed + B_signed.T)
    B_signed[sub_arts[:, None] == sub_arts[None, :]] = 0.0

    assert int((B_signed < -1e-4).sum()) > 0, "Real 40k LB RDLAE slice must contain negative conditional edges (B_ij < 0)"
    B_pos = np.maximum(B_signed, 0.0)
    B_bp = apply_bandpass_2hop_augmentation(B_pos, alpha=0.25, track_artist_id=sub_arts)
    assert np.isfinite(B_bp).all()
    assert float(B_bp.sum()) > float(B_pos.sum())

    # Read-only SQLite blocklist check on real bench_p6/corpus.sqlite (?mode=ro)
    p6_db = data_dir / "bench_p6" / "corpus.sqlite"
    if p6_db.exists():
        import sqlite3

        con = sqlite3.connect(f"file:{p6_db.resolve()}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT user_name FROM users LIMIT 1").fetchone()
            trow = con.execute("SELECT norm_artist, norm_title FROM catalog_tracks WHERE chunk_status='ok' LIMIT 1").fetchone()
        finally:
            con.close()
        assert row is not None and trow is not None
        bl_ro = ZeroLeakageBlocklist()
        bl_ro.add_blocked_user(username=str(row[0]))
        bl_ro.add_blocked_track(artist=str(trow[0]), title=str(trow[1]))
        with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
            verify_semco_batch_zero_leakage(bl_ro, usernames=[str(row[0])])
        with pytest.raises(AssertionError, match="ZERO-LEAKAGE VIOLATION"):
            verify_semco_batch_zero_leakage(bl_ro, artists=[str(trow[0])], titles=[str(trow[1])])
