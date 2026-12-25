"""Strict unit, zero-leakage, XLA/static-shape, and adversarial mutant tests for V5 DualGCN-PPR + Craft/Local ZCA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_harness import assert_neural_health, assert_zero_leakage
from eigenrhythm.bench.eval_suite import fast_roc_auc
from eigenrhythm.v5 import (
    MIX_DB_DYNAMICS_INDEX,
    CraftAcousticFeaturePipeline,
    CraftFeatureConfig,
    DualGCNHeadConfig,
    DualGCNMLPHead,
    DualGCNMLPNet,
    DualGCNPPRConfig,
    DualGCNRidgeHead,
    SubManifoldLocalZCA,
    SubManifoldLocalZCAConfig,
    build_audio_knn_graph,
    build_dualgcn_ppr_targets,
    extract_audiobox_8d_raw,
    extract_craft_ab_dyn_40d_raw,
    extract_fallback_craft_raw,
    extract_mert_l0_raw,
    extract_mert_std_raw,
    extract_omar_temp_delta_raw,
    make_artist_disjoint_folds,
    mask_mix_db_np,
    precompute_allow_only_gram_eig,
    resolve_strict_artist_disjoint_allow_mask,
    run_strict_5fold_dualgcn_distillation,
    woodbury_bg_ridge_scores,
)


def _make_synthetic_cf_and_audio(
    *,
    n_artists: int = 30,
    tracks_per_artist: int = 4,
    d_audio: int = 32,
    n_users: int = 120,
    seed: int = 7,
) -> dict[str, Any]:
    """Build synthetic multi-community audio + co-listening dataset with known artist-disjoint structure."""
    rng = np.random.default_rng(seed)
    n_items = n_artists * tracks_per_artist
    arts = np.repeat(np.arange(n_artists, dtype=np.int64), tracks_per_artist)
    n_comm = 4
    comm_centers = rng.standard_normal((n_comm, d_audio)).astype(np.float32)
    comm_centers /= np.maximum(np.linalg.norm(comm_centers, axis=1, keepdims=True), 1e-8)

    artist_comm = np.arange(n_artists) % n_comm
    audio = np.zeros((n_items, d_audio), dtype=np.float32)
    for i in range(n_items):
        c = artist_comm[arts[i]]
        v = 0.75 * comm_centers[c] + 0.25 * rng.standard_normal(d_audio).astype(np.float32)
        audio[i] = v / max(float(np.linalg.norm(v)), 1e-8)

    # Users listen mostly within one community (+ occasional bridge across adjacent communities)
    ptrs = [0]
    idxs: list[int] = []
    cnts: list[int] = []
    for u in range(n_users):
        c = u % n_comm
        comm_tracks = np.flatnonzero(artist_comm[arts] == c)
        bridge_tracks = np.flatnonzero(artist_comm[arts] == ((c + 1) % n_comm))
        chosen = rng.choice(comm_tracks, size=min(10, comm_tracks.size), replace=False).tolist()
        if u % 3 == 0:
            chosen.extend(rng.choice(bridge_tracks, size=2, replace=False).tolist())
        chosen = sorted(set(chosen))
        idxs.extend(chosen)
        cnts.extend(rng.integers(1, 8, size=len(chosen)).tolist())
        ptrs.append(len(idxs))

    return {
        "n_items": n_items,
        "arts": arts,
        "audio": audio,
        "artist_comm": artist_comm,
        "t_ptr": np.asarray(ptrs, dtype=np.int64),
        "t_idx": np.asarray(idxs, dtype=np.int32),
        "t_cnt": np.asarray(cnts, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Artist-Disjoint Guards (DualGCN + Craft + Local ZCA)
# ---------------------------------------------------------------------------


def test_resolve_strict_artist_disjoint_allow_mask_fail_closed_guards() -> None:
    """Verify allow_mask fails closed on split artists, floats/bools, or tiny allowed sets."""
    arts = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    # Valid artist-disjoint mask
    am = np.array([True, True, True, True, True, True, False, False, False, False], dtype=bool)
    mask, a_in, a_out = resolve_strict_artist_disjoint_allow_mask(len(arts), arts, allow_mask=am)
    assert np.array_equal(mask, am)
    assert set(a_in.tolist()) == {0, 1, 2}
    assert set(a_out.tolist()) == {3, 4}

    # Split artist (artist 1 has one True and one False) -> MUST fail closed!
    bad_split = np.array([True, True, True, False, True, True, True, True, False, False], dtype=bool)
    with pytest.raises(ValueError, match="FAIL-CLOSED.*splits"):
        resolve_strict_artist_disjoint_allow_mask(len(arts), arts, allow_mask=bad_split)

    # Excluding a single track with expand_excluded_track_siblings=True excludes its sibling cleanly
    mask2, a_in2, a_out2 = resolve_strict_artist_disjoint_allow_mask(
        len(arts), arts, exclude_track_ids=[6]
    )
    assert not mask2[6] and not mask2[7]
    assert set(a_in2.tolist()).isdisjoint(set(a_out2.tolist()))

    # Float artist IDs -> MUST fail closed via validate_integer_ids!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        resolve_strict_artist_disjoint_allow_mask(len(arts), arts.astype(np.float32))


def test_dualgcn_ppr_zero_leakage_artist_disjoint_guard() -> None:
    """Poisoning held-out test artists in CF counts AND audio (with 1e6 + NaN) must give EXACT 0.0 diff."""
    syn = _make_synthetic_cf_and_audio(n_artists=30, tracks_per_artist=4, d_audio=24, n_users=100, seed=11)
    arts = syn["arts"]
    # Hold out artists 24..29 (24 tracks = 20% strictly artist-disjoint)
    held_mask = arts >= 24
    allow_mask = ~held_mask

    pcfg = DualGCNPPRConfig(
        ease_l2=10.0,
        s1_top_k=16,
        audio_knn_k=12,
        svd_dim=16,
        svd_oversample=8,
        seed=7,
    )
    hcfg_r = DualGCNHeadConfig(kind="ridge", ridge_alpha=5.0, whiten_out=True, seed=7)
    hcfg_m = DualGCNHeadConfig(kind="mlp", ridge_alpha=5.0, mlp_hidden_dim=32, mlp_epochs=4, whiten_out=True, seed=7)

    # Clean fit
    tgt_clean = build_dualgcn_ppr_targets(
        syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], cfg=pcfg, allow_mask=allow_mask
    )
    assert np.all(tgt_clean.svd_target[held_mask] == 0.0)
    assert not np.any(tgt_clean.target_mask[held_mask])
    assert set(tgt_clean.allowed_artist_ids.tolist()).isdisjoint(set(tgt_clean.excluded_artist_ids.tolist()))

    head_r_clean = DualGCNRidgeHead(hcfg_r).fit(
        syn["audio"], tgt_clean.svd_target, allow_mask=allow_mask, target_mask=tgt_clean.target_mask, track_artist_id=arts
    )
    head_m_clean = DualGCNMLPHead(hcfg_m).fit(
        syn["audio"], tgt_clean.svd_target, allow_mask=allow_mask, target_mask=tgt_clean.target_mask, track_artist_id=arts
    )

    # Poison held-out rows with extreme values AND NaNs in audio, and huge fake counts in CF!
    audio_poison = syn["audio"].copy()
    audio_poison[held_mask] = 1e6
    audio_poison[np.flatnonzero(held_mask)[0], 0] = np.nan
    t_cnt_poison = syn["t_cnt"].copy()
    t_cnt_poison[held_mask[syn["t_idx"]]] = 999999

    tgt_poison = build_dualgcn_ppr_targets(
        syn["t_ptr"], syn["t_idx"], t_cnt_poison, arts, audio_poison, cfg=pcfg, allow_mask=allow_mask
    )
    head_r_poison = DualGCNRidgeHead(hcfg_r).fit(
        audio_poison, tgt_poison.svd_target, allow_mask=allow_mask, target_mask=tgt_poison.target_mask, track_artist_id=arts
    )
    head_m_poison = DualGCNMLPHead(hcfg_m).fit(
        audio_poison, tgt_poison.svd_target, allow_mask=allow_mask, target_mask=tgt_poison.target_mask, track_artist_id=arts
    )

    # Exact bit-for-bit parity on all allowed targets and fitted head weights!
    assert np.array_equal(tgt_clean.svd_target, tgt_poison.svd_target)
    assert np.array_equal(tgt_clean.target_mask, tgt_poison.target_mask)
    assert head_r_clean.W is not None and head_r_poison.W is not None
    assert np.array_equal(head_r_clean.W, head_r_poison.W)
    assert head_m_clean.net is not None and head_m_poison.net is not None
    for (n1, p1), (n2, p2) in zip(head_m_clean.net.named_parameters(), head_m_poison.net.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), f"Held-out leakage detected in MLP param {n1}"

    # Also verify canonical eval_harness Gate 1 (assert_zero_leakage) passes!
    def _fit_artifact(data: dict[str, Any]) -> np.ndarray:
        tr = build_dualgcn_ppr_targets(
            data["t_ptr"], data["t_idx"], data["t_cnt"], arts, data["audio"], cfg=pcfg, allow_mask=allow_mask
        )
        hr = DualGCNRidgeHead(hcfg_r).fit(data["audio"], tr.svd_target, allow_mask=allow_mask, target_mask=tr.target_mask)
        return np.concatenate([tr.svd_target[allow_mask].ravel(), hr.W.ravel()])  # type: ignore[union-attr]

    g1 = assert_zero_leakage(_fit_artifact, {"t_ptr": syn["t_ptr"], "t_idx": syn["t_idx"], "t_cnt": syn["t_cnt"], "audio": syn["audio"]}, held_mask)
    assert g1["passed"] and g1["max_abs_diff"] == 0.0


def test_craft_and_local_zca_zero_leakage_artist_disjoint_guard() -> None:
    """Verify CraftAcousticFeaturePipeline and SubManifoldLocalZCA (K=8) NEVER touch ~allow_mask rows."""
    rng = np.random.default_rng(23)
    n_artists, per_a = 40, 4
    n_items = n_artists * per_a
    arts = np.repeat(np.arange(n_artists, dtype=np.int64), per_a)
    held_mask = arts >= 32  # 8 held-out artists (32 tracks)
    allow_mask = ~held_mask

    E_base = rng.standard_normal((n_items, 48)).astype(np.float32)
    raw_craft = rng.standard_normal((n_items, 40)).astype(np.float32)
    raw_mert = rng.standard_normal((n_items, 64)).astype(np.float32)

    E_poison = E_base.copy()
    E_poison[held_mask] = 1e5
    E_poison[np.flatnonzero(held_mask)[0], 0] = np.nan
    craft_poison = raw_craft.copy()
    craft_poison[held_mask] = np.inf
    mert_poison = raw_mert.copy()
    mert_poison[held_mask] = np.nan

    # 1. Craft pipeline
    p_clean = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=16, mert_l0_k=24, seed=7)).fit(
        {"craft_ab_dyn_40d": raw_craft, "mert_L0": raw_mert}, allow_mask=allow_mask, track_artist_id=arts
    )
    p_poison = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=16, mert_l0_k=24, seed=7)).fit(
        {"craft_ab_dyn_40d": craft_poison, "mert_L0": mert_poison}, allow_mask=allow_mask, track_artist_id=arts
    )
    for k in ("craft_ab_dyn_40d", "mert_L0"):
        assert np.array_equal(p_clean.whiteners[k].mean, p_poison.whiteners[k].mean)
        assert np.array_equal(p_clean.whiteners[k].components, p_poison.whiteners[k].components)
        assert np.array_equal(p_clean.whiteners[k].inv_scale, p_poison.whiteners[k].inv_scale)

    # 2. Sub-Manifold Local ZCA (K=8)
    lz_cfg = SubManifoldLocalZCAConfig(n_clusters=8, k_local=16, min_cluster_size=6, seed=7)
    lz_clean = SubManifoldLocalZCA(lz_cfg).fit(E_base, allow_mask=allow_mask, track_artist_id=arts)
    lz_poison = SubManifoldLocalZCA(lz_cfg).fit(E_poison, allow_mask=allow_mask, track_artist_id=arts)

    assert lz_clean.centroids is not None and lz_poison.centroids is not None
    assert np.array_equal(lz_clean.centroids, lz_poison.centroids)
    assert lz_clean.active_clusters == lz_poison.active_clusters
    for c in lz_clean.active_clusters:
        assert np.array_equal(lz_clean.whiteners[c].components, lz_poison.whiteners[c].components)
        assert np.array_equal(lz_clean.gram_eigvals[c], lz_poison.gram_eigvals[c])
        assert np.array_equal(lz_clean.gram_eigvecs[c], lz_poison.gram_eigvecs[c])

    # Gate 1 via eval_harness on Local ZCA
    g1 = assert_zero_leakage(
        lambda x: SubManifoldLocalZCA(lz_cfg).fit(x, allow_mask=allow_mask, track_artist_id=arts).centroids,
        E_base,
        held_mask,
    )
    assert g1["passed"] and g1["max_abs_diff"] == 0.0

    # Split-artist allow_mask MUST fail closed on SubManifoldLocalZCA.fit!
    bad_mask = allow_mask.copy()
    bad_mask[0] = False  # splits artist 0!
    with pytest.raises(ValueError, match="FAIL-CLOSED.*splits"):
        SubManifoldLocalZCA(lz_cfg).fit(E_base, allow_mask=bad_mask, track_artist_id=arts)


# ---------------------------------------------------------------------------
# 2. Feature Contract (`dynamics[:, 8] == mix_db`) & Extractor Parity
# ---------------------------------------------------------------------------


def test_craft_extractors_shapes_and_mix_db_masking() -> None:
    """Verify exact shapes, mix_db masking invariance at col 8, MERT-L0 layer isolation, and OMAR delta."""
    rng = np.random.default_rng(31)
    N = 24
    ab = rng.standard_normal((N, 3, 4)).astype(np.float32)
    d12 = rng.standard_normal((N, 12)).astype(np.float32)
    d16 = rng.standard_normal((N, 3, 16)).astype(np.float32)
    sact = (rng.random((N, 3, 4)) > 0.5)

    # Perturb dynamics[:, :, 8] (mix_db) massively -> masked 40d output MUST be bit-identical!
    d16_loud = d16.copy()
    d16_loud[:, :, MIX_DB_DYNAMICS_INDEX] += 100.0
    c1 = extract_craft_ab_dyn_40d_raw(ab, d12, d16, sact, mask_mix_db=True)
    c2 = extract_craft_ab_dyn_40d_raw(ab, d12, d16_loud, sact, mask_mix_db=True)
    assert c1.shape == (N, 40)
    assert np.array_equal(c1, c2), "dynamics[:, 8] (mix_db) leaked into masked craft_ab_dyn_40d!"
    # Specifically column 8 + 12 + 8 = 28 in 40d must be exact 0.0
    assert np.all(c1[:, 28] == 0.0)
    assert np.all(mask_mix_db_np(d16)[:, :, 8] == 0.0)

    # Audiobox 8d
    ab8 = extract_audiobox_8d_raw(ab)
    assert ab8.shape == (N, 8)

    # MERT-L0 strictly isolates layer 0 (perturbing L1 & L2 produces 0.0 diff)
    mert = rng.standard_normal((N, 3, 3, 64)).astype(np.float32)
    mert_pert = mert.copy()
    mert_pert[:, :, 1:, :] = 999.0
    assert np.array_equal(extract_mert_l0_raw(mert), extract_mert_l0_raw(mert_pert))
    assert extract_mert_std_raw(rng.standard_normal((N, 3, 64)).astype(np.float32)).shape == (N, 64)

    # OMAR temporal delta works on both 5D raw and 4D student sub-tokens
    omar5 = rng.standard_normal((N, 3, 6, 3, 32)).astype(np.float32)
    d5 = extract_omar_temp_delta_raw(omar5, layer_idx=1, edge_tokens=2)
    expected5 = omar5[:, :, -2:, 1, :].mean(axis=(1, 2)) - omar5[:, :, :2, 1, :].mean(axis=(1, 2))
    assert np.allclose(d5, expected5, atol=1e-5)

    omar4 = rng.standard_normal((N, 3, 6, 32)).astype(np.float32)
    d4 = extract_omar_temp_delta_raw(omar4, edge_tokens=2)
    assert d4.shape == (N, 32)

    # Fallback craft masks mix_db too
    fb1 = extract_fallback_craft_raw(dyn16=d16, stem_active=sact, trajectory=rng.standard_normal((N, 3, 6)).astype(np.float32))
    fb2 = extract_fallback_craft_raw(dyn16=d16_loud, stem_active=sact, trajectory=fb1[:, 20:26])
    assert fb1.shape == (N, 26)
    assert np.array_equal(fb1[:, :20], fb2[:, :20])


# ---------------------------------------------------------------------------
# 3. 5-Fold Artist-Disjoint Distillation & Neural Health Gate
# ---------------------------------------------------------------------------


def test_strict_5fold_dualgcn_both_modes_and_mlp_neural_health() -> None:
    """Verify strict 5-fold distillation in both modes, DualGCN > 1hop alignment, and 0% dead grads."""
    syn = _make_synthetic_cf_and_audio(n_artists=35, tracks_per_artist=4, d_audio=24, n_users=140, seed=19)
    arts = syn["arts"]
    folds = make_artist_disjoint_folds(arts, n_folds=5, seed=7)
    for f in range(5):
        assert set(np.unique(arts[folds == f]).tolist()).isdisjoint(set(np.unique(arts[folds != f]).tolist()))

    pcfg = DualGCNPPRConfig(ease_l2=10.0, s1_top_k=16, audio_knn_k=12, svd_dim=16, svd_oversample=8, seed=7)
    hcfg_r = DualGCNHeadConfig(kind="ridge", ridge_alpha=5.0, whiten_out=True, seed=7)

    # Shared-graph parity mode: DualGCN topology-smoothed PPR must achieve higher 5-fold cosine than raw 1-hop!
    res_1h = run_strict_5fold_dualgcn_distillation(
        syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], syn["audio"],
        ppr_cfg=pcfg, head_cfg=hcfg_r, n_folds=5, mode="1hop", strict_fold_graph=False, seed=7,
    )
    res_dg = run_strict_5fold_dualgcn_distillation(
        syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], syn["audio"],
        ppr_cfg=pcfg, head_cfg=hcfg_r, n_folds=5, mode="dualgcn_ppr", strict_fold_graph=False, seed=7,
    )
    assert res_1h.mean_cos_5fold is not None and res_dg.mean_cos_5fold is not None
    assert res_dg.mean_cos_5fold > res_1h.mean_cos_5fold + 0.05

    # Strict per-fold graph-excluded mode: finite unit-norm OOF embeddings + high train-overlap alignment
    res_strict = run_strict_5fold_dualgcn_distillation(
        syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], syn["audio"],
        ppr_cfg=pcfg, head_cfg=hcfg_r, n_folds=5, mode="dualgcn_ppr", strict_fold_graph=True, seed=7,
    )
    assert res_strict.z_oof_whitened.shape == (syn["n_items"], 16)
    assert np.all(np.isfinite(res_strict.z_oof_whitened))

    # Neural health Gate 4 on DualGCNMLPNet (< 5% dead grads) + Ridge warm-start parity check
    torch.manual_seed(7)
    net = DualGCNMLPNet(d_in=24, d_out=16, hidden_dim=48, dropout=0.1).train()
    xb = torch.randn(32, 24)
    yb = torch.nn.functional.normalize(torch.randn(32, 16), dim=-1)
    pred = net(xb)
    loss = (1.0 - (pred * yb).sum(dim=-1)).mean() + 0.25 * torch.nn.functional.mse_loss(pred, yb)
    loss.backward()
    g4 = assert_neural_health(net, max_dead_grad_frac=0.05)
    assert g4["passed"] and g4["dead_elem_frac"] < 0.05

    # Verify DualGCNMLPHead matches or beats Ridge alignment on synthetic multi-hop data (no LN scale mismatch!)
    hcfg_m = DualGCNHeadConfig(kind="mlp", ridge_alpha=5.0, mlp_hidden_dim=48, mlp_epochs=10, whiten_out=True, seed=7)
    res_dg_mlp = run_strict_5fold_dualgcn_distillation(
        syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], syn["audio"],
        ppr_cfg=pcfg, head_cfg=hcfg_m, n_folds=5, mode="dualgcn_ppr", strict_fold_graph=False, seed=7,
    )
    assert res_dg_mlp.mean_cos_5fold is not None
    assert res_dg_mlp.mean_cos_5fold >= res_dg.mean_cos_5fold - 0.03, (
        f"MLP degraded vs Ridge: mlp={res_dg_mlp.mean_cos_5fold:.4f} vs ridge={res_dg.mean_cos_5fold:.4f}"
    )


# ---------------------------------------------------------------------------
# 4. XLA / Static-Shape & bf16 Compatibility
# ---------------------------------------------------------------------------


def test_xla_static_shape_and_bf16_compatibility() -> None:
    """Verify DualGCNMLPNet and SubManifoldLocalZCATorch are static-shape traceable, bf16-safe, and exact."""
    rng = np.random.default_rng(41)
    N, D = 120, 32
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    allow_mask = np.ones(N, dtype=bool)
    allow_mask[96:] = False

    # 1. SubManifoldLocalZCATorch parity vs NumPy + torch.jit.trace static shape + bf16 autocast
    lz = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=12, min_cluster_size=6, seed=7))
    lz.fit(X_np, allow_mask=allow_mask)
    embs_np, soft_np = lz.transform_cluster_embeddings(X_np)

    lz_t = lz.to_torch_module().eval()
    x_t = torch.from_numpy(X_np)
    with torch.no_grad():
        z_loc_t, soft_t = lz_t(x_t)
    assert tuple(z_loc_t.shape[:2]) == (N, 8)
    assert tuple(soft_t.shape) == (N, 8)
    assert torch.isfinite(z_loc_t).all() and torch.isfinite(soft_t).all()

    # Exact numerical parity on active clusters between NumPy and static-shape PyTorch module!
    for pos, c in enumerate(lz.active_clusters):
        kc = embs_np[pos].shape[1]
        np.testing.assert_allclose(soft_t[:, c].numpy(), soft_np[:, pos], atol=1e-5)
        np.testing.assert_allclose(z_loc_t[:, c, :kc].numpy(), embs_np[pos], atol=1e-4)

    # Trace with static shape (XLA compatibility check: zero dynamic control flow / host sync)
    traced_lz = torch.jit.trace(lz_t, (x_t[:16],))
    z_tr, s_tr = traced_lz(x_t[16:32])
    assert torch.allclose(z_tr, z_loc_t[16:32], atol=1e-5)
    assert torch.allclose(s_tr, soft_t[16:32], atol=1e-5)

    # bf16 autocast check
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        z_bf, s_bf = lz_t(x_t[:16])
    assert torch.isfinite(z_bf).all() and torch.isfinite(s_bf).all()

    # 2. DualGCNMLPNet static-shape trace + bf16 forward & backward
    net = DualGCNMLPNet(d_in=D, d_out=16, hidden_dim=48, dropout=0.0).eval()
    traced_mlp = torch.jit.trace(net, (x_t[:16],))
    y_tr = traced_mlp(x_t[16:32])
    assert tuple(y_tr.shape) == (16, 16)
    assert torch.allclose(y_tr, net(x_t[16:32]), atol=1e-5)

    net.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf = net(x_t[:16])
        loss_bf = out_bf.float().pow(2).sum()
    loss_bf.backward()
    for p in net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# 5. Adversarial Mutants: Gaussian Noise Null Control, NaN/Inf Fail-Closed, Zero-Norm Safety
# ---------------------------------------------------------------------------


def test_gaussian_noise_negative_control_auc_near_chance() -> None:
    """Replacing audio with Gaussian noise must drop DualGCN, Craft, and Local ZCA AUC to ~0.50."""
    syn = _make_synthetic_cf_and_audio(n_artists=40, tracks_per_artist=4, d_audio=32, n_users=140, seed=53)
    arts = syn["arts"]
    n_items = syn["n_items"]
    held_mask = arts >= 30  # 10 held-out artists (40 tracks)
    allow_mask = ~held_mask

    rng = np.random.default_rng(999)

    # Build synthetic test users whose TRUE targets are held-out tracks from their community
    user_items: list[tuple[np.ndarray, np.ndarray]] = []
    user_targets: list[set[int]] = []
    held_idx = np.flatnonzero(held_mask)
    for u in range(80):
        c = u % 4
        tr_pool = np.flatnonzero(allow_mask & (syn["artist_comm"][arts] == c))
        te_tgts = set(np.flatnonzero(held_mask & (syn["artist_comm"][arts] == c)).tolist())
        sel = rng.choice(tr_pool, size=min(10, tr_pool.size), replace=False)
        user_items.append((sel, np.ones(len(sel), dtype=np.float32)))
        user_targets.append(te_tgts)

    def _mean_held_auc(scores: np.ndarray) -> float:
        aucs = []
        for ui, tgts in enumerate(user_targets):
            pm = np.isin(held_idx, list(tgts))
            aucs.append(float(fast_roc_auc(scores[ui, held_idx], pm)))
        return float(np.mean(aucs))

    # A. DualGCN Ridge trained on noise audio -> AUC ~ 0.50 (while real signal audio >> 0.75!)
    pcfg = DualGCNPPRConfig(ease_l2=10.0, s1_top_k=16, audio_knn_k=12, svd_dim=16, seed=7)
    hcfg = DualGCNHeadConfig(kind="ridge", ridge_alpha=10.0, whiten_out=True, seed=7)

    tgt_sig = build_dualgcn_ppr_targets(syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], cfg=pcfg, allow_mask=allow_mask)
    z_sig = DualGCNRidgeHead(hcfg).fit(syn["audio"], tgt_sig.svd_target, allow_mask=allow_mask, target_mask=tgt_sig.target_mask).predict(syn["audio"])
    er_s, ev_s, _ = precompute_allow_only_gram_eig(z_sig, allow_mask=allow_mask)
    auc_sig = _mean_held_auc(woodbury_bg_ridge_scores(er_s, ev_s, user_items, lam=10.0, bg=3.0))
    assert auc_sig > 0.75, f"Expected strong signal AUC on clean synthetic audio, got {auc_sig:.4f}"

    # Average across 4 independent Gaussian noise draws so small-pool Monte Carlo variance stays tight
    aucs_dg_n, aucs_lz_n, aucs_c_n = [], [], []
    for s_n in (999, 1009, 1019, 1029):
        n_aud = np.random.default_rng(s_n).standard_normal((n_items, 32)).astype(np.float32)
        tgt_noise = build_dualgcn_ppr_targets(syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, n_aud, cfg=pcfg, allow_mask=allow_mask)
        z_noise = DualGCNRidgeHead(hcfg).fit(n_aud, tgt_noise.svd_target, allow_mask=allow_mask, target_mask=tgt_noise.target_mask).predict(n_aud)
        er_n, ev_n, _ = precompute_allow_only_gram_eig(z_noise, allow_mask=allow_mask)
        aucs_dg_n.append(_mean_held_auc(woodbury_bg_ridge_scores(er_n, ev_n, user_items, lam=10.0, bg=3.0)))

        lz_n = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=12, min_cluster_size=6, seed=7))
        lz_n.fit(n_aud, allow_mask=allow_mask, track_artist_id=arts)
        aucs_lz_n.append(_mean_held_auc(lz_n.score_users(n_aud, user_items)))

        cp_n = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=16, seed=7)).fit(
            {"craft_ab_dyn_40d": n_aud}, allow_mask=allow_mask, track_artist_id=arts
        )
        er_c, ev_c, _ = precompute_allow_only_gram_eig(cp_n.transform({"craft_ab_dyn_40d": n_aud})["craft_ab_dyn_40d"], allow_mask=allow_mask)
        aucs_c_n.append(_mean_held_auc(woodbury_bg_ridge_scores(er_c, ev_c, user_items, lam=10.0, bg=3.0)))

    auc_dg_noise = float(np.mean(aucs_dg_n))
    auc_lz_noise = float(np.mean(aucs_lz_n))
    auc_c_noise = float(np.mean(aucs_c_n))
    assert 0.44 <= auc_dg_noise <= 0.56, f"DualGCN Gaussian noise AUC leaked: {auc_dg_noise:.4f}"
    assert 0.44 <= auc_lz_noise <= 0.56, f"Local ZCA Gaussian noise AUC leaked: {auc_lz_noise:.4f}"
    assert 0.44 <= auc_c_noise <= 0.56, f"Craft Gaussian noise AUC leaked: {auc_c_noise:.4f}"


def test_nan_inf_fail_closed_and_zero_norm_safety() -> None:
    """NaN/Inf in allowed inputs or inference must fail closed; zero-norm rows must stay finite (zero NaN)."""
    syn = _make_synthetic_cf_and_audio(n_artists=20, tracks_per_artist=4, d_audio=16, n_users=60, seed=71)
    arts = syn["arts"]
    n_items = syn["n_items"]
    allow_mask = arts < 16
    pcfg = DualGCNPPRConfig(ease_l2=10.0, s1_top_k=10, audio_knn_k=8, svd_dim=8, svd_oversample=4, seed=7)

    # 1. NaN/Inf inside allow_mask MUST fail closed everywhere!
    aud_nan = syn["audio"].copy()
    aud_nan[0, 0] = np.nan
    aud_inf = syn["audio"].copy()
    aud_inf[1, 0] = np.inf

    for bad_aud in (aud_nan, aud_inf):
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            build_audio_knn_graph(bad_aud, k=8)
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            build_dualgcn_ppr_targets(syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, bad_aud, cfg=pcfg, allow_mask=allow_mask)
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=4, k_local=8, min_cluster_size=4)).fit(
                bad_aud, allow_mask=allow_mask, track_artist_id=arts
            )
        with pytest.raises(ValueError, match="FAIL-CLOSED"):
            CraftAcousticFeaturePipeline().fit({"craft_ab_dyn_40d": bad_aud}, allow_mask=allow_mask, track_artist_id=arts)

    # 2. Fit clean models, then verify predict/transform fail closed on NaN AND stay finite on zero-norm rows!
    tgt = build_dualgcn_ppr_targets(syn["t_ptr"], syn["t_idx"], syn["t_cnt"], arts, syn["audio"], cfg=pcfg, allow_mask=allow_mask)
    hr = DualGCNRidgeHead(DualGCNHeadConfig(kind="ridge", ridge_alpha=5.0, warm_anchor_lambda=0.2, seed=7)).fit(
        syn["audio"], tgt.svd_target, allow_mask=allow_mask, target_mask=tgt.target_mask, track_artist_id=arts
    )
    hm = DualGCNMLPHead(DualGCNHeadConfig(kind="mlp", mlp_hidden_dim=24, mlp_epochs=3, seed=7)).fit(
        syn["audio"], tgt.svd_target, allow_mask=allow_mask, target_mask=tgt.target_mask, track_artist_id=arts
    )
    lz = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=4, k_local=8, min_cluster_size=4, seed=7)).fit(
        syn["audio"], allow_mask=allow_mask, track_artist_id=arts
    )
    cp = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=8, seed=7)).fit(
        {"craft_ab_dyn_40d": syn["audio"]}, allow_mask=allow_mask, track_artist_id=arts
    )

    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        hr.predict(aud_nan)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        hm.predict(aud_inf)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        lz.score_users(aud_nan, [(np.array([0, 1]), np.array([1.0, 1.0]))])
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        cp.transform({"craft_ab_dyn_40d": aud_nan})

    # Zero-norm input rows -> 100% finite, zero rows mapped cleanly to 0.0 / uniform soft membership!
    aud_zero = syn["audio"].copy()
    aud_zero[[0, 5, n_items - 1]] = 0.0
    g_z = build_audio_knn_graph(aud_zero, k=8)
    assert np.all(np.isfinite(g_z.data))

    pr_r = hr.predict(aud_zero)
    pr_m = hm.predict(aud_zero)
    pr_c = cp.transform({"craft_ab_dyn_40d": aud_zero})["craft_ab_dyn_40d"]
    sw_z = lz.soft_membership(aud_zero)
    embs_z, _ = lz.transform_cluster_embeddings(aud_zero)
    sc_z = lz.score_users(aud_zero, [(np.array([2, 3, 4]), np.array([2.0, 1.0, 3.0]))])
    z_torch, s_torch = lz.to_torch_module()(torch.from_numpy(aud_zero))

    for arr in (pr_r, pr_m, pr_c, sw_z, sc_z, z_torch.numpy(), s_torch.numpy(), *embs_z):
        assert np.all(np.isfinite(arr)), "Zero-norm input produced non-finite output!"
    for zrow in (0, 5, n_items - 1):
        assert np.all(pr_r[zrow] == 0.0)
        assert np.all(pr_m[zrow] == 0.0)
        assert np.all(pr_c[zrow] == 0.0)
        assert np.allclose(sw_z[zrow], 1.0 / len(lz.active_clusters), atol=1e-6)
        assert float(z_torch[zrow].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Real-Data Read-Only (`?mode=ro`) Smoke Probe (AGENTS.md Guardrail #3)
# ---------------------------------------------------------------------------


def test_real_data_ro_smoke_bench_p6_slice() -> None:
    """Fast read-only smoke test on a tiny 512-track slice of real local bench_p6 data (when present)."""
    data_candidates = [
        Path(__file__).resolve().parents[1] / "data/bench_p6",
        Path("/home/q/Development/Projects/music-discovery/data/bench_p6"),
    ]
    bdir = next((p for p in data_candidates if (p / "embeddings_v2/audiobox_aesthetics.npy").is_file()), None)
    if bdir is None:
        pytest.skip("Real bench_p6 embeddings_v2 not present on this host")

    n_slice = 512
    ev2 = bdir / "embeddings_v2"
    ab = np.asarray(np.load(ev2 / "audiobox_aesthetics.npy", mmap_mode="r")[:n_slice], dtype=np.float32)
    d12 = np.asarray(np.load(ev2 / "dynamicity_12d.npy", mmap_mode="r")[:n_slice], dtype=np.float32)
    d16 = np.asarray(np.load(ev2 / "dynamics.npy", mmap_mode="r")[:n_slice], dtype=np.float32)
    sact = np.asarray(np.load(ev2 / "stem_active.npy", mmap_mode="r")[:n_slice], dtype=np.float32)
    mert_l0 = extract_mert_l0_raw(np.load(ev2 / "mert_330m.npy", mmap_mode="r")[:n_slice])
    omar_delta = extract_omar_temp_delta_raw(np.load(ev2 / "omar_temporal.npy", mmap_mode="r")[:n_slice])
    mulan = np.asarray(np.load(ev2 / "mulan.npy", mmap_mode="r")[:n_slice], dtype=np.float32).mean(axis=1)

    with np.load(bdir / "fast_pack_p6f.npz", allow_pickle=False) as fp:
        arts = np.asarray(fp["track_artist_id"][:n_slice], dtype=np.int64)

    # Artist-disjoint 80/20 split on the 512-track real slice
    folds = make_artist_disjoint_folds(arts, n_folds=5, seed=7)
    allow_mask = folds != 0

    craft40 = extract_craft_ab_dyn_40d_raw(ab, d12, d16, sact, mask_mix_db=True)
    assert craft40.shape == (n_slice, 40)
    assert np.all(craft40[:, 28] == 0.0)  # mix_db masked

    cp = CraftAcousticFeaturePipeline(CraftFeatureConfig(craft_k=40, mert_l0_k=64, omar_temp_delta_k=64, seed=7))
    raw_map = {"craft_ab_dyn_40d": craft40, "mert_L0": mert_l0, "omar_temp_delta": omar_delta}
    cp.fit(raw_map, allow_mask=allow_mask, track_artist_id=arts)
    out_w = cp.transform(raw_map)
    for k, arr in out_w.items():
        assert arr.shape[0] == n_slice and np.all(np.isfinite(arr)), f"Real-data {k} non-finite!"

    # Sub-Manifold Local ZCA (K=8) strictly on allow_mask of real MuLan slice
    lz = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=32, min_cluster_size=12, seed=7))
    lz.fit(mulan, allow_mask=allow_mask, track_artist_id=arts)
    embs_lz, soft_lz = lz.transform_cluster_embeddings(mulan)
    assert lz.fit_stats["n_clusters_active"] >= 2
    assert np.all(np.isfinite(soft_lz)) and all(np.all(np.isfinite(e)) for e in embs_lz)
    assert np.allclose(soft_lz.sum(axis=1), 1.0, atol=1e-5)

    # Verify zero leakage against poisoning held-out real slice rows
    mulan_p = mulan.copy()
    mulan_p[~allow_mask] = np.nan
    lz_p = SubManifoldLocalZCA(SubManifoldLocalZCAConfig(n_clusters=8, k_local=32, min_cluster_size=12, seed=7))
    lz_p.fit(mulan_p, allow_mask=allow_mask, track_artist_id=arts)
    assert lz.centroids is not None and lz_p.centroids is not None
    assert np.array_equal(lz.centroids, lz_p.centroids)
