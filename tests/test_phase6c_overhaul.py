"""Unit tests for Phase 6c bug fixes, RMS normalization, whitening, and 3 lean user-scoring heads."""

from __future__ import annotations

import math

import numpy as np
import torch

from eigenrhythm.audio.encoders_v2 import (
    OMAR_TARGET_RMS_DB,
    compute_chunk_dynamics,
    rms_normalize_chunks,
)
from eigenrhythm.bench.dynamicity import DYNAMICITY_V2_DIM, compute_dynamicity_features
from eigenrhythm.model.heads_v2 import (
    LeanSignedMaxSimV2,
    compute_csls_hubness,
    score_concave_dynamicity_ridge,
    score_multiview_ridge_kernel,
    train_eval_xuser_transformer_5fold,
    train_score_lean_maxsim_v2,
    train_whitened_cf_projector,
)
from eigenrhythm.model.signed_maxsim import ConcaveDynamicityHead, SignedMaxSimMember
from eigenrhythm.model.taste_projector import GlobalTasteProjector
from eigenrhythm.model.whitening import PCAWhitener, rank_quantile_bounded


def test_pca_whitener_removes_anisotropic_cone_and_pc1():
    rng = np.random.default_rng(7)
    N, D = 200, 64
    # Create severe cone + dominant 1-D PC1 (95% variance like raw OMAR-RQ)
    base = rng.normal(size=(N, D)).astype(np.float32) * 0.1
    cone_dir = np.ones((1, D), dtype=np.float32)
    cone_dir /= np.linalg.norm(cone_dir)
    pc1_amp = rng.normal(loc=5.0, scale=4.0, size=(N, 1)).astype(np.float32)
    X = pc1_amp * cone_dir + base

    raw_n = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    raw_cos = float((raw_n @ raw_n.T).mean())
    assert raw_cos > 0.45

    w = PCAWhitener.fit(X, k=32, lam=1e-3, seed=7)
    Xw = w.transform(X, l2_norm=True)
    assert Xw.shape == (N, 32)
    assert np.isfinite(Xw).all()
    assert np.allclose(np.linalg.norm(Xw, axis=1), 1.0, atol=1e-4)
    w_cos = float((Xw @ Xw.T).mean())
    assert abs(w_cos) < 0.05

    # Verify rank_quantile_bounded squashes extreme heavy-tailed outliers strictly inside (-1, 1)
    heavy = np.concatenate([rng.normal(size=(195, 4)), np.full((5, 4), 1e4)], axis=0)
    bounded = rank_quantile_bounded(heavy)
    assert bounded.shape == (200, 4)
    assert np.isfinite(bounded).all()
    assert float(bounded.min()) > -1.0 and float(bounded.max()) < 1.0


def test_encoders_v2_rms_norm_preserves_mix_db_and_normalizes_omar_input():
    sr = 24000
    t = torch.linspace(0.0, 1.0, sr)
    tone = torch.sin(2.0 * math.pi * 440.0 * t)
    # Chunk 0: quiet (-36 dB RMS), Chunk 1: loud (-4 dB RMS), Chunk 2: silent (0.0)
    quiet = tone * (10.0 ** (-36.0 / 20.0) * math.sqrt(2.0))
    loud = torch.clamp(tone * (10.0 ** (-4.0 / 20.0) * math.sqrt(2.0)), -1.0, 1.0)
    silent = torch.zeros_like(tone)
    mix = torch.stack([quiet, loud, silent], dim=0)  # (3, T)
    stems = mix.unsqueeze(1).expand(-1, 4, -1).contiguous() * 0.5

    # 1. Raw dynamics measured BEFORE RMS normalization MUST preserve real mix_db difference!
    dyn, _act = compute_chunk_dynamics(mix, stems, sr=sr)
    mix_db_raw = dyn[:, 8] * 60.0  # dynamics[8] is mix_db / 60
    assert float(mix_db_raw[1] - mix_db_raw[0]) > 25.0
    assert float(mix_db_raw[2]) <= -59.0

    # 2. RMS normalization for OMAR input brings both active chunks to ~-16 dB RMS, soft-clipped in [-1, 1], silent=0
    normed = rms_normalize_chunks(mix, target_db=OMAR_TARGET_RMS_DB)
    target_rms = 10.0 ** (OMAR_TARGET_RMS_DB / 20.0)
    rms_out = torch.sqrt(normed.pow(2).mean(dim=-1))
    assert abs(float(rms_out[0]) - target_rms) < 0.015
    assert abs(float(rms_out[1]) - target_rms) < 0.015
    assert torch.allclose(normed[2], torch.zeros_like(normed[2]))
    assert float(normed.abs().max()) <= 1.0

    # Extreme impulsive spike still soft-clips cleanly inside [-1, 1]
    spiky = torch.zeros(1, sr)
    spiky[0, 100] = 1.0
    spiky[0, 200] = -1.0
    spiky_n = rms_normalize_chunks(spiky, target_db=OMAR_TARGET_RMS_DB)
    assert float(spiky_n.abs().max()) <= 1.0
    assert float(spiky_n.abs().max()) > 0.85

    # Verify OmarTemporalEncoder honors rms_norm_omar=True vs False without needing HF weights
    from eigenrhythm.audio.encoders_v2 import OmarTemporalEncoder

    seen_rms: list[float] = []

    class _FakeOmarModel:
        def extract_embeddings(self, wav, layers):
            seen_rms.append(float(torch.sqrt(wav.float().pow(2).mean()).item()))
            B = wav.shape[0]
            return torch.zeros((len(layers), B, 12, 16), dtype=torch.float32)

    enc = OmarTemporalEncoder.__new__(OmarTemporalEncoder)
    enc.device = "cpu"
    enc.amp = "fp32"
    enc.rms_norm_omar = True
    enc.target_rms_db = OMAR_TARGET_RMS_DB
    enc.model = _FakeOmarModel()
    enc.groups = [(0, 0), (1, 1), (2, 2)]
    enc.layers = [0, 1, 2]
    enc._lidx = {0: 0, 1: 1, 2: 2}

    enc.extract_pooled(quiet.unsqueeze(0))
    assert abs(seen_rms[-1] - target_rms) < 0.015

    enc.rms_norm_omar = False
    enc.extract_pooled(quiet.unsqueeze(0))
    assert seen_rms[-1] < 0.03


def test_taste_projector_post_standardization_jitter_preserves_low_std_mulan():
    torch.manual_seed(7)
    model = GlobalTasteProjector(
        omar_dim=32, n_groups=3, mulan_dim=16, n_stems=4, dynamics_dim=16, proj_dim=24, hidden_dim=32, dropout=0.0, use_stems=False
    )
    # Simulate realistic raw MuQ-MuLan with std=0.0435!
    om = torch.randn(32, 3, 3, 32)
    mu = torch.randn(32, 3, 16) * 0.0435
    with torch.no_grad():
        model.om_mu.copy_(om.mean(dim=(0, 1), keepdim=True))
        model.om_sd.copy_(om.std(dim=(0, 1), keepdim=True) + 1e-6)
        model.mu_mu.copy_(mu.mean(dim=(0, 1), keepdim=True))
        model.mu_sd.copy_(mu.std(dim=(0, 1), keepdim=True) + 1e-6)

    model.train()
    z_clean = model(om, mu, noise_std=0.0)
    z_jitter = model(om, mu, noise_std=0.04)
    # Post-standardization 0.04 jitter should keep high cosine similarity (> 0.95), NOT drown out MuLan!
    cos = float((z_clean * z_jitter).sum(dim=-1).mean().item())
    assert cos > 0.95


def test_concave_dynamicity_head_bounded_strictly_concave_and_whitened_features():
    # 1. ConcaveDynamicityHead zero-init, bounded on extreme |z|=100 outliers, strictly concave!
    head = ConcaveDynamicityHead(dim=13, max_bonus=0.5)
    dz = torch.randn(8, 13)
    out0 = head(dz)
    assert torch.allclose(out0, torch.zeros(8))
    out0.sum().backward()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert head.quad_gate.grad is not None and torch.isfinite(head.quad_gate.grad).all()

    # Extreme outlier test: |z| = 100 MUST stay strictly inside (-0.5, +0.5)
    with torch.no_grad():
        head.weight.fill_(2.0)
        head.quad_gate.fill_(1.5)
        head.raw_alpha.fill_(1.0)
        head.mu.zero_()
    extreme = torch.full((4, 13), 100.0)
    with torch.no_grad():
        out_ext = head(extreme)
    assert float(out_ext.abs().max()) <= 0.5 + 1e-6

    # Strict concavity check: with weight=0, mu=0, quad_gate>0, moving away from 0 MUST strictly decrease score!
    with torch.no_grad():
        head.weight.zero_()
        head.mu.zero_()
        head.quad_gate.fill_(1.0)
        head.raw_alpha.fill_(0.5)
        s_center = head(torch.zeros(1, 13)).item()
        s_mid = head(torch.ones(1, 13) * 1.0).item()
        s_far = head(torch.ones(1, 13) * 3.0).item()
    assert s_center > s_mid > s_far

    # 2. Whitened dynamicity v2 with MuLan returns 13-dim strictly bounded (-1, 1) features
    rng = np.random.default_rng(7)
    N = 48
    ot = rng.normal(size=(N, 3, 6, 3, 24)).astype(np.float32)
    mu = rng.normal(size=(N, 3, 16)).astype(np.float32)
    st = rng.normal(size=(N, 3, 4, 3, 24)).astype(np.float32)
    act = np.ones((N, 3, 4), dtype=bool)
    dn = rng.normal(size=(N, 3, 16)).astype(np.float32)
    dy2 = compute_dynamicity_features(ot, st, act, dn, mulan=mu, whiten_omar=True, bounded_transform=True)
    assert dy2.shape == (N, DYNAMICITY_V2_DIM)
    assert np.isfinite(dy2).all()
    assert float(dy2.min()) > -1.0 and float(dy2.max()) < 1.0

    # 3. SignedMaxSimMember with ConcaveDynamicityHead still preserves zero-init & finite grads
    m = SignedMaxSimMember(omar_dim=24, n_groups=3, mulan_dim=16, dim=24, prototypes=4, dynamicity_dim=DYNAMICITY_V2_DIM)
    out_m = m(torch.randn(4, 3, 3, 24), torch.randn(4, 3, 16), dynamicity=torch.randn(4, DYNAMICITY_V2_DIM))
    assert torch.allclose(out_m["dyn_bonus"], torch.zeros(4))
    out_m["score"].sum().backward()
    assert m.dyn_sweet_head.weight.grad is not None and torch.isfinite(m.dyn_sweet_head.weight.grad).all()


def test_whitened_cf_and_all_three_heads_end_to_end():
    rng = np.random.default_rng(11)
    N, D = 80, 32
    # Two clean planted audio clusters: 0..39 vs 40..79
    c0 = rng.normal(size=(1, D)).astype(np.float32)
    c1 = -c0
    emb = np.vstack([
        c0 + 0.35 * rng.normal(size=(40, D)).astype(np.float32),
        c1 + 0.35 * rng.normal(size=(40, D)).astype(np.float32),
    ])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    art_id = np.repeat(np.arange(20, dtype=np.int64), 4)
    dyn_w = rng.normal(size=(N, 16)).astype(np.float32)
    dyn_v2 = rank_quantile_bounded(rng.normal(size=(N, 13)).astype(np.float32))
    r_hub = compute_csls_hubness(emb, k=10)

    # 1. WhitenedCFProjector smoke & unit-norm check
    pairs = np.array([[i, (i + 4) % 40] for i in range(40)] + [[40 + i, 40 + (i + 4) % 40] for i in range(40)], dtype=np.int64)
    weights = np.ones(len(pairs), dtype=np.float32)
    _proj, cf_emb = train_whitened_cf_projector(emb, emb, emb, emb, dyn_w, pairs, weights, art_id, proj_dim=D, steps=15, batch_size=32, seed=7)
    assert cf_emb.shape == (N, D) and np.isfinite(cf_emb).all()
    assert np.allclose(np.linalg.norm(cf_emb, axis=1), 1.0, atol=1e-4)

    # Create 10 synthetic users (5 cluster-0 lovers, 5 cluster-1 lovers)
    U = 10
    user_items = []
    user_events = []
    for u in range(U):
        base = 0 if u < 5 else 40
        idxs = np.sort(rng.choice(np.arange(base, base + 24), size=12, replace=False)).astype(np.int64)
        w = np.ones(len(idxs), dtype=np.float32)
        rec = np.linspace(0.0, 1.0, len(idxs), dtype=np.float32)
        user_items.append((idxs, w))
        user_events.append((idxs, w, rec))

    # 2. Head A (Ridge + vMF + Concave Dynamicity) recovers planted cluster cleanly
    sc_a = score_multiview_ridge_kernel([("main", emb, r_hub, 0.5, 0.5)], user_items)
    assert sc_a.shape == (U, N) and np.isfinite(sc_a).all()
    assert sc_a[0, 24:40].mean() > sc_a[0, 40:80].mean() + 0.5
    sc_dyn = score_concave_dynamicity_ridge(dyn_v2, user_items)
    assert sc_dyn.shape == (U, N) and np.isfinite(sc_dyn).all()

    # 3. Head B (Lean MaxSim v2) gates use_veto OFF when no skips, ON when explicit skips provided, and recovers cluster
    m_noveto = LeanSignedMaxSimV2([torch.randn(4, D)], [torch.randn(D)], use_veto=False)
    assert not hasattr(m_noveto, "neg_protos")
    m_veto = LeanSignedMaxSimV2([torch.randn(4, D)], [torch.randn(D)], use_veto=True)
    assert hasattr(m_veto, "neg_protos")

    folds = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
    u2f = [u % 5 for u in range(U)]
    sc_b = train_score_lean_maxsim_v2(
        [[emb, cf_emb]] * 5, [r_hub] * 5, u2f, user_items, art_id,
        dynamicity_v2=dyn_v2, k_protos=4, steps=12, seed=7,
    )
    assert sc_b.shape == (U, N) and np.isfinite(sc_b).all()
    assert sc_b[0, 24:40].mean() > sc_b[0, 40:80].mean() + 0.5

    # Explicit skips trigger veto path cleanly
    skips = [np.array([40, 41], dtype=np.int64) if u < 5 else np.array([0, 1], dtype=np.int64) for u in range(U)]
    sc_b_sk = train_score_lean_maxsim_v2(
        [[emb]] * 5, [r_hub] * 5, u2f, user_items, art_id,
        explicit_neg_items=skips, k_protos=4, steps=8, seed=7,
    )
    assert sc_b_sk.shape == (U, N) and np.isfinite(sc_b_sk).all()

    # 4. Head C (Cross-User Set-to-Query Transformer, strict 5-fold CV + excluded artists!)
    fold_excl = [{8, 18}, {9, 19}, {6, 16}, {7, 17}, {5, 15}]
    sc_c = train_eval_xuser_transformer_5fold(
        [[emb, cf_emb]] * 5, folds, user_events, art_id, r_hub,
        fold_excluded_artists=fold_excl, n_queries=4, steps=15, batch_users=6, seed=7,
    )
    assert sc_c.shape == (U, N) and np.isfinite(sc_c).all()
    assert sc_c[0, 24:40].mean() > sc_c[0, 40:80].mean() + 0.5
