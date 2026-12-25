"""Strict unit & adversarial mutant tests for V4 Experiments 4 (ESC + MAMEX) and 6 (Gated-MIMA + Signed MaxSim Veto).

Covers:
  - Exp 4a ESC step-0 parity (< 1e-6), live `esc_alpha` grads, token-drop & grad-checkpoint compatibility.
  - Exp 4b MAMEX step-0 parity (< 1e-6), simplex & `pure_audio_only` invariants, vocal suppression routing,
    `mix_db` loudness invariance, live grads, NaN/Inf fail-closed, and Gaussian noise mutant (~0.50 AUC).
  - Exp 6a Gated-MIMA 5-step Sinkhorn doubly-stochastic & masked invariants, end-to-end & stop-grad gradients,
    anti-collapse (`within_proto_cos <= 0.45`), audio-spectral-entropy Q1 vs Q4 separation, Q1 deadzone.
  - Exp 6b Signed MaxSim negation monotonicity, zero-energy-gate false-veto immunity, live grads,
    fail-closed zero-leakage `lb_2852_skips` loader (planted leak, truncated binary, causal joiner),
    plus real-data read-only smoke check when local `outputs/lb_2852_skips` is present.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.data.zero_leakage_blocklist import ZeroLeakageBlocklist
from eigenrhythm.encoder_v1.model import _build_rope_cache
from eigenrhythm.encoder_v2.backbone import (
    EigenRhythmEncoderV2,
    EncoderV2Config,
    PureRoPEDiffV2Block,
)
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig
from eigenrhythm.encoder_v3.config import (
    TASTE_DIRECT_ASPECT_INDEX,
    VOCAL_LYRIC_ASPECT_INDEX,
    EncoderV3Config,
)
from eigenrhythm.encoder_v3.model import MIX_DB_DYNAMICS_INDEX, EncoderV3ChunkAggNet
from eigenrhythm.model.eval import ndcg_at_k, roc_auc
from eigenrhythm.taste_xfmr.gradcache_cotrain import GradCacheCoTrainConfig, can_cache_frozen_prefix
from eigenrhythm.v4.mamex_router import (
    MAMEX_MODALITY_DIM,
    MAMEXModalityRouter,
    MAMEXRouterConfig,
    build_candidate_modality_features,
    build_candidate_modality_features_np,
)
from eigenrhythm.v4.mima_veto import (
    OAD_FLAG_ABANDONED_90D,
    OAD_FLAG_SHARED_90D,
    OAD_LOOKAHEAD_WINDOW_SEC,
    OAD_REC_BYTES,
    SKIP_REC_BYTES,
    GatedMIMAConfig,
    GatedMIMAMultiInterestResidual,
    SignedMaxSimVetoConfig,
    SignedMaxSimVetoHead,
    aggregate_catalog_skip_stats,
    compute_audio_spectral_entropy,
    compute_within_proto_cos,
    extract_sinkhorn_prototypes,
    join_lb_skips_to_user_histories,
    load_lb_2852_skips,
    mima_exclusive_assign,
    mima_exclusive_assignment_loss,
)

SKIP_STRUCT = struct.Struct("<IIHBhi3x")
OAD_STRUCT = struct.Struct("<IIiB3x")


# ============================================================================
# Exp 4a: ESC Zero-Init Embedding Skip Tests
# ============================================================================


def test_esc_block_step0_parity_live_grads_and_response() -> None:
    torch.manual_seed(7)
    d_model, n_heads, ffn_dim = 64, 4, 128
    blk_base = PureRoPEDiffV2Block(d_model, n_heads, ffn_dim, dropout=0.0, use_esc=False).eval()
    blk_esc = PureRoPEDiffV2Block(d_model, n_heads, ffn_dim, dropout=0.0, use_esc=True).eval()
    blk_esc.load_state_dict(blk_base.state_dict(), strict=False)
    assert blk_esc.esc_alpha is not None
    assert float(blk_esc.esc_alpha.abs().max().item()) == 0.0

    B, T = 2, 16
    x = torch.randn(B, T, d_model)
    x0 = torch.randn(B, T, d_model)
    cos, sin = _build_rope_cache(T, d_model // n_heads)

    with torch.no_grad():
        y_base = blk_base(x, cos, sin)
        y_esc = blk_esc(x, cos, sin, x_0=x0)
    max_diff = float((y_base - y_esc).abs().max().item())
    assert max_diff < 1e-6, f"Expected step-0 ESC parity < 1e-6, got {max_diff}"

    # Verify live non-zero gradient on esc_alpha using directional target
    blk_esc.train()
    target = torch.randn_like(y_esc)
    out = blk_esc(x, cos, sin, x_0=x0)
    loss = (out * target).mean()
    loss.backward()
    assert blk_esc.esc_alpha.grad is not None
    g_norm = float(blk_esc.esc_alpha.grad.abs().item())
    assert np.isfinite(g_norm) and g_norm > 1e-5, f"Dead or non-finite esc_alpha grad: {g_norm}"

    # Non-zero alpha_l changes output cleanly
    blk_esc.eval()
    with torch.no_grad():
        blk_esc.esc_alpha.fill_(0.1)
        y_moved = blk_esc(x, cos, sin, x_0=x0)
    assert float((y_moved - y_base).abs().max().item()) > 1e-3


def test_esc_encoder_v2_and_v3_step0_parity_token_drop_and_grad_ckpt() -> None:
    torch.manual_seed(11)
    # 1. EncoderV2Base tiny parity + warm-start + grad_checkpoint
    v3_base = EncoderV3ChunkAggNet(EncoderV3Config.tiny(use_esc=False, esc_start_layer=2)).eval()
    v3_esc = EncoderV3ChunkAggNet(EncoderV3Config.tiny(use_esc=True, esc_start_layer=2)).eval()

    # Check esc_alpha exists ONLY on layers >= esc_start_layer (2, 3)
    for li, blk in enumerate(v3_esc.chunk_encoder.layers):
        if li < 2:
            assert blk.esc_alpha is None
        else:
            assert blk.esc_alpha is not None
            assert float(blk.esc_alpha.item()) == 0.0

    # Warm-start load_from_encoder_v2_622b resets perturbed esc_alpha back to 0.0
    with torch.no_grad():
        v3_esc.chunk_encoder.layers[2].esc_alpha.fill_(0.5)
    info = v3_esc.load_from_encoder_v2_622b(v3_base.chunk_encoder.state_dict())
    assert info["loaded_tensors"] > 0
    assert float(v3_esc.chunk_encoder.layers[2].esc_alpha.item()) == 0.0
    v3_esc.load_state_dict(v3_base.state_dict(), strict=False)

    feats = torch.randn(2, 240, 72)  # 12 tokens after stride 6
    aux = torch.randn(2, 72, 4)
    pos_ids = torch.tensor([[0, 2, 3, 5, 7, 9], [1, 2, 4, 6, 8, 11]], dtype=torch.long)

    with torch.no_grad():
        o0 = v3_base.forward_chunk(feats, aux, pos_ids=pos_ids)
        o1 = v3_esc.forward_chunk(feats, aux, pos_ids=pos_ids)
    for k in ("mulan_emb", "clap2_emb", "cf_emb", "chunk_aspects"):
        diff = float((o0[k] - o1[k]).abs().max().item())
        assert diff < 1e-6, f"ESC parity failed on {k}: {diff}"

    # Verify grad_checkpoint + use_esc backward pass produces live finite grads on esc_alpha
    v3_esc.train()
    v3_esc.chunk_encoder.set_grad_checkpoint(True)
    o_tr = v3_esc.forward_chunk(feats, aux, pos_ids=pos_ids)
    tgt = torch.randn_like(o_tr["chunk_aspects"])
    loss = -(o_tr["chunk_aspects"] * tgt).sum()
    loss.backward()
    for li in (2, 3):
        g = v3_esc.chunk_encoder.layers[li].esc_alpha.grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().item()) > 1e-6

    # 2. EigenRhythmEncoderV2 nano parity
    cfg0 = EncoderV2Config.showdown_preset("pure_rope_diffv2_full", with_teacher_heads=False)
    cfg0.d_model, cfg0.n_layers, cfg0.n_heads, cfg0.n_kv_heads, cfg0.ffn_dim = 64, 4, 4, 4, 128
    cfg0.dropout = 0.0
    cfg1 = EncoderV2Config(**{**cfg0.__dict__, "use_esc": True, "esc_start_layer": 2})
    m0 = EigenRhythmEncoderV2(cfg0).eval()
    m1 = EigenRhythmEncoderV2(cfg1).eval()
    m1.load_state_dict(m0.state_dict(), strict=False)
    with torch.no_grad():
        r0 = m0.forward_features(feats, aux)
        r1 = m1.forward_features(feats, aux)
    assert float((r0["mulan_emb"] - r1["mulan_emb"]).abs().max().item()) < 1e-6


def test_esc_fail_closed_missing_x0_and_prefix_cache() -> None:
    """P0-2 guard: ESC must never silently no-op when x_0 is omitted or inside frozen prefix caching."""
    blk = PureRoPEDiffV2Block(64, 4, 128, dropout=0.0, use_esc=True).eval()
    x = torch.randn(1, 8, 64)
    cos, sin = _build_rope_cache(8, 16)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        blk(x, cos, sin)

    cfg_v2 = EncoderV2BaseConfig(
        d_model=64,
        n_early_layers=0,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        readout_heads=4,
        compact_dim=32,
        mulan_dim=32,
        clap2_dim=32,
        mert_dim=32,
        cf_dim=32,
        drop_ratio=0.0,
        use_esc=True,
        esc_start_layer=2,
        with_teacher_heads=False,
    )
    enc = EncoderV2Base(cfg_v2).eval()
    for blk in enc.layers:
        if getattr(blk, "esc_alpha", None) is not None:
            with torch.no_grad():
                blk.esc_alpha.fill_(0.25)
    feats = torch.randn(1, 240, 72)
    aux = torch.randn(1, 72, 4)
    # P1-2: forward_frozen_prefix threads x_0_norm cleanly at slice 0 for exact ESC parity
    with torch.no_grad():
        ref = enc.forward_features(feats, aux)
        pref = enc.forward_frozen_prefix(feats, start_idx=2)
        assert pref.shape[1] == 3  # [x_0_norm, layer_0, layer_1]
        out_pref = enc.forward_features_from_prefix(pref, aux, start_idx=2)
    assert float((ref["mulan_emb"] - out_pref["mulan_emb"]).abs().max().item()) < 1e-6
    # Stripping x_0_norm without passing it explicitly MUST still fail closed!
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        enc.forward_features_from_prefix(pref[:, 1:], aux, start_idx=2)
    for p in enc.stem.parameters():
        p.requires_grad = False
    for li in range(2):
        for p in enc.layers[li].parameters():
            p.requires_grad = False
    gc_cfg = GradCacheCoTrainConfig(encoder_eval_mode=True, encoder_unfreeze_blocks=2)
    ok, sidx, reason = can_cache_frozen_prefix(enc, gc_cfg)
    assert ok is True and sidx == 2 and reason == "ok"


# ============================================================================
# Exp 4b: MAMEX Modality-Complete Aspect Routing Tests
# ============================================================================


def test_mamex_step0_parity_simplex_pure_audio_and_loudness_invariance() -> None:
    torch.manual_seed(13)
    B, C, M = 3, 10, 8
    cfg = MAMEXRouterConfig(n_aspects=M, zero_init=True, vocal_suppress_init=0.0)
    router = MAMEXModalityRouter(cfg).eval()

    user_logits = torch.randn(B, M)
    stem_act = torch.rand(C, 4)
    dyn = torch.randn(C, 16)
    cand_mod = build_candidate_modality_features(stem_act, dyn)
    assert cand_mod.shape == (C, MAMEX_MODALITY_DIM)
    user_mod = torch.rand(B, MAMEX_MODALITY_DIM)

    # Loudness invariance: arbitrary / NaN mix_db at dynamics[:, 8] must have ZERO effect
    dyn_loud = dyn.clone()
    dyn_loud[:, MIX_DB_DYNAMICS_INDEX] = 999.0
    dyn_nan = dyn.clone()
    dyn_nan[:, MIX_DB_DYNAMICS_INDEX] = float("nan")
    assert float((build_candidate_modality_features(stem_act, dyn_loud) - cand_mod).abs().max().item()) == 0.0
    assert float((build_candidate_modality_features(stem_act, dyn_nan) - cand_mod).abs().max().item()) == 0.0

    with torch.no_grad():
        g_shared = router(user_logits, cand_mod, user_mod_feats=user_mod, check_finite=True)
        g_per_u = router(
            user_logits, cand_mod.unsqueeze(0).expand(B, C, -1), user_mod_feats=user_mod, check_finite=True
        )
        expected = torch.softmax(user_logits, dim=-1).unsqueeze(1).expand(B, C, M)

    assert float((g_shared - expected).abs().max().item()) < 1e-6
    assert float((g_shared - g_per_u).abs().max().item()) < 1e-6
    assert float((g_shared.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6

    # pure_audio_only zeroes taste_direct aspect 7 strictly
    with torch.no_grad():
        g_pa = router(user_logits, cand_mod, pure_audio_only=True, check_finite=True)
    assert float(g_pa[:, :, TASTE_DIRECT_ASPECT_INDEX].abs().max().item()) == 0.0
    assert float((g_pa.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6


def test_mamex_vocal_suppression_routes_instrumentals_and_has_live_grads() -> None:
    torch.manual_seed(17)
    B, C, M = 4, 8, 8
    cfg = MAMEXRouterConfig(n_aspects=M, zero_init=True, vocal_suppress_init=3.0)
    router = MAMEXModalityRouter(cfg)
    user_logits = torch.zeros(B, M)
    # Candidate 0 = pure vocal (p_vocal=1.0), Candidate 1 = pure instrumental (p_vocal=0.0)
    cand_mod = torch.full((C, MAMEX_MODALITY_DIM), 0.5)
    cand_mod[0, 0] = 1.0
    cand_mod[1, 0] = 0.0
    user_mod = torch.rand(B, MAMEX_MODALITY_DIM)
    aspect_scores = torch.randn(B, C, M)

    scores, g = router.score_aspects(aspect_scores, user_logits, cand_mod, user_mod_feats=user_mod, check_finite=True)
    # Instrumental track MUST route strictly less weight to vocal aspect & more to non-vocal experts
    assert float(g[:, 1, VOCAL_LYRIC_ASPECT_INDEX].mean().item()) < 0.2 * float(
        g[:, 0, VOCAL_LYRIC_ASPECT_INDEX].mean().item()
    )
    non_voc_idx = [i for i in range(M) if i != VOCAL_LYRIC_ASPECT_INDEX]
    assert float(g[:, 1, non_voc_idx].sum(dim=-1).mean().item()) > float(
        g[:, 0, non_voc_idx].sum(dim=-1).mean().item()
    )

    # Dead-grad check across router parameters after 1 non-zero init step
    nn.init.normal_(router.cand_fc2.weight, std=0.02)
    nn.init.normal_(router.int_out.weight, std=0.02)
    nn.init.normal_(router.hadamard_out.weight, std=0.02)
    scores2, _ = router.score_aspects(aspect_scores, user_logits, cand_mod, user_mod_feats=user_mod)
    target = torch.randn_like(scores2)
    loss = F.mse_loss(scores2, target)
    loss.backward()
    live_params = sum(
        1 for p in router.parameters() if p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.abs().max() > 0
    )
    assert live_params == sum(1 for _ in router.parameters()), "Dead gradient detected in MAMEXModalityRouter"


def test_mamex_default_zero_vocal_suppress_live_grad_and_bf16() -> None:
    """P0-1 & P1-1 guard: default vocal_suppress_init=0.0 must have live grad & router must run in bf16."""
    torch.manual_seed(19)
    cfg = MAMEXRouterConfig(n_aspects=6, taste_direct_idx=None, zero_init=True, vocal_suppress_init=0.0)
    router = MAMEXModalityRouter(cfg)
    user_logits = torch.zeros(2, 6)
    cand_mod = torch.full((4, MAMEX_MODALITY_DIM), 0.5)
    cand_mod[:, 0] = 0.0  # pure instrumental -> (1 - p_vocal) == 1.0
    user_mod = torch.rand(2, MAMEX_MODALITY_DIM)
    aspect_scores = torch.randn(2, 4, 6)
    target = torch.randn(2, 4)

    opt = torch.optim.Adam(router.parameters(), lr=0.1)
    opt.zero_grad()
    sc, _ = router.score_aspects(aspect_scores, user_logits, cand_mod, user_mod_feats=user_mod)
    F.mse_loss(sc, target).backward()
    assert router.raw_vocal_suppress.grad is not None
    assert float(router.raw_vocal_suppress.grad.abs().item()) > 1e-6, "Dead grad at vocal_suppress_init=0.0!"
    opt.step()
    assert float(router.raw_vocal_suppress.abs().item()) > 1e-4

    # P1-1: bfloat16 model weights execute cleanly without mixed-dtype crash
    router_bf16 = MAMEXModalityRouter(cfg).to(dtype=torch.bfloat16)
    sc_bf, g_bf = router_bf16.score_aspects(
        aspect_scores.to(torch.bfloat16),
        user_logits.to(torch.bfloat16),
        cand_mod.to(torch.bfloat16),
        user_mod_feats=user_mod.to(torch.bfloat16),
    )
    assert sc_bf.dtype == torch.bfloat16 and bool(torch.isfinite(sc_bf).all())
    assert bool(torch.isfinite(g_bf).all())


def test_mamex_fail_closed_nan_inf_and_noise_mutant() -> None:
    router = MAMEXModalityRouter(MAMEXRouterConfig(n_aspects=6, taste_direct_idx=None))
    u = torch.zeros(2, 6)
    m_bad = torch.zeros(4, MAMEX_MODALITY_DIM)
    m_bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        router(u, m_bad, check_finite=True)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        build_candidate_modality_features_np(np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32))

    # Adversarial Gaussian noise mutant -> AUC ~ 0.50, NDCG near random floor
    rng = np.random.default_rng(123)
    U_n, N_c = 40, 200
    noise_scores = torch.from_numpy(rng.standard_normal((U_n, N_c, 6)).astype(np.float32))
    noise_mod = torch.from_numpy(rng.uniform(0.0, 1.0, size=(N_c, MAMEX_MODALITY_DIM)).astype(np.float32))
    with torch.no_grad():
        sc, _ = router.score_aspects(noise_scores, torch.zeros(U_n, 6), noise_mod, check_finite=True)
    sc_np = sc.numpy()
    aucs, ndcgs = [], []
    for i in range(U_n):
        y = np.zeros(N_c, dtype=np.float64)
        y[rng.choice(N_c, size=5, replace=False)] = 1.0
        aucs.append(roc_auc(sc_np[i], y > 0))
        ndcgs.append(ndcg_at_k(sc_np[i], y, k=20, seed=i))
    mean_auc = float(np.mean(aucs))
    mean_ndcg = float(np.mean(ndcgs))
    assert 0.42 <= mean_auc <= 0.58, f"Noise mutant AUC drifted from 0.50: {mean_auc}"
    assert mean_ndcg < 0.12, f"Noise mutant NDCG suspiciously inflated: {mean_ndcg}"


# ============================================================================
# Exp 6a: Gated-MIMA Sinkhorn Multi-Interest Residual Tests
# ============================================================================


def test_mima_sinkhorn_doubly_stochastic_masked_and_xla_static() -> None:
    torch.manual_seed(23)
    # 1. Square unmasked (B=4, K=6, K=6) on unit-sphere cosine similarities [-1, 1]
    u = F.normalize(torch.randn(4, 6, 32), dim=-1)
    v = F.normalize(torch.randn(4, 6, 32), dim=-1)
    sim_sq = torch.bmm(u, v.transpose(1, 2))
    P_sq = mima_exclusive_assign(sim_sq, eps=0.2, n_iters=5)
    assert P_sq.shape == (4, 6, 6)
    assert bool(torch.isfinite(P_sq).all())
    assert float((P_sq.sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((P_sq.sum(dim=-2) - 1.0).abs().max().item()) < 5e-2
    # Tighter doubly-stochastic convergence with more iterations on the same similarity kernel
    P_sq25 = mima_exclusive_assign(sim_sq, eps=0.2, n_iters=25)
    assert float((P_sq25.sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((P_sq25.sum(dim=-2) - 1.0).abs().max().item()) < 1e-4

    # 2. Rectangular (B=3, K_pos=24, K_m=6) on unit-sphere cosine similarities with padded masks + all-False row!
    u_r = F.normalize(torch.randn(3, 24, 32), dim=-1)
    v_r = F.normalize(torch.randn(3, 6, 32), dim=-1)
    sim_rect = torch.bmm(u_r, v_r.transpose(1, 2))
    mask = torch.zeros(3, 24, dtype=torch.bool)
    mask[0, :24] = True
    mask[1, :12] = True
    # mask[2] is all-False!
    P_rect = mima_exclusive_assign(sim_rect, pos_mask=mask, eps=0.15, n_iters=5)
    assert bool(torch.isfinite(P_rect).all())
    # Masked rows are exact 0.0
    assert float(P_rect[1, 12:].abs().max().item()) == 0.0
    assert float(P_rect[2].abs().max().item()) == 0.0
    # Valid rows sum to 1.0; prototype column loads balanced at N_valid / K_m
    assert float((P_rect[0].sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((P_rect[0].sum(dim=-2) - 4.0).abs().max().item()) < 0.25
    assert float((P_rect[1, :12].sum(dim=-1) - 1.0).abs().max().item()) < 1e-4
    assert float((P_rect[1, :12].sum(dim=-2) - 2.0).abs().max().item()) < 0.20


def test_mima_sinkhorn_inf_fail_closed_and_masked_nan_no_grad_leak() -> None:
    """P0-5/A/B/C guard: valid ±Inf (incl single -Inf) fails closed; masked NaN (incl all-False slot 0)
    never leaks NaN into gradients or mima_exclusive_assignment_loss."""
    # +Inf fails closed
    sim_inf = torch.zeros(1, 4, 4)
    sim_inf[0, 0, 0] = float("inf")
    P_inf = mima_exclusive_assign(sim_inf, eps=0.2, n_iters=5)
    assert not bool(torch.isfinite(P_inf).all()), "Sinkhorn silently failed open on +Inf!"

    # Single valid -Inf also fails closed (must NOT silently normalize over remaining finite entries!)
    sim_ninf = torch.zeros(1, 4, 4)
    sim_ninf[0, 0, 0] = float("-inf")
    P_ninf = mima_exclusive_assign(sim_ninf, eps=0.2, n_iters=5)
    assert not bool(torch.isfinite(P_ninf).all()), "Sinkhorn silently failed open on single valid -Inf!"

    # NaN in masked rows AND in slot 0 of an all-False batch row must NOT leak NaN grads or NaN loss!
    sim = torch.randn(2, 6, 4)
    sim[0, 4:, :] = float("nan")
    sim[1, :, :] = float("nan")  # All-False row with NaN in slot 0!
    sim.requires_grad_(True)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [False, False, False, False, False, False],
        ]
    )
    P = mima_exclusive_assign(sim, pos_mask=mask, eps=0.2, n_iters=5)
    assert bool(torch.isfinite(P).all())
    assert float(P[0, 4:].abs().max().item()) == 0.0
    assert float(P[1].abs().max().item()) == 0.0
    P.sum().backward()
    assert sim.grad is not None
    assert bool(torch.isfinite(sim.grad).all()), "Masked/all-False NaN leaked into gradients!"

    # mima_exclusive_assignment_loss must also stay finite + finite grads when NaN is strictly in masked rows
    for detach_flag in (True, False):
        sim2 = torch.randn(2, 6, 4)
        sim2[0, 4:, :] = float("nan")
        sim2[1, :, :] = float("nan")
        sim2.requires_grad_(True)
        loss, l_asg, _ = mima_exclusive_assignment_loss(sim2, pos_mask=mask, eps=0.2, tau=0.2, n_iters=5, detach_plan=detach_flag)
        assert bool(torch.isfinite(loss)) and bool(torch.isfinite(l_asg)), f"Masked NaN poisoned loss (detach={detach_flag})"
        loss.backward()
        assert sim2.grad is not None and bool(torch.isfinite(sim2.grad).all())
        assert float(sim2.grad[0, 4:].abs().max().item()) == 0.0
        assert float(sim2.grad[1].abs().max().item()) == 0.0


def test_mima_sinkhorn_gradients_and_prevents_prototype_collapse() -> None:
    torch.manual_seed(29)
    # 1. Verify differentiable gradients flow through 5-step Sinkhorn (both detach_plan=False and True)
    for detach_flag in (False, True):
        sim = torch.randn(2, 12, 4, requires_grad=True)
        loss, l_asg, l_ort = mima_exclusive_assignment_loss(sim, eps=0.15, tau=0.15, n_iters=5, detach_plan=detach_flag)
        assert bool(torch.isfinite(loss))
        loss.backward()
        assert sim.grad is not None and bool(torch.isfinite(sim.grad).all())
        assert float(sim.grad.abs().max().item()) > 1e-4

    # 2. Synthetic 4-cluster multi-interest user: start prototypes collapsed (within_proto_cos > 0.98!),
    # optimize MIMA exclusive assignment loss and verify collapse is broken (`within_proto_cos <= 0.45`)!
    D, K_m = 32, 4
    centers = F.normalize(torch.eye(K_m, D), dim=-1)  # 4 orthogonal taste clusters
    # 24 positives (6 per cluster + tiny noise)
    pos = torch.cat([centers[k : k + 1].expand(6, D) + 0.05 * torch.randn(6, D) for k in range(K_m)], dim=0)
    pos = F.normalize(pos, dim=-1).unsqueeze(0)  # (1, 24, D)

    base_dir = F.normalize(torch.randn(1, 1, D), dim=-1)
    protos = torch.nn.Parameter((base_dir + 0.02 * torch.randn(1, K_m, D)).clone())
    assert float(compute_within_proto_cos(protos.detach()).item()) > 0.95

    opt = torch.optim.Adam([protos], lr=0.15)
    for _ in range(80):
        opt.zero_grad()
        p_norm = F.normalize(protos, dim=-1)
        sim_pk = torch.einsum("bpd,bkd->bpk", pos, p_norm)
        loss, _, _ = mima_exclusive_assignment_loss(sim_pk, eps=0.10, tau=0.10, n_iters=5, protos=p_norm, ortho_weight=0.5)
        loss.backward()
        opt.step()

    wpc_after = float(compute_within_proto_cos(protos.detach()).item())
    assert wpc_after <= 0.45, f"MIMA failed to prevent prototype collapse: within_proto_cos={wpc_after}"


def test_spectral_entropy_q1_vs_q4_and_gated_mima_deadzone() -> None:
    torch.manual_seed(31)
    D = 64
    basis = F.normalize(torch.randn(4, D), dim=-1)
    # Orthogonalize 4 cluster centers via QR
    q_mat, _ = torch.linalg.qr(basis.T)
    centers = q_mat.T[:4]  # (4, D) orthonormal

    def _make_hist(n_clusters: int, L: int) -> torch.Tensor:
        xs = [centers[i % n_clusters] + 0.08 * torch.randn(D) for i in range(L)]
        return F.normalize(torch.stack(xs, dim=0), dim=-1)

    h_q1_short = _make_hist(1, 32)
    h_q1_long = _make_hist(1, 128)
    h_q4_short = _make_hist(4, 32)
    h_q4_long = _make_hist(4, 128)

    e_q1_s = float(compute_audio_spectral_entropy(h_q1_short, top_k_eigs=8).item())
    e_q1_l = float(compute_audio_spectral_entropy(h_q1_long, top_k_eigs=8).item())
    e_q4_s = float(compute_audio_spectral_entropy(h_q4_short, top_k_eigs=8).item())
    e_q4_l = float(compute_audio_spectral_entropy(h_q4_long, top_k_eigs=8).item())

    # Narrow Q1 MUST have strictly lower spectral entropy than eclectic Q4 regardless of history length!
    assert e_q1_s < e_q4_s - 0.15, f"Q1 ({e_q1_s}) not separated from Q4 ({e_q4_s})"
    assert e_q1_l < e_q4_l - 0.15, f"Q1 long ({e_q1_l}) not separated from Q4 long ({e_q4_l})"
    assert e_q1_l < e_q4_s - 0.10, f"Length confound broke Q1_long ({e_q1_l}) < Q4_short ({e_q4_s})"

    # Sinkhorn prototype extractor keeps within_proto_cos low on Q4
    protos_q4, wpc_q4 = extract_sinkhorn_prototypes(h_q4_long, n_protos=4)
    assert float(wpc_q4.item()) <= 0.45

    # Gated-MIMA with Q1 deadzone leaves Q1 completely untouched (0.0 diff) while boosting Q4!
    mid_h = 0.5 * (e_q1_s + e_q4_s)
    mima = GatedMIMAMultiInterestResidual(
        GatedMIMAConfig(
            n_protos=4,
            tau=0.12,
            eta_max=0.25,
            entropy_threshold=mid_h,
            entropy_sharpness=20.0,
            hard_q1_deadzone=0.15,
        )
    )
    protos_q1, _ = extract_sinkhorn_prototypes(h_q1_short, n_protos=4)
    protos_b = torch.stack([protos_q1, protos_q4], dim=0)  # (2, 4, D)
    ent_b = torch.tensor([e_q1_s, e_q4_s], dtype=torch.float32)
    cands = F.normalize(torch.randn(20, D), dim=-1)
    base_s = torch.randn(2, 20)
    out = mima(base_s, protos_b, cands, ent_b, check_finite=True)

    assert float(out["eta"][0].item()) == 0.0, f"Q1 gate should be exact 0.0, got {out['eta'][0].item()}"
    assert float((out["scores"][0] - base_s[0]).abs().max().item()) == 0.0
    assert float(out["eta"][1].item()) > 0.15

    # NaN fail-closed check
    bad_base = base_s.clone()
    bad_base[0, 0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        mima(bad_base, protos_b, cands, ent_b, check_finite=True)


# ============================================================================
# Exp 6b: Signed MaxSim Skip Veto & Zero-Leakage lb_2852_skips Tests
# ============================================================================


def test_signed_maxsim_negation_monotonicity_energy_gate_and_grads() -> None:
    torch.manual_seed(37)
    D, K_neg = 32, 4
    veto_head = SignedMaxSimVetoHead(
        SignedMaxSimVetoConfig(dim=D, n_neg_protos=K_neg, max_veto_penalty=3.0, init_beta=5.0, init_margin=0.20)
    )

    # Construct orthogonal unit basis vectors: e0 = negative prototype direction, e1 = orthogonal safe direction
    e0 = torch.zeros(D)
    e0[0] = 1.0
    e1 = torch.zeros(D)
    e1[1] = 1.0
    neg_protos = e0.view(1, 1, D).expand(1, K_neg, D).clone()  # (B=1, K_neg, D)

    # Sweep candidate alignment cosine c in [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 0.95, 1.0]
    cos_grid = torch.tensor([-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 0.95, 1.0], dtype=torch.float32)
    cand_vecs = []
    for c_val in cos_grid:
        s_val = torch.sqrt((1.0 - c_val * c_val).clamp_min(0.0))
        cand_vecs.append(c_val * e0 + s_val * e1)
    cand_tokens = torch.stack(cand_vecs, dim=0).unsqueeze(1)  # (C=8, T=1, D)
    pos_scores = torch.zeros(1, len(cos_grid))

    out = veto_head(pos_scores, neg_protos, cand_tokens, has_neg=torch.tensor([True]), check_finite=True)
    scores = out["scores"][0]
    veto = out["veto"][0]

    # Bounded non-positive
    assert float(veto.max().item()) <= 0.0
    assert float(veto.min().item()) >= -3.0
    # Strict negation monotonicity: as alignment with negative prototype increases, score monotonically decreases
    diffs = scores[1:] - scores[:-1]
    assert bool((diffs <= 1e-6).all()), f"Negation monotonicity violated: scores={scores.tolist()}"
    assert float(scores[-1].item()) < float(scores[0].item()) - 0.5

    # Energy gate == 0 (silent vocal stem on instrumental) => exact 0.0 veto (zero false vetoes!)
    zero_gate = torch.zeros(len(cos_grid), 1)
    out_silent = veto_head(pos_scores, neg_protos, cand_tokens, token_gate=zero_gate, has_neg=torch.tensor([True]))
    assert float(out_silent["veto"].abs().max().item()) == 0.0

    # has_neg == False => exact 0.0 veto
    out_noneg = veto_head(pos_scores, neg_protos, cand_tokens, has_neg=torch.tensor([False]))
    assert float(out_noneg["veto"].abs().max().item()) == 0.0

    # Live gradients check
    neg_p_grad = neg_protos.clone().detach().requires_grad_(True)
    out_g = veto_head(pos_scores, neg_p_grad, cand_tokens, has_neg=torch.tensor([True]))
    out_g["scores"].mean().backward()
    for name, p in veto_head.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().max().item()) > 1e-6, (
            f"Dead grad in SignedMaxSimVetoHead.{name}"
        )

    # NaN fail-closed check (both cand_tokens and pos_scores)
    bad_tok = cand_tokens.clone()
    bad_tok[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        veto_head(pos_scores, neg_protos, bad_tok, check_finite=True)
    bad_pos = pos_scores.clone()
    bad_pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        veto_head(bad_pos, neg_protos, cand_tokens, check_finite=True)

    # P0-6 guard: zero-padded / zero-weight negative prototype slots must NOT trigger false vetoes!
    neg_1real = torch.zeros(1, K_neg, D)
    neg_1real[0, 0] = e0
    neg_w_1real = torch.tensor([[1.0] + [0.0] * (K_neg - 1)])
    # Candidate completely opposite e0 (cos == -1.0)
    opp_tok = (-e0).view(1, 1, D)
    v_padded, wm_padded = veto_head.compute_veto(
        neg_1real, opp_tok, neg_weights=neg_w_1real, has_neg=torch.tensor([True])
    )
    veto_1slot = SignedMaxSimVetoHead(
        SignedMaxSimVetoConfig(dim=D, n_neg_protos=1, max_veto_penalty=3.0, init_beta=5.0, init_margin=0.20)
    )
    v_single, wm_single = veto_1slot.compute_veto(
        e0.view(1, 1, D), opp_tok, has_neg=torch.tensor([True])
    )
    assert float((v_padded - v_single).abs().max().item()) < 1e-5, (
        f"Padded zero neg_protos triggered false veto: padded={v_padded.item()} vs single={v_single.item()}"
    )
    assert float(wm_padded.item()) < -0.99 and float(wm_single.item()) < -0.99


def test_lb_2852_loader_zero_leakage_planted_leak_scrub_and_causal_join(tmp_path: Path) -> None:
    sdir = tmp_path / "lb_skips"
    sdir.mkdir()

    # Build synthetic binary files matching exact SKIP_REC (20B) and OAD_REC (16B) layouts
    # uid=1 (alice_clean), uid=2 (bob_eval_leak)
    # track 0 (clean_artist), track 1 (leaked_eval_artist)
    (sdir / "uid_map.tsv").write_text("1\talice_clean\n2\tbob_eval_leak\n", encoding="utf-8")
    cm = {
        "fields": [
            "deezer_track_id",
            "deezer_artist_id",
            "recording_mbid",
            "artist_mbid",
            "art_norm",
            "art_coll",
            "art_title_norm",
            "art_title_coll",
        ],
        "n_tracks": 2,
        "meta": {
            "0": ["", "", "mbid-clean-0", "", "clean band", "cleanband", "clean band||song a", "cleanband||songa"],
            "1": ["", "", "mbid-leak-1", "", "sealed artist", "sealedartist", "sealed artist||song b", "sealedartist||songb"],
        },
    }
    (sdir / "catalog_meta.json").write_text(json.dumps(cm), encoding="utf-8")

    # skips_exact: (uid=1, ts=100, track=0 clean), (uid=1, ts=500, track=0 future), (uid=2, ts=120, track=0 leaked user)
    raw_ex = b"".join([
        SKIP_STRUCT.pack(1, 100, 18, 3, 210, 0),
        SKIP_STRUCT.pack(1, 500, 12, 1, 180, 0),
        SKIP_STRUCT.pack(2, 120, 20, 0, -1, 0),
    ])
    (sdir / "skips_exact.bin").write_bytes(raw_ex)
    (sdir / "skips_cat.bin").write_bytes(b"")
    # oad: (uid=1, ts=110, track=0, OAD_SHARED), (uid=1, ts=130, track=1 leaked track, ABANDONED)
    raw_oad = b"".join([
        OAD_STRUCT.pack(1, 110, 0, OAD_FLAG_SHARED_90D),
        OAD_STRUCT.pack(1, 130, 1, OAD_FLAG_ABANDONED_90D),
    ])
    (sdir / "oad.bin").write_bytes(raw_oad)

    bl = ZeroLeakageBlocklist()
    bl.add_blocked_user(username="bob_eval_leak")
    bl.add_blocked_track_meta({"artist": "Sealed Artist", "title": "Song B", "recording_mbid": "mbid-leak-1"})

    # 1. Fail-closed when neither blocklist nor data_dir is provided (P0-3!)
    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        load_lb_2852_skips(sdir, blocklist=None, data_dir=None, load_feedback=False)
    ds_unv = load_lb_2852_skips(sdir, blocklist=None, data_dir=None, allow_unverified=True, load_feedback=False)
    assert ds_unv.audit["zero_overlap_verified"] is False

    # 2. Fail-closed on planted leak when fail_on_leak=True
    with pytest.raises(RuntimeError, match="FAIL-CLOSED ZERO-LEAKAGE VIOLATION"):
        load_lb_2852_skips(sdir, blocklist=bl, fail_on_leak=True, scrub=False, load_feedback=False)

    # 3. Scrub mode removes all leaked user & track records cleanly
    ds = load_lb_2852_skips(sdir, blocklist=bl, fail_on_leak=False, scrub=True, load_feedback=False)
    assert ds.audit["zero_overlap_verified"] is True
    assert ds.audit["violations_detected"] >= 2
    assert len(ds.skips_exact) == 2
    assert set(ds.skips_exact["uid"].tolist()) == {1}
    assert len(ds.oad_all) == 1
    assert set(ds.oad_all["track_idx"].tolist()) == {0}

    # 4. Causal joiner enforces BOTH per-event ts causality AND 90-day OAD lookahead horizon (P0-4!)
    # skip at ts=100, OAD at ts=110 (90d lookahead matures at 110 + OAD_LOOKAHEAD_WINDOW_SEC!)
    t_oad_mature = 110 + OAD_LOOKAHEAD_WINDOW_SEC
    joined = join_lb_skips_to_user_histories(
        ds,
        {"alice_clean": [(0, 90), (0, 120), (0, t_oad_mature + 10)]},
        strict_causal_max_ts={"alice_clean": t_oad_mature + 10},
    )
    # pos 0 (ts=90 < skip 100): False! pos 1 (ts=120 >= 100): skip True, OAD still False (within 90d)!
    # pos 2 (ts >= 110 + 90d): BOTH skip and OAD True!
    assert joined["alice_clean"]["rapid_advance_skip_flag"].tolist() == [False, True, True]
    assert joined["alice_clean"]["one_and_done_flag"].tolist() == [False, False, True]
    assert joined["alice_clean"]["abandoned_flag"].tolist() == [False, False, False]

    # Cutoff inside the 90-day OAD window (110 + 10d < 110 + 90d) MUST exclude OAD lookahead!
    joined_short = join_lb_skips_to_user_histories(
        ds,
        {"alice_clean": [(0, 110 + 10 * 86400)]},
        strict_causal_max_ts={"alice_clean": 110 + 10 * 86400},
    )
    assert joined_short["alice_clean"]["rapid_advance_skip_flag"].tolist() == [True]
    assert joined_short["alice_clean"]["one_and_done_flag"].tolist() == [False]

    # 5. Aggregate catalog skip stats
    agg = aggregate_catalog_skip_stats(ds)
    assert agg["skip_exact_cnt"][0] == 2.0
    assert agg["skip_exact_cnt"][1] == 0.0
    assert agg["oad_cnt"][0] == 1.0

    # 6. Truncated binary file fails closed
    (sdir / "skips_exact.bin").write_bytes(raw_ex + b"\x00\x01")
    with pytest.raises(ValueError, match="not divisible"):
        load_lb_2852_skips(sdir, blocklist=bl, load_feedback=False)


def test_lb_2852_real_data_ro_smoke() -> None:
    """Guardrail #3 read-only smoke test against local `outputs/lb_2852_skips` when present."""
    main_root = Path("/home/q/Development/Projects/music-discovery")
    main_skips = main_root / "outputs/lb_2852_skips"
    if not (main_skips / "skips_exact.bin").is_file():
        pytest.skip("local outputs/lb_2852_skips not present")
    assert (main_skips / "skips_exact.bin").stat().st_size == 184851 * SKIP_REC_BYTES
    assert (main_skips / "oad.bin").stat().st_size == (515528 + 1315599) * OAD_REC_BYTES
    # Unverified inspect explicitly sets zero_overlap_verified=False
    ds_raw = load_lb_2852_skips(main_skips, allow_unverified=True, load_feedback=True)
    assert ds_raw.audit["zero_overlap_verified"] is False
    assert len(ds_raw.skips_exact) == 184851
    assert len(ds_raw.oad_shared) == 515528
    assert len(ds_raw.abandoned) == 1315599
    assert ds_raw.n_catalog_tracks == 141782
    # Verified zero-leakage check against a real read-only personal library blocklist slice
    bl_ro = ZeroLeakageBlocklist()
    bl_ro.add_blocked_user(username="hisamiowo")
    ds_ver = load_lb_2852_skips(main_skips, blocklist=bl_ro, fail_on_leak=True, load_feedback=True)
    assert ds_ver.audit["zero_overlap_verified"] is True
    assert ds_ver.audit["violations_detected"] == 0
