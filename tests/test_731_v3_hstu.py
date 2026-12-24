"""Deterministic CPU-only adversarial test suite for `#731` `EncoderV3-Chunk/AggNet` + `AudioHSTU-ColBERT`."""

from __future__ import annotations

import copy
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eigenrhythm.audio_hstu import (  # noqa: E402
    ENGAGEMENT_TIER_EXPLORATORY,
    ENGAGEMENT_TIER_ONE_AND_DONE,
    ENGAGEMENT_TIER_SKIP,
    ENGAGEMENT_TIER_STICKY,
    AudioHSTUColBERT,
    AudioHSTUConfig,
    AudioHSTULoss,
    AudioHSTULossConfig,
    GradedEngagement,
    SlowMemoryInput,
    TrackV3Features,
    compute_static_top5_csls_hubness,
    fuse_item_projection_into_encoder,
    scheduled_maxsim_temp,
)
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig  # noqa: E402
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    MIX_DB_DYNAMICS_INDEX,
    TASTE_DIRECT_ASPECT_INDEX,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    apply_variable_w_crop_dropout,
    compute_cross_aspect_decorrelation_loss,
    compute_encoder_v3_aux_losses,
    compute_preview_parity_dino_loss,
    compute_relative_window_positions,
)


def _make_synthetic_track_feats(
    lead: tuple[int, ...],
    d_aspect: int = 32,
    n_arc: int = 4,
    *,
    seed: int = 0,
) -> TrackV3Features:
    g = torch.Generator().manual_seed(seed)
    asp = torch.randn(*lead, 8, d_aspect, generator=g)
    asp = asp / asp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    arc = torch.randn(*lead, n_arc, d_aspect, generator=g)
    arc = arc / arc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dyn = torch.randn(*lead, 16, generator=g)
    dyn[..., 8] = -12.0  # dynamics[:, 8] == mix_db contract
    return TrackV3Features(aspects=asp, arc_tokens=arc, dynamics_16=dyn)


def _make_synthetic_engagement(B: int, L: int, *, seed: int = 0) -> GradedEngagement:
    g = torch.Generator().manual_seed(seed)
    base_tiers = [
        ENGAGEMENT_TIER_EXPLORATORY,
        ENGAGEMENT_TIER_STICKY,
        ENGAGEMENT_TIER_ONE_AND_DONE,
        ENGAGEMENT_TIER_SKIP,
    ]
    tiers = torch.tensor([[base_tiers[(i + b) % len(base_tiers)] for i in range(L)] for b in range(B)], dtype=torch.long)
    dt = torch.rand(B, L, generator=g) * 600.0 + 10.0
    sess = torch.cumsum((torch.rand(B, L, generator=g) > 0.65).long(), dim=1)
    plays = torch.randint(1, 6, (B, L), generator=g).float()
    comp = torch.rand(B, L, generator=g)
    return GradedEngagement(
        tier=tiers,
        delta_prev_sec=dt,
        session_id=sess,
        play_count=plays,
        completion_ratio=comp,
        is_skip_proxy=torch.zeros(B, L),
    )


# ---------------------------------------------------------------------------
# (a) Strict ts[t+1] Causality
# ---------------------------------------------------------------------------


def test_a_strict_ts_t_plus_1_causality() -> None:
    torch.manual_seed(7)
    cfg = AudioHSTUConfig.tiny()
    model = AudioHSTUColBERT(cfg).eval()

    B, L, C = 2, 10, 8
    hist_audio = _make_synthetic_track_feats((B, L), d_aspect=cfg.d_aspect, seed=1)
    eng = _make_synthetic_engagement(B, L, seed=2)
    hist_mask = torch.ones(B, L, dtype=torch.bool)
    hist_mask[1, 7:] = False  # variable valid length: row 0 -> L=10, row 1 -> L=7

    base = model.encode_history_causal(hist_audio, eng, hist_mask)["hist_ctx"]

    # Perturb EVERY future field at index > t_cut (t_cut = 4)
    t_cut = 4
    hist_audio_p = TrackV3Features(
        aspects=hist_audio.aspects.clone(),
        arc_tokens=hist_audio.arc_tokens.clone(),
        dynamics_16=hist_audio.dynamics_16.clone(),
    )
    hist_audio_p.aspects[:, t_cut + 1 :] = torch.randn_like(hist_audio_p.aspects[:, t_cut + 1 :])
    hist_audio_p.arc_tokens[:, t_cut + 1 :] = torch.randn_like(hist_audio_p.arc_tokens[:, t_cut + 1 :])
    hist_audio_p.dynamics_16[:, t_cut + 1 :] = 99.0

    eng_p = GradedEngagement(
        tier=eng.tier.clone(),
        delta_prev_sec=eng.delta_prev_sec.clone(),
        session_id=eng.session_id.clone(),
        play_count=eng.play_count.clone(),
        completion_ratio=eng.completion_ratio.clone(),
        is_skip_proxy=eng.is_skip_proxy.clone() if eng.is_skip_proxy is not None else None,
    )
    eng_p.tier[:, t_cut + 1 :] = ENGAGEMENT_TIER_SKIP
    eng_p.delta_prev_sec[:, t_cut + 1 :] = 123456.0
    eng_p.session_id[:, t_cut + 1 :] += 77
    eng_p.play_count[:, t_cut + 1 :] = 999.0
    eng_p.completion_ratio[:, t_cut + 1 :] = 0.01

    pert = model.encode_history_causal(hist_audio_p, eng_p, hist_mask)["hist_ctx"]
    diff_prefix = (base[:, : t_cut + 1] - pert[:, : t_cut + 1]).abs().max().item()
    assert diff_prefix == 0.0, f"Future token perturbation leaked into <= t_cut: max_abs_diff={diff_prefix}"

    # Verify future IS actually different after t_cut on valid slots
    diff_future = (base[0, t_cut + 1 :] - pert[0, t_cut + 1 :]).abs().max().item()
    assert diff_future > 1e-4, "Model appears insensitive to future token perturbation"

    # Strict last-valid-position masking for unshifted `is_skip_proxy` (prevents ts[L_b] leakage!)
    cand = _make_synthetic_track_feats((C,), d_aspect=cfg.d_aspect, seed=3)
    eng_sp0 = copy.deepcopy(eng)
    eng_sp0.tier.fill_(ENGAGEMENT_TIER_EXPLORATORY)
    eng_sp0.is_skip_proxy = torch.zeros(B, L)

    eng_sp1 = copy.deepcopy(eng_sp0)
    assert eng_sp1.is_skip_proxy is not None
    eng_sp1.is_skip_proxy[0, L - 1] = 1.0  # last valid pos for row 0
    eng_sp1.is_skip_proxy[1, 6] = 1.0  # last valid pos for row 1 (hist_mask[1, 7:] == False)

    out0 = model(hist_audio, eng_sp0, hist_mask, cand)
    out1 = model(hist_audio, eng_sp1, hist_mask, cand)
    assert float((out0["logits"] - out1["logits"]).abs().max().item()) == 0.0
    assert float((out0["veto"] - out1["veto"]).abs().max().item()) == 0.0
    assert bool(out1["has_neg"].any().item()) is False


# ---------------------------------------------------------------------------
# (b) NaN / Inf / Padding Mask Safety
# ---------------------------------------------------------------------------


def test_b_nan_and_padding_mask_safety() -> None:
    torch.manual_seed(11)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).train()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())

    B, S, Tf = 3, 6, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    wm = torch.ones(B, S, dtype=torch.bool)
    wm[0, 2:] = False
    wm[1, :] = False  # all-False window mask row!
    # Poison padded windows with NaN / Inf
    wf[0, 2:] = float("nan")
    wa[0, 2:] = float("inf")
    wf[1, :] = float("nan")
    wa[1, :] = float("-inf")

    e_out = enc.forward_windows(wf, wa, wm, return_teacher_preds=True)
    for k in ("aspects", "arc_tokens", "dynamics_16", "window_weights", "pred_vocal_lyric"):
        assert torch.isfinite(e_out[k]).all(), f"Non-finite EncoderV3 output {k} under padded NaN/all-False mask"
    assert float(e_out["aspects"][1].abs().max().item()) == 0.0

    # Poison vocal teacher with NaN even where mask is True (sanitize_teacher_target must fail-closed to 0)
    voc_t = torch.randn(B, enc_cfg.teacher_vocal_lyric_dim)
    voc_t[0, 0] = float("nan")
    voc_m = torch.ones(B, dtype=torch.bool)
    aux = compute_encoder_v3_aux_losses(
        e_out,
        valid_mask=wm.any(dim=-1),
        vocal_teacher_emb=voc_t,
        vocal_teacher_mask=voc_m,
    )
    assert torch.isfinite(aux.total).all()

    # AudioHSTU with NaN in masked history, all-False slow memory, and all-False negs
    L, L_s, C = 6, 4, 5
    hist_a = _make_synthetic_track_feats((B, L), d_aspect=hstu_cfg.d_aspect, seed=5)
    hist_m = torch.ones(B, L, dtype=torch.bool)
    hist_m[0, 3:] = False
    hist_a.aspects[0, 3:] = float("nan")
    hist_a.arc_tokens[0, 3:] = float("inf")
    hist_a.dynamics_16[0, 3:] = float("-inf")

    eng = _make_synthetic_engagement(B, L, seed=6)
    eng.delta_prev_sec[0, 3:] = float("nan")
    eng.completion_ratio[0, 3:] = float("nan")

    slow = SlowMemoryInput(
        aspects=torch.full((B, L_s, 8, hstu_cfg.d_aspect), float("nan")),
        play_count=torch.full((B, L_s), float("nan")),
        sticky_flag=torch.full((B, L_s), float("nan")),
        valid_mask=torch.zeros(B, L_s, dtype=torch.bool),
    )
    cand = _make_synthetic_track_feats((C,), d_aspect=hstu_cfg.d_aspect, seed=7)
    h_out = hstu(hist_a, eng, hist_m, cand, slow_memory=slow)
    assert torch.isfinite(h_out["logits"]).all()
    assert torch.isfinite(h_out["veto"]).all()

    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_mask[:, 0] = True
    l_out = loss_fn(h_out["logits"], pos_mask)
    total = aux.total + l_out.total
    assert torch.isfinite(total).all()
    total.backward()

    for name, p in list(enc.named_parameters()) + list(hstu.named_parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name} under masked NaN/Inf!"


# ---------------------------------------------------------------------------
# (c) bf16 Forward + Backward Finite Grads
# ---------------------------------------------------------------------------


def test_c_bf16_forward_backward_finite_grads() -> None:
    torch.manual_seed(17)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).train()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())

    B, S, Tf = 2, 6, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    wm = torch.ones(B, S, dtype=torch.bool)
    wm[1, 2:] = False

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        e_out = enc.forward_windows(wf, wa, wm, return_teacher_preds=True)
        tracks = TrackV3Features.from_encoder_v3_outputs(e_out)
        # Build 2x4 history and 2-item candidate pool from encoded tracks
        idx_h = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.long)
        hist_t = tracks.gather_leading(idx_h)
        eng = _make_synthetic_engagement(2, 4, seed=18)
        h_mask = torch.ones(2, 4, dtype=torch.bool)
        h_out = hstu(hist_t, eng, h_mask, tracks)
        pos_mask = torch.tensor([[True, False], [False, True]])
        l_hstu = loss_fn(h_out["logits"], pos_mask)
        l_aux = compute_encoder_v3_aux_losses(e_out)
        loss = l_hstu.total + l_aux.total

    assert torch.isfinite(loss).all()
    loss.backward()

    n_nonzero_enc = 0
    for name, p in enc.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"bf16 non-finite grad in encoder.{name}"
            if float(p.grad.abs().sum().item()) > 0.0:
                n_nonzero_enc += 1
    n_nonzero_hstu = 0
    for name, p in hstu.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"bf16 non-finite grad in hstu.{name}"
            if float(p.grad.abs().sum().item()) > 0.0:
                n_nonzero_hstu += 1
    assert n_nonzero_enc > 20 and n_nonzero_hstu > 20


# ---------------------------------------------------------------------------
# (d) 0%-CF Pure-Audio Mode & W=2 Preview-Parity vs W=6 Full-Track
# ---------------------------------------------------------------------------


def test_d_pure_audio_0pct_cf_and_preview_parity_w2_vs_w6() -> None:
    torch.manual_seed(23)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).eval()

    B, S, Tf = 4, 6, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    wm_full = torch.ones(B, S, dtype=torch.bool)
    wm_crop = torch.zeros(B, S, dtype=torch.bool)
    wm_crop[:, :2] = True

    # 1. Pure-audio 0%-CF mode zeros v_taste_direct (aspect 7) cleanly
    out_pa = enc.forward_windows(wf, wa, wm_full, include_cf=False, zero_taste_direct=True)
    assert float(out_pa["aspects"][:, TASTE_DIRECT_ASPECT_INDEX].abs().max().item()) == 0.0
    assert float(out_pa["aspects"][:, :7].norm(dim=-1).min().item()) > 0.99

    # 2. AudioHSTU in pure_audio_only=True is 100% invariant to perturbing aspect 7 (v_taste_direct)
    hist_a = _make_synthetic_track_feats((2, 6), d_aspect=hstu_cfg.d_aspect, seed=24)
    cand_a = _make_synthetic_track_feats((6,), d_aspect=hstu_cfg.d_aspect, seed=25)
    eng = _make_synthetic_engagement(2, 6, seed=26)
    hm = torch.ones(2, 6, dtype=torch.bool)

    hist_b = TrackV3Features(hist_a.aspects.clone(), hist_a.arc_tokens.clone(), hist_a.dynamics_16.clone())
    cand_b = TrackV3Features(cand_a.aspects.clone(), cand_a.arc_tokens.clone(), cand_a.dynamics_16.clone())
    hist_b.aspects[:, :, TASTE_DIRECT_ASPECT_INDEX] = torch.randn_like(hist_b.aspects[:, :, TASTE_DIRECT_ASPECT_INDEX]) * 50.0
    cand_b.aspects[:, TASTE_DIRECT_ASPECT_INDEX] = torch.randn_like(cand_b.aspects[:, TASTE_DIRECT_ASPECT_INDEX]) * 50.0

    r0 = hstu(hist_a, eng, hm, cand_a, pure_audio_only=True)
    r1 = hstu(hist_b, eng, hm, cand_b, pure_audio_only=True)
    assert float((r0["logits"] - r1["logits"]).abs().max().item()) == 0.0
    assert float(r0["g_u"][:, TASTE_DIRECT_ASPECT_INDEX].abs().max().item()) < 1e-6
    assert abs(float(r0["g_u"][:, :7].sum(dim=-1).mean().item()) - 1.0) < 1e-5

    # 3. W=2 preview crop vs W=6 full track equivalence + variable-W crop dropout + opt-in DINO-A loss
    out_w6 = enc.forward_windows(wf, wa, wm_full)
    out_w2 = enc.forward_windows(wf, wa, wm_crop)
    assert out_w6["aspects"].shape == out_w2["aspects"].shape == (B, 8, enc_cfg.d_aspect)
    assert out_w6["arc_tokens"].shape == out_w2["arc_tokens"].shape == (B, 4, enc_cfg.d_aspect)
    assert torch.isfinite(out_w6["aspects"]).all() and torch.isfinite(out_w2["aspects"]).all()

    g_rng = torch.Generator().manual_seed(99)
    wm_dropped = apply_variable_w_crop_dropout(wm_full, crop_windows=2, crop_prob=1.0, training=True, generator=g_rng)
    assert wm_dropped.shape == wm_full.shape
    assert (wm_dropped.sum(dim=-1) == 2).all()

    l_dino = compute_preview_parity_dino_loss(out_w2["aspects"], out_w6["aspects"])
    assert torch.isfinite(l_dino).all() and float(l_dino.item()) >= 0.0


# ---------------------------------------------------------------------------
# (e) XLA Static-Shape Invariance Across Padded Masks & Optional ASR Vocal Mask
# ---------------------------------------------------------------------------


def test_e_xla_static_shape_invariance_across_padded_masks() -> None:
    torch.manual_seed(31)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).eval()

    B, S, Tf = 3, 6, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    voc_emb = torch.randn(B, enc_cfg.teacher_vocal_lyric_dim)

    shapes_seen: list[tuple[tuple[int, ...], ...]] = []
    for n_valid_w, voc_on in ((2, False), (4, True), (6, False)):
        wm = torch.zeros(B, S, dtype=torch.bool)
        wm[:, :n_valid_w] = True
        e_out = enc.forward_windows(wf, wa, wm, return_teacher_preds=True)
        vmask = torch.full((B,), voc_on, dtype=torch.bool)
        aux = compute_encoder_v3_aux_losses(
            e_out,
            valid_mask=wm.any(dim=-1),
            vocal_teacher_emb=voc_emb,
            vocal_teacher_mask=vmask,
        )
        if not voc_on:
            assert float(aux.optional_teachers.item()) == 0.0
        else:
            assert float(aux.optional_teachers.item()) > 0.0 and torch.isfinite(aux.optional_teachers)

        shapes_seen.append(
            (
                tuple(e_out["aspects"].shape),
                tuple(e_out["arc_tokens"].shape),
                tuple(e_out["dynamics_16"].shape),
                tuple(e_out["window_weights"].shape),
                tuple(aux.total.shape),
            )
        )
    assert len(set(shapes_seen)) == 1, f"Dynamic output shapes across padded masks: {shapes_seen}"

    # Verify AudioHSTU output shapes are identical across varying history & slow valid counts
    h_shapes: list[tuple[tuple[int, ...], ...]] = []
    hist_a = _make_synthetic_track_feats((B, 8), d_aspect=hstu_cfg.d_aspect, seed=32)
    cand_a = _make_synthetic_track_feats((10,), d_aspect=hstu_cfg.d_aspect, seed=33)
    eng = _make_synthetic_engagement(B, 8, seed=34)
    for lh, ls in ((2, 0), (5, 3), (8, 6)):
        hm = torch.zeros(B, 8, dtype=torch.bool)
        hm[:, :lh] = True
        sm = torch.zeros(B, 6, dtype=torch.bool)
        if ls > 0:
            sm[:, :ls] = True
        slow = SlowMemoryInput(
            aspects=_make_synthetic_track_feats((B, 6), d_aspect=hstu_cfg.d_aspect, seed=35).aspects,
            play_count=torch.ones(B, 6),
            sticky_flag=torch.ones(B, 6),
            valid_mask=sm,
        )
        out = hstu(hist_a, eng, hm, cand_a, slow_memory=slow)
        h_shapes.append((tuple(out["logits"].shape), tuple(out["q_pos"].shape), tuple(out["q_neg"].shape), tuple(out["g_u"].shape)))
    assert len(set(h_shapes)) == 1, f"AudioHSTU shapes varied with mask lengths: {h_shapes}"


# ---------------------------------------------------------------------------
# (f) Backward Grad Flow Through All 8 Aspects + SongStructureAggNet + AudioHSTU + SkipVetoHead
# ---------------------------------------------------------------------------


def test_f_backward_grad_flow_all_8_aspects_aggnet_hstu_skipveto() -> None:
    torch.manual_seed(41)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).train()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())

    N_tracks, S, Tf = 6, 6, 36
    wf = torch.randn(N_tracks, S, 240, Tf)
    wa = torch.randn(N_tracks, S, Tf, 4)
    wm = torch.ones(N_tracks, S, dtype=torch.bool)
    wm[3:, 2:] = False

    e_out = enc.forward_windows(wf, wa, wm, return_teacher_preds=True)
    bank = TrackV3Features.from_encoder_v3_outputs(e_out)

    B, L, L_s = 2, 6, 4
    h_idx = torch.tensor([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], dtype=torch.long)
    s_idx = torch.tensor([[0, 2, 4, 1], [1, 3, 5, 0]], dtype=torch.long)
    eng = _make_synthetic_engagement(B, L, seed=42)
    hm = torch.ones(B, L, dtype=torch.bool)
    slow = SlowMemoryInput(
        aspects=bank.gather_leading(s_idx).aspects,
        play_count=torch.randint(1, 8, (B, L_s)).float(),
        sticky_flag=torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]]),
        valid_mask=torch.ones(B, L_s, dtype=torch.bool),
    )

    h_out = hstu(bank.gather_leading(h_idx), eng, hm, bank, slow_memory=slow)
    assert bool((h_out["veto"] <= 0.0).all().item()), "SkipVetoHead produced positive veto!"
    assert bool((h_out["veto"] >= -hstu_cfg.max_veto_penalty - 1e-5).all().item()), "SkipVetoHead exceeded bound!"

    # Verify exact 0.0 veto when user has no skips / one-and-done events
    eng_no_neg = copy.deepcopy(eng)
    eng_no_neg.tier.fill_(ENGAGEMENT_TIER_STICKY)
    with torch.no_grad():
        h_no_neg = hstu(bank.gather_leading(h_idx), eng_no_neg, hm, bank, slow_memory=slow)
        assert float(h_no_neg["veto"].abs().max().item()) == 0.0

    pos_mask = torch.zeros(B, N_tracks, dtype=torch.bool)
    pos_mask[0, 1] = True
    pos_mask[1, 4] = True
    oad_mask = torch.zeros(B, N_tracks, dtype=torch.bool)
    oad_mask[0, 2] = True
    skip_mask = torch.zeros(B, N_tracks, dtype=torch.bool)
    skip_mask[0, 3] = True
    skip_mask[1, 0] = True

    l_hstu = loss_fn(h_out["logits"], pos_mask, oad_neg_mask=oad_mask, skip_neg_mask=skip_mask)
    voc_t = torch.randn(N_tracks, enc_cfg.teacher_vocal_lyric_dim)
    voc_m = torch.ones(N_tracks, dtype=torch.bool)
    l_aux = compute_encoder_v3_aux_losses(e_out, vocal_teacher_emb=voc_t, vocal_teacher_mask=voc_m)
    total = l_hstu.total + l_aux.total
    total.backward()

    # Check non-zero finite grads on EVERY SINGLE ONE of the 8 aspect adapters
    for aname in ASPECT_NAMES_8:
        ad = enc.aspect_bank.adapters[aname]
        g_norm = sum(float(p.grad.abs().sum().item()) for p in ad.parameters() if p.grad is not None)
        assert g_norm > 0.0 and math.isfinite(g_norm), f"Dead grad in aspect adapter {aname}!"

    # Check SongStructureAggNet grads
    for sub_name, mod in (
        ("agg_net.blocks", enc.agg_net.blocks),
        ("agg_net.arc_out_proj", enc.agg_net.arc_out_proj),
    ):
        g_norm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert g_norm > 0.0 and math.isfinite(g_norm), f"Dead grad in {sub_name}!"
    assert enc.agg_net.agg_gate.grad is not None and float(enc.agg_net.agg_gate.grad.abs().sum().item()) > 0.0
    assert enc.agg_net.final_aspect_proj.grad is not None and float(enc.agg_net.final_aspect_proj.grad.abs().sum().item()) > 0.0

    # Check AudioHSTU-ColBERT + SlowMemoryBank + SkipVetoHead grads
    for sub_name, mod in (
        ("hstu.hstu_blocks", hstu.hstu_blocks),
        ("hstu.slow_bank", hstu.slow_bank),
        ("hstu.pos_cross_blocks", hstu.pos_cross_blocks),
        ("hstu.pos_self_blocks", hstu.pos_self_blocks),
        ("hstu.aspect_gate_mlp", hstu.aspect_gate_mlp),
        ("hstu.skip_veto", hstu.skip_veto),
    ):
        g_norm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert g_norm > 0.0 and math.isfinite(g_norm), f"Dead grad in {sub_name}!"
    assert hstu.item_aspect_proj.grad is not None and float(hstu.item_aspect_proj.grad.abs().sum().item()) > 0.0
    assert hstu.raw_logit_scale.grad is not None and float(hstu.raw_logit_scale.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# (g) Warm-Start #622b -> EncoderV3 Parity Smoke Test & Legacy #622b Untouched
# ---------------------------------------------------------------------------


def test_g_warmstart_622b_parity_and_pool_cf_temperature() -> None:
    torch.manual_seed(51)
    # Build tiny #622b-compatible EncoderV2Base (exact legacy config flags)
    v3_ws_cfg = EncoderV3Config.tiny(
        cross_attn_qk_norm=False,
        diff_lambda_bounds=None,
        layer_scale_init=1.0,
        drop_path_rate=0.0,
        pool_cf_temperature=3.0,
    )
    v2_cfg = v3_ws_cfg.to_encoder_v2_config()
    v2_cfg.layer_scale_init = 0.0  # legacy #622b has NO ls_attn / ls_ff tensors!
    v2_model = EncoderV2Base(v2_cfg).eval()

    # Save into exact #622b checkpoint layout (`model_state` + `ema_state.shadow` trainable-only overlay)
    full_sd = v2_model.state_dict()
    shadow_keys = [k for k in full_sd if k.startswith(("layers.3.", "mulan_head."))]
    fake_622b_ckpt = {
        "schema_version": 2,
        "arch_version": "v2.3.1-polish",
        "model_state": full_sd,
        "ema_state": {
            "decay": 0.995,
            "num_updates": 140,
            "trainable_only": True,
            "shadow": {k: full_sd[k].clone() for k in shadow_keys},
        },
    }

    v3_model = EncoderV3ChunkAggNet(v3_ws_cfg).eval()
    ws_info = v3_model.load_from_encoder_v2_622b(fake_622b_ckpt, strict_step0_parity=True)
    assert ws_info["source_key"] == "model_state+ema_state.shadow"
    assert ws_info["loaded_tensors"] == len(v2_model.state_dict())
    assert len(ws_info["unexpected_keys"]) == 0
    # Only newly added Audit #6 LayerScale parameters should be missing from legacy #622b
    assert all("ls_attn" in k or "ls_ff" in k for k in ws_info["missing_keys"])

    feats = torch.randn(2, 240, 36)
    aux = torch.randn(2, 36, 4)
    with torch.no_grad():
        v2_out = v2_model.forward_features(feats, aux, include_cf=True)
        v3_out = v3_model.forward(feats, aux, include_cf=True)

    for k in ("mulan_emb", "clap2_emb", "mert_emb", "clap2_l_emb", "cf_emb", "stream_compact", "dynamics_16"):
        diff = float((v2_out[k] - v3_out[k]).abs().max().item())
        assert diff < 1e-5, f"Step-0 #622b warm-start parity failed on {k}: max_abs_diff={diff}"

    # Verify v_taste_direct at step-0 matches cf_emb[:d_aspect] normalized (cosine > 0.99999)
    cf_prefix = v2_out["cf_emb"][:, : v3_ws_cfg.d_aspect]
    cf_prefix = cf_prefix / cf_prefix.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos_td = float((v3_out["aspects"][:, TASTE_DIRECT_ASPECT_INDEX] * cf_prefix).sum(dim=-1).min().item())
    assert cos_td > 0.99999, f"Step-0 v_taste_direct did not inherit #622b cf_emb: cos={cos_td}"

    # Verify WSP pool_cf T=3.0 increases effective token entropy vs T=1.0
    pool_cf = v3_model.chunk_encoder.cf_branch.pool_cf
    x_seq = torch.randn(4, 16, v3_ws_cfg.cf_side_adapter_dim) * 3.0
    with torch.no_grad():
        logits_raw = pool_cf.score(x_seq).float()
        w_t1 = torch.softmax(logits_raw / 1.0, dim=1)
        w_t3 = torch.softmax(logits_raw / 3.0, dim=1)
        eff_t1 = float((1.0 / (w_t1.pow(2).sum(dim=1))).mean().item())
        eff_t3 = float((1.0 / (w_t3.pow(2).sum(dim=1))).mean().item())
    assert eff_t3 > eff_t1, f"Expected pool_cf T=3.0 eff_n ({eff_t3}) > T=1.0 ({eff_t1})"

    # Verify production v2.3.1-polish config matches EncoderV3Config.from_622b_warmstart() trunk geometry
    prod_v2 = EncoderV2BaseConfig.v231_polish()
    prod_v3 = EncoderV3Config.from_622b_warmstart().to_encoder_v2_config()
    for field in ("d_model", "n_layers", "n_heads", "n_kv_heads", "ffn_dim", "stem_type", "stem_ffn_dim", "cf_dim", "clap2_l_dim"):
        assert getattr(prod_v2, field) == getattr(prod_v3, field), f"Prod #622b mismatch on {field}"


# ---------------------------------------------------------------------------
# (h) Foldable Linear Item Projection (`W_item_a`) Parity (< 1e-5)
# ---------------------------------------------------------------------------


def test_h_fuse_item_projection_into_encoder_parity() -> None:
    torch.manual_seed(61)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    hstu = AudioHSTUColBERT(hstu_cfg).eval()

    # Give AudioHSTU non-trivial learned linear W_item_a AND test optional P0-1 / Procrustes rotation R_a
    M, Da = enc_cfg.n_aspects, enc_cfg.d_aspect
    with torch.no_grad():
        w_item = torch.eye(Da).unsqueeze(0).repeat(M, 1, 1) + 0.35 * torch.randn(M, Da, Da)
        hstu.item_aspect_proj.copy_(w_item)
        # Random orthogonal rotations R_a per aspect
        q_list = [torch.linalg.qr(torch.randn(Da, Da)).Q for _ in range(M)]
        extra_rot = torch.stack(q_list, dim=0)

    N_tracks, S, Tf = 5, 6, 36
    wf = torch.randn(N_tracks, S, 240, Tf)
    wa = torch.randn(N_tracks, S, Tf, 4)
    wm = torch.ones(N_tracks, S, dtype=torch.bool)
    wm[3:, 2:] = False

    h_idx = torch.tensor([[0, 1, 2, 3], [4, 3, 2, 1]], dtype=torch.long)
    eng = _make_synthetic_engagement(2, 4, seed=62)
    hm = torch.ones(2, 4, dtype=torch.bool)

    with torch.no_grad():
        # Pre-fold: EncoderV3 -> R_a -> AudioHSTU (applies W_item_a internally)
        e_pre = enc.forward_windows(wf, wa, wm)
        asp_rot = torch.einsum("aij,naj->nai", extra_rot, e_pre["aspects"])
        asp_rot = asp_rot / asp_rot.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # Expected standalone aspects after folding W_item_a @ R_a
        asp_expected = hstu.project_item_aspects(asp_rot)
        bank_pre = TrackV3Features(aspects=asp_rot, arc_tokens=e_pre["arc_tokens"], dynamics_16=e_pre["dynamics_16"])
        h_pre = hstu(bank_pre.gather_leading(h_idx), eng, hm, bank_pre)

        # Fold W_item_a @ R_a directly into EncoderV3 (zero extra runtime layer!)
        fuse_info = fuse_item_projection_into_encoder(enc, hstu, extra_rotations=extra_rot, reset_hstu_proj=True)
        assert fuse_info["used_extra_rotations"] is True
        assert fuse_info["reset_hstu_proj"] is True
        eye_ref = torch.eye(Da).unsqueeze(0).expand(M, Da, Da)
        assert float((hstu.item_aspect_proj - eye_ref).abs().max().item()) == 0.0

        # Post-fold: standalone EncoderV3 -> AudioHSTU (with identity item_aspect_proj)
        e_post = enc.forward_windows(wf, wa, wm)
        bank_post = TrackV3Features.from_encoder_v3_outputs(e_post)
        h_post = hstu(bank_post.gather_leading(h_idx), eng, hm, bank_post)

    asp_diff = float((asp_expected - e_post["aspects"]).abs().max().item())
    logit_diff = float((h_pre["logits"] - h_post["logits"]).abs().max().item())
    assert asp_diff < 1e-5, f"Folded EncoderV3 aspect parity failed: max_abs_diff={asp_diff}"
    assert logit_diff < 1e-5, f"Folded AudioHSTU logit parity failed: max_abs_diff={logit_diff}"


# ---------------------------------------------------------------------------
# (i) Training Harness, Param Budget, P0-1 Whitening (0.02), Drive API v3 Uploader
# ---------------------------------------------------------------------------


def test_i_harness_param_budget_p01_whitening_and_drive_v3(tmp_path: Path) -> None:
    import train_731_v6e1 as t731

    # 1. Verify AudioHSTU-ColBERT base param count is inside 35-50M & item-ID mutant fails closed
    hstu_base = AudioHSTUColBERT(AudioHSTUConfig.base())
    n_hstu = sum(p.numel() for p in hstu_base.parameters())
    assert 35_000_000 <= n_hstu <= 50_000_000, f"AudioHSTU base params {n_hstu:,} outside 35-50M!"
    # Mutant: attaching a catalog-sized item-ID embedding must fail closed
    hstu_base._bad_item_table = nn.Embedding(1000, 16)
    with pytest.raises(AssertionError, match="Forbidden item-ID embedding table"):
        hstu_base.assert_no_item_id_tables()
    del hstu_base

    # 2. Verify V6E1 HBM budget fits comfortably within 32 GiB
    budget = t731.estimate_v6e1_hbm_gib(EncoderV3Config.base(), AudioHSTUConfig.base(), enable_self_distill=False)
    assert budget["estimated_peak_gib"] < 24.0 and budget["headroom_gib"] > 8.0

    # 3. Verify built-in P0-1 whitening (eps_ratio=0.02) on 8-aspect bank
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((64, 8, 32)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    allow = np.zeros(64, dtype=bool)
    allow[:48] = True
    whitened, w_map = t731.whiten_v3_aspect_bank_p01(raw, allow_mask=allow, eps_ratio=0.02)
    assert whitened.shape == raw.shape
    assert np.isfinite(whitened).all()
    assert set(w_map.keys()) == set(ASPECT_NAMES_8)
    norms = np.linalg.norm(whitened, axis=-1)
    assert float(np.abs(norms - 1.0).max()) < 1e-4

    # 4. Verify NativeDriveV3Uploader uses Google Drive API v3 resumable HTTP (zero rclone, secret from file)
    tok_file = tmp_path / "gdrive_tok.json"
    tok_file.write_text(json.dumps({"access_token": "test-secret-token-xyz"}), encoding="utf-8")
    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, body: bytes, headers: dict[str, str] | None = None):
            self._buf = io.BytesIO(body)
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _mock_urlopen(req: Any, timeout: float = 60.0) -> _FakeResp:
        del timeout
        calls.append((req.get_method(), req.full_url))
        if req.get_method() == "GET":
            return _FakeResp(b'{"files": []}')
        if req.get_method() == "POST":
            return _FakeResp(b"", headers={"Location": "https://www.googleapis.com/upload/drive/v3/session/abc"})
        if req.get_method() == "PUT":
            return _FakeResp(b'{"id": "file_123"}')
        raise AssertionError(f"Unexpected HTTP method {req.get_method()}")

    uploader = t731.NativeDriveV3Uploader(folder_id="folder_99", token_file=tok_file, urlopen_fn=_mock_urlopen)
    assert uploader.enabled is True

    # 5. End-to-end 2-step synthetic smoke (lean default: enable_self_distill=False)
    smoke_cfg = t731.Train731Config(
        preset="tiny",
        steps=2,
        batch_size=2,
        u_static=4,
        micro_bs=2,
        queue_size=4,
        enable_self_distill=False,
    )
    summary = t731.run_synthetic_smoke(smoke_cfg, out_dir=tmp_path / "run_smoke", uploader=uploader)
    assert summary["steps"] == 2
    assert math.isfinite(summary["metrics"]["loss_total"])
    assert summary["metrics"]["loss_dino"] == 0.0
    assert summary["metrics"]["loss_vocal_teacher"] == 0.0
    assert summary["drive_upload"]["uploaded"] is True
    assert summary["drive_upload"]["file_id"] == "file_123"
    methods = [m for m, _u in calls]
    assert methods[:2] == ["GET", "POST"] and len(methods) >= 4 and methods[-1] == "GET" and all(m == "PUT" for m in methods[2:-1])
    assert all("googleapis.com" in u for _m, u in calls)


# ---------------------------------------------------------------------------
# Gate Blocker Regression Tests (Blockers 1, 2, 3)
# ---------------------------------------------------------------------------


def test_gate_csls_invalid_slot_zero_contamination() -> None:
    """Blocker 2A: perturbing invalid CSLS slots (incl. NaN/Inf/1e6) gives 0.0 diff on valid r_top5 & 0.0 grad leak."""
    torch.manual_seed(701)

    # Case 1: Shared 3D catalog (C=10, 8, 16) with 1D cand_mask (6 valid, 4 invalid)
    C, M, Da = 10, 8, 16
    base = torch.randn(C, M, Da, dtype=torch.float32)
    base = base / base.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    mask_1d = torch.tensor([True, True, False, True, False, True, True, False, True, False], dtype=torch.bool)

    x_clean = base.clone().detach().requires_grad_(True)
    r_clean = compute_static_top5_csls_hubness(x_clean, k=5, cand_mask=mask_1d)
    assert r_clean.shape == (C,)
    assert torch.isfinite(r_clean).all()
    assert float(r_clean[~mask_1d].abs().max().item()) == 0.0
    r_clean.sum().backward()
    assert x_clean.grad is not None
    assert torch.isfinite(x_clean.grad).all()
    assert float(x_clean.grad[~mask_1d].abs().max().item()) == 0.0

    # Mutant A: huge finite adversarial values in invalid slots
    x_mut = base.clone().detach()
    x_mut[~mask_1d] = torch.randn_like(x_mut[~mask_1d]) * 1e5 + 777.0
    x_mut.requires_grad_(True)
    r_mut = compute_static_top5_csls_hubness(x_mut, k=5, cand_mask=mask_1d)
    assert float((r_clean[mask_1d] - r_mut[mask_1d]).abs().max().item()) == 0.0
    assert float(r_mut[~mask_1d].abs().max().item()) == 0.0
    r_mut.sum().backward()
    assert x_mut.grad is not None
    assert torch.isfinite(x_mut.grad).all()
    assert float(x_mut.grad[~mask_1d].abs().max().item()) == 0.0
    assert float((x_clean.grad[mask_1d] - x_mut.grad[mask_1d]).abs().max().item()) == 0.0

    # Mutant B: NaN and +Inf in invalid slots
    x_nan = base.clone().detach()
    x_nan[2] = float("nan")
    x_nan[4] = float("inf")
    x_nan[7] = float("-inf")
    x_nan.requires_grad_(True)
    r_nan = compute_static_top5_csls_hubness(x_nan, k=5, cand_mask=mask_1d)
    assert torch.isfinite(r_nan).all()
    assert float((r_clean[mask_1d] - r_nan[mask_1d]).abs().max().item()) == 0.0
    r_nan.sum().backward()
    assert x_nan.grad is not None
    assert torch.isfinite(x_nan.grad).all()
    assert float(x_nan.grad[~mask_1d].abs().max().item()) == 0.0

    # Case 2: Fewer than k valid neighbors (3 valid, k=5) + 1 valid + 0 valid (all finite, zero NaN grad!)
    for n_val in (3, 1, 0):
        m_small = torch.zeros(C, dtype=torch.bool)
        m_small[:n_val] = True
        xs = base.clone().detach()
        xs[~m_small] = float("nan")
        xs.requires_grad_(True)
        rs = compute_static_top5_csls_hubness(xs, k=5, cand_mask=m_small)
        assert torch.isfinite(rs).all()
        assert float(rs[~m_small].abs().max().item()) == 0.0
        rs.sum().backward()
        assert xs.grad is not None and torch.isfinite(xs.grad).all()
        assert float(xs.grad[~m_small].abs().max().item()) == 0.0

    # Case 3: 4D per-user pool (B=2, C=8, M=8, Da=16) with per-row 2D mask
    B = 2
    x4 = torch.randn(B, 8, M, Da)
    m4 = torch.tensor(
        [
            [True, True, True, False, True, False, False, True],
            [False, True, True, True, False, True, True, False],
        ],
        dtype=torch.bool,
    )
    x4_clean = x4.clone().detach().requires_grad_(True)
    r4_clean = compute_static_top5_csls_hubness(x4_clean, k=5, cand_mask=m4)
    x4_mut = x4.clone().detach()
    x4_mut[~m4] = float("nan")
    x4_mut.requires_grad_(True)
    r4_mut = compute_static_top5_csls_hubness(x4_mut, k=5, cand_mask=m4)
    assert torch.isfinite(r4_mut).all()
    assert float((r4_clean[m4] - r4_mut[m4]).abs().max().item()) == 0.0
    assert float(r4_mut[~m4].abs().max().item()) == 0.0
    r4_mut.sum().backward()
    assert x4_mut.grad is not None and torch.isfinite(x4_mut.grad).all()
    assert float(x4_mut.grad[~m4].abs().max().item()) == 0.0


def test_gate_gradcache_partial_valid_and_droppath_parity() -> None:
    """Blocker 2: 3-pass GradCache matches monolithic backward (`max_abs < 1e-4`, `rel < 1e-3`) under partial_valid + drop_path_rate=0.05."""
    import copy

    import train_731_v6e1 as t731
    from eigenrhythm.encoder_v3 import compute_aspect_uniformity_loss

    def _run_parity_case(*, drop_path_rate: float, micro_bs: int, uniformity_w: float, seed: int) -> tuple[float, float]:
        torch.manual_seed(seed)
        enc_cfg = EncoderV3Config.tiny(
            drop_path_rate=drop_path_rate,
            preview_crop_prob=0.0,  # isolate DropPath + partial_valid + CSLS parity cleanly
            grad_checkpoint=False,
        )
        hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
        enc_gc = EncoderV3ChunkAggNet(enc_cfg).train()
        hstu_gc = AudioHSTUColBERT(hstu_cfg).train()
        enc_ref = copy.deepcopy(enc_gc).train()
        hstu_ref = copy.deepcopy(hstu_gc).train()

        U, B, L_f, S_max, Tf = 8, 2, 5, enc_cfg.max_windows, 36
        # Partial valid unique tracks (5 True, 3 False) with adversarial values in invalid slots
        u_vm = torch.tensor([True, True, True, False, True, True, False, False], dtype=torch.bool)
        wf = torch.randn(U, S_max, 240, Tf)
        wa = torch.randn(U, S_max, Tf, 4)
        wm = torch.ones(U, S_max, dtype=torch.bool)
        wm[2:5, 2:] = False  # mix of W=6 and W=2

        # History/slow indices strictly reference valid unique slots [0, 1, 2, 4, 5]
        h_idx = torch.tensor([[0, 1, 2, 4, 5], [5, 4, 2, 1, 0]], dtype=torch.long)
        h_mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]], dtype=torch.bool)
        eng = _make_synthetic_engagement(B, L_f, seed=seed + 1)
        s_idx = torch.tensor([[0, 1, 2], [4, 5, 0]], dtype=torch.long)
        s_plays = torch.tensor([[4.0, 2.0, 1.0], [5.0, 3.0, 1.0]])
        s_sticky = (s_plays >= 3.0).float()
        s_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)

        cand_idx = torch.arange(U, dtype=torch.long)
        pos_mask = torch.zeros(B, U, dtype=torch.bool)
        pos_mask[0, 1] = True
        pos_mask[0, 4] = True
        pos_mask[1, 0] = True
        pos_mask[1, 5] = True

        # Partially filled MoCo queue (2 valid, 4 invalid) to exercise queue CSLS masking too!
        moco_gc = t731.MoCoAspectQueue(queue_size=6, n_aspects=enc_cfg.n_aspects, d_aspect=enc_cfg.d_aspect, n_arc=enc_cfg.n_arc_tokens, dyn_dim=enc_cfg.dynamics_dim)
        q_seed = TrackV3Features(
            aspects=torch.randn(2, enc_cfg.n_aspects, enc_cfg.d_aspect),
            arc_tokens=torch.randn(2, enc_cfg.n_arc_tokens, enc_cfg.d_aspect),
            dynamics_16=torch.randn(2, enc_cfg.dynamics_dim),
        )
        moco_gc.enqueue(q_seed, torch.tensor([True, True], dtype=torch.bool))
        moco_ref = copy.deepcopy(moco_gc)

        loss_fn = AudioHSTULoss(AudioHSTULossConfig())
        tcfg = t731.Train731Config(
            preset="tiny",
            u_static=U,
            micro_bs=micro_bs,
            preview_crop_prob=0.0,
            enable_self_distill=False,
            anchor_622b_weight=0.0,
            uniformity_cov_weight=uniformity_w,
            uniformity_var_weight=uniformity_w,
            cross_aspect_decorr_weight=uniformity_w,
            vocal_teacher_weight=0.0,
            w_item_norm_reg_weight=0.0,
        )

        # ---- Run GradCache step ----
        torch.manual_seed(seed + 100)
        enc_gc.zero_grad(set_to_none=True)
        hstu_gc.zero_grad(set_to_none=True)
        res_gc = t731.run_v3_gradcache_step(
            encoder=enc_gc,
            hstu=hstu_gc,
            hstu_loss_fn=loss_fn,
            moco_queue=moco_gc,
            unique_window_feats=wf,
            unique_window_aux=wa,
            unique_window_mask=wm,
            unique_valid_mask=u_vm,
            hist_local_idx=h_idx,
            hist_mask=h_mask,
            eng=eng,
            slow_local_idx=s_idx,
            slow_plays=s_plays,
            slow_sticky=s_sticky,
            slow_mask=s_mask,
            cand_local_idx=cand_idx,
            pos_mask_live=pos_mask,
            micro_bs=micro_bs,
            cfg=tcfg,
            use_bf16=False,
        )

        # ---- Run Monolithic / Direct Autograd Reference with identical RNG stream ----
        torch.manual_seed(seed + 100)
        enc_ref.zero_grad(set_to_none=True)
        hstu_ref.zero_grad(set_to_none=True)
        if drop_path_rate > 0.0 and micro_bs < U:
            # Match identical micro-batch RNG stream with full retained autograd graph (no GradCache detachment)
            n_chunks = U // micro_bs
            outs = [
                enc_ref.forward_windows(
                    wf[ci * micro_bs : (ci + 1) * micro_bs],
                    wa[ci * micro_bs : (ci + 1) * micro_bs],
                    wm[ci * micro_bs : (ci + 1) * micro_bs],
                    include_cf=True,
                    zero_taste_direct=False,
                    return_teacher_preds=False,
                )
                for ci in range(n_chunks)
            ]
            ref_asp = torch.cat([o["aspects"].float() for o in outs], dim=0)
            ref_arc = torch.cat([o["arc_tokens"].float() for o in outs], dim=0)
            ref_dyn = torch.cat([o["dynamics_16"].float() for o in outs], dim=0)
        else:
            o_mono = enc_ref.forward_windows(wf, wa, wm, include_cf=True, zero_taste_direct=False, return_teacher_preds=False)
            ref_asp = o_mono["aspects"].float()
            ref_arc = o_mono["arc_tokens"].float()
            ref_dyn = o_mono["dynamics_16"].float()

        bank_ref = TrackV3Features(aspects=ref_asp, arc_tokens=ref_arc, dynamics_16=ref_dyn)
        q_f, q_v = moco_ref.get_features(dtype=ref_asp.dtype)
        live_c = bank_ref.gather_leading(cand_idx)
        cand_all = TrackV3Features(
            aspects=torch.cat([live_c.aspects, q_f.aspects], dim=0),
            arc_tokens=torch.cat([live_c.arc_tokens, q_f.arc_tokens], dim=0),
            dynamics_16=torch.cat([live_c.dynamics_16, q_f.dynamics_16], dim=0),
        )
        cand_valid_live = u_vm[cand_idx]
        cand_mask_pool = torch.cat([cand_valid_live, q_v], dim=0)
        cand_mask_all = cand_mask_pool.unsqueeze(0).expand(B, cand_mask_pool.shape[0])
        pos_mask_all = torch.cat([pos_mask, torch.zeros((B, q_v.shape[0]), dtype=torch.bool)], dim=1)
        slow_a = bank_ref.gather_leading(s_idx)
        slow_in = SlowMemoryInput(aspects=slow_a.aspects, play_count=s_plays, sticky_flag=s_sticky, valid_mask=s_mask)
        h_out_ref = hstu_ref(bank_ref.gather_leading(h_idx), eng, h_mask, cand_all, slow_memory=slow_in, cand_mask=cand_mask_pool)
        loss_h_ref = loss_fn(
            h_out_ref["logits"],
            pos_mask_all,
            cand_mask=cand_mask_all,
            q_pos=h_out_ref["q_pos"],
            sim_pm=h_out_ref["sim_pm"],
            g_u=h_out_ref["g_u"],
        )
        if uniformity_w > 0.0:
            c_l, v_l = compute_aspect_uniformity_loss(ref_asp, valid_mask=u_vm, include_taste_direct=True)
            d_l = compute_cross_aspect_decorrelation_loss(ref_asp, valid_mask=u_vm, include_taste_direct=True)
            tot_ref = loss_h_ref.total + uniformity_w * (c_l + v_l + d_l)
        else:
            tot_ref = loss_h_ref.total
        tot_ref.backward()

        assert abs(float(res_gc["loss_total"].item()) - float(tot_ref.detach().item())) < 1e-5

        max_abs = 0.0
        max_rel = 0.0
        compared = 0
        for (n1, p1), (n2, p2) in zip(
            list(enc_gc.named_parameters()) + list(hstu_gc.named_parameters()),
            list(enc_ref.named_parameters()) + list(hstu_ref.named_parameters()),
            strict=True,
        ):
            assert n1 == n2
            if p1.grad is None and p2.grad is None:
                continue
            g1 = p1.grad if p1.grad is not None else torch.zeros_like(p1)
            g2 = p2.grad if p2.grad is not None else torch.zeros_like(p2)
            assert torch.isfinite(g1).all() and torch.isfinite(g2).all(), f"Non-finite grad on {n1}"
            diff = float((g1 - g2).abs().max().item())
            max_abs = max(max_abs, diff)
            g_scale = float(g2.abs().max().item())
            if g_scale >= 1e-3:
                max_rel = max(max_rel, diff / g_scale)
            compared += 1
        assert compared > 40
        return max_abs, max_rel

    # 1. partial_valid + drop_path_rate=0.05 + multi-chunk GradCache (micro_bs=4 < U=8) + uniformity
    ma1, mr1 = _run_parity_case(drop_path_rate=0.05, micro_bs=4, uniformity_w=0.05, seed=711)
    assert ma1 < 1e-4 and mr1 < 1e-3, f"DropPath multi-chunk parity failed: max_abs={ma1:.2e}, rel={mr1:.2e}"

    # 2. partial_valid + drop_path_rate=0.05 + monolithic single-call (micro_bs=U=8)
    ma2, mr2 = _run_parity_case(drop_path_rate=0.05, micro_bs=8, uniformity_w=0.05, seed=712)
    assert ma2 < 1e-4 and mr2 < 1e-3, f"DropPath monolithic parity failed: max_abs={ma2:.2e}, rel={mr2:.2e}"

    # 3. partial_valid + drop_path_rate=0.0 + multi-chunk GradCache (micro_bs=4 < U=8) vs monolithic single-call
    ma3, mr3 = _run_parity_case(drop_path_rate=0.0, micro_bs=4, uniformity_w=0.05, seed=713)
    assert ma3 < 1e-4 and mr3 < 1e-3, f"Multi-chunk vs monolithic parity failed: max_abs={ma3:.2e}, rel={mr3:.2e}"


def test_gate_real_mega_shard_loader_and_zero_val_leak(tmp_path: Path) -> None:
    """Blocker 1: real mega-shard loader uses user_ptr.npy, leaks 0 val items, populates -2/-1/+1/+2 tiers, and runs Phase-1/2."""
    import train_731_v6e1 as t731

    real_shards = Path("/home/q/Development/Projects/music-discovery/outputs/wave0_multi_source_mega/shards")
    if not real_shards.is_dir():
        pytest.skip(f"Real mega shards not present at {real_shards}")

    # 1. Load real mega-taste shards read-only (must load user_ptr.npy with zero FileNotFoundError)
    sampler = t731.MegaTasteGraphSampler(
        real_shards,
        batch_size=64,
        l_fast=256,
        l_slow=64,
        k_causal=16,
        n_shared_negs=64,
        seed=731,
    )
    assert sampler.train_users.size > 500_000
    assert (real_shards / "user_ptr.npy").is_file()
    assert sampler.causal_engagement_tier is not None
    assert sampler.engagement_tier is not None
    assert sampler.one_and_done_flag is not None
    assert sampler.rapid_advance_skip_flag is not None
    assert sampler.plays_so_far_track is not None

    # 2. Prove ZERO val-only item leakage into sampler._train_items!
    #    Verify every val user (user_split == 1) vs every train user (user_split == 0):
    #    val users share popular train-artist history tracks, while held-out val-ONLY items MUST NEVER leak!
    us = np.load(real_shards / "user_split.npy", mmap_mode="r")
    up = np.load(real_shards / "user_ptr.npy", mmap_mode="r")
    it = np.load(real_shards / "item_idx.npy", mmap_mode="r")
    val_users = np.nonzero(us == 1)[0]
    assert val_users.size > 0
    val_item_parts = [np.asarray(it[int(up[u]) : int(up[u + 1])], dtype=np.int64) for u in val_users.tolist()]
    val_items_set = set(np.unique(np.concatenate(val_item_parts)).tolist())

    # Independently build ground-truth train-only items via explicit user_split == 0 event mask on val span
    # and compare exact set equality with sampler._train_items
    true_train_items, _ = t731._extract_train_only_unique_items(it, up, us)
    true_train_set = set(true_train_items.tolist())
    val_only_items = val_items_set - true_train_set
    # Confirm val_only_items is non-empty (so the naive [ptr[0]:ptr[-1]] bug WOULD have leaked!)
    assert len(val_only_items) > 0, "Expected non-empty val-only item set in real mega shards"
    train_items_set = set(sampler._train_items.tolist())
    assert train_items_set == true_train_set
    assert len(train_items_set & val_only_items) == 0, (
        f"VAL-ONLY ITEM LEAKAGE DETECTED: {len(train_items_set & val_only_items)} val-only items inside _train_items!"
    )

    # 3. Sample batches directly from real shards and prove strictly causal tiers (-2, +1, +2) populate in h_tier
    #    while retrospective 90-day one_and_done_flag populates future oad_neg_valid (never leaking into h_tier!).
    tier_counts = {
        ENGAGEMENT_TIER_SKIP: 0,
        ENGAGEMENT_TIER_ONE_AND_DONE: 0,
        ENGAGEMENT_TIER_EXPLORATORY: 0,
        ENGAGEMENT_TIER_STICKY: 0,
    }
    oad_future_total = 0
    for _ in range(28):
        b = sampler.sample_batch()
        valid_tiers = b["h_tier"][b["h_mask"]]
        for tv in tier_counts:
            tier_counts[tv] += int(np.sum(valid_tiers == tv))
        oad_future_total += int(np.sum(b["oad_neg_valid"]))
        # Ensure extra_negs never contain any val-only item
        assert len(set(b["extra_negs"].tolist()) & val_only_items) == 0
    for tv in (ENGAGEMENT_TIER_SKIP, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_STICKY):
        assert tier_counts[tv] > 0, f"Expected non-zero count for real causal tier {tv}, got {tier_counts}"
    assert oad_future_total > 0, f"Expected non-zero future one-and-done targets (oad_neg_valid), got {oad_future_total}"

    # 4. Run real 2-step Phase-1 (hstu_only) AND Phase-2 (joint_cotrain) training loops end-to-end against real shards!
    p1_cfg = t731.Train731Config(
        mode="hstu_only",
        preset="tiny",
        steps=2,
        batch_size=4,
        l_fast=16,
        l_slow=8,
        k_causal=4,
        u_static=32,
        micro_bs=8,
        queue_size=8,
        log_every=2,
        save_every=2,
        seed=732,
    )
    p1_sum = t731.run_mega_training(
        p1_cfg,
        mega_shard_dir=real_shards,
        out_dir=tmp_path / "real_p1",
        device_spec="cpu",
        allow_synthetic_smoke=True,
    )
    assert p1_sum["status"] == "completed"
    assert p1_sum["mode"] == "hstu_only"
    assert p1_sum["steps"] == 2
    assert math.isfinite(p1_sum["metrics"]["loss_total"])
    assert Path(p1_sum["checkpoint"]).is_file()

    p2_cfg = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        steps=2,
        batch_size=2,
        l_fast=8,
        l_slow=4,
        k_causal=4,
        u_static=8,
        micro_bs=4,
        queue_size=4,
        log_every=2,
        save_every=2,
        seed=733,
    )
    p2_sum = t731.run_mega_training(
        p2_cfg,
        mega_shard_dir=real_shards,
        out_dir=tmp_path / "real_p2",
        device_spec="cpu",
        allow_synthetic_smoke=True,
    )
    assert p2_sum["status"] == "completed"
    assert p2_sum["mode"] == "joint_cotrain"
    assert p2_sum["steps"] == 2
    assert math.isfinite(p2_sum["metrics"]["loss_total"])
    assert p2_sum["fuse_export"] is not None
    assert Path(p2_sum["checkpoint"]).is_file()

    # 5. Also verify real on-disk memmap PreExtractedV3EmbeddingStore & RawAudioWindowStore readers
    emb_dir = tmp_path / "pre_emb"
    emb_dir.mkdir()
    np.save(emb_dir / "aspects.npy", np.random.randn(16, 8, 32).astype(np.float32))
    np.save(emb_dir / "arc_tokens.npy", np.random.randn(16, 4, 32).astype(np.float32))
    np.save(emb_dir / "dynamics_16.npy", np.random.randn(16, 16).astype(np.float32))
    emb_store = t731.PreExtractedV3EmbeddingStore(emb_dir, n_aspects=8, d_aspect=32, n_arc_tokens=4, dynamics_dim=16)
    tf_out = emb_store.fetch_features(np.array([0, 3, 5, 0]), np.array([True, True, True, False]), device=torch.device("cpu"))
    assert tf_out.aspects.shape == (4, 8, 32)
    assert float(tf_out.aspects[3].abs().max().item()) == 0.0

    raw_dir = tmp_path / "raw_win"
    raw_dir.mkdir()
    np.save(raw_dir / "window_feats.npy", np.random.randn(16, 6, 240, 36).astype(np.float16))
    np.save(raw_dir / "window_aux.npy", np.random.randn(16, 6, 36, 4).astype(np.float16))
    np.save(raw_dir / "window_mask.npy", np.ones((16, 6), dtype=np.bool_))
    raw_store = t731.RawAudioWindowStore(raw_dir, vocal_dim=64)
    w_out = raw_store.fetch_windows(np.array([1, 2, 0]), np.array([True, True, False]), device=torch.device("cpu"))
    assert w_out["window_feats"].shape == (3, 6, 240, 36)
    assert not bool(w_out["window_mask"][2].any().item())


def test_gate_no_per_param_item_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Blocker 3: zero per-parameter `.item()` calls in finite check; host sync ONLY on log_every."""
    import inspect

    import train_731_v6e1 as t731

    # 1. Legacy per-parameter `.item()` loop helper must be completely removed; AST confirms 0 `.item()` calls!
    import ast

    assert not hasattr(t731, "_check_all_grads_finite"), "Per-parameter _check_all_grads_finite must be removed!"
    src_fn = inspect.getsource(t731.clip_and_check_finite_on_device)
    tree = ast.parse(src_fn)
    item_ast_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert len(item_ast_calls) == 0, f"clip_and_check_finite_on_device must never call .item(), found {len(item_ast_calls)}"

    # 2. Runtime spy on torch.Tensor.item proving clip_and_check_finite_on_device does ZERO `.item()` across 120 params
    orig_item = torch.Tensor.item
    item_calls = 0

    def _counted_item(self: torch.Tensor) -> Any:
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    params = [nn.Parameter(torch.randn(8, 8)) for _ in range(120)]
    loss = sum((p * p).sum() for p in params)
    assert isinstance(loss, torch.Tensor)
    loss.backward()

    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        item_calls = 0
        gn, ok = t731.clip_and_check_finite_on_device(params, loss.detach(), max_norm=1.0)
        assert item_calls == 0, f"Expected 0 .item() calls in clip_and_check_finite_on_device, got {item_calls}"
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
    assert bool(ok.item()) is True and math.isfinite(float(gn.item()))

    # 3. Non-finite mutant: zeros grads on-device (protects weights!) and flags all_finite=False with 0 `.item()` calls
    params_bad = [nn.Parameter(torch.ones(4, 4)) for _ in range(20)]
    opt_bad = torch.optim.SGD(params_bad, lr=0.1)
    for p in params_bad:
        p.grad = torch.ones_like(p)
    params_bad[7].grad[0, 0] = float("nan")
    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        item_calls = 0
        _gn_bad, ok_bad = t731.clip_and_check_finite_on_device(params_bad, torch.tensor(1.0), max_norm=1.0)
        assert item_calls == 0, f"Expected 0 .item() calls on NaN grad check, got {item_calls}"
        opt_bad.step()
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
    assert bool(ok_bad.item()) is False
    # Weights must remain 100% finite and uncorrupted despite opt.step()!
    assert all(bool(torch.isfinite(p).all().item()) for p in params_bad)
    assert all(float((p - 1.0).abs().max().item()) == 0.0 for p in params_bad)

    # 4. End-to-end 3-step run with log_every=3 proves `.item()` happens ONLY on step 3 (not steps 1 or 2)
    per_step_item_counts: list[int] = []
    orig_clip = t731.clip_and_check_finite_on_device

    def _spy_clip(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal item_calls
        item_calls = 0
        out = orig_clip(*args, **kwargs)
        per_step_item_counts.append(item_calls)
        return out

    monkeypatch.setattr(t731, "clip_and_check_finite_on_device", _spy_clip)
    monkeypatch.setattr(torch.Tensor, "item", _counted_item)
    try:
        smoke_cfg = t731.Train731Config(
            preset="tiny",
            steps=3,
            batch_size=2,
            u_static=4,
            micro_bs=2,
            queue_size=4,
            log_every=3,
            enable_self_distill=False,
        )
        t731.run_synthetic_smoke(smoke_cfg, out_dir=tmp_path / "sync_check")
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        monkeypatch.setattr(t731, "clip_and_check_finite_on_device", orig_clip)

    assert per_step_item_counts == [0, 0, 0], f"Expected 0 .item() inside clip/finite check per step, got {per_step_item_counts}"


# ---------------------------------------------------------------------------
# Deep Arch Audit P0 (#1-#8) & P1 (#1-#4) Regression Tests
# ---------------------------------------------------------------------------


def test_p0_1_csls_off_or_detached_in_train_active_at_eval() -> None:
    """P0-1: top5_csls is OFF by default in train (zero cluster-repulsion grad), detached if opted in, ON at eval."""
    torch.manual_seed(801)
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=16)
    hstu = AudioHSTUColBERT(hstu_cfg).train()
    B, L, C = 2, 6, 8

    hist = _make_synthetic_track_feats((B, L), d_aspect=16, seed=802)
    eng = _make_synthetic_engagement(B, L, seed=803)
    hm = torch.ones(B, L, dtype=torch.bool)
    cand = _make_synthetic_track_feats((C,), d_aspect=16, seed=804)
    cand.aspects.requires_grad_(True)

    # 1. Default train(): r_top5 == 0.0 (disabled -> zero cluster-repulsion gradient!)
    out_tr = hstu(hist, eng, hm, cand)
    assert float(out_tr["r_top5"].abs().max().item()) == 0.0
    assert torch.allclose(out_tr["sim_raw"], out_tr["sim_raw"], atol=0.0)

    # 2. Opt-in apply_csls_in_train=True + detach_csls_in_train=True: r_top5 non-zero, yet d(r_top5)/d(cand) == 0.0!
    hstu_det = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16, apply_csls_in_train=True, detach_csls_in_train=True)).train()
    c_asp_in = cand.aspects.detach().clone().requires_grad_(True)
    cand_det = TrackV3Features(aspects=c_asp_in, arc_tokens=cand.arc_tokens, dynamics_16=cand.dynamics_16)
    out_det = hstu_det(hist, eng, hm, cand_det)
    assert float(out_det["r_top5"].abs().max().item()) > 0.0
    assert not out_det["r_top5"].requires_grad, "r_top5 MUST be strictly detached during training!"

    # 3. Eval mode: top5_csls active and non-zero
    hstu.eval()
    with torch.no_grad():
        out_ev = hstu(hist, eng, hm, cand.to(dtype=torch.float32))
    assert float(out_ev["r_top5"].abs().max().item()) > 0.0


def test_p0_2_w2_crop_rel_pos_and_dur_mlp_invariance() -> None:
    """P0-2: W=2 crops ALWAYS get rel_pos == [0.25, 0.75] across all start offsets AND dur_mlp is masked for W<=2."""
    torch.manual_seed(811)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    S = enc_cfg.max_windows
    M, Da = enc_cfg.n_aspects, enc_cfg.d_aspect

    # Two fixed 15s chunk embeddings placed at EVERY valid start offset 0..S-2
    c_two = torch.randn(1, 2, M, Da)
    c_two = c_two / c_two.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    d_two = torch.randn(1, 2, enc_cfg.dynamics_dim)

    ref_out = None
    for start in range(S - 1):
        ca = torch.zeros(1, S, M, Da)
        cd = torch.zeros(1, S, enc_cfg.dynamics_dim)
        wm = torch.zeros(1, S, dtype=torch.bool)
        ca[0, start : start + 2] = c_two[0]
        cd[0, start : start + 2] = d_two[0]
        wm[0, start : start + 2] = True

        rp = compute_relative_window_positions(wm)
        assert torch.allclose(rp[0, start : start + 2], torch.tensor([0.25, 0.75]), atol=1e-7), (
            f"W=2 crop at start={start} got rel_pos={rp[0, start:start+2].tolist()}, expected [0.25, 0.75]"
        )

        # Also pass wildly different duration_sec (30s vs 360s) -> must produce IDENTICAL outputs when W=2!
        with torch.no_grad():
            o_30 = enc.agg_net(ca, cd, wm, duration_sec=torch.tensor([30.0]))
            o_360 = enc.agg_net(ca, cd, wm, duration_sec=torch.tensor([360.0]))
        assert float((o_30["aspects"] - o_360["aspects"]).abs().max().item()) == 0.0, "dur_mlp leaked on W=2!"
        assert float((o_30["arc_tokens"] - o_360["arc_tokens"]).abs().max().item()) == 0.0
        if ref_out is None:
            ref_out = o_30
        else:
            diff_a = float((ref_out["aspects"] - o_30["aspects"]).abs().max().item())
            diff_r = float((ref_out["arc_tokens"] - o_30["arc_tokens"]).abs().max().item())
            assert diff_a < 1e-6 and diff_r < 1e-6, f"W=2 start offset {start} shifted output: {diff_a:.2e}, {diff_r:.2e}"

    # Verify full-length W=6 tracks DO use dur_mlp (duration_sec 90s vs 360s differs!)
    ca_full = torch.randn(1, S, M, Da)
    cd_full = torch.randn(1, S, enc_cfg.dynamics_dim)
    wm_full = torch.ones(1, S, dtype=torch.bool)
    with torch.no_grad():
        f_90 = enc.agg_net(ca_full, cd_full, wm_full, duration_sec=torch.tensor([90.0]))
        f_360 = enc.agg_net(ca_full, cd_full, wm_full, duration_sec=torch.tensor([360.0]))
    assert float((f_90["aspects"] - f_360["aspects"]).abs().max().item()) > 1e-5


def test_p0_3_warmstart_diff_lambda_bounds_zero_mutation() -> None:
    """P0-3: from_622b_warmstart sets diff_lambda_bounds=None so all 12 layers match #622b to <1e-5."""
    ws_prod = EncoderV3Config.from_622b_warmstart()
    assert ws_prod.diff_lambda_bounds is None, f"Expected diff_lambda_bounds=None on warmstart, got {ws_prod.diff_lambda_bounds}"

    torch.manual_seed(821)
    v3_ws_cfg = EncoderV3Config.tiny(
        cross_attn_qk_norm=False,
        diff_lambda_bounds=None,
        layer_scale_init=1.0,
        drop_path_rate=0.0,
        pool_cf_temperature=3.0,
    )
    v2_cfg = v3_ws_cfg.to_encoder_v2_config()
    v2_cfg.layer_scale_init = 0.0
    v2_cfg.diff_lambda_bounds = None
    v2_m = EncoderV2Base(v2_cfg).eval()
    v3_m = EncoderV3ChunkAggNet(v3_ws_cfg).eval()
    v3_m.load_from_encoder_v2_622b({"model_state": v2_m.state_dict()}, strict_step0_parity=True)

    feats = torch.randn(2, 240, 36)
    aux = torch.randn(2, 36, 4)
    with torch.no_grad():
        o2 = v2_m.forward_features(feats, aux, include_cf=True)
        o3 = v3_m.forward(feats, aux, include_cf=True)
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "cf_emb", "dynamics_16"):
        diff = float((o2[k] - o3[k]).abs().max().item())
        assert diff < 1e-5, f"Warm-start diff_lambda mutation on {k}: {diff}"


def test_p0_4_gate_bf16_non_starvation_staggered_taps_and_decorr() -> None:
    """P0-4: >=0.05 gates stay live in bf16, asym_scorer[1] has non-zero step-0 grad, staggered taps, CKA decorr works."""
    torch.manual_seed(831)
    cfg = EncoderV3Config.tiny()
    assert cfg.aspect_res_gate_init >= 0.05
    assert cfg.agg_layer_scale_init >= 0.05
    assert cfg.agg_res_gate_init >= 0.05

    enc = EncoderV3ChunkAggNet(cfg).train()

    # 1. Verify staggered tap priors: early/mid prior for timbre vs top prior for mood/taste
    w_timbre = torch.softmax(enc.aspect_bank.adapters["v_timbre_inst"].tap_logits, dim=0)
    w_taste = torch.softmax(enc.aspect_bank.adapters["v_taste_direct"].tap_logits, dim=0)
    assert float(w_timbre[0].item()) > float(w_timbre[-1].item())
    assert float(w_taste[-1].item()) > float(w_taste[0].item())

    # 2. bf16 forward + backward: verify asym_scorer[1], agg_gate, and all 8 res_gates receive live non-zero grads
    wf = torch.randn(4, cfg.max_windows, 240, 36)
    wa = torch.randn(4, cfg.max_windows, 36, 4)
    wm = torch.ones(4, cfg.max_windows, dtype=torch.bool)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = enc.forward_windows(wf, wa, wm)
        decorr = compute_cross_aspect_decorrelation_loss(out["aspects"])
        loss = (out["aspects"].float() ** 2).mean() + out["aspects"].float().sum() * 0.01 + decorr
    loss.backward()

    assert enc.agg_net.asym_scorer[1].weight.grad is not None
    assert float(enc.agg_net.asym_scorer[1].weight.grad.abs().max().item()) > 0.0, "asym_scorer[1] starved at step 0!"
    assert enc.agg_net.agg_gate.grad is not None
    assert float(enc.agg_net.agg_gate.grad.abs().max().item()) > 0.0, "agg_gate starved in bf16!"
    for name, ad in enc.aspect_bank.adapters.items():
        assert ad.res_gate.grad is not None and float(ad.res_gate.grad.abs().max().item()) > 0.0, f"{name} res_gate starved!"

    # 3. Cross-aspect decorrelation mutant: identical/rotated copies -> CKA ~ 1.0 vs independent -> small
    z_base = torch.randn(32, 16)
    q_rot = torch.linalg.qr(torch.randn(16, 16)).Q
    z_copy = torch.stack([z_base if i % 2 == 0 else z_base @ q_rot for i in range(8)], dim=1).requires_grad_(True)
    l_copy = compute_cross_aspect_decorrelation_loss(z_copy)
    assert float(l_copy.item()) > 0.99, f"Expected CKA ~ 1.0 for orthogonally rotated aspect copies, got {l_copy.item()}"
    l_copy.backward()
    assert z_copy.grad is not None and float(z_copy.grad.abs().max().item()) > 0.0

    z_indep = torch.randn(64, 8, 16)
    l_indep = compute_cross_aspect_decorrelation_loss(z_indep)
    assert float(l_indep.item()) < 0.25, f"Expected low CKA for independent aspects, got {l_indep.item()}"


def test_p0_5_w_item_joint_freeze_and_affine_fold_fail_closed() -> None:
    """P0-5: joint co-train freezes W_item_a = I; hstu_only unfreezes it; non-zero affine -mu fails closed."""
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny())
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=enc.cfg.d_aspect))

    hstu.configure_item_projection_trainable(False, reset_to_identity=True)
    assert not hstu.item_aspect_proj.requires_grad
    eye = torch.eye(enc.cfg.d_aspect).unsqueeze(0).expand(8, enc.cfg.d_aspect, enc.cfg.d_aspect)
    assert float((hstu.item_aspect_proj - eye).abs().max().item()) == 0.0

    hstu.configure_item_projection_trainable(True)
    assert hstu.item_aspect_proj.requires_grad

    # Non-zero PCAWhitener affine mean shift MUST fail closed!
    mu_nonzero = torch.full((8, enc.cfg.d_aspect), 0.1)
    with pytest.raises(ValueError, match="Cannot fold non-zero affine mean shift"):
        fuse_item_projection_into_encoder(enc, hstu, extra_mean_shift=mu_nonzero)


def test_p0_6_tier_minus_1_excluded_from_skip_veto() -> None:
    """P0-6: Tier -1 (one-and-done) is strictly excluded from SkipVetoHead and routed to oad_margin_weight=0.15-0.20."""
    torch.manual_seed(851)
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16)).eval()
    B, L, C = 2, 6, 5
    hist = _make_synthetic_track_feats((B, L), d_aspect=16, seed=852)
    cand = _make_synthetic_track_feats((C,), d_aspect=16, seed=853)
    hm = torch.ones(B, L, dtype=torch.bool)

    # User 0: Tier -1 (one-and-done) + Tier +1/+2 ONLY (NO Tier -2, NO skip_proxy!) -> has_neg MUST be False & veto == 0.0!
    # User 1: Has Tier -2 -> has_neg MUST be True!
    tiers = torch.tensor(
        [
            [ENGAGEMENT_TIER_ONE_AND_DONE, ENGAGEMENT_TIER_ONE_AND_DONE, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_STICKY, ENGAGEMENT_TIER_ONE_AND_DONE, ENGAGEMENT_TIER_EXPLORATORY],
            [ENGAGEMENT_TIER_SKIP, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_STICKY, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_EXPLORATORY, ENGAGEMENT_TIER_STICKY],
        ],
        dtype=torch.long,
    )
    eng = GradedEngagement(
        tier=tiers,
        delta_prev_sec=torch.full((B, L), 120.0),
        session_id=torch.zeros(B, L, dtype=torch.long),
        play_count=torch.ones(B, L),
        completion_ratio=torch.full((B, L), 0.8),
        is_skip_proxy=None,
    )
    with torch.no_grad():
        out = hstu(hist, eng, hm, cand)
    assert bool(out["has_neg"][0].item()) is False, "Tier -1 leaked into SkipVetoHead!"
    assert float(out["veto"][0].abs().max().item()) == 0.0, "Non-zero veto produced from Tier -1!"
    assert bool(out["has_neg"][1].item()) is True

    lcfg = AudioHSTULossConfig()
    assert 0.15 <= lcfg.oad_margin_weight <= 0.20


def test_p0_7_hstu_per_head_norm_and_fast_med_rms_balance() -> None:
    """P0-7: per-head RMSNorm + active-mass non-negative attention eliminates 3.4x fast-head crush at L=256."""
    torch.manual_seed(861)
    hstu_cfg = AudioHSTUConfig.tiny(d_model=128, n_heads=8, n_layers=2, max_fast_len=256)
    blk = AudioHSTUColBERT(hstu_cfg).hstu_blocks[0].eval()
    assert blk.attn_norm.weight.shape == (hstu_cfg.d_model // hstu_cfg.n_heads,), "Expected per-head RMSNorm(head_dim)!"

    B, L, D = 2, 256, 128
    H, Dh = 8, 16
    x = torch.randn(B, L, D)
    vm = torch.ones(B, L, dtype=torch.bool)
    # Realistic multi-day listening span (minutes inside session, hours/days across sessions)
    dt = torch.where(torch.arange(L) % 12 == 0, torch.full((L,), 86400.0), torch.full((L,), 180.0))
    cum_t = torch.cumsum(dt, dim=0).unsqueeze(0).expand(B, L)
    sess = (torch.arange(L) // 12).unsqueeze(0).expand(B, L)

    from eigenrhythm.encoder_v1.model import _build_rope_cache

    cos, sin = _build_rope_cache(L, Dh)
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        captured.append(out.detach())

    handle = blk.attn_norm.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            y = blk(x, cos, sin, vm, cum_t, sess)
    finally:
        handle.remove()

    assert torch.isfinite(y).all()
    normed_h = captured[0]  # (B, L, H, Dh)
    fast_rms = float(normed_h[:, :, : H // 2, :].float().pow(2).mean().sqrt().item())
    med_rms = float(normed_h[:, :, H // 2 :, :].float().pow(2).mean().sqrt().item())
    ratio = fast_rms / max(med_rms, 1e-6)
    assert 0.6 <= ratio <= 1.6, f"Fast/medium head RMS imbalanced at L=256: ratio={ratio:.3f} (fast={fast_rms:.3f}, med={med_rms:.3f})"


def test_p0_8_packed_window_equivalence_and_mix_db_invariance() -> None:
    """P0-8: static W_total window packing matches full B*S (<1e-5) with fewer chunk FLOPs + +6 dB mix_db gives cos=1.0000."""
    torch.manual_seed(871)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    B, S, Tf = 4, enc_cfg.max_windows, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    # 9 active windows out of 24 total (W_cap = 12 saves 2x chunk FLOPs!)
    wm = torch.zeros(B, S, dtype=torch.bool)
    wm[0, :3] = True
    wm[1, 1:3] = True
    wm[2, :2] = True
    wm[3, 2:4] = True

    called_batch_sizes: list[int] = []
    orig_fc = enc.forward_chunk

    def _spy_fc(f: torch.Tensor, a: torch.Tensor, **kw: Any) -> dict[str, torch.Tensor]:
        called_batch_sizes.append(int(f.shape[0]))
        return orig_fc(f, a, **kw)

    enc.forward_chunk = _spy_fc  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            o_full = enc.forward_windows(wf, wa, wm, packed_window_cap=None)
            o_pack = enc.forward_windows(wf, wa, wm, packed_window_cap=12)
    finally:
        enc.forward_chunk = orig_fc  # type: ignore[method-assign]

    assert called_batch_sizes == [B * S, 12], f"Expected chunk batch sizes [24, 12], got {called_batch_sizes}"
    for k in ("aspects", "arc_tokens", "dynamics_16", "window_weights", "mulan_emb", "cf_emb"):
        diff = float((o_full[k] - o_pack[k]).abs().max().item())
        assert diff < 1e-5, f"Packed W_total mismatch on {k}: max_abs={diff}"

    # Verify +6 dB mix_db invariance (dynamics[:, 8] == mix_db) across AspectBank, AggNet, AND AudioHSTU!
    M, Da = enc_cfg.n_aspects, enc_cfg.d_aspect
    ca = torch.randn(2, S, M, Da)
    ca = ca / ca.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cd = torch.randn(2, S, enc_cfg.dynamics_dim)
    cd_plus6 = cd.clone()
    cd_plus6[:, :, MIX_DB_DYNAMICS_INDEX] += 6.0  # +6 dB mix_db shift!

    with torch.no_grad():
        agg0 = enc.agg_net(ca, cd, wm[:2])
        agg6 = enc.agg_net(ca, cd_plus6, wm[:2])
    cos_agg = float((agg0["aspects"] * agg6["aspects"]).sum(dim=-1).min().item())
    assert cos_agg > 0.99999, f"AggNet leaked mix_db (+6 dB): min_cos={cos_agg}"
    assert float((agg0["arc_tokens"] - agg6["arc_tokens"]).abs().max().item()) < 1e-6

    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=Da)).eval()
    hist0 = _make_synthetic_track_feats((2, 4), d_aspect=Da, seed=872)
    hist6 = TrackV3Features(
        aspects=hist0.aspects.clone(),
        arc_tokens=hist0.arc_tokens.clone(),
        dynamics_16=hist0.dynamics_16.clone(),
    )
    hist6.dynamics_16[:, :, MIX_DB_DYNAMICS_INDEX] += 6.0
    cand = _make_synthetic_track_feats((6,), d_aspect=Da, seed=873)
    eng = _make_synthetic_engagement(2, 4, seed=874)
    hm = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        h0 = hstu(hist0, eng, hm, cand)
        h6 = hstu(hist6, eng, hm, cand)
    assert float((h0["logits"] - h6["logits"]).abs().max().item()) < 1e-6, "AudioHSTU leaked mix_db (+6 dB)!"


def test_p1_upgrades_logq_frozen_temp_proto_balance_and_self_attn() -> None:
    """P1 upgrades: log-Q debiasing, frozen temp=1.0, proto_balance replaces ListNet, maxsim schedule + proto self-attn."""
    torch.manual_seed(881)
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=16)
    hstu = AudioHSTUColBERT(hstu_cfg).train()

    # 1. Frozen temperature=1.0 buffer (not trainable parameter!) + post-hoc calibration setter
    param_names = {n for n, _ in hstu.named_parameters()}
    assert "raw_temperature" not in param_names, "temperature must be frozen buffer during training!"
    assert float(hstu.temperature.item()) == 1.0
    hstu.set_posthoc_temperature(2.0)
    assert float(hstu.temperature.item()) == 2.0
    hstu.set_posthoc_temperature(1.0)

    # 2. Smooth-to-sharp maxsim_temp schedule (0.12 -> 0.03) + buffer update
    assert abs(scheduled_maxsim_temp(1, 100, t_start=0.12, t_end=0.03) - 0.12) < 1e-6
    assert abs(scheduled_maxsim_temp(100, 100, t_start=0.12, t_end=0.03) - 0.03) < 1e-6
    hstu.set_maxsim_temp(0.05)
    assert abs(float(hstu.maxsim_temp_buf.item()) - 0.05) < 1e-6

    # 3. ListNet disabled by default; proto_balance active & lower for orthogonal prototypes than collapsed copies
    lcfg = AudioHSTULossConfig()
    assert lcfg.listnet_weight == 0.0 and lcfg.proto_balance_weight > 0.0
    loss_fn = AudioHSTULoss(lcfg)

    B, L, C = 2, 6, 8
    hist = _make_synthetic_track_feats((B, L), d_aspect=16, seed=882)
    cand = _make_synthetic_track_feats((C,), d_aspect=16, seed=883)
    eng = _make_synthetic_engagement(B, L, seed=884)
    hm = torch.ones(B, L, dtype=torch.bool)
    pos_m = torch.zeros(B, C, dtype=torch.bool)
    pos_m[0, 0] = True
    pos_m[1, 1] = True

    out = hstu(hist, eng, hm, cand)
    log_q = torch.tensor([-2.0, -10.0, -3.0, -8.0, -4.0, -9.0, -5.0, -6.0])
    l_no_q = loss_fn(out["logits"], pos_m, q_pos=out["q_pos"], sim_pm=out["sim_pm"], g_u=out["g_u"])
    l_with_q = loss_fn(out["logits"], pos_m, log_q_cand=log_q, q_pos=out["q_pos"], sim_pm=out["sim_pm"], g_u=out["g_u"])
    assert float(l_with_q.listnet.item()) == 0.0
    assert float(l_with_q.proto_balance.item()) > 0.0
    assert abs(float(l_no_q.infonce.item()) - float(l_with_q.infonce.item())) > 1e-3, "log_q_cand had no effect on InfoNCE!"

    # 4. Prototype self-attention receives live gradients
    l_with_q.total.backward()
    assert len(hstu.pos_self_blocks) == 1
    assert hstu.pos_self_blocks[0].qkv.weight.grad is not None
    assert float(hstu.pos_self_blocks[0].qkv.weight.grad.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# Audit #2 Regression Tests (4 Launch / Leakage / XLA Blockers)
# ---------------------------------------------------------------------------


def _write_synthetic_mega_shard(shard_dir: Path, *, oad_value: int = 1) -> None:
    """Create a minimal read-only-compatible wave0 mega-shard fixture on disk."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_users = 8
    seq_len = 24
    total_events = n_users * seq_len
    user_ptr = np.arange(0, total_events + 1, seq_len, dtype=np.int64)
    user_split = np.zeros((n_users,), dtype=np.int8)
    user_split[-2:] = 1  # 6 train users, 2 val users

    rng = np.random.default_rng(12345)
    item_idx = rng.integers(0, 40, size=(total_events,), dtype=np.int64)
    artist_id = (item_idx % 20).astype(np.int64)
    # Give future tail disjoint artists so unseen-artist positive + OAD target extraction fires
    for u in range(n_users):
        st = int(user_ptr[u])
        item_idx[st + 12 : st + seq_len] = 40 + (u * 12 + np.arange(12))
        artist_id[st + 12 : st + seq_len] = 100 + (u * 12 + np.arange(12))

    delta_prev = np.full((total_events,), 180.0, dtype=np.float32)
    sess_b = np.zeros((total_events,), dtype=np.int8)
    sess_b[::6] = 1
    completion = np.full((total_events,), 0.85, dtype=np.float32)
    causal_comp = np.full((total_events,), 0.85, dtype=np.float16)
    plays_so_far = np.ones((total_events,), dtype=np.int32)
    plays_so_far[::3] = 3
    cet = np.where(plays_so_far >= 3, 2, 0).astype(np.int8)
    et = cet.copy()
    ras = np.zeros((total_events,), dtype=np.uint8)
    ras[2::8] = 1
    skp = np.zeros((total_events,), dtype=np.uint8)
    stk = (plays_so_far >= 3).astype(np.uint8)
    fb = np.zeros((total_events,), dtype=np.int8)
    oad = np.full((total_events,), int(oad_value), dtype=np.uint8)
    # Val users always have one_and_done_flag == 0 in real shards
    oad[int(user_ptr[6]) :] = 0

    (shard_dir / "manifest.json").write_text('{"zero_overlap_verified": true, "checks": {"final_test_touched": false}}', encoding="utf-8")
    np.save(shard_dir / "user_ptr.npy", user_ptr)
    np.save(shard_dir / "user_split.npy", user_split)
    np.save(shard_dir / "item_idx.npy", item_idx)
    np.save(shard_dir / "artist_id.npy", artist_id)
    np.save(shard_dir / "delta_prev_sec.npy", delta_prev)
    np.save(shard_dir / "session_boundary.npy", sess_b)
    np.save(shard_dir / "completion.npy", completion)
    np.save(shard_dir / "causal_completion_v2.npy", causal_comp)
    np.save(shard_dir / "plays_so_far_track.npy", plays_so_far)
    np.save(shard_dir / "causal_engagement_tier.npy", cet)
    np.save(shard_dir / "engagement_tier.npy", et)
    np.save(shard_dir / "rapid_advance_skip_flag.npy", ras)
    np.save(shard_dir / "is_skip_proxy.npy", skp)
    np.save(shard_dir / "sticky_flag.npy", stk)
    np.save(shard_dir / "explicit_feedback.npy", fb)
    np.save(shard_dir / "one_and_done_flag.npy", oad)


def test_audit2_no_future_oad_in_h_tier(tmp_path: Path) -> None:
    """Audit #2 Blocker 1: retrospective 90d one_and_done_flag NEVER enters causal h_tier (stays on fut_oad only)."""
    import train_731_v6e1 as t731

    dir_a = tmp_path / "shard_oad_1"
    dir_b = tmp_path / "shard_oad_0"
    _write_synthetic_mega_shard(dir_a, oad_value=1)
    _write_synthetic_mega_shard(dir_b, oad_value=0)

    s_a = t731.MegaTasteGraphSampler(dir_a, batch_size=4, l_fast=12, l_slow=4, k_causal=6, k_neg_targets=6, seed=901)
    s_b = t731.MegaTasteGraphSampler(dir_b, batch_size=4, l_fast=12, l_slow=4, k_causal=6, k_neg_targets=6, seed=901)

    b_a = s_a.sample_batch()
    b_b = s_b.sample_batch()

    # Perturbing one_and_done_flag across the entire shard MUST produce EXACT 0 diff on causal h_tier!
    assert np.array_equal(b_a["h_tier"], b_b["h_tier"]), (
        f"Future-target leakage! one_and_done_flag mutated causal h_tier: "
        f"diff_count={int(np.sum(b_a['h_tier'] != b_b['h_tier']))}"
    )
    assert np.array_equal(b_a["h_is_skip_proxy"], b_b["h_is_skip_proxy"])
    # Meanwhile, future target oad_neg_valid MUST still receive one_and_done_flag!
    assert int(np.sum(b_a["oad_neg_valid"])) > 0, "Expected future oad_neg_valid to be populated when one_and_done_flag=1"
    assert int(np.sum(b_b["oad_neg_valid"])) == 0, "Expected 0 future oad_neg_valid when one_and_done_flag=0"

    # Also verify rapid_advance_skip_flag is strictly masked at the final history position (n_fast - 1)
    for bi in range(b_a["h_mask"].shape[0]):
        n_valid = int(np.sum(b_a["h_mask"][bi]))
        if n_valid >= 1:
            assert float(b_a["h_is_skip_proxy"][bi, n_valid - 1]) == 0.0


def test_audit2_xla_hygiene_no_fill_masked_select_cpu_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Audit #2 Blocker 2: no .fill_ in set_maxsim_temp, no masked_select in CKA, capturable AdamW, 0 .cpu()/.numpy() on non-log steps."""
    import ast
    import inspect

    import train_731_v6e1 as t731

    # 1. set_maxsim_temp / set_posthoc_temperature / set_csls_alpha use .copy_ and ZERO .fill_
    for fn in (
        AudioHSTUColBERT.set_maxsim_temp,
        AudioHSTUColBERT.set_posthoc_temperature,
        AudioHSTUColBERT.set_csls_alpha,
    ):
        tree = ast.parse(inspect.getsource(fn).lstrip())
        attrs = [
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        ]
        assert "fill_" not in attrs, f"{fn.__name__} must not call .fill_ (bakes HLO constants on XLA)"
        assert "copy_" in attrs, f"{fn.__name__} must use .copy_ from tensor"

    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16))
    hstu.set_maxsim_temp(0.07)
    assert abs(float(hstu.maxsim_temp_buf.item()) - 0.07) < 1e-6

    # 2. compute_cross_aspect_decorrelation_loss has ZERO masked_select and matches explicit off-diagonal formula
    cka_tree = ast.parse(inspect.getsource(compute_cross_aspect_decorrelation_loss))
    cka_attrs = [
        node.func.attr
        for node in ast.walk(cka_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "masked_select" not in cka_attrs, "compute_cross_aspect_decorrelation_loss must not use dynamic masked_select!"
    torch.manual_seed(911)
    asp = torch.randn(8, 8, 16)
    asp = asp / asp.norm(dim=-1, keepdim=True)
    vm = torch.tensor([True, True, True, True, True, True, False, False])
    v_static = float(compute_cross_aspect_decorrelation_loss(asp, valid_mask=vm).item())
    # Independent reference off-diagonal CKA
    z = asp[vm]
    zc = z - z.mean(dim=0, keepdim=True)
    grams = [zc[:, m] @ zc[:, m].T for m in range(8)]
    ref_vals = []
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            num = (grams[i] * grams[j]).sum()
            den = grams[i].norm() * grams[j].norm()
            ref_vals.append(max(0.0, float((num / den.clamp_min(1e-6)).item())))
    assert abs(v_static - (sum(ref_vals) / len(ref_vals))) < 1e-5

    # 3. build_optimizer sets capturable=True, foreach=False, fused=False on XLA / tensor lr
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny())
    cfg_xla = t731.Train731Config(preset="tiny", steps=2)
    opt_xla = t731.build_optimizer(enc, hstu, cfg_xla, is_xla=True, device=torch.device("cpu"))
    assert opt_xla.defaults["capturable"] is True
    assert opt_xla.defaults["foreach"] is False
    assert opt_xla.defaults["fused"] is False
    for g in opt_xla.param_groups:
        assert isinstance(g["lr"], torch.Tensor)
    # Non-XLA CPU optimizer uses scalar lr and steps cleanly
    opt_cpu = t731.build_optimizer(enc, hstu, cfg_xla, is_xla=False, device=torch.device("cpu"))
    assert opt_cpu.defaults["capturable"] is False
    p0 = opt_cpu.param_groups[0]["params"][0]
    p0.grad = torch.ones_like(p0) * 1e-3
    opt_cpu.step()

    # 4. Zero .cpu() / .numpy() host-sync calls on device tensors during non-logging steps of run_mega_training!
    shard_dir = tmp_path / "xla_sync_shard"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    packed_check = t731.pack_mega_batch_to_static_u(
        t731.MegaTasteGraphSampler(shard_dir, batch_size=2, l_fast=8, l_slow=4, k_causal=4, seed=912).sample_batch(),
        u_static=8,
        device=torch.device("cpu"),
    )
    assert "cand_local_idx_np" in packed_check and isinstance(packed_check["cand_local_idx_np"], np.ndarray)

    orig_cpu = torch.Tensor.cpu
    orig_numpy = torch.Tensor.numpy
    cpu_calls = 0
    numpy_calls = 0

    def _spy_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal cpu_calls
        cpu_calls += 1
        return orig_cpu(self, *args, **kwargs)

    def _spy_numpy(self: torch.Tensor, *args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal numpy_calls
        numpy_calls += 1
        return orig_numpy(self, *args, **kwargs)

    # Intercept right before step 2 logs by checking source has ZERO .cpu().numpy() on cand_local_idx
    # AND running a 1-step Phase-1 inner-step spy with 0 .cpu()/.numpy() calls
    sampler = t731.MegaTasteGraphSampler(shard_dir, batch_size=2, l_fast=8, l_slow=4, k_causal=4, seed=913)
    hstu_s = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16))
    hstu_s.configure_item_projection_trainable(True)
    moco_s = t731.MoCoAspectQueue(queue_size=4, n_aspects=8, d_aspect=16, n_arc=4, dyn_dim=16)
    loss_s = AudioHSTULoss(AudioHSTULossConfig())
    store_s = t731.DeterministicHashAudioStore(n_aspects=8, d_aspect=16, n_arc_tokens=4, dynamics_dim=16, seed=913)
    opt_s = t731.build_optimizer(None, hstu_s, cfg_xla, is_xla=False, device=torch.device("cpu"))
    raw_b = sampler.sample_batch()

    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    monkeypatch.setattr(torch.Tensor, "numpy", _spy_numpy)
    try:
        packed = t731.pack_mega_batch_to_static_u(raw_b, u_static=8, device=torch.device("cpu"))
        cand_local_np = packed["cand_local_idx_np"]
        cand_ids_np = packed["unique_item_ids"][cand_local_np]
        cand_vm_np = packed["unique_valid_mask_np"][cand_local_np]
        log_q_live = torch.from_numpy(sampler.lookup_log_q(cand_ids_np, cand_vm_np)).to(dtype=torch.float32)
        bank_feats = store_s.fetch_features(packed["unique_item_ids"], packed["unique_valid_mask_np"], device=torch.device("cpu"))
        opt_s.zero_grad(set_to_none=True)
        res = t731.run_phase1_hstu_step(
            hstu=hstu_s,
            hstu_loss_fn=loss_s,
            moco_queue=moco_s,
            bank_feats=bank_feats,
            unique_valid_mask=packed["unique_valid_mask"],
            hist_local_idx=packed["hist_local_idx"],
            hist_mask=packed["hist_mask"],
            eng=packed["eng"],
            slow_local_idx=packed["slow_local_idx"],
            slow_plays=packed["slow_plays"],
            slow_sticky=packed["slow_sticky"],
            slow_mask=packed["slow_mask"],
            cand_local_idx=packed["cand_local_idx"],
            pos_mask_live=packed["pos_mask_live"],
            log_q_live=log_q_live,
            use_bf16=False,
        )
        t731.clip_and_check_finite_on_device(
            [p for p in hstu_s.parameters() if p.requires_grad],
            res["loss_total"],
            max_norm=1.0,
        )
        opt_s.step()
    finally:
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
        monkeypatch.setattr(torch.Tensor, "numpy", orig_numpy)

    assert cpu_calls == 0 and numpy_calls == 0, (
        f"Expected 0 .cpu()/.numpy() calls on non-logging step, got cpu={cpu_calls}, numpy={numpy_calls}"
    )


def test_audit2_log_q_centered_nonzero_grad_rare_pos() -> None:
    """Audit #2 Blocker 3: centered log-Q prevents +30 clamp saturation (grad_pos > 0 on rare underground positives)."""
    loss_fn = AudioHSTULoss(AudioHSTULossConfig(logit_clamp=30.0, proto_balance_weight=0.0, label_smoothing=0.0))

    # Realistic wave0 log_q range [-18.84, -4.79], rare positive at index 0 with log_f=+16.0, lq=-18.84!
    # Uncentered `16.0 - (-18.84) = +34.84` saturated clamp(+30.0) and killed grad_pos to 0.0.
    logits = torch.tensor(
        [[16.0, 14.0, 12.0, 10.0, 8.0, 6.0, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    pos_mask = torch.tensor([[True, False, False, False, False, False, False, False]])
    cand_mask = torch.tensor([[True, True, True, True, True, True, False, False]])
    log_q = torch.tensor([-18.84, -15.95, -14.20, -10.50, -7.20, -4.79, -99.0, 50.0], dtype=torch.float32)

    out = loss_fn(logits, pos_mask, cand_mask=cand_mask, log_q_cand=log_q)
    out.total.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    grad_pos = float(logits.grad[0, 0].item())
    assert abs(grad_pos) > 1e-4, f"Rare positive gradient died in +30 clamp! grad_pos={grad_pos}"
    # Invalid slots must receive exact 0.0 gradient
    assert float(logits.grad[0, 6].item()) == 0.0 and float(logits.grad[0, 7].item()) == 0.0

    # Shift-invariance + invalid-slot isolation check: adding +15.0 to valid lq AND mutating invalid lq gives exact 0 diff
    logits2 = logits.detach().clone().requires_grad_(True)
    log_q2 = log_q.clone()
    log_q2[:6] = log_q2[:6] + 15.0
    log_q2[6:] = torch.tensor([1234.0, -1234.0])
    out2 = loss_fn(logits2, pos_mask, cand_mask=cand_mask, log_q_cand=log_q2)
    out2.total.backward()
    assert abs(float(out.total.item()) - float(out2.total.item())) < 1e-6
    assert float((logits.grad - logits2.grad).abs().max().item()) < 1e-6


def test_audit2_packed_window_cap_no_zero_track_and_bf16_pt_store(tmp_path: Path) -> None:
    """Audit #2 Blocker 4: W_cap >= B preserves >=1 window/track, bf16 .pt store loads, #622b anchor & stage1_encoder wired."""
    import train_731_v6e1 as t731

    # 1. packed_window_cap with active > W_cap >= B: EVERY valid track keeps >= 1 window (zero all-zero tail tracks!)
    torch.manual_seed(921)
    enc_cfg = EncoderV3Config.tiny(max_windows=4)
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    B, S, Tf = 6, 4, 36
    wf = torch.randn(B, S, 240, Tf)
    wa = torch.randn(B, S, Tf, 4)
    wm = torch.ones(B, S, dtype=torch.bool)  # 24 active windows > W_cap = 8 >= B = 6

    called_bs: list[int] = []
    orig_fc = enc.forward_chunk

    def _spy_fc(f: torch.Tensor, a: torch.Tensor, **kw: Any) -> dict[str, torch.Tensor]:
        called_bs.append(int(f.shape[0]))
        return orig_fc(f, a, **kw)

    enc.forward_chunk = _spy_fc  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            out = enc.forward_windows(wf, wa, wm, packed_window_cap=8)
    finally:
        enc.forward_chunk = orig_fc  # type: ignore[method-assign]

    assert called_bs == [8], f"Expected packed chunk batch 8, got {called_bs}"
    w_sums = out["window_weights"].sum(dim=1)
    assert bool((w_sums > 0.99).all().item()), f"Tail track lost all windows! window_weight sums={w_sums.tolist()}"
    asp_norms = out["aspects"].float().norm(dim=-1)  # (B, 8)
    assert bool((asp_norms > 0.999).all().item()), f"Erased zero-norm tail track detected! min_norm={asp_norms.min().item()}"

    # W_cap < B must fail-loud with ValueError
    with pytest.raises(ValueError, match="packed_window_cap"):
        enc.forward_windows(wf, wa, wm, packed_window_cap=4)

    # 2. PreExtractedV3EmbeddingStore loads bfloat16 .pt payloads cleanly (both aspects and flat embeddings)
    bf16_pt = tmp_path / "v3_bf16.pt"
    torch.save(
        {
            "aspects": torch.randn(10, 8, 16, dtype=torch.bfloat16),
            "arc_tokens": torch.randn(10, 4, 16, dtype=torch.bfloat16),
            "dynamics_16": torch.randn(10, 16, dtype=torch.bfloat16),
        },
        bf16_pt,
    )
    st_bf16 = t731.PreExtractedV3EmbeddingStore(bf16_pt, n_aspects=8, d_aspect=16, n_arc_tokens=4, dynamics_dim=16)
    feats = st_bf16.fetch_features(np.array([0, 2, 0]), np.array([True, True, False]), device=torch.device("cpu"))
    assert feats.aspects.shape == (3, 8, 16) and feats.aspects.dtype == torch.float32
    assert torch.isfinite(feats.aspects).all()
    assert float(feats.aspects[2].abs().max().item()) == 0.0

    bf16_flat_pt = tmp_path / "flat_bf16.pt"
    torch.save({"embeddings": torch.randn(10, 16, dtype=torch.bfloat16)}, bf16_flat_pt)
    st_flat = t731.PreExtractedV3EmbeddingStore(bf16_flat_pt, n_aspects=8, d_aspect=16, n_arc_tokens=4, dynamics_dim=16)
    assert st_flat.n_items == 10 and st_flat.aspects is not None and st_flat.aspects.dtype == np.float32

    # 3. Frozen #622b reference anchor wired + explicit stage1_encoder dispatch (no silent fallthrough!)
    shard_dir = tmp_path / "anchor_stage1_shard"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)

    # Create a matching tiny #622b-format checkpoint using canonical 'model_state' key
    from eigenrhythm.encoder_v2.model import EncoderV2Base

    v2_tiny = EncoderV2Base(enc_cfg.to_encoder_v2_config())
    ckpt_622b = tmp_path / "tiny_622b.pt"
    torch.save({"model_state": v2_tiny.state_dict()}, ckpt_622b)

    # 3a. joint_cotrain with warmstart_622b + anchor_622b_weight > 0 activates live loss_anchor_622b
    cfg_joint = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        warmstart_622b=str(ckpt_622b),
        anchor_622b_weight=0.10,
        unfreeze_top_blocks=2,
        steps=2,
        batch_size=2,
        l_fast=8,
        l_slow=4,
        k_causal=4,
        u_static=8,
        micro_bs=4,
        packed_windows_per_mb=8,
        queue_size=4,
        log_every=2,
        save_every=2,
        seed=922,
    )
    sum_joint = t731.run_mega_training(cfg_joint, mega_shard_dir=shard_dir, out_dir=tmp_path / "joint_anc", device_spec="cpu", allow_synthetic_smoke=True)
    assert sum_joint["anchor_622b_active"] is True
    assert sum_joint["metrics"]["loss_anchor_622b"] > 0.0, (
        f"Expected live >0 loss_anchor_622b on step 2 after step 1 update, got {sum_joint['metrics']}"
    )

    # 3b. stage1_encoder runs EncoderV3-only path cleanly (no HSTU state, no silent joint_cotrain fallthrough)
    cfg_s1 = t731.Train731Config(
        mode="stage1_encoder",
        preset="tiny",
        warmstart_622b=str(ckpt_622b),
        anchor_622b_weight=0.10,
        unfreeze_top_blocks=2,
        steps=2,
        batch_size=2,
        l_fast=8,
        l_slow=4,
        k_causal=4,
        u_static=8,
        micro_bs=4,
        packed_windows_per_mb=8,
        log_every=2,
        save_every=2,
        seed=923,
    )
    sum_s1 = t731.run_mega_training(cfg_s1, mega_shard_dir=shard_dir, out_dir=tmp_path / "s1_out", device_spec="cpu", allow_synthetic_smoke=True)
    assert sum_s1["mode"] == "stage1_encoder" and sum_s1["status"] == "completed"
    assert sum_s1["anchor_622b_active"] is True
    assert sum_s1["fuse_export"] is None
    assert "loss_hstu" not in sum_s1["metrics"]
    assert math.isfinite(sum_s1["metrics"]["loss_total"])
    assert sum_s1["metrics"]["loss_anchor_622b"] > 0.0
    s1_ckpt = torch.load(sum_s1["checkpoint"], map_location="cpu", weights_only=False)
    assert "encoder_state" in s1_ckpt and "hstu_state" not in s1_ckpt

    # 3c. CLI parser wires --packed-windows-per-mb cleanly
    ns = t731.parse_args(["--packed-windows-per-mb", "32", "--mode", "stage1_encoder"])
    assert ns.packed_windows_per_mb == 32 and ns.mode == "stage1_encoder"


# ---------------------------------------------------------------------------
# Audit #3 Regression Tests (3 Final V6E1 XLA / Checkpoint Launch Blockers)
# ---------------------------------------------------------------------------


def test_audit3_lambdalr_base_lrs_are_python_floats(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit #3 Blocker 1: LambdaLR base_lrs are pure Python floats (never Tensor), zero .item() sync on step."""
    import ast
    import inspect

    import train_731_v6e1 as t731

    # 1. Neither run_synthetic_smoke nor run_mega_training constructs raw LambdaLR directly (uses build_xla_safe_lambda_lr)
    for fn in (t731.run_synthetic_smoke, t731.run_mega_training):
        tree = ast.parse(inspect.getsource(fn))
        raw_lambda_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "LambdaLR"
        ]
        assert len(raw_lambda_calls) == 0, f"{fn.__name__} must use build_xla_safe_lambda_lr, not raw LambdaLR"

    # 2. Construct XLA tensor-LR optimizer + scheduler; prove base_lrs are all Python floats and LRs stay Tensor
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny())
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16))
    cfg = t731.Train731Config(preset="tiny", steps=10)
    opt = t731.build_optimizer(enc, hstu, cfg, is_xla=True, device=torch.device("cpu"))
    assert all(isinstance(g["lr"], torch.Tensor) for g in opt.param_groups)

    sched = t731.build_xla_safe_lambda_lr(opt, lr_lambda=lambda s: min(1.0, (s + 1) / 5.0))
    assert len(sched.base_lrs) == len(opt.param_groups)
    assert all(type(b) is float for b in sched.base_lrs), f"Non-float base_lrs detected: {[type(b) for b in sched.base_lrs]}"
    assert all(isinstance(g["lr"], torch.Tensor) for g in opt.param_groups)

    # 3. Stepping scheduler on XLA tensor LRs MUST make ZERO .item() host-sync calls!
    orig_item = torch.Tensor.item
    item_calls = 0

    def _spy_item(self: torch.Tensor) -> Any:
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    try:
        for _ in range(3):
            opt.step()
            t731._step_scheduler_xla_safe(sched, opt, is_xla=True)
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert item_calls == 0, f"Expected 0 .item() host sync calls during XLA scheduler step, got {item_calls}"
    assert all(isinstance(g["lr"], torch.Tensor) for g in opt.param_groups)
    # After 3 steps (last_epoch=3 -> scale (3+1)/5 = 0.8), verify exact LR scaling
    for g, base in zip(opt.param_groups, sched.base_lrs, strict=True):
        assert abs(float(g["lr"].item()) - base * 0.8) < 1e-9
        assert abs(float(g["_xla_lr_float"]) - base * 0.8) < 1e-9


def test_audit3_gradcache_xla_sync_and_microbatch_slice_streaming(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Audit #3 Blocker 2: per-micro-batch xla_sync boundaries + CPU-sliced bf16/fp16 window streaming + HBM budget."""
    import train_731_v6e1 as t731

    # 1. RawAudioWindowStore keeps full-U windows on CPU in half precision when keep_windows_on_host=True
    raw_dir = tmp_path / "raw_host_stream"
    raw_dir.mkdir()
    np.save(raw_dir / "window_feats.npy", np.random.randn(12, 4, 240, 36).astype(np.float16))
    np.save(raw_dir / "window_aux.npy", np.random.randn(12, 4, 36, 4).astype(np.float16))
    np.save(raw_dir / "window_mask.npy", np.ones((12, 4), dtype=np.bool_))
    store = t731.RawAudioWindowStore(raw_dir, vocal_dim=32)
    wb = store.fetch_windows(
        np.arange(8, dtype=np.int64),
        np.ones(8, dtype=bool),
        device=torch.device("cpu"),
        keep_windows_on_host=True,
        window_dtype=torch.bfloat16,
    )
    assert wb["window_feats"].device.type == "cpu" and wb["window_feats"].dtype == torch.bfloat16
    assert wb["window_aux"].device.type == "cpu" and wb["window_aux"].dtype == torch.bfloat16

    # 2. Verify xla_sync() fires per micro-batch & pass in BOTH run_v3_gradcache_step and run_stage1_encoder_step
    #    and encoder.forward_windows ONLY ever sees micro_bs=4 slices (never full U=8)!
    torch.manual_seed(931)
    enc_cfg = EncoderV3Config.tiny(max_windows=4, teacher_vocal_lyric_dim=32)
    hstu_cfg = AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)
    enc = EncoderV3ChunkAggNet(enc_cfg).train()
    hstu = AudioHSTUColBERT(hstu_cfg).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = t731.MoCoAspectQueue(queue_size=4, n_aspects=8, d_aspect=enc_cfg.d_aspect, n_arc=enc_cfg.n_arc_tokens, dyn_dim=16)

    U, mb, B, Lf = 8, 4, 2, 6
    n_chunks = U // mb
    u_vm = torch.ones(U, dtype=torch.bool)
    h_idx = torch.randint(0, U, (B, Lf))
    h_mask = torch.ones(B, Lf, dtype=torch.bool)
    eng = _make_synthetic_engagement(B, Lf, seed=932)
    cand_idx = torch.arange(U)
    pos_m = torch.zeros(B, U, dtype=torch.bool)
    pos_m[0, 0] = True
    pos_m[1, 1] = True

    sync_calls = 0

    def _spy_xla_sync(*args: Any, **kwargs: Any) -> None:
        nonlocal sync_calls
        sync_calls += 1

    seen_mb_sizes: list[int] = []
    orig_fw = enc.forward_windows

    def _spy_fw(wf_in: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        seen_mb_sizes.append(int(wf_in.shape[0]))
        return orig_fw(wf_in, *args, **kwargs)

    monkeypatch.setattr(t731, "is_xla_device", lambda _d: True)
    monkeypatch.setattr(t731, "xla_sync", _spy_xla_sync)
    enc.forward_windows = _spy_fw  # type: ignore[method-assign]
    try:
        # 2a. run_v3_gradcache_step: Pass 1 (2) + Pass 2 (1) + Pass 3 (2) == 5 xla_sync calls
        sync_calls = 0
        seen_mb_sizes.clear()
        res_gc = t731.run_v3_gradcache_step(
            encoder=enc,
            hstu=hstu,
            hstu_loss_fn=loss_fn,
            moco_queue=moco,
            unique_window_feats=wb["window_feats"],  # bf16 on host CPU!
            unique_window_aux=wb["window_aux"],
            unique_window_mask=wb["window_mask"],
            unique_valid_mask=u_vm,
            hist_local_idx=h_idx,
            hist_mask=h_mask,
            eng=eng,
            slow_local_idx=None,
            slow_plays=None,
            slow_sticky=None,
            slow_mask=None,
            cand_local_idx=cand_idx,
            pos_mask_live=pos_m,
            micro_bs=mb,
            cfg=t731.Train731Config(preset="tiny", preview_crop_prob=0.5),
            use_bf16=False,
        )
        assert sync_calls == 2 * n_chunks + 1, f"Expected {2 * n_chunks + 1} xla_sync calls in GradCache, got {sync_calls}"
        assert seen_mb_sizes == [mb] * (2 * n_chunks), f"Expected micro_bs slices {[mb] * (2 * n_chunks)}, got {seen_mb_sizes}"
        assert torch.isfinite(res_gc["loss_total"]).all()

        # 2b. run_stage1_encoder_step: Pass 1 (2) + reg backward (1) + Pass 2 (2) == 5 xla_sync calls
        enc.zero_grad(set_to_none=True)
        sync_calls = 0
        seen_mb_sizes.clear()
        res_s1 = t731.run_stage1_encoder_step(
            encoder=enc,
            unique_window_feats=wb["window_feats"],
            unique_window_aux=wb["window_aux"],
            unique_window_mask=wb["window_mask"],
            unique_valid_mask=u_vm,
            micro_bs=mb,
            cfg=t731.Train731Config(preset="tiny", mode="stage1_encoder"),
            use_bf16=False,
        )
        assert sync_calls == 2 * n_chunks + 1, f"Expected {2 * n_chunks + 1} xla_sync calls in Stage1, got {sync_calls}"
        assert seen_mb_sizes == [mb] * (2 * n_chunks)
        assert torch.isfinite(res_s1["loss_total"]).all()
    finally:
        enc.forward_windows = orig_fw  # type: ignore[method-assign]

    # 3. HBM budget reflects micro-batch bf16 window streaming (<0.1 GiB, not 8.04 GiB) + bf16 ref_622b (<0.6 GiB)
    budget = t731.estimate_v6e1_hbm_gib(
        EncoderV3Config.base(),
        AudioHSTUConfig.base(),
        anchor_622b_active=True,
    )
    assert 0.3 < budget["ref_622b_bf16_gib"] < 0.7
    assert 0.01 < budget["mb_window_feats_gib"] < 0.15
    assert budget["estimated_peak_gib"] < 32.0 and budget["headroom_gib"] > 0.0


def test_audit3_resume_and_phase1_to_phase2_w_item_fold_and_fail_closed_load(tmp_path: Path) -> None:
    """Audit #3 Blocker 3: full --resume, Phase-1 -> Phase-2 W_item_a fold parity (<1e-5), fail-closed 622b load."""
    import train_731_v6e1 as t731

    # 1. Fail-closed load_from_encoder_v2_622b: empty/wrong-key checkpoints MUST raise RuntimeError!
    enc_cfg = EncoderV3Config.tiny()
    enc_probe = EncoderV3ChunkAggNet(enc_cfg)
    with pytest.raises(RuntimeError, match="loaded 0 tensors"):
        enc_probe.load_from_encoder_v2_622b({"model": {}})
    with pytest.raises(RuntimeError, match="loaded 0 tensors"):
        enc_probe.load_from_encoder_v2_622b({})

    shard_dir = tmp_path / "audit3_shard"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)

    # 2. Full --resume round-trip (saves & restores optimizer, scheduler, moco_queue, ema_encoder, step)
    out_res = tmp_path / "resume_run"
    cfg_r1 = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        enable_self_distill=True,
        steps=2,
        batch_size=2,
        l_fast=8,
        l_slow=4,
        k_causal=4,
        u_static=8,
        micro_bs=4,
        queue_size=4,
        log_every=2,
        save_every=2,
        seed=941,
    )
    sum_r1 = t731.run_mega_training(cfg_r1, mega_shard_dir=shard_dir, out_dir=out_res, device_spec="cpu", allow_synthetic_smoke=True)
    ckpt_r1 = torch.load(sum_r1["checkpoint"], map_location="cpu", weights_only=False)
    for req_key in ("step", "encoder_state", "hstu_state", "ema_encoder_state", "moco_queue_state", "optimizer_state", "scheduler_state"):
        assert req_key in ckpt_r1, f"Missing {req_key!r} in saved checkpoint!"
    assert ckpt_r1["step"] == 2
    assert all(type(g["lr"]) is float for g in ckpt_r1["optimizer_state"]["param_groups"])

    cfg_r2 = copy.deepcopy(cfg_r1)
    cfg_r2.steps = 4
    sum_r2 = t731.run_mega_training(
        cfg_r2,
        mega_shard_dir=shard_dir,
        out_dir=out_res,
        resume_path=sum_r1["checkpoint"],
        device_spec="cpu",
        allow_synthetic_smoke=True,
    )
    assert sum_r2["start_step"] == 2 and sum_r2["steps"] == 4
    assert sum_r2["resumed_from"] == sum_r1["checkpoint"]
    assert math.isfinite(sum_r2["metrics"]["loss_total"])
    ckpt_r2 = torch.load(sum_r2["checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt_r2["step"] == 4
    # Verify optimizer state step counters advanced continuously to 4 (not reset to 2!)
    opt_steps = [int(v["step"].item()) for v in ckpt_r2["optimizer_state"]["state"].values() if "step" in v]
    assert len(opt_steps) > 0 and max(opt_steps) == 4, f"Expected resumed optimizer step=4, got {opt_steps[:5]}"

    # Also verify _load_optimizer_state_portable rebinds XLA tensor LRs cleanly on resume
    enc_xla_res = EncoderV3ChunkAggNet(enc_cfg)
    enc_xla_res.configure_stage2_unfreezing(min(int(cfg_r1.unfreeze_top_blocks), enc_cfg.n_layers))
    hstu_xla_res = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=16))
    hstu_xla_res.configure_item_projection_trainable(False, reset_to_identity=True)
    opt_xla_res = t731.build_optimizer(enc_xla_res, hstu_xla_res, cfg_r1, is_xla=True, device=torch.device("cpu"))
    t731._load_optimizer_state_portable(opt_xla_res, ckpt_r1["optimizer_state"], is_xla=True, device=torch.device("cpu"))
    assert all(isinstance(g["lr"], torch.Tensor) and "_xla_lr_float" in g for g in opt_xla_res.param_groups)

    # 3. Phase-1 -> Phase-2 handoff: preserves Phase-1's non-identity W_item_a via fold with EXACT logit parity < 1e-5!
    torch.manual_seed(942)
    enc_p1 = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_p1 = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)).eval()
    # Give Phase-1 HSTU a clearly non-identity orthogonal+scaled W_item_a per aspect
    with torch.no_grad():
        for a in range(enc_cfg.n_aspects):
            q, _ = torch.linalg.qr(torch.randn(enc_cfg.d_aspect, enc_cfg.d_aspect))
            hstu_p1.item_aspect_proj[a].copy_(q * 1.15)
    eye = torch.eye(enc_cfg.d_aspect).unsqueeze(0).expand_as(hstu_p1.item_aspect_proj)
    assert float((hstu_p1.item_aspect_proj - eye).abs().max().item()) > 0.5

    p1_enc_ckpt = tmp_path / "p1_enc.pt"
    p1_hstu_ckpt = tmp_path / "p1_hstu.pt"
    torch.save({"encoder_state": enc_p1.state_dict()}, p1_enc_ckpt)
    torch.save({"hstu_state": hstu_p1.state_dict()}, p1_hstu_ckpt)

    # Compute exact pre-handoff logits using (enc_p1 + non-identity hstu_p1)
    U_eval, S_eval, Tf_eval = 6, enc_cfg.max_windows, 36
    wf_e = torch.randn(U_eval, S_eval, 240, Tf_eval)
    wa_e = torch.randn(U_eval, S_eval, Tf_eval, 4)
    wm_e = torch.ones(U_eval, S_eval, dtype=torch.bool)
    h_idx_e = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    hm_e = torch.ones(2, 4, dtype=torch.bool)
    eng_e = _make_synthetic_engagement(2, 4, seed=943)

    with torch.no_grad():
        eo_pre = enc_p1.forward_windows(wf_e, wa_e, wm_e)
        bank_pre = TrackV3Features(aspects=eo_pre["aspects"], arc_tokens=eo_pre["arc_tokens"], dynamics_16=eo_pre["dynamics_16"])
        logits_pre = hstu_p1(bank_pre.gather_leading(h_idx_e), eng_e, hm_e, bank_pre)["logits"]

    # Hand off Phase-1 -> Phase-2 joint_cotrain with lr=0, wd=0 for 1 step so weights reflect exact post-handoff fold
    cfg_p2_zero = t731.Train731Config(
        mode="joint_cotrain",
        preset="tiny",
        steps=1,
        batch_size=2,
        l_fast=8,
        l_slow=4,
        k_causal=4,
        u_static=8,
        micro_bs=4,
        queue_size=4,
        lr_encoder=0.0,
        lr_new_heads=0.0,
        lr_hstu=0.0,
        weight_decay=0.0,
        log_every=1,
        save_every=1,
        seed=944,
    )
    sum_p2 = t731.run_mega_training(
        cfg_p2_zero,
        mega_shard_dir=shard_dir,
        out_dir=tmp_path / "p2_handoff",
        init_encoder_ckpt=p1_enc_ckpt,
        init_hstu_ckpt=p1_hstu_ckpt,
        device_spec="cpu",
        allow_synthetic_smoke=True,
    )
    assert sum_p2["handoff_fuse_info"] is not None
    p2_ckpt = torch.load(sum_p2["checkpoint"], map_location="cpu", weights_only=False)

    enc_p2 = EncoderV3ChunkAggNet(enc_cfg).eval()
    hstu_p2 = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=enc_cfg.d_aspect)).eval()
    enc_p2.load_state_dict(p2_ckpt["encoder_state"], strict=True)
    hstu_p2.load_state_dict(p2_ckpt["hstu_state"], strict=True)

    # Phase-2 HSTU item_aspect_proj is reset to exact identity I, while Phase-1 W_item_a is preserved in EncoderV3!
    assert float((hstu_p2.item_aspect_proj - eye).abs().max().item()) < 1e-6
    assert float((enc_p2.agg_net.final_aspect_proj - enc_p1.agg_net.final_aspect_proj).abs().max().item()) > 0.5
    # Align eval maxsim_temp_buf (step 1 of steps=1 schedules maxsim_temp=0.03 vs init 0.12)
    hstu_p2.set_maxsim_temp(float(hstu_p1.maxsim_temp_buf.item()))
    with torch.no_grad():
        eo_post = enc_p2.forward_windows(wf_e, wa_e, wm_e)
        bank_post = TrackV3Features(aspects=eo_post["aspects"], arc_tokens=eo_post["arc_tokens"], dynamics_16=eo_post["dynamics_16"])
        logits_post = hstu_p2(bank_post.gather_leading(h_idx_e), eng_e, hm_e, bank_post)["logits"]

    logit_diff = float((logits_pre - logits_post).abs().max().item())
    assert logit_diff < 1e-5, f"Phase-1 -> Phase-2 W_item_a handoff logit mismatch: max_abs={logit_diff}"

    # Verify CLI wires --resume, --init-hstu-ckpt, --init-encoder-ckpt cleanly
    ns = t731.parse_args(["--resume", "r.pt", "--init-hstu-ckpt", "h.pt", "--init-encoder-ckpt", "e.pt"])
    assert ns.resume == "r.pt" and ns.init_hstu_ckpt == "h.pt" and ns.init_encoder_ckpt == "e.pt"


def test_corrected_logq_arxiv_2507_09331_exact_numerics_and_grads() -> None:
    """Opt-in `corrected_logq` (arXiv:2507.09331) excludes deterministic positive from Q and keeps default unchanged."""
    import torch.nn.functional as F
    import train_731_v6e1 as t731

    # Default flag stays False
    assert AudioHSTULossConfig().corrected_logq is False
    assert t731.Train731Config().corrected_logq is False
    assert t731.parse_args([]).corrected_logq is False
    assert t731.parse_args(["--corrected-logq"]).corrected_logq is True

    # 1. Uniform Q over full catalog recovers exact unweighted full softmax (loss + gradients)
    torch.manual_seed(2025)
    B, C = 4, 12
    logits = torch.randn(B, C, requires_grad=True)
    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_idx = torch.tensor([0, 3, 7, 11])
    pos_mask[torch.arange(B), pos_idx] = True
    log_q_unif = torch.full((C,), -math.log(C), dtype=torch.float32)

    cfg_corr = AudioHSTULossConfig(
        infonce_weight=1.0,
        proto_balance_weight=0.0,
        listnet_weight=0.0,
        oad_margin_weight=0.0,
        skip_veto_weight=0.0,
        label_smoothing=0.0,
        corrected_logq=True,
    )
    loss_corr = AudioHSTULoss(cfg_corr)(logits, pos_mask, log_q_cand=log_q_unif).infonce
    grad_corr = torch.autograd.grad(loss_corr, logits, retain_graph=True)[0]

    loss_ref = F.cross_entropy(logits, pos_idx)
    grad_ref = torch.autograd.grad(loss_ref, logits)[0]
    assert torch.allclose(loss_corr, loss_ref, atol=1e-6), f"Uniform Q mismatch: {loss_corr} vs {loss_ref}"
    assert torch.allclose(grad_corr, grad_ref, atol=1e-6), f"Uniform Q grad mismatch: {(grad_corr - grad_ref).abs().max()}"

    # 2. Non-uniform Q exact gradient equivalence with uncertainty-weighted formulation:
    #    w_up = sg(1 - P_hat(p|u)) * grad(-s_p + log Z_hat_neg)
    counts = torch.tensor([1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0, 3.0, 7.0, 25.0, 80.0, 500.0])
    log_q_nu = torch.log(counts / counts.sum())
    logits_nu = torch.randn(B, C, requires_grad=True)
    loss_nu = AudioHSTULoss(cfg_corr)(logits_nu, pos_mask, log_q_cand=log_q_nu).infonce
    grad_nu = torch.autograd.grad(loss_nu, logits_nu)[0]

    logits_sg = logits_nu.detach().clone().requires_grad_(True)
    q_pos = (torch.exp(log_q_nu).unsqueeze(0) * pos_mask.float()).sum(dim=-1, keepdim=True)
    log_q_prime = log_q_nu.unsqueeze(0) - torch.log1p(-q_pos)
    neg_mask = ~pos_mask
    k_neg = neg_mask.float().sum(dim=-1, keepdim=True)
    z_neg_terms = (logits_sg - log_q_prime - torch.log(k_neg)).masked_fill(~neg_mask, float("-inf"))
    log_z_neg = torch.logsumexp(z_neg_terms, dim=-1)
    s_pos = (logits_sg * pos_mask.float()).sum(dim=-1)
    log_z_all = torch.logaddexp(s_pos, log_z_neg)
    p_pos = torch.exp((s_pos - log_z_all).detach())
    w_up = 1.0 - p_pos
    loss_sg = (w_up * (-s_pos + log_z_neg)).mean()
    grad_sg = torch.autograd.grad(loss_sg, logits_sg)[0]
    assert torch.allclose(grad_nu, grad_sg, atol=1e-6), f"SG grad mismatch: {(grad_nu - grad_sg).abs().max()}"

    # 3. Positive logit is NOT shifted by log_q (unlike standard centered log-Q)
    #    For rare positive (Q_pos << 1), changing log_q[pos] leaves corrected loss nearly invariant,
    #    whereas standard centered log-Q shifts dramatically.
    cfg_std = AudioHSTULossConfig(
        infonce_weight=1.0,
        proto_balance_weight=0.0,
        listnet_weight=0.0,
        oad_margin_weight=0.0,
        skip_veto_weight=0.0,
        label_smoothing=0.0,
        corrected_logq=False,
    )
    lq_a = torch.full((1, C), -10.0)
    lq_b = lq_a.clone()
    lq_b[0, 0] = -18.0  # tiny Q change ~4.5e-5 -> ~1e-8
    pm_1 = torch.zeros(1, C, dtype=torch.bool)
    pm_1[0, 0] = True
    l_1 = torch.linspace(-2.0, 2.0, C).unsqueeze(0)
    d_corr = abs(
        float(AudioHSTULoss(cfg_corr)(l_1, pm_1, log_q_cand=lq_a).infonce.item())
        - float(AudioHSTULoss(cfg_corr)(l_1, pm_1, log_q_cand=lq_b).infonce.item())
    )
    d_std = abs(
        float(AudioHSTULoss(cfg_std)(l_1, pm_1, log_q_cand=lq_a).infonce.item())
        - float(AudioHSTULoss(cfg_std)(l_1, pm_1, log_q_cand=lq_b).infonce.item())
    )
    assert d_corr < 1e-3 and d_std > 1.0, f"Expected corrected invariant vs std shift: d_corr={d_corr} d_std={d_std}"

    # 4. Adversarial mutant: NaN/Inf in log_q_cand and zero-negative row fail closed (finite loss & grads)
    lq_bad = torch.full((B, C), -8.0)
    lq_bad[0, 1] = float("nan")
    lq_bad[1, 2] = float("inf")
    lq_bad[2, 3] = float("-inf")
    logits_bad = torch.randn(B, C, requires_grad=True)
    out_bad = AudioHSTULoss(cfg_corr)(logits_bad, pos_mask, log_q_cand=lq_bad)
    assert torch.isfinite(out_bad.total)
    g_bad = torch.autograd.grad(out_bad.total, logits_bad)[0]
    assert torch.isfinite(g_bad).all()

    # All-positive row (K_neg == 0) must remain finite
    pm_all = torch.ones(2, 4, dtype=torch.bool)
    la_all = torch.randn(2, 4, requires_grad=True)
    out_all = AudioHSTULoss(cfg_corr)(la_all, pm_all, log_q_cand=torch.full((4,), -2.0))
    assert torch.isfinite(out_all.total)
    assert torch.isfinite(torch.autograd.grad(out_all.total, la_all)[0]).all()


def test_emb_norm_vs_playcount_corr_diagnostic() -> None:
    """`compute_emb_norm_vs_playcount_corr` (`arXiv:2611.03456`) detects norm growth & fails closed."""
    from eigenrhythm.audio_hstu import compute_emb_norm_vs_playcount_corr

    # 1. Constant-norm (L2-normalized) embeddings -> corr == 0.0
    g = torch.Generator().manual_seed(77)
    n = 64
    e_unit = torch.randn(n, 8, 16, generator=g)
    e_unit = e_unit / e_unit.norm(dim=-1, keepdim=True)
    pc = torch.logspace(0, 5, n)
    r_unit = compute_emb_norm_vs_playcount_corr(e_unit, pc)
    assert r_unit["n_valid"] == n
    assert abs(r_unit["corr_log_playcount"]) < 1e-4
    assert r_unit["max_abs_aspect_corr_log_playcount"] < 1e-4

    # 2. Single-aspect orthogonal norm inflation proportional to log1p(play_count)
    scale = 1.0 + 0.5 * torch.log1p(pc)
    e_infl = e_unit.clone()
    e_infl[:, 3, :] = e_infl[:, 3, :] * scale.view(n, 1)
    r_infl = compute_emb_norm_vs_playcount_corr(e_infl, pc)
    assert r_infl["per_aspect_corr_log_playcount"][3] > 0.9999
    assert r_infl["max_abs_aspect_corr_log_playcount"] > 0.9999
    assert r_infl["corr_log_playcount"] > 0.99

    # 3. 2D embedding + NaN/Inf/masked mutant fail-closed
    e2 = torch.randn(n, 32, generator=g)
    e2 = (e2 / e2.norm(dim=-1, keepdim=True)) * scale.view(n, 1)
    vm = torch.ones(n, dtype=torch.bool)
    e2[0, 0] = float("nan")
    e2[1, 0] = float("inf")
    vm[2] = False
    r2 = compute_emb_norm_vs_playcount_corr(e2, pc, valid_mask=vm)
    assert r2["n_valid"] == n - 3
    assert r2["corr_log_playcount"] > 0.9999

    # Fewer than 2 valid rows -> finite 0.0
    r_empty = compute_emb_norm_vs_playcount_corr(e2[:1], pc[:1])
    assert r_empty["n_valid"] == 0 and r_empty["corr_log_playcount"] == 0.0


def test_trap3_no_fallback_positive_poison(tmp_path: Path) -> None:
    """Trap #3 regression: sampler retries t_cut & users and NEVER emits seen-artist/skip/OAD fallback positives."""
    import train_731_v6e1 as t731

    # Construct shard with 4 train users:
    # - u0, u1: single-artist only (MUST be skipped/resampled, never poisoned!)
    # - u2: has only seen artists after t_cut=3, genuine unseen artist ONLY if t_cut=2
    # - u3: normal user with unseen-artist non-skip non-OAD future item
    items = np.array(
        [
            # u0 (0..5): single artist 100
            10, 11, 12, 13, 14, 15,
            # u1 (6..11): single artist 200
            20, 21, 22, 23, 24, 25,
            # u2 (12..17): artist 300 except idx 3 (item 33, artist 301), last 2 are skips
            30, 31, 32, 33, 34, 35,
            # u3 (18..23): unseen artist 401 at tail
            40, 41, 42, 43, 44, 45,
        ],
        dtype=np.int64,
    )
    artists = np.array(
        [
            100, 100, 100, 100, 100, 100,
            200, 200, 200, 200, 200, 200,
            300, 300, 300, 301, 300, 300,
            400, 400, 401, 401, 402, 402,
        ],
        dtype=np.int64,
    )
    user_ptr = np.array([0, 6, 12, 18, 24], dtype=np.int64)
    user_split = np.array([0, 0, 0, 0], dtype=np.int8)
    n = items.size
    skips = np.zeros(n, dtype=np.uint8)
    skips[16:18] = 1  # tail skips on u2
    et = np.ones(n, dtype=np.int8)
    et[16:18] = -2

    sdir = tmp_path / "trap3_shards"
    sdir.mkdir()
    (sdir / "manifest.json").write_text(json.dumps({"zero_overlap_verified": True, "checks": {"final_test_touched": False}}), encoding="utf-8")
    np.save(sdir / "user_ptr.npy", user_ptr)
    np.save(sdir / "user_split.npy", user_split)
    np.save(sdir / "item_idx.npy", items)
    np.save(sdir / "artist_id.npy", artists)
    np.save(sdir / "delta_prev_sec.npy", np.full(n, 100.0, dtype=np.float32))
    np.save(sdir / "session_boundary.npy", np.zeros(n, dtype=np.uint8))
    np.save(sdir / "completion.npy", np.ones(n, dtype=np.float32))
    np.save(sdir / "engagement_tier.npy", et)
    np.save(sdir / "is_skip_proxy.npy", skips)

    # 1. Mixed fixture: requesting batch_size=2 ALWAYS gets genuine unseen-artist positives (zero poison from u0/u1!)
    sampler = t731.MegaTasteGraphSampler(sdir, batch_size=2, l_fast=8, l_slow=4, k_causal=4, n_shared_negs=4, seed=123)
    poison_items = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 34, 35}
    for _ in range(30):
        b = sampler.sample_batch()
        assert sampler.last_batch_fallback_drops == 0
        assert bool(b["pos_valid"].any(axis=1).all())
        pos_ids = set(b["pos_items"][b["pos_valid"]].tolist())
        assert pos_ids.isdisjoint(poison_items), f"Poisoned fallback positive leaked: {pos_ids & poison_items}"
        assert pos_ids.issubset({33, 42, 43, 44, 45})

    # 2. All-single-artist degenerate fixture: MUST fail closed (pos_valid all False), NEVER emit fake positive!
    sdir_deg = tmp_path / "trap3_deg"
    sdir_deg.mkdir()
    (sdir_deg / "manifest.json").write_text(json.dumps({"zero_overlap_verified": True, "checks": {"final_test_touched": False}}), encoding="utf-8")
    np.save(sdir_deg / "user_ptr.npy", np.array([0, 6, 12], dtype=np.int64))
    np.save(sdir_deg / "user_split.npy", np.array([0, 0], dtype=np.int8))
    np.save(sdir_deg / "item_idx.npy", items[:12])
    np.save(sdir_deg / "artist_id.npy", artists[:12])
    np.save(sdir_deg / "delta_prev_sec.npy", np.full(12, 100.0, dtype=np.float32))
    np.save(sdir_deg / "session_boundary.npy", np.zeros(12, dtype=np.uint8))
    np.save(sdir_deg / "completion.npy", np.ones(12, dtype=np.float32))

    deg_sampler = t731.MegaTasteGraphSampler(sdir_deg, batch_size=2, l_fast=8, l_slow=4, k_causal=4, n_shared_negs=2, seed=7)
    bd = deg_sampler.sample_batch()
    assert deg_sampler.last_batch_fallback_drops == 2
    assert not bool(bd["pos_valid"].any()), "Single-artist degenerate fixture emitted fake positive target!"


def test_trap4_history_prioritized_over_extra_negs() -> None:
    """Trap #4 regression: `pack_mega_batch_to_static_u` keeps `h_idx` ahead of `extra_negs` when capping at `U_static`."""
    import train_731_v6e1 as t731

    B, Lf, Ls = 2, 12, 4
    # Distinct disjoint ID ranges so eviction is unambiguous
    pos_items = np.array([[1, 2], [3, 4]], dtype=np.int64)
    pos_valid = np.ones((2, 2), dtype=bool)
    pos_weights = np.ones((2, 2), dtype=np.float32)
    h_idx = np.arange(100, 100 + B * Lf, dtype=np.int64).reshape(B, Lf)
    h_mask = np.ones((B, Lf), dtype=bool)
    s_idx = np.arange(200, 200 + B * Ls, dtype=np.int64).reshape(B, Ls)
    s_mask = np.ones((B, Ls), dtype=bool)
    extra_negs = np.arange(1000, 1128, dtype=np.int64)  # 128 shared negatives

    batch = {
        "h_idx": h_idx,
        "h_mask": h_mask,
        "h_tier": np.ones((B, Lf), dtype=np.int64),
        "h_dt": np.ones((B, Lf), dtype=np.float32),
        "h_sess": np.ones((B, Lf), dtype=np.int64),
        "h_plays": np.ones((B, Lf), dtype=np.float32),
        "h_comp": np.ones((B, Lf), dtype=np.float32),
        "s_idx": s_idx,
        "s_mask": s_mask,
        "s_plays": np.ones((B, Ls), dtype=np.float32),
        "s_sticky": np.ones((B, Ls), dtype=np.float32),
        "pos_items": pos_items,
        "pos_valid": pos_valid,
        "pos_weights": pos_weights,
        "extra_negs": extra_negs,
    }
    # U_static=40 holds all 4 pos + 24 hist + 8 slow = 36, leaving 4 slots for extra_negs (0 history dropped!)
    pk = t731.pack_mega_batch_to_static_u(batch, u_static=40, device="cpu")
    assert int(pk["hist_mask"].sum().item()) == B * Lf, "History was evicted by extra_negs!"
    assert int(pk["slow_mask"].sum().item()) == B * Ls, "Slow memory was evicted by extra_negs!"
    uids = set(pk["unique_item_ids"][pk["unique_valid_mask_np"]].tolist())
    assert set(range(100, 100 + B * Lf)).issubset(uids)
    assert len(uids & set(extra_negs.tolist())) == 4


def test_trap2_skip_veto_zero_skip_exact_zero_loss_and_grads() -> None:
    """Trap #2 verification: zero-skip batches emit exact 0.0 veto, 0.0 skip_veto loss, and zero NaN grads."""
    torch.manual_seed(42)
    cfg = AudioHSTUConfig.tiny()
    model = AudioHSTUColBERT(cfg).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig(skip_veto_weight=0.25))

    B, L, C = 3, 8, 10
    hist_a = _make_synthetic_track_feats((B, L), d_aspect=cfg.d_aspect, seed=50)
    cand_a = _make_synthetic_track_feats((C,), d_aspect=cfg.d_aspect, seed=51)
    eng = _make_synthetic_engagement(B, L, seed=52)
    # Remove ALL Tier -2 skips and skip proxies across entire batch
    eng.tier.fill_(ENGAGEMENT_TIER_EXPLORATORY)
    eng.is_skip_proxy = torch.zeros(B, L)
    hm = torch.ones(B, L, dtype=torch.bool)

    out = model(hist_a, eng, hm, cand_a)
    assert not bool(out["has_neg"].any().item())
    assert float(out["veto"].abs().max().item()) == 0.0

    pos_mask = torch.zeros(B, C, dtype=torch.bool)
    pos_mask[:, 0] = True
    skip_neg_mask = torch.zeros(B, C, dtype=torch.bool)  # zero skip negatives
    lo = loss_fn(out["logits"], pos_mask, skip_neg_mask=skip_neg_mask)
    assert float(lo.skip_veto.item()) == 0.0
    lo.total.backward()

    for name, p in model.skip_veto.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite SkipVetoHead grad on zero-skip batch: {name}"
            assert float(p.grad.abs().max().item()) == 0.0, f"Expected exact 0 grad on {name} when has_neg=False"


def test_731_self_history_excluded_from_infonce_negs() -> None:
    """P0 collapse-fix regression: user's own history & slow-memory tracks are excluded from InfoNCE negatives."""
    import train_731_v6e1 as t731

    B, Lf, Ls = 2, 4, 3
    batch = {
        "h_idx": np.array([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=np.int64),
        "h_mask": np.ones((B, Lf), dtype=bool),
        "h_tier": np.ones((B, Lf), dtype=np.int64),
        "h_dt": np.ones((B, Lf), dtype=np.float32),
        "h_sess": np.ones((B, Lf), dtype=np.int64),
        "h_plays": np.ones((B, Lf), dtype=np.float32),
        "h_comp": np.ones((B, Lf), dtype=np.float32),
        "s_idx": np.array([[10, 14, 15], [20, 24, 25]], dtype=np.int64),
        "s_mask": np.ones((B, Ls), dtype=bool),
        "s_plays": np.ones((B, Ls), dtype=np.float32),
        "s_sticky": np.ones((B, Ls), dtype=np.float32),
        "pos_items": np.array([[100], [101]], dtype=np.int64),
        "pos_valid": np.ones((B, 1), dtype=bool),
        "pos_weights": np.ones((B, 1), dtype=np.float32),
        "extra_negs": np.array([200, 201, 202, 203], dtype=np.int64),
    }
    pk = t731.pack_mega_batch_to_static_u(batch, u_static=32, device="cpu")
    excl = pk["self_exclude_mask_live"]
    pos_m = pk["pos_mask_live"]
    u_ids = pk["unique_item_ids"]
    # User 0's own history & slow items {10,11,12,13,14,15} MUST be excluded for user 0, NOT for user 1!
    for item_id in (10, 11, 12, 13, 14, 15):
        slot = int(np.flatnonzero(u_ids == item_id)[0])
        assert bool(excl[0, slot].item()), f"User 0 own item {item_id} was not masked out of negatives!"
        assert not bool(excl[1, slot].item()), f"User 0 item {item_id} wrongly excluded for User 1!"
    # Positives are NEVER excluded
    assert not bool((excl & pos_m).any().item())

    # Adversarial mutant: perturbing logits on user 0's own history slots by +1000 must change InfoNCE by exact 0.0!
    loss_fn = AudioHSTULoss(AudioHSTULossConfig(proto_balance_weight=0.0, xuser_unif_weight=0.0, gate_entropy_weight=0.0))
    cm = pk["unique_valid_mask"].unsqueeze(0).expand(B, 32) & (~excl)
    torch.manual_seed(99)
    logits_base = torch.randn(B, 32)
    logits_mut = logits_base.clone()
    logits_mut[0, excl[0]] = 1000.0
    l_base = loss_fn(logits_base, pos_m, cand_mask=cm).infonce
    l_mut = loss_fn(logits_mut, pos_m, cand_mask=cm).infonce
    assert abs(float(l_base.item()) - float(l_mut.item())) < 1e-6


def test_731_moco_queue_never_copies_padding_tail() -> None:
    """P0 regression: MoCoAspectQueue with n >= queue_size never wipes queue with right-padded invalid tail."""
    import train_731_v6e1 as t731

    q = t731.MoCoAspectQueue(queue_size=64, n_aspects=8, d_aspect=16, n_arc=4, dyn_dim=16)
    n_live = 192  # > queue_size=64, with valid prefix 0..99 and empty padding 100..191
    feats = _make_synthetic_track_feats((n_live,), d_aspect=16, seed=71)
    vm = torch.zeros(n_live, dtype=torch.bool)
    vm[:100] = True
    lq = torch.full((n_live,), -7.0)
    lp = torch.full((n_live,), -9.0)
    q.enqueue(feats, vm, log_q=lq, log_p_prior=lp)
    # Default valid-first chunk (queue_size // 4 = 16) must be 100% valid, never empty tail!
    assert int(q.valid.sum().item()) == 16
    assert torch.isfinite(q.aspects).all()
    # Explicit strided select_idx covering valid prefix + tail uniform negs
    sidx = torch.linspace(0, 99, 16, dtype=torch.long)
    q.enqueue(feats, vm, log_q=lq, log_p_prior=lp, select_idx=sidx)
    assert int(q.valid.sum().item()) == 32


def test_731_mixture_logq_and_pmi_pop_prior(tmp_path: Path) -> None:
    """Verify exact normalized mixture log-Q proposal + PMI popularity prior (`pop_prior_alpha=1.0`)."""
    import train_731_v6e1 as t731

    # Build tiny synthetic heavy-tailed shard
    d = tmp_path / "shards"
    d.mkdir()
    rng = np.random.default_rng(7)
    # 20 train users, 100 items with heavy skew (items 0..4 dominate)
    probs = np.array([0.15, 0.12, 0.10, 0.08, 0.05] + [0.50 / 95.0] * 95)
    probs /= probs.sum()
    u_ptr = [0]
    items_l, arts_l, dt_l, sb_l, cp_l = [], [], [], [], []
    for _ in range(20):
        L = 40
        it = rng.choice(100, size=L, p=probs).astype(np.int64)
        items_l.append(it)
        arts_l.append(it // 2)
        dt_l.append(np.full(L, 60.0, dtype=np.float32))
        sb_l.append(np.zeros(L, dtype=np.int8))
        cp_l.append(np.ones(L, dtype=np.float32))
        u_ptr.append(u_ptr[-1] + L)
    np.save(d / "item_idx.npy", np.concatenate(items_l))
    np.save(d / "artist_id.npy", np.concatenate(arts_l))
    np.save(d / "user_ptr.npy", np.array(u_ptr, dtype=np.int64))
    np.save(d / "user_split.npy", np.zeros(20, dtype=np.int8))
    np.save(d / "delta_prev_sec.npy", np.concatenate(dt_l))
    np.save(d / "session_boundary.npy", np.concatenate(sb_l))
    np.save(d / "completion.npy", np.concatenate(cp_l))
    (d / "manifest.json").write_text(json.dumps({"zero_overlap_verified": True, "checks": {"final_test_touched": False}}), encoding="utf-8")

    samp = t731.MegaTasteGraphSampler(d, batch_size=4, l_fast=16, l_slow=16, k_causal=4, n_shared_negs=32, seed=7)
    lq_mix = samp.lookup_log_q(samp._train_items, use_mixture=True)
    # Must be a true normalized probability distribution over train_items!
    assert abs(float(np.exp(lq_mix).sum()) - 1.0) < 1e-4
    # OOB valid item must NOT return 0.0 (must return min_log_q)
    oob = samp.lookup_log_q(np.array([999999], dtype=np.int64), np.array([True]), use_mixture=True)
    assert float(oob[0]) < -1.0

    # Verify pop_prior_alpha=1.0 with corrected_logq=True gives finite grads and shifts optimal logits by -log P
    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(
            corrected_logq=True,
            pop_prior_alpha=1.0,
            proto_balance_weight=0.0,
            xuser_unif_weight=0.0,
            gate_entropy_weight=0.0,
            label_smoothing=0.0,
        )
    )
    B, C = 4, 16
    logits = torch.zeros((B, C), requires_grad=True)
    pm = torch.zeros((B, C), dtype=torch.bool)
    pm[:, 0] = True
    log_p = torch.linspace(-2.0, -10.0, C)
    log_q = torch.full((C,), -math.log(C))
    out = loss_fn(logits, pm, log_q_cand=log_q, log_p_prior=log_p)
    assert torch.isfinite(out.total)
    out.total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_731_anti_collapse_guards_in_context_ridge_and_encoder_step0() -> None:
    """Adversarial mutant checks for xuser_unif, g_u floor, VICReg(Q), hard_neg, in-context Ridge, and EncoderV3 step-0."""
    import train_731_v6e1 as t731

    torch.manual_seed(123)
    # 1. Collapsed identical q_pos across users MUST trigger high xuser_unif loss & geometry flag
    B, K_u, M, Da = 6, 8, 8, 16
    q_single = F.normalize(torch.randn(1, K_u, M, Da), dim=-1)
    q_collapsed = q_single.expand(B, K_u, M, Da).clone()
    q_diverse = F.normalize(torch.randn(B, K_u, M, Da), dim=-1)
    g_unif = torch.full((B, M), 1.0 / M)
    g_dead = torch.zeros((B, M))
    g_dead[:, 0] = 1.0

    loss_fn = AudioHSTULoss(
        AudioHSTULossConfig(xuser_unif_weight=1.0, gate_entropy_weight=1.0, q_vicreg_weight=1.0, hard_neg_weight=0.5)
    )
    logits = torch.randn(B, 20, requires_grad=True)
    pm = torch.zeros(B, 20, dtype=torch.bool)
    pm[:, 0] = True
    l_col = loss_fn(logits, pm, q_pos=q_collapsed, g_u=g_dead)
    l_div = loss_fn(logits, pm, q_pos=q_diverse, g_u=g_unif)
    assert float(l_col.xuser_unif.item()) > 0.95
    assert float(l_div.xuser_unif.item()) < 0.25
    assert float(l_col.gate_entropy.item()) > 1.5
    assert float(l_div.gate_entropy.item()) < 1e-4

    geom_col = t731.compute_hstu_geometry_diagnostics(q_collapsed, g_dead)
    assert float(geom_col["cross_user_qmean_cos"].item()) > 0.99
    assert float(geom_col["g_u_eff"].item()) < 1.05

    # 2. AudioHSTUColBERT with history_anchor + in_context_ridge + g_u floor: finite grads, NaN-pad safe, pure_audio safe
    cfg = AudioHSTUConfig.tiny(
        d_aspect=Da,
        history_anchor_enabled=True,
        in_context_ridge_enabled=True,
        aspect_gate_floor=0.55,
    )
    model = AudioHSTUColBERT(cfg).train()
    hist_a = _make_synthetic_track_feats((B, 8), d_aspect=Da, seed=10)
    cand_a = _make_synthetic_track_feats((20,), d_aspect=Da, seed=11)
    eng = _make_synthetic_engagement(B, 8, seed=12)
    hm = torch.ones(B, 8, dtype=torch.bool)
    slow_asp = F.normalize(torch.randn(B, 6, M, Da), dim=-1)
    slow_mask = torch.ones(B, 6, dtype=torch.bool)
    slow_mask[:, 4:] = False
    # Inject NaNs into masked slow-memory slots (must produce zero contamination!)
    slow_asp_nan = slow_asp.clone()
    slow_asp_nan[:, 4:] = float("nan")
    slow_in = SlowMemoryInput(
        aspects=slow_asp_nan,
        play_count=torch.ones(B, 6) * 3.0,
        sticky_flag=torch.ones(B, 6),
        valid_mask=slow_mask,
    )
    out = model(hist_a, eng, hm, cand_a, slow_memory=slow_in)
    assert torch.isfinite(out["logits"]).all()
    assert float(out["g_u"].min().item()) >= 0.55 / 8.0 - 1e-4
    lo = loss_fn(out["logits"], pm, q_pos=out["q_pos"], sim_pm=out["sim_pm"], g_u=out["g_u"])
    lo.total.backward()
    assert model.raw_ridge_lam is not None and model.raw_ridge_lam.grad is not None and torch.isfinite(model.raw_ridge_lam.grad).all()
    assert model.pos_res_gate is not None and model.pos_res_gate.grad is not None and torch.isfinite(model.pos_res_gate.grad).all()

    # Pure-audio 0%-CF mode zeros aspect 7 cleanly even with aspect_gate_floor > 0
    model.eval()
    with torch.no_grad():
        out_pa = model(hist_a, eng, hm, cand_a, slow_memory=slow_in, pure_audio_only=True)
    assert float(out_pa["g_u"][:, 7].abs().max().item()) == 0.0
    assert float(out_pa["q_pos"][:, :, 7, :].abs().max().item()) == 0.0

    # 3. EncoderV3 step-0 unit-norm residual scaling: v_taste_direct retains >0.99 cosine with cf_emb[:Da] even at res_gate=0.05!
    ecfg = EncoderV3Config.tiny(aspect_res_gate_init=0.05, agg_res_gate_init=0.05)
    enc = EncoderV3ChunkAggNet(ecfg).eval()
    wf = torch.randn(2, 2, 240, 36)
    wa = torch.randn(2, 2, 36, 4)
    wm = torch.ones(2, 2, dtype=torch.bool)
    with torch.no_grad():
        eo = enc.forward_windows(wf, wa, wm, include_cf=True)
        # Compare v_taste_direct against normalized chunk cf_emb[:Da] mean
        c0 = enc.chunk_encoder.forward_features(wf[:, 0], wa[:, 0], include_cf=True)["cf_emb"][:, : ecfg.d_aspect]
        c1 = enc.chunk_encoder.forward_features(wf[:, 1], wa[:, 1], include_cf=True)["cf_emb"][:, : ecfg.d_aspect]
        cf_ref = F.normalize(F.normalize(c0, dim=-1) + F.normalize(c1, dim=-1), dim=-1)
        cos_td = float((eo["aspects"][:, TASTE_DIRECT_ASPECT_INDEX] * cf_ref).sum(dim=-1).mean().item())
    assert cos_td > 0.985, f"Step-0 v_taste_direct corrupted by residual noise: cos={cos_td}"


# ---------------------------------------------------------------------------
# Audit #7 Regression Tests (ALL 4 P0 Blockers + ALL 3 P1 Findings)
# ---------------------------------------------------------------------------


def test_audit7_p0_1_phase1_zca_to_phase2_exact_handoff_and_fresh_moco(tmp_path: Path) -> None:
    """P0-1: Embedded frozen ZCA in EncoderV3 gives <1e-4 Phase-1->Phase-2 handoff parity & fresh MoCo queue."""
    import train_731_v6e1 as t731

    torch.manual_seed(7001)
    ecfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(ecfg).eval()
    Da = ecfg.d_aspect
    N, S, Tf = 24, 2, 36
    wf = torch.randn(N, S, 240, Tf)
    wa = torch.randn(N, S, Tf, 4)
    wm = torch.ones(N, S, dtype=torch.bool)

    with torch.no_grad():
        raw_out = enc.forward_windows(wf, wa, wm, include_cf=True)
    raw_asp = raw_out["aspects"].cpu().numpy()

    # 1. Fit P0-1 ZCA and verify EncoderV3 embedded ZCA matches numpy apply_aspect_p01_zca (<1e-5)
    mu_z, mat_z = t731.fit_aspect_p01_zca(raw_asp, eps_ratio=0.02)
    zca_asp_np = t731.apply_aspect_p01_zca(raw_asp, mu_z, mat_z)
    enc.set_aspect_zca(torch.from_numpy(mu_z), torch.from_numpy(mat_z))
    assert enc.has_aspect_zca()
    with torch.no_grad():
        zca_out = enc.forward_windows(wf, wa, wm, include_cf=True)
    diff_zca = float((zca_out["aspects"] - torch.from_numpy(zca_asp_np)).abs().max().item())
    assert diff_zca < 1e-5, f"Embedded ZCA mismatch vs apply_aspect_p01_zca: max_abs={diff_zca}"

    # 2. Phase-1 (pre-extracted ZCA + non-identity W_item_a) -> Phase-2 (live EncoderV3 with folded W_item_a)
    hcfg = AudioHSTUConfig.tiny(d_aspect=Da, scoring_mode="hybrid_coupled")
    hstu = AudioHSTUColBERT(hcfg).eval()
    with torch.no_grad():
        hstu.item_aspect_proj.add_(0.15 * torch.randn_like(hstu.item_aspect_proj))

    hist_f1 = TrackV3Features(
        aspects=torch.from_numpy(zca_asp_np[:8]).unsqueeze(0).expand(2, 8, 8, Da).clone(),
        arc_tokens=raw_out["arc_tokens"][:8].unsqueeze(0).expand(2, 8, ecfg.n_arc_tokens, Da).clone(),
        dynamics_16=raw_out["dynamics_16"][:8].unsqueeze(0).expand(2, 8, ecfg.dynamics_dim).clone(),
    )
    cand_f1 = TrackV3Features(
        aspects=torch.from_numpy(zca_asp_np[8:20]),
        arc_tokens=raw_out["arc_tokens"][8:20],
        dynamics_16=raw_out["dynamics_16"][8:20],
    )
    eng = _make_synthetic_engagement(2, 8, seed=7002)
    hm = torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        logits_p1 = hstu(hist_f1, eng, hm, cand_f1)["logits"]

    fuse_info = fuse_item_projection_into_encoder(enc, hstu, reset_hstu_proj=True)
    assert fuse_info["fused_target"] == "aspect_zca_mat"
    with torch.no_grad():
        live_out = enc.forward_windows(wf, wa, wm, include_cf=True)
        hist_f2 = TrackV3Features(
            aspects=live_out["aspects"][:8].unsqueeze(0).expand(2, 8, 8, Da).clone(),
            arc_tokens=live_out["arc_tokens"][:8].unsqueeze(0).expand(2, 8, ecfg.n_arc_tokens, Da).clone(),
            dynamics_16=live_out["dynamics_16"][:8].unsqueeze(0).expand(2, 8, ecfg.dynamics_dim).clone(),
        )
        cand_f2 = TrackV3Features(
            aspects=live_out["aspects"][8:20],
            arc_tokens=live_out["arc_tokens"][8:20],
            dynamics_16=live_out["dynamics_16"][8:20],
        )
        logits_p2 = hstu(hist_f2, eng, hm, cand_f2)["logits"]
    max_d_logits = float((logits_p1 - logits_p2).abs().max().item())
    assert max_d_logits < 1e-4, f"Phase-1->Phase-2 ZCA handoff drift too large: max|d_logits|={max_d_logits}"

    # 3. Legacy EncoderV3 checkpoint without aspect_zca_* keys loads cleanly under strict=True
    legacy_sd = {k: v for k, v in enc.state_dict().items() if "aspect_zca_" not in k}
    enc_leg = EncoderV3ChunkAggNet(ecfg).eval()
    enc_leg.load_state_dict(legacy_sd, strict=True)
    assert not enc_leg.has_aspect_zca()

    # 4. End-to-end run_mega_training Phase-1 (with ZCA) -> Phase-2: installs ZCA and resets MoCo queue (no stale load)
    shard_dir = tmp_path / "mega_p01"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    emb_npz = tmp_path / "preext_tiny.npz"
    rng = np.random.default_rng(7003)
    asp_all = rng.standard_normal((200, 8, Da)).astype(np.float32)
    asp_all /= np.maximum(np.linalg.norm(asp_all, axis=-1, keepdims=True), 1e-6)
    np.savez(emb_npz, aspects=asp_all)

    p1_dir = tmp_path / "p1_run"
    p1_cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=32, micro_bs=8, queue_size=8, steps=2, log_every=2, save_every=2, n_uniform_negs=8,
    )
    p1_res = t731.run_mega_training(
        p1_cfg, mega_shard_dir=shard_dir, out_dir=p1_dir, preextracted_emb_path=emb_npz,
        apply_p01_zca_train=True, device_spec="cpu",
    )
    p1_ckpt = torch.load(p1_res["checkpoint"], map_location="cpu", weights_only=False)
    assert isinstance(p1_ckpt.get("aspect_zca_state"), dict) and p1_ckpt["aspect_zca_state"].get("enabled") is True
    # Tag Phase-1 MoCo item_ids with a sentinel value to verify Phase-2 does NOT load stale Phase-1 MoCo state
    p1_ckpt["moco_queue_state"]["item_ids"].fill_(999999)
    p1_ckpt["moco_queue_state"]["valid"].fill_(True)
    p1_tagged = tmp_path / "p1_tagged.pt"
    torch.save(p1_ckpt, p1_tagged)

    p2_dir = tmp_path / "p2_run"
    p2_cfg = t731.Train731Config(
        mode="joint_cotrain", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    p2_res = t731.run_mega_training(
        p2_cfg, mega_shard_dir=shard_dir, out_dir=p2_dir, init_hstu_ckpt=p1_tagged, device_spec="cpu", allow_synthetic_smoke=True,
    )
    p2_ckpt = torch.load(p2_res["checkpoint"], map_location="cpu", weights_only=False)
    assert p2_res["handoff_fuse_info"]["fused_target"] == "aspect_zca_mat"
    assert bool(p2_ckpt["encoder_state"]["agg_net.aspect_zca_enabled"].item()) is True
    assert not bool((p2_ckpt["moco_queue_state"]["item_ids"] == 999999).any().item()), "Stale Phase-1 MoCo queue leaked into Phase 2!"


def test_audit7_p0_2_phase2_online_ug1k_catches_live_encoder_collapse(tmp_path: Path) -> None:
    """P0-2: OnlineUG1kEvaluator fails closed on rank-1 live EncoderV3 collapse even with healthy frozen npz."""
    import train_731_v6e1 as t731

    rng = np.random.default_rng(7021)
    N, U, Da = 64, 6, 32
    asp = rng.standard_normal((N, 8, Da)).astype(np.float32)
    asp /= np.maximum(np.linalg.norm(asp, axis=-1, keepdims=True), 1e-6)
    arc = rng.standard_normal((N, 4, Da)).astype(np.float32)
    arc /= np.maximum(np.linalg.norm(arc, axis=-1, keepdims=True), 1e-6)
    dyn = np.zeros((N, 16), dtype=np.float32)
    arts = np.arange(N, dtype=np.int64)
    h_idx = rng.integers(0, N, size=(U, 8), dtype=np.int64)
    h_mask = np.ones((U, 8), dtype=bool)
    h_tier = np.full((U, 8), 2, dtype=np.int64)
    h_dt = np.full((U, 8), 60.0, dtype=np.float32)
    h_sess = np.zeros((U, 8), dtype=np.int64)
    h_plays = np.ones((U, 8), dtype=np.float32)
    h_comp = np.ones((U, 8), dtype=np.float32)
    s_idx = h_idx.copy()
    s_plays = np.ones((U, 8), dtype=np.float32)
    s_sticky = np.zeros((U, 8), dtype=np.float32)
    s_mask = np.ones((U, 8), dtype=bool)
    pool_idx = np.tile(np.arange(N, dtype=np.int64), U)
    pool_ptr = np.arange(0, (U + 1) * N, N, dtype=np.int64)
    target_idx = np.arange(U, dtype=np.int64)
    target_ptr = np.arange(0, U + 1, dtype=np.int64)

    npz_p = tmp_path / "mini_ug1k.npz"
    np.savez(
        npz_p, aspects=asp, arc_tokens=arc, dynamics_16=dyn, arts=arts,
        v3_init_sha256=np.array("fb28951524fa4005f0b685b52a076218e55c1744095594c11c13daad308570e6"),  # wave-7 p0-3: strict provenance requires bundle metadata
        h_idx=h_idx, h_mask=h_mask, h_tier=h_tier, h_dt=h_dt, h_sess=h_sess,
        h_plays=h_plays, h_comp=h_comp, s_idx=s_idx, s_plays=s_plays, s_sticky=s_sticky,
        s_mask=s_mask, pool_ptr=pool_ptr, pool_idx=pool_idx, target_ptr=target_ptr, target_idx=target_idx,
    )
    ev = t731.OnlineUG1kEvaluator(npz_p, n_users=U, l_fast=8, l_slow=8, expected_v3_init_sha256="fb28951524fa4005f0b685b52a076218e55c1744095594c11c13daad308570e6")
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=Da, aspect_gate_floor=0.55)).eval()
    hstu.configure_item_projection_trainable(False, reset_to_identity=True)

    # Healthy isotropic live aspects -> PASS
    live_healthy = F.normalize(torch.randn(32, 8, Da), dim=-1)
    m_ok = ev.evaluate(hstu, torch.device("cpu"), live_aspects=live_healthy)
    assert m_ok["collapse_guard_pass"] == 1.0, f"Healthy live aspects should pass guard: {m_ok}"
    assert m_ok["ug1k_live_aspect_cos_max"] < 0.45
    assert m_ok["ug1k_live_aspect_pr_min"] >= 4.0

    # Mutant 1: Rank-1 collapsed live aspects (all items near-identical on aspect 0) -> FAIL CLOSED
    live_collapsed = live_healthy.clone()
    v0 = F.normalize(torch.randn(1, Da), dim=-1)
    live_collapsed[:, 0, :] = F.normalize(v0.expand(32, Da) + 0.01 * torch.randn(32, Da), dim=-1)
    m_col = ev.evaluate(hstu, torch.device("cpu"), live_aspects=live_collapsed)
    assert m_col["collapse_guard_pass"] == 0.0, f"Rank-1 live collapse was NOT caught: {m_col}"
    assert m_col["ug1k_live_aspect_cos_max"] > 0.90
    assert m_col["ug1k_live_aspect_pr_min"] < 1.5

    # Mutant 2: Live EncoderV3 with rank-1 collapsed final_aspect_proj passed via encoder + probe_windows -> FAIL CLOSED
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny()).eval()
    with torch.no_grad():
        u_vec = F.normalize(torch.randn(Da, 1), dim=0)
        enc.agg_net.final_aspect_proj[0].copy_(u_vec @ u_vec.T)
    probe_win = {
        "window_feats": torch.randn(16, 2, 240, 36),
        "window_aux": torch.randn(16, 2, 36, 4),
        "window_mask": torch.ones(16, 2, dtype=torch.bool),
    }
    m_enc_col = ev.evaluate(hstu, torch.device("cpu"), encoder=enc, probe_windows=probe_win)
    assert m_enc_col["collapse_guard_pass"] == 0.0, f"Collapsed live EncoderV3 was NOT caught: {m_enc_col}"

    # Mutant 3: NaN in live aspects -> FAIL CLOSED
    live_nan = live_healthy.clone()
    live_nan[0, 0, 0] = float("nan")
    m_nan = ev.evaluate(hstu, torch.device("cpu"), live_aspects=live_nan)
    assert m_nan["collapse_guard_pass"] == 0.0


def test_audit7_p0_3_moco_queue_zero_history_pos_dup_leaks(tmp_path: Path) -> None:
    """P0-3: MoCoAspectQueue stores real item_ids and masks 100% of history, positives, and live duplicates."""
    import train_731_v6e1 as t731

    torch.manual_seed(7031)
    shard_dir = tmp_path / "mega_p03"
    _write_synthetic_mega_shard(shard_dir, oad_value=0)
    sampler = t731.MegaTasteGraphSampler(shard_dir, batch_size=4, l_fast=16, l_slow=16, k_causal=4, n_shared_negs=8, seed=7031)
    Da = 32
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=Da)).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = t731.MoCoAspectQueue(queue_size=16, n_aspects=8, d_aspect=Da)
    store = t731.DeterministicHashAudioStore(d_aspect=Da, seed=7031)

    # Step 1 populates MoCo queue with real item IDs
    b1 = sampler.sample_batch()
    p1 = t731.pack_mega_batch_to_static_u(b1, u_static=32, device="cpu")
    feats1 = store.fetch_features(p1["unique_item_ids"], p1["unique_valid_mask_np"], device=torch.device("cpu"))
    t731.run_phase1_hstu_step(
        hstu=hstu, hstu_loss_fn=loss_fn, moco_queue=moco, bank_feats=feats1,
        unique_valid_mask=p1["unique_valid_mask"], hist_local_idx=p1["hist_local_idx"],
        hist_mask=p1["hist_mask"], eng=p1["eng"], slow_local_idx=p1["slow_local_idx"],
        slow_plays=p1["slow_plays"], slow_sticky=p1["slow_sticky"], slow_mask=p1["slow_mask"],
        cand_local_idx=p1["cand_local_idx"], pos_mask_live=p1["pos_mask_live"],
        self_exclude_mask_live=p1["self_exclude_mask_live"],
        unique_item_ids=p1["unique_item_ids_t"],
        hist_item_ids_raw=p1["hist_item_ids_raw"],
        slow_item_ids_raw=p1["slow_item_ids_raw"],
        pos_item_ids_raw=p1["pos_item_ids_raw"],
        use_bf16=False,
    )
    assert bool((moco.item_ids[moco.valid] >= 0).all().item()), "MoCo queue did not store real item_ids!"

    # Step 2: intentionally plant user 0's history item, slow item, true positive, and live dup into MoCo queue
    b2 = sampler.sample_batch()
    p2 = t731.pack_mega_batch_to_static_u(b2, u_static=32, device="cpu")
    u0_hist_id = int(p2["hist_item_ids_raw"][0, 0].item())
    u0_slow_id = int(p2["slow_item_ids_raw"][0, 0].item())
    u0_pos_id = int(p2["pos_item_ids_raw"][0, 0].item())
    live_dup_id = int(p2["unique_item_ids_t"][0].item())
    assert u0_hist_id >= 0 and u0_slow_id >= 0 and u0_pos_id >= 0 and live_dup_id >= 0
    with torch.no_grad():
        moco.valid[:4] = True
        moco.item_ids[0] = u0_hist_id
        moco.item_ids[1] = u0_slow_id
        moco.item_ids[2] = u0_pos_id
        moco.item_ids[3] = live_dup_id
        moco.valid[4] = True
        moco.item_ids[4] = 888888  # completely disjoint clean negative

    u_vm = p2["unique_valid_mask"]
    cand_ids = p2["unique_item_ids_t"][p2["cand_local_idx"]]
    q_excl = t731._build_moco_exclude_mask(
        moco_queue=moco, q_valid=moco.valid, B=4, device=torch.device("cpu"),
        cand_item_ids_live=cand_ids, cand_valid_live=u_vm[p2["cand_local_idx"]],
        unique_item_ids=p2["unique_item_ids_t"], u_vm=u_vm,
        hist_local_idx=p2["hist_local_idx"], hist_mask=p2["hist_mask"],
        slow_local_idx=p2["slow_local_idx"], slow_mask=p2["slow_mask"],
        hist_item_ids_raw=p2["hist_item_ids_raw"],
        slow_item_ids_raw=p2["slow_item_ids_raw"],
        pos_item_ids_raw=p2["pos_item_ids_raw"],
    )
    assert bool(q_excl[0, 0].item()) is True, "User history item leaked in MoCo queue!"
    assert bool(q_excl[0, 1].item()) is True, "User slow-memory item leaked in MoCo queue!"
    assert bool(q_excl[0, 2].item()) is True, "User true positive leaked as false negative in MoCo queue!"
    assert bool(q_excl[:, 3].all().item()) is True, "Live-candidate duplicate leaked in MoCo queue!"
    assert bool(q_excl[0, 4].item()) is False, "Clean disjoint MoCo negative was falsely masked!"

    # Also verify Phase-2 GradCache populates real item_ids into MoCo queue
    enc = EncoderV3ChunkAggNet(EncoderV3Config.tiny()).train()
    moco2 = t731.MoCoAspectQueue(queue_size=16, n_aspects=8, d_aspect=Da)
    win2 = store.fetch_windows(p2["unique_item_ids"], p2["unique_valid_mask_np"], device=torch.device("cpu"))
    t731.run_v3_gradcache_step(
        encoder=enc, hstu=hstu, hstu_loss_fn=loss_fn, moco_queue=moco2,
        unique_window_feats=win2["window_feats"], unique_window_aux=win2["window_aux"],
        unique_window_mask=win2["window_mask"], unique_valid_mask=p2["unique_valid_mask"],
        hist_local_idx=p2["hist_local_idx"], hist_mask=p2["hist_mask"], eng=p2["eng"],
        slow_local_idx=p2["slow_local_idx"], slow_plays=p2["slow_plays"],
        slow_sticky=p2["slow_sticky"], slow_mask=p2["slow_mask"],
        cand_local_idx=p2["cand_local_idx"], pos_mask_live=p2["pos_mask_live"],
        self_exclude_mask_live=p2["self_exclude_mask_live"],
        unique_item_ids=p2["unique_item_ids_t"],
        hist_item_ids_raw=p2["hist_item_ids_raw"],
        slow_item_ids_raw=p2["slow_item_ids_raw"],
        pos_item_ids_raw=p2["pos_item_ids_raw"],
        micro_bs=8, cfg=t731.Train731Config(preset="tiny", u_static=32, micro_bs=8), use_bf16=False,
    )
    assert bool((moco2.item_ids[moco2.valid] >= 0).all().item()), "Phase-2 GradCache did not populate MoCo item_ids!"


def test_audit7_p0_4_hybrid_coupled_cholesky_bf16_autocast_spd() -> None:
    """P0-4: hybrid_coupled in-context Ridge Cholesky stays strict FP32 SPD under bf16 autocast at D=256, L_slow=256."""
    torch.manual_seed(7041)
    Da = 256
    cfg = AudioHSTUConfig.tiny(
        d_aspect=Da,
        d_model=128,
        n_heads=4,
        max_slow_len=256,
        scoring_mode="hybrid_coupled",
        in_context_ridge_enabled=True,
    )
    model = AudioHSTUColBERT(cfg).eval()
    # Set raw_ridge_lam so softplus(raw_ridge_lam) + 1.0 == 1.001 (tightest SPD margin!)
    with torch.no_grad():
        assert model.raw_ridge_lam is not None
        model.raw_ridge_lam.fill_(math.log(math.expm1(0.001)))

    B, Lf, Ls, C = 2, 8, 256, 12
    hist = _make_synthetic_track_feats((B, Lf), d_aspect=Da, seed=7042)
    cand = _make_synthetic_track_feats((C,), d_aspect=Da, seed=7043)
    eng = _make_synthetic_engagement(B, Lf, seed=7044)
    hm = torch.ones(B, Lf, dtype=torch.bool)
    # Near-collinear high-play-count slow history (plays=1e4) that broke bf16 Gram SPD
    base_v = F.normalize(torch.randn(B, 1, 8, Da), dim=-1)
    slow_asp = F.normalize(base_v + 0.05 * torch.randn(B, Ls, 8, Da), dim=-1)
    slow_in = SlowMemoryInput(
        aspects=slow_asp,
        play_count=torch.full((B, Ls), 1e4, dtype=torch.float32),
        sticky_flag=torch.ones(B, Ls, dtype=torch.float32),
        valid_mask=torch.ones(B, Ls, dtype=torch.bool),
    )

    with torch.no_grad():
        out_fp32 = model(hist, eng, hm, cand, slow_memory=slow_in)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf16 = model(hist, eng, hm, cand, slow_memory=slow_in)

    assert torch.isfinite(out_fp32["logits"]).all()
    assert torch.isfinite(out_bf16["logits"]).all()
    assert torch.isfinite(out_bf16["q_base_cent"]).all()
    # In-context Ridge base centroid MUST match fp32 closely (zero bf16 Cholesky blowup!)
    cent_diff = float((out_fp32["q_base_cent"].float() - out_bf16["q_base_cent"].float()).abs().max().item())
    assert cent_diff < 5e-3, f"bf16 autocast drifted q_base_cent Cholesky: max_abs={cent_diff}"


def test_audit7_p1_1_pre_l2_norms_phase2_wired_and_eval_parity() -> None:
    """P1-1: pre_l2_aspect_norms preserved in forward_windows, w_item_norm_reg wired in Phase 2, eval formula exact."""
    import eval_731_v3_hstu as e731
    import train_731_v6e1 as t731

    torch.manual_seed(7111)
    ecfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(ecfg).eval()
    with torch.no_grad():
        enc.agg_net.agg_gate.fill_(0.4)
        enc.agg_net.final_aspect_proj.mul_(1.5)
    wf = torch.randn(4, 2, 240, 36)
    wa = torch.randn(4, 2, 36, 4)
    wm = torch.ones(4, 2, dtype=torch.bool)

    with torch.no_grad():
        fw_out = enc.forward_windows(wf, wa, wm, include_cf=True)
        ev_out = e731._forward_encoder_v3_full_for_eval(enc, wf, wa, wm, use_bf16=False)
    assert "pre_l2_aspect_norms" in fw_out
    diff_eval = float((fw_out["pre_l2_aspect_norms"].float() - ev_out["pre_l2_aspect_norms"].float()).abs().max().item())
    assert diff_eval < 1e-4, f"eval_731_v3_hstu pre_l2_aspect_norms drifted from EncoderV3: max_abs={diff_eval}"

    # Verify w_item_norm_reg_weight > 0 produces live norm_reg loss and grad on final_aspect_proj in Phase-2 GradCache
    enc.train()
    hstu = AudioHSTUColBERT(AudioHSTUConfig.tiny(d_aspect=ecfg.d_aspect)).train()
    loss_fn = AudioHSTULoss(AudioHSTULossConfig())
    moco = t731.MoCoAspectQueue(queue_size=8, n_aspects=8, d_aspect=ecfg.d_aspect)
    u_vm = torch.ones(4, dtype=torch.bool)
    h_loc = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    hm = torch.ones(2, 2, dtype=torch.bool)
    eng = _make_synthetic_engagement(2, 2, seed=7112)
    c_loc = torch.arange(4, dtype=torch.long)
    pm = torch.zeros(2, 4, dtype=torch.bool)
    pm[0, 2] = True
    pm[1, 0] = True
    res = t731.run_v3_gradcache_step(
        encoder=enc, hstu=hstu, hstu_loss_fn=loss_fn, moco_queue=moco,
        unique_window_feats=wf, unique_window_aux=wa, unique_window_mask=wm, unique_valid_mask=u_vm,
        hist_local_idx=h_loc, hist_mask=hm, eng=eng,
        slow_local_idx=None, slow_plays=None, slow_sticky=None, slow_mask=None,
        cand_local_idx=c_loc, pos_mask_live=pm, micro_bs=2,
        cfg=t731.Train731Config(preset="tiny", u_static=4, micro_bs=2, w_item_norm_reg_weight=0.5, anchor_622b_weight=0.0),
        use_bf16=False,
    )
    assert float(res["loss_item_norm_reg"].item()) > 0.05, f"w_item_norm_reg unwired in Phase 2: {res['loss_item_norm_reg']}"
    assert float(res["pre_l2_aspect_norm_mean"].item()) > 1.2
    assert enc.agg_net.final_aspect_proj.grad is not None and float(enc.agg_net.final_aspect_proj.grad.abs().max().item()) > 0.0


def test_audit7_p1_2_run_mega_training_restores_hstu_cfg_on_init_and_resume(tmp_path: Path) -> None:
    """P1-2: run_mega_training restores saved hstu_cfg non-tensor fields on --resume and --init-hstu-ckpt (<1e-6)."""
    import train_731_v6e1 as t731

    shard_dir = tmp_path / "mega_p12"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    p1_dir = tmp_path / "p1_custom"
    p1_cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=32, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
        scoring_mode="coupled_maxsim", aspect_gate_floor=0.25, aspect_gate_temp=2.2,
    )
    p1_res = t731.run_mega_training(p1_cfg, mega_shard_dir=shard_dir, out_dir=p1_dir, device_spec="cpu", allow_synthetic_smoke=True)
    p1_ckpt_p = Path(p1_res["checkpoint"])

    # Resume with DIFFERENT CLI cfg defaults -> MUST keep checkpoint's scoring_mode & floats!
    res_dir = tmp_path / "p1_resumed"
    diff_cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=32, micro_bs=8, queue_size=8, steps=2, log_every=1, save_every=1, n_uniform_negs=4,
        scoring_mode="hybrid_coupled", aspect_gate_floor=0.55, aspect_gate_temp=1.5,
    )
    res_out = t731.run_mega_training(diff_cfg, mega_shard_dir=shard_dir, out_dir=res_dir, resume_path=p1_ckpt_p, device_spec="cpu", allow_synthetic_smoke=True)
    res_ckpt = torch.load(res_out["checkpoint"], map_location="cpu", weights_only=False)
    assert res_ckpt["hstu_cfg"]["scoring_mode"] == "coupled_maxsim"
    assert abs(float(res_ckpt["hstu_cfg"]["aspect_gate_floor"]) - 0.25) < 1e-6
    assert abs(float(res_ckpt["hstu_cfg"]["aspect_gate_temp"]) - 2.2) < 1e-6

    # Init Phase-2 with DIFFERENT CLI cfg defaults -> MUST preserve Phase-1 hstu_cfg non-tensor fields!
    p2_dir = tmp_path / "p2_init"
    p2_cfg = t731.Train731Config(
        mode="joint_cotrain", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
        scoring_mode="aspect_maxsim", aspect_gate_floor=0.70, aspect_gate_temp=0.9,
    )
    p2_out = t731.run_mega_training(p2_cfg, mega_shard_dir=shard_dir, out_dir=p2_dir, init_hstu_ckpt=p1_ckpt_p, device_spec="cpu", allow_synthetic_smoke=True)
    p2_ckpt = torch.load(p2_out["checkpoint"], map_location="cpu", weights_only=False)
    assert p2_ckpt["hstu_cfg"]["scoring_mode"] == "coupled_maxsim"
    assert abs(float(p2_ckpt["hstu_cfg"]["aspect_gate_floor"]) - 0.25) < 1e-6
    assert abs(float(p2_ckpt["hstu_cfg"]["aspect_gate_temp"]) - 2.2) < 1e-6


def test_audit7_p1_3_dynamic_q_mix_and_eval_val_loss_q_pad_parity(tmp_path: Path) -> None:
    """P1-3: exact dynamic q_mix from n_extra_negs_kept normalizes to 1.0 + _eval_val_loss Q-pad parity."""
    import train_731_v6e1 as t731

    shard_dir = tmp_path / "mega_p13"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    sampler = t731.MegaTasteGraphSampler(shard_dir, batch_size=4, l_fast=16, l_slow=16, k_causal=4, n_shared_negs=32, seed=7131)

    tr_items = sampler._train_items
    for k_kept in (0, 5, 32):
        lq = sampler.lookup_log_q(tr_items, use_mixture=True, n_uniform_kept=k_kept)
        z_sum = float(np.sum(np.exp(lq.astype(np.float64))))
        assert abs(z_sum - 1.0) < 1e-4, f"Dynamic q_mix not normalized for n_uniform_kept={k_kept}: sum={z_sum}"

    # Verify smaller n_uniform_kept lowers tail proposal probability vs inflated n_shared_negs=32
    lq_0 = sampler.lookup_log_q(tr_items, use_mixture=True, n_uniform_kept=0)
    lq_32 = sampler.lookup_log_q(tr_items, use_mixture=True, n_uniform_kept=32)
    min_item_idx = int(np.argmin(sampler._item_counts[tr_items]))
    assert float(lq_0[min_item_idx]) < float(lq_32[min_item_idx]), "Dynamic q_mix failed to reduce tail proposal at k=0!"

    # Verify pack_mega_batch_to_static_u reports exact n_extra_negs_kept (0 when U_static is tight)
    b = sampler.sample_batch()
    p_tight = t731.pack_mega_batch_to_static_u(b, u_static=8, device="cpu")
    assert p_tight["n_extra_negs_kept"] == 0

    # Verify _eval_val_loss runs cleanly with Q-padded candidate dim (val_batches=1)
    out_dir = tmp_path / "p13_run"
    cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    res = t731.run_mega_training(cfg, mega_shard_dir=shard_dir, out_dir=out_dir, val_batches=1, device_spec="cpu", allow_synthetic_smoke=True)
    assert math.isfinite(res["metrics"]["val_loss_total"])
    assert math.isfinite(res["metrics"]["val_loss_infonce"])


def test_audit8_p1_1_online_ug1k_uses_train_zca_and_folded_w_item(tmp_path: Path) -> None:
    """Audit-8 P1-1: OnlineUG1kEvaluator uses exact train aspect_zca_state and folded W_item_a parity."""
    import copy

    import train_731_v6e1 as t731

    rng = np.random.default_rng(801)
    N_ug, U_ug, M, Da = 48, 6, 8, 16
    asp_raw = rng.standard_normal((N_ug, M, Da)).astype(np.float32)
    asp_raw /= np.linalg.norm(asp_raw, axis=-1, keepdims=True)
    arc_raw = rng.standard_normal((N_ug, 4, Da)).astype(np.float32)
    arc_raw /= np.linalg.norm(arc_raw, axis=-1, keepdims=True)
    dyn_raw = rng.standard_normal((N_ug, 16)).astype(np.float32)

    # Different "train" distribution so train ZCA != eval-catalog ZCA
    tr_asp = rng.standard_normal((128, M, Da)).astype(np.float32) * 2.0 + 0.5
    tr_asp /= np.linalg.norm(tr_asp, axis=-1, keepdims=True)
    mu_tr, mat_tr = t731.fit_aspect_p01_zca(tr_asp, eps_ratio=0.02)

    arts = np.arange(N_ug, dtype=np.int64)
    h_idx = np.stack([(np.arange(4) + u * 4) % N_ug for u in range(U_ug)], axis=0).astype(np.int64)
    h_mask = np.ones((U_ug, 4), dtype=bool)
    pool_list, tgt_list, pool_ptr, tgt_ptr = [], [], [0], [0]
    for u in range(U_ug):
        seen = set(h_idx[u].tolist())
        pl = [i for i in range(N_ug) if i not in seen]
        pool_list.extend(pl)
        pool_ptr.append(len(pool_list))
        tgt_list.append(pl[0])
        tgt_ptr.append(len(tgt_list))

    ug_p = tmp_path / "ug_p11.npz"
    np.savez(
        ug_p,
        aspects=asp_raw, arc_tokens=arc_raw, dynamics_16=dyn_raw, arts=arts,
        v3_init_sha256=np.array("a8ab33d883ab8ce22f3429bfecb8b88fcd48350f76b501fdd15ab15981391c86"),  # wave-7 p0-3: strict provenance requires bundle metadata
        h_idx=h_idx, h_mask=h_mask, h_tier=np.ones((U_ug, 4), dtype=np.int64),
        h_dt=np.full((U_ug, 4), 100.0, dtype=np.float32), h_sess=np.zeros((U_ug, 4), dtype=np.int64),
        h_plays=np.ones((U_ug, 4), dtype=np.float32), h_comp=np.ones((U_ug, 4), dtype=np.float32),
        s_idx=h_idx, s_plays=np.ones((U_ug, 4), dtype=np.float32), s_sticky=np.zeros((U_ug, 4), dtype=np.float32),
        s_mask=h_mask, pool_ptr=np.asarray(pool_ptr, dtype=np.int64), pool_idx=np.asarray(pool_list, dtype=np.int64),
        target_ptr=np.asarray(tgt_ptr, dtype=np.int64), target_idx=np.asarray(tgt_list, dtype=np.int64),
    )

    zca_state = {"mu": torch.from_numpy(mu_tr), "mat": torch.from_numpy(mat_tr), "enabled": True}
    ev_tr = t731.OnlineUG1kEvaluator(ug_p, n_users=U_ug, l_fast=4, l_slow=4, apply_p01_zca=True, aspect_zca_state=zca_state, expected_v3_init_sha256="a8ab33d883ab8ce22f3429bfecb8b88fcd48350f76b501fdd15ab15981391c86")
    assert ev_tr.aspect_zca_mode == "train_aspect_zca_state"
    expected_asp = t731.apply_aspect_p01_zca(asp_raw, mu_tr, mat_tr)
    assert float(np.max(np.abs(ev_tr.cat_asp - expected_asp))) < 1e-6

    # Non-identity W_item_a parity when Phase-2 resets hstu.item_aspect_proj = I
    torch.manual_seed(17)
    hcfg = AudioHSTUConfig.tiny(d_aspect=Da, scoring_mode="hybrid_coupled")
    hstu_p1 = AudioHSTUColBERT(hcfg).eval()
    with torch.no_grad():
        hstu_p1.item_aspect_proj.add_(torch.randn_like(hstu_p1.item_aspect_proj) * 0.2)
    w_item = hstu_p1.item_aspect_proj.detach().clone()
    hstu_p2 = copy.deepcopy(hstu_p1).eval()
    hstu_p2.configure_item_projection_trainable(False, reset_to_identity=True)

    ev_folded = t731.OnlineUG1kEvaluator(
        ug_p, n_users=U_ug, l_fast=4, l_slow=4, aspect_zca_state=zca_state, item_aspect_proj=w_item, expected_v3_init_sha256="a8ab33d883ab8ce22f3429bfecb8b88fcd48350f76b501fdd15ab15981391c86"
    )
    m_p1 = ev_tr.evaluate(hstu_p1, torch.device("cpu"))
    m_p2 = ev_folded.evaluate(hstu_p2, torch.device("cpu"))
    assert abs(m_p1["ug1k_cold_ndcg@20"] - m_p2["ug1k_cold_ndcg@20"]) < 1e-6
    assert abs(m_p1["ug1k_roc_auc"] - m_p2["ug1k_roc_auc"]) < 1e-6


def test_audit8_p1_2_phase1_resume_auto_restores_aspect_zca_state(tmp_path: Path) -> None:
    """Audit-8 P1-2: Phase-1 --resume auto-restores saved aspect_zca_state even if --apply-p01-zca is omitted."""
    import train_731_v6e1 as t731

    shard_dir = tmp_path / "mega_p12_zca"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    rng = np.random.default_rng(802)
    emb_npz = tmp_path / "pre_p12.npz"
    asp = rng.standard_normal((128, 8, 32)).astype(np.float32)
    asp /= np.linalg.norm(asp, axis=-1, keepdims=True)
    np.savez(
        emb_npz,
        aspects=asp,
        arc_tokens=rng.standard_normal((128, 4, 32)).astype(np.float32),
        dynamics_16=rng.standard_normal((128, 16)).astype(np.float32),
    )

    p1_cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    p1_res = t731.run_mega_training(
        p1_cfg, mega_shard_dir=shard_dir, out_dir=tmp_path / "p1_a",
        preextracted_emb_path=emb_npz, apply_p01_zca_train=True, device_spec="cpu",
    )
    p1_ck = torch.load(p1_res["checkpoint"], map_location="cpu", weights_only=False)
    assert isinstance(p1_ck.get("aspect_zca_state"), dict)

    # Resume WITHOUT apply_p01_zca_train=True -> MUST auto-restore exact saved aspect_zca_state!
    p1_res_cfg = t731.Train731Config(
        mode="hstu_only", preset="tiny", batch_size=2, l_fast=16, l_slow=16, k_causal=4,
        u_static=16, micro_bs=8, queue_size=8, steps=2, log_every=1, save_every=1, n_uniform_negs=4,
    )
    res2 = t731.run_mega_training(
        p1_res_cfg, mega_shard_dir=shard_dir, out_dir=tmp_path / "p1_b",
        preextracted_emb_path=emb_npz, resume_path=Path(p1_res["checkpoint"]),
        apply_p01_zca_train=False, device_spec="cpu",
    )
    ck2 = torch.load(res2["checkpoint"], map_location="cpu", weights_only=False)
    assert isinstance(ck2.get("aspect_zca_state"), dict) and ck2["aspect_zca_state"].get("enabled") is True
    assert torch.allclose(p1_ck["aspect_zca_state"]["mu"], ck2["aspect_zca_state"]["mu"], atol=0.0)
    assert torch.allclose(p1_ck["aspect_zca_state"]["mat"], ck2["aspect_zca_state"]["mat"], atol=0.0)


def test_audit8_p1_3_phase2_anchor_622b_from_init_encoder_ckpt_or_fail_closed(tmp_path: Path) -> None:
    """Audit-8 P1-3: Phase-2 initializes ref_622b_encoder from --init-encoder-ckpt when --warmstart-622b is omitted."""
    import train_731_v6e1 as t731

    shard_dir = tmp_path / "mega_p13_anc"
    _write_synthetic_mega_shard(shard_dir, oad_value=1)
    enc_cfg = EncoderV3Config.tiny()
    enc = EncoderV3ChunkAggNet(enc_cfg).eval()
    init_enc_p = tmp_path / "v3_init.pt"
    torch.save({"encoder_state": enc.state_dict(), "encoder_cfg": enc_cfg.to_dict()}, init_enc_p)

    # 1. --init-encoder-ckpt WITHOUT --warmstart-622b activates anchor_622b_active=True!
    p2_cfg = t731.Train731Config(
        mode="joint_cotrain", preset="tiny", warmstart_622b="", anchor_622b_weight=0.05,
        batch_size=2, l_fast=16, l_slow=16, k_causal=4, u_static=16, micro_bs=8,
        queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    res = t731.run_mega_training(
        p2_cfg, mega_shard_dir=shard_dir, out_dir=tmp_path / "p2_anc",
        init_encoder_ckpt=init_enc_p, device_spec="cpu", allow_synthetic_smoke=True,
    )
    assert res["anchor_622b_active"] is True

    # 2. Adversarial mutant: preset='base' with anchor_622b_weight > 0 and neither warmstart nor init_encoder fails closed!
    bad_cfg = t731.Train731Config(
        mode="joint_cotrain", preset="base", warmstart_622b="", anchor_622b_weight=0.05,
        batch_size=2, l_fast=16, l_slow=16, k_causal=4, u_static=16, micro_bs=8,
        queue_size=8, steps=1, log_every=1, save_every=1, n_uniform_negs=4,
    )
    with pytest.raises(ValueError, match="P1-3"):
        t731.run_mega_training(bad_cfg, mega_shard_dir=shard_dir, out_dir=tmp_path / "p2_bad", device_spec="cpu", allow_synthetic_smoke=True)
