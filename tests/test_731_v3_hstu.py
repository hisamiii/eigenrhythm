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
    fuse_item_projection_into_encoder,
)
from eigenrhythm.encoder_v2.model import EncoderV2Base, EncoderV2BaseConfig  # noqa: E402
from eigenrhythm.encoder_v3 import (  # noqa: E402
    ASPECT_NAMES_8,
    TASTE_DIRECT_ASPECT_INDEX,
    EncoderV3ChunkAggNet,
    EncoderV3Config,
    apply_variable_w_crop_dropout,
    compute_encoder_v3_aux_losses,
    compute_preview_parity_dino_loss,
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
        ("hstu.aspect_gate_mlp", hstu.aspect_gate_mlp),
        ("hstu.skip_veto", hstu.skip_veto),
    ):
        g_norm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert g_norm > 0.0 and math.isfinite(g_norm), f"Dead grad in {sub_name}!"
    assert hstu.item_aspect_proj.grad is not None and float(hstu.item_aspect_proj.grad.abs().sum().item()) > 0.0
    assert hstu.raw_csls_alpha.grad is not None and float(hstu.raw_csls_alpha.grad.abs().sum().item()) > 0.0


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
    assert [m for m, _u in calls] == ["GET", "POST", "PUT"]
    assert all("googleapis.com" in u for _m, u in calls)
