"""Unit tests for #580 Wave 3 iso-wall-time upper-Transformer ablation (`encoder_v2`).

Kills mutants on:
  1. QK-Norm (`use_qk_norm=True` vs `False`) scale invariance and exact DIFF V2 reference
  2. `BlockAttnResGate` (`use_block_attnres=True`) exact attention math, key RMSNorm anti-domination, and grad flow
  3. Looped upper stack (`loop_upper_repeats=2`) exact per-layer call counts (untied ConvNeXt1D early + T=2 core)
  4. 60% stratified AudioMAE token dropping + exact RoPE position preservation + unmasked tail/eval parity
  5. Parameter parity, analytic FLOPs, Gate 4 neural health, and `bf16` stability across all 4 candidates
  6. FP32 + dynamic INT8 external-STFT ONNX export parity for Block AttnRes, Looped Upper, and Drop60
  7. `select_showdown_winner` hard-gate precedence and all-fail `winner=None` rejection
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from eigenrhythm.bench.eval_harness import assert_neural_health
from eigenrhythm.encoder_v1.model import RMSNorm, _build_rope_cache
from eigenrhythm.encoder_v2.backbone import (
    UPPER_ABLATION_CANDIDATES,
    BlockAttnResGate,
    DiffV2Attention,
    EigenRhythmEncoderV2,
    EncoderV2Config,
    apply_rope_indexed,
    build_encoder_v2,
    estimate_encoder_v2_step_flops,
    gather_sequence_tokens,
    sample_token_drop_indices,
)
from eigenrhythm.encoder_v2.showdown_eval import export_and_verify_encoder_v2_onnx


def _make_compact_upper_cfg(candidate_name: str, *, with_teacher_heads: bool = True) -> EncoderV2Config:
    cfg = EncoderV2Config.upper_ablation_preset(candidate_name, with_teacher_heads=with_teacher_heads)
    cfg.d_model = 64
    cfg.n_heads = 4
    cfg.n_kv_heads = 4
    cfg.ffn_dim = 96
    cfg.early_ffn_dim = 96
    cfg.n_early_layers = 2
    cfg.conv_kernel = 7
    cfg.stem_c2d = 8
    cfg.stem_c_aux = 16
    cfg.dropout = 0.0
    if cfg.loop_upper_repeats > 1:
        cfg.n_layers = 4
        cfg.loop_upper_entry = 1
        cfg.loop_upper_exit = 1
    else:
        cfg.n_layers = 4
        cfg.attnres_block_size = 2
    return cfg


def test_qk_norm_flag_toggle_and_scale_normalization_mutant(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill QK-Norm mutants: verify RMSNorm wiring, unit-RMS Q/K normalization, and exact SDPA/ONNX parity."""
    torch.manual_seed(11)
    B, T, D, H = 2, 16, 64, 4
    Dh = D // H
    cos, sin = _build_rope_cache(64, Dh)

    attn_qk = DiffV2Attention(d_model=D, n_heads=H, dropout=0.0, use_qk_norm=True).eval()
    attn_no = DiffV2Attention(d_model=D, n_heads=H, dropout=0.0, use_qk_norm=False).eval()

    for m in (attn_qk.q1_norm, attn_qk.q2_norm, attn_qk.k1_norm, attn_qk.k2_norm):
        assert isinstance(m, RMSNorm)
    for m in (attn_no.q1_norm, attn_no.q2_norm, attn_no.k1_norm, attn_no.k2_norm):
        assert isinstance(m, nn.Identity)

    # Copy identical projection weights & zero biases so scaling Q/K projections isolates QK-Norm
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "lambda_proj", "out_proj"):
            getattr(attn_no, name).weight.copy_(getattr(attn_qk, name).weight)
            getattr(attn_qk, name).bias.zero_()
            getattr(attn_no, name).bias.zero_()

    x = torch.randn(B, T, D)
    with torch.no_grad():
        out_qk_base = attn_qk(x, cos, sin)
        out_no_base = attn_no(x, cos, sin)
        assert float((out_qk_base - out_no_base).abs().max().item()) > 1e-2

        # Scale q_proj and k_proj weights by 5.0: QK-Norm (scale-invariant RMSNorm) must stay invariant,
        # while non-QK-Norm attention logits explode by 25x and output changes substantially.
        attn_qk.q_proj.weight.mul_(5.0)
        attn_qk.k_proj.weight.mul_(5.0)
        attn_no.q_proj.weight.mul_(5.0)
        attn_no.k_proj.weight.mul_(5.0)

        out_qk_scaled = attn_qk(x, cos, sin)
        out_no_scaled = attn_no(x, cos, sin)

        assert torch.allclose(out_qk_base, out_qk_scaled, atol=1e-5), (
            f"QK-Norm failed scale invariance: {(out_qk_base - out_qk_scaled).abs().max().item()}"
        )
        assert float((out_no_base - out_no_scaled).abs().max().item()) > 0.05

        # Verify SDPA and ONNX branches match for both QK-Norm=True and QK-Norm=False
        for attn in (attn_qk, attn_no):
            monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: False)
            y_sdpa = attn(x, cos, sin)
            monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
            y_onnx = attn(x, cos, sin)
            assert torch.allclose(y_sdpa, y_onnx, atol=1e-5)


def test_block_attnres_gate_exact_math_and_key_norm_anti_domination() -> None:
    """Kill Block AttnRes mutants: verify exact depth-attention formula and RMSNorm key conditioning."""
    torch.manual_seed(23)
    B, T, D = 2, 12, 64
    gate = BlockAttnResGate(d_model=D).eval()
    with torch.no_grad():
        gate.pseudo_query.copy_(torch.randn(D) * 0.25)

    h0 = torch.randn(B, T, D)
    h1 = torch.randn(B, T, D)
    h2 = torch.randn(B, T, D)
    prev = [h0, h1, h2]

    with torch.no_grad():
        out = gate(h2, prev)
        # Independent mathematical reference
        q = gate.q_proj(gate.q_norm(h2)) + gate.pseudo_query
        stack_v = torch.stack(prev, dim=2)
        stack_k = gate.k_norm(stack_v)
        logits = (stack_k * q.unsqueeze(2)).sum(dim=-1) * (1.0 / math.sqrt(float(D)))
        w = torch.softmax(logits, dim=-1)
        ref = h2 + gate.alpha * (w.unsqueeze(-1) * stack_v).sum(dim=2)
        assert torch.allclose(out, ref, atol=1e-5)

        # Kill no-op mutant: gate must meaningfully modify cur_h when alpha != 0
        assert float((out - h2).abs().max().item()) > 1e-2

        # Kill k_norm omission mutant: scaling h0 by 100x must NOT change attention weights
        # because k_norm normalizes every block state along D before dot-product.
        stack_v_scaled = torch.stack([h0 * 100.0, h1, h2], dim=2)
        logits_scaled = (gate.k_norm(stack_v_scaled) * q.unsqueeze(2)).sum(dim=-1) * (1.0 / math.sqrt(float(D)))
        w_scaled = torch.softmax(logits_scaled, dim=-1)
        assert torch.allclose(w, w_scaled, atol=1e-5), "Key RMSNorm failed to prevent magnitude domination"

        # Kill unused-pseudo_query mutant
        gate.pseudo_query.add_(2.0)
        out_pq = gate(h2, prev)
        assert float((out_pq - out).abs().max().item()) > 1e-3


def test_looped_upper_stack_exact_call_counts_and_adapter_specialization() -> None:
    """Kill looped-upper mutants: verify untied early ConvNeXt1D (1x) + T=2 core calls + adapter effect."""
    torch.manual_seed(31)
    cfg = EncoderV2Config.upper_ablation_preset("hybrid_diffv2_drop45_looped_upper_qknorm", with_teacher_heads=False)
    assert cfg.n_early_layers == 2
    assert cfg.n_layers == 9
    assert cfg.loop_upper_repeats == 2
    assert cfg.loop_upper_entry == 3
    assert cfg.loop_upper_exit == 3
    assert cfg.n_loop_core_layers == 3
    assert cfg.n_effective_upper_layers == 12
    assert cfg.total_backbone_layers == 14

    # Compact model for fast forward tracing (2 early + 1 entry + 2 core x T=2 + 1 exit = 6 eff upper, 8 total)
    c_cfg = _make_compact_upper_cfg("hybrid_diffv2_drop45_looped_upper_qknorm", with_teacher_heads=False)
    assert c_cfg.n_effective_upper_layers == 6
    assert c_cfg.total_backbone_layers == 8
    m = EigenRhythmEncoderV2(c_cfg).eval()
    assert len(m.loop_adapters) == 2
    assert m.layer_w_mulan is not None and m.layer_w_mulan.logits.numel() == 8

    early_calls = [0 for _ in m.early_layers]
    upper_calls = [0 for _ in m.layers]
    adapter_calls = [0 for _ in m.loop_adapters]
    hooks = []
    for i, blk in enumerate(m.early_layers):
        hooks.append(blk.register_forward_hook(lambda _mod, _inp, _out, idx=i: early_calls.__setitem__(idx, early_calls[idx] + 1)))
    for i, blk in enumerate(m.layers):
        hooks.append(blk.register_forward_hook(lambda _mod, _inp, _out, idx=i: upper_calls.__setitem__(idx, upper_calls[idx] + 1)))
    for i, adp in enumerate(m.loop_adapters):
        hooks.append(adp.register_forward_hook(lambda _mod, _inp, _out, idx=i: adapter_calls.__setitem__(idx, adapter_calls[idx] + 1)))

    feats = torch.randn(2, int(m.frontend.out_channels), 240)
    aux = torch.randn(2, 240, 4)
    try:
        with torch.no_grad():
            out_base = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
    finally:
        for h in hooks:
            h.remove()

    # Untied early ConvNeXt1D run exactly once; entry/exit upper layers once; middle core layers T=2 times
    assert early_calls == [1, 1], f"Early ConvNeXt1D call counts wrong: {early_calls}"
    assert upper_calls == [1, 2, 2, 1], f"Looped upper layer call counts wrong: {upper_calls}"
    assert adapter_calls == [1, 1], f"Loop adapter call counts wrong: {adapter_calls}"

    # Kill unused second-loop adapter mutant: perturbing loop_adapters[1] must change output
    with torch.no_grad():
        m.loop_adapters[1].up.weight.add_(0.25)
        out_mut = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
    assert float((out_base - out_mut).abs().max().item()) > 1e-3

    # Invalid loop configs must raise loudly
    with pytest.raises(ValueError):
        EncoderV2Config(backbone_type="hybrid_diffv2_drop45", n_layers=4, loop_upper_repeats=2, loop_upper_entry=2, loop_upper_exit=2)
    with pytest.raises(ValueError):
        EncoderV2Config(backbone_type="hybrid_diffv2_drop45", loop_upper_repeats=0)


def test_drop60_stratified_token_drop_and_rope_position_preservation() -> None:
    """Kill 60% drop mutants: exact 96/240 (16 per 40-token segment), exact RoPE preservation, and eval/tail parity."""
    B, H, T, Dh = 3, 4, 240, 16
    gen = torch.Generator().manual_seed(60)

    pos_strat = sample_token_drop_indices(B, T, 0.60, n_segments=6, generator=gen)
    assert pos_strat.shape == (B, 96)  # exact 40% kept = 60% dropped (6 * 16 = 96)
    for b in range(B):
        row = pos_strat[b].tolist()
        assert row == sorted(set(row)), "Kept indices under 60% drop must be strictly ascending without duplicates"
        assert 0 <= row[0] and row[-1] < T
        for seg in range(6):
            in_seg = [p for p in row if seg * 40 <= p < (seg + 1) * 40]
            assert len(in_seg) == 16, f"Segment {seg} kept {len(in_seg)} != 16 under 60% stratified drop"

    cos, sin = _build_rope_cache(T, Dh)
    x_full = torch.randn(B, H, T, Dh, generator=gen)
    rot_full = apply_rope_indexed(x_full, cos, sin, pos_ids=None)
    idx_h = pos_strat.view(B, 1, -1, 1).expand(B, H, 96, Dh)
    rot_kept = apply_rope_indexed(torch.gather(x_full, dim=2, index=idx_h), cos, sin, pos_ids=pos_strat)
    rot_expected = torch.gather(rot_full, dim=2, index=idx_h)
    assert float((rot_kept - rot_expected).abs().max().item()) <= 1e-6

    # DiffV2Attention with 60%-dropped pos_ids must differ from contiguous [0..95]
    attn = DiffV2Attention(d_model=64, n_heads=4, dropout=0.0, use_qk_norm=True).eval()
    h_full = torch.randn(B, T, 64, generator=gen)
    h_kept = gather_sequence_tokens(h_full, pos_strat)
    with torch.no_grad():
        out_true = attn(h_kept, cos, sin, pos_ids=pos_strat)
        out_wrong = attn(h_kept, cos, sin, pos_ids=None)
    assert float((out_true - out_wrong).abs().max().item()) > 1e-3

    # Eval mode and unmasked tail (`set_token_drop_ratio(0.0)`) must match identically
    m = EigenRhythmEncoderV2(_make_compact_upper_cfg("hybrid_diffv2_drop60_qknorm", with_teacher_heads=False))
    feats = torch.randn(2, int(m.frontend.out_channels), 360)  # 360 frames -> 60 tokens (divisible by K=6)
    aux = torch.randn(2, 360, 4)
    m.eval()
    with torch.no_grad():
        o_eval = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
    m.train()
    m.set_token_drop_ratio(0.0)
    with torch.no_grad():
        o_tail = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
    assert torch.allclose(o_eval, o_tail, atol=1e-6)


def test_drop60_forward_features_threads_rope_pos_ids_end_to_end() -> None:
    """Kill mutant M5b: verify `EigenRhythmEncoderV2.forward_features` threads `active_pos_ids` into `self.layers`."""
    torch.manual_seed(58)
    cfg = _make_compact_upper_cfg("hybrid_diffv2_drop60_qknorm", with_teacher_heads=False)
    m = EigenRhythmEncoderV2(cfg)
    feats = torch.randn(2, int(m.frontend.out_channels), 360)  # 360 frames -> 60 tokens (K=6 -> 24 kept @ 60% drop)
    aux = torch.randn(2, 360, 4)

    # 1. Train mode with automatic 60% token dropping: spy every upper layer & attention module
    seen_layer_pos: list[torch.Tensor | None] = []
    seen_attn_pos: list[torch.Tensor | None] = []
    hooks = []
    for blk in m.layers:
        hooks.append(
            blk.register_forward_pre_hook(
                lambda _mod, args, kwargs: seen_layer_pos.append(
                    kwargs.get("pos_ids") if "pos_ids" in kwargs else (args[3] if len(args) > 3 else None)
                ),
                with_kwargs=True,
            )
        )
        hooks.append(
            blk.attn.register_forward_pre_hook(
                lambda _mod, args, kwargs: seen_attn_pos.append(
                    kwargs.get("pos_ids") if "pos_ids" in kwargs else (args[3] if len(args) > 3 else None)
                ),
                with_kwargs=True,
            )
        )

    m.train()
    m.set_token_drop_ratio(0.60)
    try:
        with torch.no_grad():
            _ = m.forward_features(feats, aux, return_teacher=False)
    finally:
        for h in hooks:
            h.remove()

    assert len(seen_layer_pos) == len(m.layers)
    assert len(seen_attn_pos) == len(m.layers)
    ref_pos = seen_layer_pos[0]
    assert ref_pos is not None, "M5b regression: forward_features passed pos_ids=None under 60% train drop"
    assert ref_pos.shape == (2, 24)
    for b in range(2):
        row = ref_pos[b].tolist()
        assert row == sorted(set(row)) and 0 <= row[0] and row[-1] < 60
        for seg in range(6):
            assert sum(seg * 10 <= p < (seg + 1) * 10 for p in row) == 4
    for lp, ap in zip(seen_layer_pos, seen_attn_pos):
        assert lp is not None and torch.equal(lp, ref_pos)
        assert ap is not None and torch.equal(ap, ref_pos)

    # 2. Deterministic behavioral check: passing non-contiguous dropped `pos_ids` must match manual
    #    RoPE-indexed upper execution and diverge meaningfully from forcing `pos_ids=None` inside `self.layers`.
    m.eval()
    with torch.no_grad():
        out_real = m.forward_features(feats, aux, return_teacher=False, pos_ids=ref_pos)["mulan_emb"]

        # Replicate upper stack manually with true `ref_pos` vs forced `pos_ids=None` mutant
        h = m.stem(feats)
        cos, sin = m.rope_cos, m.rope_sin
        early_outs = []
        for eblk in m.early_layers:
            h = eblk(h)
            early_outs.append(h)

        h_true = gather_sequence_tokens(h, ref_pos)
        outs_true = [gather_sequence_tokens(eo, ref_pos) for eo in early_outs]
        for blk in m.layers:
            h_true = blk(h_true, cos, sin, pos_ids=ref_pos)
            outs_true.append(h_true)

        h_none = gather_sequence_tokens(h, ref_pos)
        outs_none = [gather_sequence_tokens(eo, ref_pos) for eo in early_outs]
        for blk in m.layers:
            h_none = blk(h_none, cos, sin, pos_ids=None)
            outs_none.append(h_none)

        def _mulan_from_layers(layer_outs: list[torch.Tensor]) -> torch.Tensor:
            stacked = torch.stack(layer_outs, dim=1)
            h_m = m.head_norms["mulan"](m.layer_w_mulan(stacked))
            return torch.nn.functional.normalize(m.mulan_head(m.pool_mulan(h_m)), dim=-1)

        out_manual_true = _mulan_from_layers(outs_true)
        out_manual_none = _mulan_from_layers(outs_none)

    assert torch.allclose(out_real, out_manual_true, atol=1e-5), (
        f"M5b regression: forward_features diverged from RoPE-indexed reference ({(out_real - out_manual_true).abs().max().item()})"
    )
    assert float((out_real - out_manual_none).abs().max().item()) > 1e-3, (
        "M5b regression: forward_features matched pos_ids=None contiguous mutant"
    )


def test_block_attnres_forward_features_depth_causality_and_accumulation() -> None:
    """Kill mutants M3c & M3d: verify exact BlockAttnRes accumulation (`len==g+2`), evolution, and depth causality."""
    torch.manual_seed(77)
    cfg = _make_compact_upper_cfg("hybrid_diffv2_drop45_attnres_qknorm", with_teacher_heads=False)
    cfg.n_layers = 6
    cfg.attnres_block_size = 2  # 3 gates: g=0 after L1, g=1 after L3, g=2 after L5
    m = EigenRhythmEncoderV2(cfg).eval()
    assert len(m.attnres_gates) == 3

    feats = torch.randn(2, int(m.frontend.out_channels), 240)
    aux = torch.randn(2, 240, 4)

    def _run_and_capture() -> tuple[torch.Tensor, list[tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]], torch.Tensor]:
        captured: list[list[tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]]] = [[] for _ in m.attnres_gates]
        early_last_out: list[torch.Tensor] = []
        hooks = []
        hooks.append(
            m.early_layers[-1].register_forward_hook(lambda _mod, _inp, out: early_last_out.append(out.detach().clone()))
        )
        for g, gate in enumerate(m.attnres_gates):
            def _make_hook(idx: int):
                def _hook(_mod, inp, out):
                    cur_h, prev_blocks = inp
                    captured[idx].append((
                        cur_h.detach().clone(),
                        [b.detach().clone() for b in prev_blocks],
                        out.detach().clone(),
                    ))
                return _hook
            hooks.append(gate.register_forward_hook(_make_hook(g)))
        try:
            with torch.no_grad():
                emb = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
        finally:
            for h in hooks:
                h.remove()
        assert len(early_last_out) == 1
        for g in range(len(m.attnres_gates)):
            assert len(captured[g]) == 1, f"Gate {g} expected 1 call, got {len(captured[g])}"
        return early_last_out[0], [c[0] for c in captured], emb

    h_upper_in, base_gates, base_emb = _run_and_capture()

    # 1. Exact block_states accumulation: len(prev_blocks) == g + 2 (kills M3d missing append & M3c extra append)
    for g, (cur_h, prev_blocks, gate_out) in enumerate(base_gates):
        assert len(prev_blocks) == g + 2, f"Gate {g} expected {g + 2} block states, got {len(prev_blocks)}"
        assert torch.equal(prev_blocks[0], h_upper_in), f"Gate {g} prev_blocks[0] must equal upper-stack entry state"
        assert torch.equal(prev_blocks[-1], cur_h), f"Gate {g} prev_blocks[-1] must equal pre-gate current block state"
        # Non-trivial evolution across blocks
        assert float((prev_blocks[-1] - prev_blocks[0]).abs().max().item()) > 1e-2
        if g > 0:
            assert float((prev_blocks[g + 1] - prev_blocks[g]).abs().max().item()) > 1e-2
        assert float((gate_out - cur_h).abs().max().item()) > 1e-3

    # 2. Strict depth causality (kills M3c future-layer leakage):
    #    Perturbing final upper layer `layers[-1]` must leave gates 0 and 1 bitwise identical (inputs + outputs),
    #    while gate 2 (which runs after `layers[-1]`) and final embedding must change.
    saved_last = m.layers[-1].ff.w3.weight.detach().clone()
    try:
        with torch.no_grad():
            m.layers[-1].ff.w3.weight.add_(1.0)
        _, pert_last_gates, pert_last_emb = _run_and_capture()
    finally:
        with torch.no_grad():
            m.layers[-1].ff.w3.weight.copy_(saved_last)

    for g in (0, 1):
        base_cur, base_prev, base_out = base_gates[g]
        pert_cur, pert_prev, pert_out = pert_last_gates[g]
        assert torch.equal(base_cur, pert_cur), f"M3c causality leak into gate {g} cur_h from layers[-1]"
        assert len(base_prev) == len(pert_prev)
        for p_idx, (bp, pp) in enumerate(zip(base_prev, pert_prev)):
            assert torch.equal(bp, pp), f"M3c causality leak into gate {g} prev_blocks[{p_idx}] from layers[-1]"
        assert torch.equal(base_out, pert_out), f"M3c causality leak into gate {g} output from layers[-1]"
    assert float((base_gates[2][2] - pert_last_gates[2][2]).abs().max().item()) > 1e-2
    assert float((base_emb - pert_last_emb).abs().max().item()) > 1e-3

    # Also verify perturbing middle layer `layers[2]` leaves gate 0 bitwise identical while changing gates 1 & 2
    saved_mid = m.layers[2].ff.w3.weight.detach().clone()
    try:
        with torch.no_grad():
            m.layers[2].ff.w3.weight.add_(1.0)
        _, pert_mid_gates, _ = _run_and_capture()
    finally:
        with torch.no_grad():
            m.layers[2].ff.w3.weight.copy_(saved_mid)

    assert torch.equal(base_gates[0][0], pert_mid_gates[0][0])
    assert all(torch.equal(bp, pp) for bp, pp in zip(base_gates[0][1], pert_mid_gates[0][1]))
    assert torch.equal(base_gates[0][2], pert_mid_gates[0][2])
    assert float((base_gates[1][2] - pert_mid_gates[1][2]).abs().max().item()) > 1e-2
    assert float((base_gates[2][2] - pert_mid_gates[2][2]).abs().max().item()) > 1e-2


def test_upper_ablation_presets_param_ratios_and_flops() -> None:
    """All 4 full-scale #580 presets must sit tightly around ~22.5M serving params with expected FLOP ordering."""
    serving = {}
    flops = {}
    for cname in UPPER_ABLATION_CANDIDATES:
        cfg = EncoderV2Config.upper_ablation_preset(cname, with_teacher_heads=True)
        m = build_encoder_v2(cname, with_teacher_heads=True)
        cnt = m.count_parameters()
        serving[cname] = cnt["serving"]
        flops[cname] = estimate_encoder_v2_step_flops(cfg, batch_size=24, seq_len=240)
        assert 22_000_000 <= cnt["serving"] <= 23_500_000, f"{cname} serving out of range: {cnt['serving']}"

    base_s = serving["hybrid_diffv2_drop45_qknorm"]
    assert serving["hybrid_diffv2_drop60_qknorm"] == base_s
    assert 1.00 < serving["hybrid_diffv2_drop45_attnres_qknorm"] / base_s < 1.03
    assert 1.00 <= serving["hybrid_diffv2_drop45_looped_upper_qknorm"] / base_s < 1.005

    # Expected FLOPs/step ordering: drop60 < drop45 < attnres < looped_upper
    assert flops["hybrid_diffv2_drop60_qknorm"] < 0.85 * flops["hybrid_diffv2_drop45_qknorm"]
    assert flops["hybrid_diffv2_drop45_attnres_qknorm"] > flops["hybrid_diffv2_drop45_qknorm"]
    assert flops["hybrid_diffv2_drop45_looped_upper_qknorm"] > 1.15 * flops["hybrid_diffv2_drop45_qknorm"]


@pytest.mark.parametrize("candidate_name", UPPER_ABLATION_CANDIDATES)
def test_upper_ablation_gradient_health_and_bf16_stability(candidate_name: str) -> None:
    """Every #580 candidate must pass Gate 4 (`assert_neural_health`) in dropped + unmasked modes and stay finite in bf16."""
    torch.manual_seed(7)
    cfg = _make_compact_upper_cfg(candidate_name, with_teacher_heads=True)
    m = EigenRhythmEncoderV2(cfg)
    feats = torch.randn(2, int(m.frontend.out_channels), 360)
    aux = torch.randn(2, 360, 4)

    for drop_override in (cfg.token_drop_ratio, 0.0):
        m.train()
        m.set_token_drop_ratio(drop_override)
        m.zero_grad(set_to_none=True)
        out = m.forward_features(feats, aux, return_teacher=True)
        loss = sum(v.float().pow(2).mean() for v in out.values())
        loss.backward()
        health = assert_neural_health(m, max_dead_grad_frac=0.05)
        assert health["passed"] is True
        assert health["unconnected_tensor_frac"] == 0.0

    # BF16 stability check
    m.train()
    m.set_token_drop_ratio(cfg.token_drop_ratio)
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = m.forward_features(feats, aux, return_teacher=True)
        loss_bf16 = sum(v.float().pow(2).mean() for v in out_bf16.values())
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad bf16 grad in {candidate_name}:{name}"


@pytest.mark.parametrize(
    "candidate_name",
    (
        "hybrid_diffv2_drop60_qknorm",
        "hybrid_diffv2_drop45_attnres_qknorm",
        "hybrid_diffv2_drop45_looped_upper_qknorm",
    ),
)
def test_upper_ablation_onnx_fp32_and_int8_parity(candidate_name: str, tmp_path: Path) -> None:
    """Drop60, Block AttnRes, and Looped Upper variants must all export cleanly to FP32 + INT8 ONNX with strict parity."""
    torch.manual_seed(7)
    cfg = _make_compact_upper_cfg(candidate_name, with_teacher_heads=False)
    model = EigenRhythmEncoderV2(cfg).eval()
    rep = export_and_verify_encoder_v2_onnx(
        model,
        tmp_path / f"onnx_{candidate_name}",
        chunk_samples=60_000,  # 2.5s (240 frames -> 40 tokens)
        export_int8=True,
    )
    assert rep["fp32_min_cosine"] >= 0.9999, f"{candidate_name} FP32 parity failed: {rep['fp32_parity']}"
    assert rep["fp32_max_abs_diff"] <= 1e-4, f"{candidate_name} FP32 max_abs_diff too high: {rep['fp32_parity']}"
    assert rep["int8_min_cosine"] >= 0.995, f"{candidate_name} INT8 parity failed: {rep['int8_parity']}"
    assert Path(rep["fp32_onnx_path"]).is_file()
    assert Path(rep["int8_onnx_path"]).is_file()


def _load_upper_ablation_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "w3_upper_ablation.py"
    spec = importlib.util.spec_from_file_location("w3_upper_ablation_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_entry(
    *,
    val_cos: float,
    mtt_auc: float,
    p6_ndcg20: float,
    bpp: float,
    tps: float,
    serving: int = 22_500_000,
    unified_pass: bool = True,
    depth_pass: bool = True,
    mtt_g3_pass: bool = True,
) -> dict:
    return {
        "params": {"serving": serving},
        "training": {"tracks_per_sec": tps, "ms_per_step_mean": 24_000.0 / max(tps, 1e-6)},
        "iso_wall_time": {
            "val_cos_macro": val_cos,
            "mtt": {
                "mtt_roc_auc": mtt_auc,
                "gate1_zero_leakage": {"passed": True},
                "gate3_beats_placebo_and_null": {"passed": mtt_g3_pass},
            },
            "bench_p6": {
                "p6_ndcg20": p6_ndcg20,
                "bits_per_play": bpp,
                "gate1_tracks_zero_leakage": {"passed": True},
                "gate1_users_zero_leakage": {"passed": True},
                "gate2_depth_variance_flat": {"passed": depth_pass},
                "gate3_beats_placebo_and_null": {"passed": True},
            },
        },
        "hard_gates": {"unified_all_four": {"passed": unified_pass}},
    }


def test_upper_ablation_select_showdown_winner_hard_gates_and_all_fail_none() -> None:
    """Kill hard-gate bypass mutants in `w3_upper_ablation.select_showdown_winner`."""
    mod = _load_upper_ablation_script_module()
    select_winner = mod.select_showdown_winner

    res = {
        "hybrid_diffv2_drop45_qknorm": _make_entry(val_cos=0.43, mtt_auc=0.76, p6_ndcg20=0.070, bpp=8.57, tps=65.0),
        "hybrid_diffv2_drop60_qknorm": _make_entry(
            val_cos=0.49, mtt_auc=0.80, p6_ndcg20=0.090, bpp=8.45, tps=78.0, depth_pass=False
        ),
        "hybrid_diffv2_drop45_attnres_qknorm": _make_entry(
            val_cos=0.44, mtt_auc=0.765, p6_ndcg20=0.072, bpp=8.56, tps=63.0, serving=22_930_000
        ),
        "hybrid_diffv2_drop45_looped_upper_qknorm": _make_entry(
            val_cos=0.425, mtt_auc=0.758, p6_ndcg20=0.068, bpp=8.58, tps=55.0
        ),
    }
    dec = select_winner(res)
    assert dec["winner"] == "hybrid_diffv2_drop45_attnres_qknorm"
    assert dec["verdicts"]["hybrid_diffv2_drop60_qknorm"] == "KILL (hard gate fail)"
    assert dec["verdicts"]["hybrid_diffv2_drop45_attnres_qknorm"] == "PROMOTE"
    assert dec["verdicts"]["hybrid_diffv2_drop45_qknorm"] == "KILL"

    # All-fail must return winner=None with zero PROMOTE verdicts
    res_all_fail = {
        "hybrid_diffv2_drop45_qknorm": _make_entry(
            val_cos=0.43, mtt_auc=0.76, p6_ndcg20=0.070, bpp=8.57, tps=65.0, unified_pass=False
        ),
        "hybrid_diffv2_drop60_qknorm": _make_entry(
            val_cos=0.44, mtt_auc=0.76, p6_ndcg20=0.071, bpp=8.56, tps=75.0, mtt_g3_pass=False
        ),
    }
    dec_none = select_winner(res_all_fail)
    assert dec_none["winner"] is None
    assert all(v == "KILL (hard gate fail)" for v in dec_none["verdicts"].values())
