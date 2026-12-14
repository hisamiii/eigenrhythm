"""Unit tests for #579 Wave 3 iso-wall-time backbone showdown (`encoder_v2`).

Covers:
  1. Exact RoPE position preservation under 45% AudioMAE random token dropping (stratified & global)
  2. Parameter parity and FLOP reduction across all 4 showdown presets
  3. Gradient flow / zero dead params via `eval_harness.assert_neural_health` (dropped & unmasked)
  4. `bf16` numerical stability across all 4 backbones
  5. Zero-leakage, `bits_per_play`/`bits_saved_vs_pop`, and all 4 mandatory hard gates (pass + fail)
  6. FP32 + dynamic INT8 external-STFT ONNX export parity for the winning `hybrid_diffv2_drop45` block
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from eigenrhythm.bench.eval_harness import HardGateViolation, assert_neural_health, assert_zero_leakage
from eigenrhythm.encoder_v1.model import _build_rope_cache
from eigenrhythm.encoder_v2.backbone import (
    BACKBONE_TYPES,
    DiffV2Attention,
    EigenRhythmEncoderV2,
    EncoderV2Config,
    apply_rope_indexed,
    build_encoder_v2,
    estimate_encoder_v2_step_flops,
    gather_sequence_tokens,
    sample_token_drop_indices,
)
from eigenrhythm.encoder_v2.showdown_eval import (
    evaluate_mtt_frozen_probe,
    evaluate_p6_pure_audio_and_bits,
    export_and_verify_encoder_v2_onnx,
    select_trained_serving_emb,
    verify_all_four_hard_gates,
)


def _make_compact_cfg(backbone_type: str, *, with_teacher_heads: bool = True) -> EncoderV2Config:
    cfg = EncoderV2Config.showdown_preset(backbone_type, with_teacher_heads=with_teacher_heads)
    cfg.d_model = 64
    cfg.n_heads = 4
    cfg.n_kv_heads = 4
    cfg.ffn_dim = 96
    cfg.early_ffn_dim = 96
    cfg.n_layers = 2
    cfg.n_early_layers = 2 if backbone_type == "hybrid_diffv2_drop45" else 0
    cfg.conv_kernel = 7
    cfg.stem_c2d = 8
    cfg.stem_c_aux = 16
    cfg.dropout = 0.0
    return cfg


def test_rope_exact_position_preservation_under_45pct_drop() -> None:
    """Kept tokens under 45% random dropping must receive bit-exact original RoPE rotations."""
    B, H, T, Dh = 3, 4, 240, 16
    gen = torch.Generator().manual_seed(42)

    # 1. Stratified per-segment 45% drop (K=6 windows of 40 tokens -> 22 kept/window = 132 total)
    pos_strat = sample_token_drop_indices(B, T, 0.45, n_segments=6, generator=gen)
    assert pos_strat.shape == (B, 132)
    for b in range(B):
        row = pos_strat[b].tolist()
        assert row == sorted(set(row)), "Kept indices must be strictly ascending without duplicates"
        assert 0 <= row[0] and row[-1] < T
        # Every 40-token segment must have exact 22 kept tokens
        for seg in range(6):
            in_seg = [p for p in row if seg * 40 <= p < (seg + 1) * 40]
            assert len(in_seg) == 22

    # 2. Global unstratified 45% drop
    pos_glob = sample_token_drop_indices(B, T, 0.45, n_segments=None, generator=gen)
    assert pos_glob.shape == (B, 132)

    # 3. Exact mathematical RoPE position preservation for every kept token
    cos, sin = _build_rope_cache(T, Dh)
    x_full = torch.randn(B, H, T, Dh, generator=gen)
    rot_full = apply_rope_indexed(x_full, cos, sin, pos_ids=None)

    for pos_ids in (pos_strat, pos_glob):
        idx_h = pos_ids.view(B, 1, -1, 1).expand(B, H, pos_ids.shape[1], Dh)
        x_kept = torch.gather(x_full, dim=2, index=idx_h)
        rot_kept = apply_rope_indexed(x_kept, cos, sin, pos_ids=pos_ids)
        rot_expected = torch.gather(rot_full, dim=2, index=idx_h)
        max_diff = float((rot_kept - rot_expected).abs().max().item())
        assert max_diff <= 1e-6, f"RoPE mismatch under 45% token dropping: {max_diff}"

    # 4. DiffV2Attention check: attending over a 2-token kept subset with true original pos_ids
    # must differ meaningfully from contiguous [0, 1] positions, confirming pos_ids affects Q/K RoPE.
    attn = DiffV2Attention(d_model=64, n_heads=4, dropout=0.0).eval()
    h_full = torch.randn(2, 240, 64, generator=gen)
    pos_pair = torch.tensor([[10, 190], [25, 220]], dtype=torch.long)
    h_pair = gather_sequence_tokens(h_full, pos_pair)
    out_true_pos = attn(h_pair, cos, sin, pos_ids=pos_pair)
    out_wrong_pos = attn(h_pair, cos, sin, pos_ids=None)  # contiguous [0, 1] instead of [10, 190]
    assert float((out_true_pos - out_wrong_pos).abs().max().item()) > 1e-3


def test_eval_mode_and_unmasked_tail_use_full_sequence() -> None:
    """Drop45 models must disable dropping in eval() mode and when set_token_drop_ratio(0.0)."""
    for bt in ("pure_rope_diffv2_drop45", "hybrid_diffv2_drop45"):
        m = EigenRhythmEncoderV2(_make_compact_cfg(bt, with_teacher_heads=False))
        feats = torch.randn(2, int(m.frontend.out_channels), 240)
        aux = torch.randn(2, 240, 4)

        # Eval mode must be deterministic (no random token dropping)
        m.eval()
        with torch.no_grad():
            o1 = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
            o2 = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
        assert torch.allclose(o1, o2, atol=1e-6)

        # Unmasked tail (training mode with token_drop_ratio=0.0, dropout=0.0) must match eval()
        m.train()
        m.set_token_drop_ratio(0.0)
        with torch.no_grad():
            o_tail = m.forward_features(feats, aux, return_teacher=False)["mulan_emb"]
        assert torch.allclose(o1, o_tail, atol=1e-6)


def test_showdown_presets_param_parity_and_drop_flop_savings() -> None:
    """All 4 full-scale presets must be tightly parameter-matched (~22M serving) with real FLOP savings."""
    serving_counts = {}
    for bt in BACKBONE_TYPES:
        m = build_encoder_v2(bt, with_teacher_heads=True)
        cnt = m.count_parameters()
        serving_counts[bt] = cnt["serving"]
        assert 20_000_000 <= cnt["serving"] <= 25_000_000, f"{bt} serving params out of 20-25M: {cnt['serving']}"

    # Parameter spread across all 4 architectures must stay tight (< 3%)
    spread = (max(serving_counts.values()) - min(serving_counts.values())) / float(min(serving_counts.values()))
    assert spread < 0.03, f"Unfair param mismatch across candidates: {serving_counts}"

    # Verify 45% token dropping meaningfully cuts analytic FLOPs per step
    for bt in ("pure_rope_diffv2_drop45", "hybrid_diffv2_drop45"):
        cfg = EncoderV2Config.showdown_preset(bt, with_teacher_heads=True)
        f_full = estimate_encoder_v2_step_flops(cfg, batch_size=24, seq_len=240, active_drop_ratio=0.0)
        f_drop = estimate_encoder_v2_step_flops(cfg, batch_size=24, seq_len=240, active_drop_ratio=0.45)
        assert f_drop < 0.70 * f_full, f"Expected meaningful FLOP reduction for {bt}: {f_drop / f_full:.3f}"


@pytest.mark.parametrize("backbone_type", BACKBONE_TYPES)
def test_gradient_flow_no_dead_params_and_bf16_stability(backbone_type: str) -> None:
    """Every backbone must pass Gate 4 (`assert_neural_health`) and remain 100% finite in `bf16`."""
    torch.manual_seed(7)
    m = EigenRhythmEncoderV2(_make_compact_cfg(backbone_type, with_teacher_heads=True))
    feats = torch.randn(2, int(m.frontend.out_channels), 240)
    aux = torch.randn(2, 240, 4)

    # 1. FP32 gradient health under active training drop ratio (0.45 for drop45 models, 0.0 otherwise)
    m.train()
    m.zero_grad(set_to_none=True)
    out = m.forward_features(feats, aux, return_teacher=True)
    loss = sum(v.float().pow(2).mean() for v in out.values())
    loss.backward()
    health = assert_neural_health(m, max_dead_grad_frac=0.05)
    assert health["passed"] is True
    assert health["unconnected_tensor_frac"] == 0.0

    # 2. BF16 autocast forward + backward numerical stability
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = m.forward_features(feats, aux, return_teacher=True)
        loss_bf16 = sum(v.float().pow(2).mean() for v in out_bf16.values())
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    for k, v in out_bf16.items():
        assert torch.all(torch.isfinite(v)), f"Non-finite bf16 output '{k}' in {backbone_type}"
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad bf16 grad in {name}"
    norms = out_bf16["mulan_emb"].float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-2)


def test_zero_leakage_bits_per_play_and_all_four_hard_gates() -> None:
    """Verify Gate 1..4 pass on clean signal data AND raise loudly on leakage / placebo / dead grads."""
    rng = np.random.default_rng(7)

    # Synthetic structured embeddings + labels (so trained signal cleanly beats placebo & null)
    n_mtt, d_emb, n_tags = 120, 32, 6
    mtt_tr = np.zeros(n_mtt, dtype=bool)
    mtt_tr[:80] = True
    latent_mtt = rng.normal(size=(n_mtt, n_tags))
    mtt_labels = (latent_mtt > 0.2).astype(np.float32)
    proj_mtt = rng.normal(size=(n_tags, d_emb))
    mtt_emb = latent_mtt @ proj_mtt + 0.35 * rng.normal(size=(n_mtt, d_emb))
    mtt_placebo = rng.normal(size=(n_mtt, d_emb))

    mtt_rep = evaluate_mtt_frozen_probe(
        mtt_emb, mtt_tr, mtt_labels, placebo_emb=mtt_placebo, seed=7
    )
    assert mtt_rep["gate1_zero_leakage"]["passed"] is True
    assert mtt_rep["gate1_zero_leakage"]["max_abs_diff"] == 0.0
    assert mtt_rep["gate3_beats_placebo_and_null"]["passed"] is True
    assert mtt_rep["mtt_roc_auc"] > 0.75

    # Synthetic bench_p6 with strictly disjoint train/eval artists (with d==0 and d>=2 artists in eval)
    n_p6, n_users = 160, 40
    p6_tr = np.zeros(n_p6, dtype=bool)
    p6_tr[:80] = True
    # Artists 0..39 in train; eval has singletons (d==0) AND repeated artists (d>=2) for Gate 2
    p6_arts = np.empty(n_p6, dtype=np.int64)
    p6_arts[:80] = np.arange(80)
    # 50 singletons + 10 artists with 3 tracks each = 80 eval tracks
    p6_arts[80:130] = np.arange(1000, 1050)
    p6_arts[130:160] = np.repeat(np.arange(2000, 2010), 3)

    track_z = rng.normal(size=(n_p6, d_emb))
    track_z /= np.linalg.norm(track_z, axis=1, keepdims=True)
    user_z = rng.normal(size=(n_users, d_emb))
    user_z /= np.linalg.norm(user_z, axis=1, keepdims=True)
    aff = user_z @ track_z.T
    # Give every user positives in both train and eval aligned with their audio taste vector
    u_labels = np.zeros((n_users, n_p6), dtype=bool)
    for ui in range(n_users):
        top_tr = np.argsort(-aff[ui, :80])[:6]
        top_ev = 80 + np.argsort(-aff[ui, 80:])[:4]
        u_labels[ui, top_tr] = True
        u_labels[ui, top_ev] = True

    p6_placebo = rng.normal(size=(n_p6, d_emb))
    p6_rep = evaluate_p6_pure_audio_and_bits(
        track_z, p6_tr, u_labels, p6_arts, placebo_emb=p6_placebo, seed=7
    )
    assert p6_rep["gate1_tracks_zero_leakage"]["passed"] is True
    assert p6_rep["gate1_users_zero_leakage"]["passed"] is True
    assert p6_rep["gate2_depth_variance_flat"]["passed"] is True
    assert p6_rep["gate3_beats_placebo_and_null"]["passed"] is True
    assert p6_rep["bits_per_play"] < p6_rep["uniform_bits"]
    assert p6_rep["bits_saved_vs_pop"] > 0.0

    # Unified all-4 hard gates pass
    m = EigenRhythmEncoderV2(_make_compact_cfg("hybrid_diffv2_drop45", with_teacher_heads=True))
    m.train()
    feats = torch.randn(2, int(m.frontend.out_channels), 240)
    aux = torch.randn(2, 240, 4)
    sum(v.float().pow(2).mean() for v in m.forward_features(feats, aux, return_teacher=True).values()).backward()

    unified = verify_all_four_hard_gates(
        val_emb=mtt_emb,
        val_targets=mtt_labels,
        val_cos=0.45,
        val_placebo_cos=0.01,
        val_null_cos=0.22,
        p6_scores_for_depth=aff[:, 80:],
        p6_eval_artist_ids=p6_arts[80:],
        model_with_grads=m,
        seed=7,
    )
    assert unified["passed"] is True

    # Adversarial checks: verify gates FAIL LOUDLY on violations
    with pytest.raises(HardGateViolation):
        # Leaky fit_fn that uses ALL rows including held-out rows
        assert_zero_leakage(lambda d: d["x"].mean(axis=0), {"x": mtt_emb}, held_mask=~mtt_tr, atol=1e-5)

    with pytest.raises(HardGateViolation):
        # Placebo beats candidate -> Gate 3 must reject
        evaluate_mtt_frozen_probe(mtt_placebo, mtt_tr, mtt_labels, placebo_emb=mtt_emb, seed=7)

    # Select only trained heads helper must exclude untrained heads
    dummy_out = {
        "mulan_emb": torch.randn(2, 512),
        "cf_emb": torch.randn(2, 256),
        "clap2_emb": torch.randn(2, 512),
    }
    assert select_trained_serving_emb(dummy_out, {"mulan", "clap2"}).shape == (2, 1024)
    assert select_trained_serving_emb(dummy_out, {"mulan", "cf", "clap2"}).shape == (2, 1280)


def test_winning_hybrid_diffv2_onnx_export_fp32_and_int8_parity(tmp_path: Path) -> None:
    """Winning `hybrid_diffv2_drop45` block must export cleanly to FP32 + INT8 ONNX with strict parity."""
    torch.manual_seed(7)
    cfg = _make_compact_cfg("hybrid_diffv2_drop45", with_teacher_heads=False)
    model = EigenRhythmEncoderV2(cfg).eval()

    rep = export_and_verify_encoder_v2_onnx(
        model,
        tmp_path / "onnx_hybrid",
        chunk_samples=60_000,  # 2.5s (240 frames -> 40 tokens) for fast unit-test export
        export_int8=True,
    )
    assert rep["backbone_type"] == "hybrid_diffv2_drop45"
    assert rep["fp32_min_cosine"] >= 0.9999, f"FP32 ONNX cosine parity degraded: {rep['fp32_parity']}"
    assert rep["fp32_max_abs_diff"] <= 1e-4, f"FP32 ONNX max_abs_diff too high: {rep['fp32_parity']}"
    assert rep["int8_min_cosine"] >= 0.995, f"INT8 ONNX cosine parity degraded: {rep['int8_parity']}"
    assert Path(rep["fp32_onnx_path"]).is_file()
    assert Path(rep["int8_onnx_path"]).is_file()


def _load_showdown_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "w3_backbone_showdown.py"
    spec = importlib.util.spec_from_file_location("w3_backbone_showdown_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_showdown_entry(
    *,
    val_cos: float,
    mtt_auc: float,
    p6_ndcg20: float,
    bpp: float,
    tps: float,
    unified_pass: bool = True,
    depth_pass: bool = True,
    mtt_g3_pass: bool = True,
    p6_g3_pass: bool = True,
) -> dict:
    return {
        "training": {"tracks_per_sec": tps},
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
                "gate3_beats_placebo_and_null": {"passed": p6_g3_pass},
            },
        },
        "hard_gates": {"unified_all_four": {"passed": unified_pass}},
    }


def test_select_showdown_winner_hard_gate_precedence_and_all_fail_rejection() -> None:
    """Kill mutant M3: failing hard gate must disqualify top scorer; all-fail must return winner=None."""
    mod = _load_showdown_script_module()
    select_showdown_winner = mod.select_showdown_winner

    # (a1) Single-fail hard-gate precedence (unified_all_four fails on highest-scoring candidate)
    res_single_fail = {
        "conformer_diffv2": _make_showdown_entry(val_cos=0.41, mtt_auc=0.75, p6_ndcg20=0.065, bpp=8.59, tps=45.0),
        "pure_rope_diffv2_drop45": _make_showdown_entry(val_cos=0.43, mtt_auc=0.76, p6_ndcg20=0.070, bpp=8.56, tps=68.0),
        "hybrid_diffv2_drop45": _make_showdown_entry(
            val_cos=0.49, mtt_auc=0.82, p6_ndcg20=0.095, bpp=8.40, tps=80.0, unified_pass=False
        ),
    }
    dec_a1 = select_showdown_winner(res_single_fail)
    assert dec_a1["winner"] == "pure_rope_diffv2_drop45"
    assert dec_a1["verdicts"]["hybrid_diffv2_drop45"] == "KILL (hard gate fail)"
    assert dec_a1["verdicts"]["pure_rope_diffv2_drop45"] == "PROMOTE"
    assert dec_a1["verdicts"]["conformer_diffv2"] == "KILL"

    # (a2) Downstream Gate 2 fail on highest-scoring candidate must also disqualify it
    res_depth_fail = {
        "conformer_diffv2": _make_showdown_entry(val_cos=0.41, mtt_auc=0.75, p6_ndcg20=0.065, bpp=8.59, tps=45.0),
        "hybrid_diffv2_drop45": _make_showdown_entry(
            val_cos=0.48, mtt_auc=0.80, p6_ndcg20=0.090, bpp=8.45, tps=70.0, depth_pass=False
        ),
    }
    dec_a2 = select_showdown_winner(res_depth_fail)
    assert dec_a2["winner"] == "conformer_diffv2"
    assert dec_a2["verdicts"]["hybrid_diffv2_drop45"] == "KILL (hard gate fail)"
    assert dec_a2["verdicts"]["conformer_diffv2"] == "PROMOTE"

    # (b) All-gates-fail rejection: must return winner=None with zero PROMOTE verdicts
    res_all_fail = {
        "conformer_diffv2": _make_showdown_entry(
            val_cos=0.41, mtt_auc=0.75, p6_ndcg20=0.065, bpp=8.59, tps=45.0, unified_pass=False
        ),
        "pure_rope_diffv2_drop45": _make_showdown_entry(
            val_cos=0.43, mtt_auc=0.76, p6_ndcg20=0.070, bpp=8.56, tps=68.0, mtt_g3_pass=False
        ),
        "hybrid_diffv2_drop45": _make_showdown_entry(
            val_cos=0.45, mtt_auc=0.77, p6_ndcg20=0.075, bpp=8.55, tps=65.0, p6_g3_pass=False
        ),
    }
    dec_b = select_showdown_winner(res_all_fail)
    assert dec_b["winner"] is None
    assert all(v == "KILL (hard gate fail)" for v in dec_b["verdicts"].values())


def test_diff_v2_attention_exact_subtraction_reference_sdpa_and_onnx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill mutant M2b: verify exact `(a1 - sigmoid(lam) * a2) @ v` subtraction in both SDPA and ONNX branches."""
    torch.manual_seed(19)
    B, T, D, H = 2, 16, 64, 4
    Dh = D // H
    attn = DiffV2Attention(d_model=D, n_heads=H, dropout=0.0, use_qk_norm=True).eval()
    cos, sin = _build_rope_cache(64, Dh)
    x = torch.randn(B, T, D)
    pos_dropped = torch.tensor(
        [
            [0, 3, 5, 9, 12, 15, 19, 22, 27, 31, 35, 40, 44, 49, 55, 61],
            [1, 2, 7, 10, 14, 18, 21, 25, 29, 33, 38, 42, 46, 51, 58, 63],
        ],
        dtype=torch.long,
    )

    for pos_ids in (None, pos_dropped):
        with torch.no_grad():
            # Independent explicit mathematical reference
            q1, q2 = attn.q_proj(x).chunk(2, dim=-1)
            k1, k2 = attn.k_proj(x).chunk(2, dim=-1)
            v = attn.v_proj(x).reshape(B, T, H, Dh).transpose(1, 2)
            q1 = apply_rope_indexed(attn.q1_norm(q1.reshape(B, T, H, Dh).transpose(1, 2)), cos, sin, pos_ids)
            q2 = apply_rope_indexed(attn.q2_norm(q2.reshape(B, T, H, Dh).transpose(1, 2)), cos, sin, pos_ids)
            k1 = apply_rope_indexed(attn.k1_norm(k1.reshape(B, T, H, Dh).transpose(1, 2)), cos, sin, pos_ids)
            k2 = apply_rope_indexed(attn.k2_norm(k2.reshape(B, T, H, Dh).transpose(1, 2)), cos, sin, pos_ids)
            scale = 1.0 / math.sqrt(float(Dh))
            a1 = torch.softmax(torch.matmul(q1, k1.transpose(-2, -1)) * scale, dim=-1)
            a2 = torch.softmax(torch.matmul(q2, k2.transpose(-2, -1)) * scale, dim=-1)
            lam = torch.sigmoid(attn.lambda_proj(x)).transpose(1, 2).unsqueeze(-1)

            ref_sub = attn.out_proj(torch.matmul(a1 - lam * a2, v).transpose(1, 2).reshape(B, T, D))
            ref_add = attn.out_proj(torch.matmul(a1 + lam * a2, v).transpose(1, 2).reshape(B, T, D))

            # 1. PyTorch SDPA branch (`o1 - lam * o2`)
            monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: False)
            out_sdpa = attn(x, cos, sin, pos_ids=pos_ids)
            assert torch.allclose(out_sdpa, ref_sub, atol=1e-5), (
                f"SDPA DIFF V2 diverged from subtraction reference: {(out_sdpa - ref_sub).abs().max().item()}"
            )
            assert float((out_sdpa - ref_add).abs().max().item()) > 0.1, (
                "SDPA DIFF V2 failed to separate subtraction from addition sign-flip mutant"
            )

            # 2. ONNX explicit matmul+softmax branch (`a1 - lam * a2`)
            monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
            out_onnx = attn(x, cos, sin, pos_ids=pos_ids)
            assert torch.allclose(out_onnx, ref_sub, atol=1e-5), (
                f"ONNX DIFF V2 diverged from subtraction reference: {(out_onnx - ref_sub).abs().max().item()}"
            )
            assert float((out_onnx - ref_add).abs().max().item()) > 0.1, (
                "ONNX DIFF V2 failed to separate subtraction from addition sign-flip mutant"
            )
            assert torch.allclose(out_sdpa, out_onnx, atol=1e-5)
