"""Unit, parity, loudness-invariance, and adversarial mutant tests for `v2.3-w4-wide` (`MXUPatchAudioStem`)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eigenrhythm.bench.v2_suite import load_encoder_checkpoint
from eigenrhythm.encoder_v1.model import FreqTimeConv2dStem
from eigenrhythm.encoder_v2 import (
    CompiledPostBackwardStep,
    EncoderV2Base,
    EncoderV2BaseConfig,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    MXUPatchAudioStem,
    build_encoder_v22_base,
    build_encoder_v23_w4_wide,
    build_encoder_v2_preset,
    build_v2_adamw,
    estimate_encoder_v2_base_step_flops,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.distill import UnwrappedModelEMA


def _compact_v23_cfg(**overrides) -> EncoderV2BaseConfig:
    """Fast CPU-scale `v2.3-w4-wide` config preserving every architectural invariant."""
    kw = dict(
        tier="base",
        backbone_type="wide_mxu_diffv2_drop47_qknorm",
        arch_version="v2.3-w4-wide",
        stem_type="mxu_patch",
        stem_ffn_dim=128,
        d_model=128,
        n_early_layers=0,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=256,
        early_ffn_dim=256,
        dropout=0.0,
        readout_heads=4,
        use_qk_norm=True,
        drop_ratio=0.0,
        mxu_align_tokens=0,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        with_teacher_heads=True,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=256,
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=64,
        cf_side_adapter_ffn_dim=128,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=2,
        isolate_dynamics_trunk=True,
        use_subln=True,
        contiguous_energy_bands=True,
        use_trajectory_delta=False,
        cf_per_group_norm=True,
    )
    kw.update(overrides)
    return EncoderV2BaseConfig(**kw)


def _make_stage1_targets(cfg: EncoderV2BaseConfig, B: int, seed: int = 19) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    valid = torch.ones((B,), dtype=torch.bool)
    return {
        "mulan": torch.randn((B, cfg.mulan_dim), generator=g),
        "valid_mulan": valid,
        "clap2": torch.randn((B, cfg.clap2_dim), generator=g),
        "clap2_mid": torch.randn((B, cfg.teacher_clap2_mid_dim), generator=g),
        "valid_clap2": valid,
        "mert_whitened": torch.randn((B, cfg.mert_dim), generator=g),
        "mert_ep_alf": torch.randn((B, cfg.teacher_mert_dim), generator=g),
        "mert_groups": torch.randn((B, cfg.teacher_mert_groups, cfg.teacher_mert_dim), generator=g),
        "valid_mert": valid,
        "omar_mix": torch.randn((B, cfg.temporal_k, cfg.teacher_n_groups, cfg.teacher_omar_dim), generator=g),
        "valid_omar_mix": valid,
        "omar_stems": torch.randn((B, 4, cfg.temporal_k, cfg.teacher_n_groups, cfg.teacher_omar_dim), generator=g),
        "valid_omar_stems": valid,
        "stem_active": torch.rand((B, cfg.temporal_k, 4), generator=g),
        "dynamics": torch.randn((B, cfg.dynamics_dim), generator=g),
        "valid_dynamics": valid,
        "trajectory": torch.rand((B, cfg.trajectory_dim), generator=g),
    }


def test_v22_default_zero_breakage_and_legacy_cfg_compat(tmp_path: Path):
    """Default v2.1/v2.2 configs keep legacy Conv2d stem and load legacy dicts with 0.0 diff."""
    cfg_default = EncoderV2BaseConfig()
    cfg_v22 = EncoderV2BaseConfig.v22_base()
    assert cfg_default.stem_type == "legacy"
    assert cfg_v22.stem_type == "legacy"

    # Simulate legacy checkpoint dict that predates stem_type / stem_ffn_dim fields
    legacy_tiny_dict = _compact_v23_cfg(
        arch_version="v2.2-w3-base",
        stem_type="legacy",
        n_early_layers=1,
        attn_impl="sdpa",
    ).to_dict()
    legacy_tiny_dict.pop("stem_type")
    legacy_tiny_dict.pop("stem_ffn_dim")

    restored_cfg = EncoderV2BaseConfig.from_dict(legacy_tiny_dict)
    assert restored_cfg.stem_type == "legacy"

    torch.manual_seed(7)
    m_orig = EncoderV2Base(restored_cfg).eval()
    assert isinstance(m_orig.stem, FreqTimeConv2dStem)

    ckpt_p = save_v2_checkpoint(tmp_path / "legacy_v22.pt", model=m_orig, step=5, stage="stage1")
    meta = load_v2_checkpoint(ckpt_p, model=None, restore_rng=False)
    m_rebuilt = meta["model"].eval()
    assert isinstance(m_rebuilt.stem, FreqTimeConv2dStem)

    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)
    with torch.no_grad():
        o1 = m_orig.forward_features(feats, aux)
        o2 = m_rebuilt.forward_features(feats, aux)
    for k in o1:
        assert float((o1[k] - o2[k]).abs().max().item()) == 0.0, f"Drift on {k}"


def test_v23_w4_wide_preset_contract_and_mxu_stem_structure():
    """Verify v2.3-w4-wide preset dimensions, GQA, zero narrow/depthwise convs, and 3D/4D stem parity."""
    cfg = EncoderV2BaseConfig.v23_w4_wide()
    cfg_p = EncoderV2BaseConfig.from_preset("v2.3-w4-wide")
    assert cfg.to_dict() == cfg_p.to_dict()
    assert cfg.arch_version == "v2.3-w4-wide"
    assert cfg.d_model == 1024
    assert cfg.d_model % 128 == 0
    assert cfg.n_layers == 12
    assert cfg.n_early_layers == 0
    assert cfg.n_heads == 8
    assert cfg.d_model // cfg.n_heads == 128
    assert cfg.n_kv_heads == 4
    assert cfg.ffn_dim == 3584
    assert cfg.ffn_dim % 128 == 0
    assert cfg.dropout == 0.0
    assert cfg.attn_impl == "diff_fused_math"
    assert cfg.stem_type == "mxu_patch"
    assert cfg.stem_ffn_dim == 2560
    assert cfg.stem_ffn_dim % 128 == 0
    assert cfg.fused_layer_weighting is True
    assert cfg.with_acoustic_mrl_head is True
    assert cfg.cf_side_adapter is True
    assert cfg.isolate_dynamics_trunk is True

    m = build_encoder_v23_w4_wide()
    m22 = build_encoder_v22_base()
    assert isinstance(m22.stem, FreqTimeConv2dStem)
    assert isinstance(m.stem, MXUPatchAudioStem)
    assert len(m.early_layers) == 0
    # Zero Conv2d and zero depthwise Conv1d anywhere in stem
    for mod in m.stem.modules():
        assert not isinstance(mod, nn.Conv2d), f"Unexpected Conv2d in MXUPatchAudioStem: {mod}"
        assert not isinstance(mod, nn.Conv1d), f"Unexpected Conv1d in MXUPatchAudioStem: {mod}"

    counts = m.count_parameters()
    counts22 = m22.count_parameters()
    assert counts["frontend"] == 0
    assert 220_000_000 <= counts["serving"] <= 245_000_000
    assert counts["serving"] > counts22["serving"]
    assert counts["total"] > counts["serving"]
    fl23 = estimate_encoder_v2_base_step_flops(m.cfg, batch_size=128, active_drop_ratio=0.4667, stage="stage1")
    fl22 = estimate_encoder_v2_base_step_flops(m22.cfg, batch_size=128, active_drop_ratio=0.4667, stage="stage1")
    assert fl23 > fl22 > 0.0

    # Stem 3D (B, 240, 1440) vs 4D (B, 1, 240, 1440) exact parity and exact T=240 grid
    stem_small = MXUPatchAudioStem(96, 48, 84, 12, d_model=128, stem_ffn_dim=256, dropout=0.0).eval()
    x3 = torch.randn(2, 240, 1440)
    x4 = x3.unsqueeze(1)
    with torch.no_grad():
        y3 = stem_small(x3)
        y4 = stem_small(x4)
        y_odd = stem_small(torch.randn(1, 240, 147))
    assert y3.shape == (2, 240, 128)
    assert y4.shape == (2, 240, 128)
    assert float((y3 - y4).abs().max().item()) == 0.0
    assert y_odd.shape == (1, 25, 128)

    # Fail-closed validation on invalid stem_type / preset
    with pytest.raises(ValueError, match="Unsupported stem_type"):
        EncoderV2BaseConfig(stem_type="bad_stem")
    with pytest.raises(ValueError, match="Unknown encoder_v2 arch preset"):
        build_encoder_v2_preset("v9.9-does-not-exist")


def test_v23_mxu_patch_loudness_and_mono_invariance():
    """CRITICAL: -6/+6 dB unclipped gain yields ~1.000 self-cosine on cf_emb & acoustic_mrl_emb while dynamics_16 tracks mix_db."""
    torch.manual_seed(123)
    cfg = _compact_v23_cfg()
    model = EncoderV2Base(cfg).eval()

    # Build realistic stereo 24 kHz audio (1.5s = 36,000 samples -> 144 frames -> 24 tokens)
    sr = 24_000
    t = torch.linspace(0.0, 1.5, int(sr * 1.5), dtype=torch.float32)
    left = (
        0.18 * torch.sin(2.0 * math.pi * 220.0 * t)
        + 0.10 * torch.sin(2.0 * math.pi * 660.0 * t + 0.4)
        + 0.05 * torch.sin(2.0 * math.pi * 1760.0 * t)
    )
    right = (
        0.15 * torch.sin(2.0 * math.pi * 220.0 * t + 0.25)
        + 0.12 * torch.sin(2.0 * math.pi * 440.0 * t)
        + 0.04 * torch.sin(2.0 * math.pi * 1320.0 * t)
    )
    wav_0db = torch.stack([left, right], dim=0).unsqueeze(0)  # (1, 2, 36000)
    gain_m6 = 10.0 ** (-6.0 / 20.0)
    gain_p6 = 10.0 ** (+6.0 / 20.0)
    wav_m6 = wav_0db * gain_m6
    wav_p6 = wav_0db * gain_p6

    with torch.no_grad():
        out_0 = model(wav_0db)
        out_m6 = model(wav_m6)
        out_p6 = model(wav_p6)

    for key in ("cf_emb", "acoustic_mrl_emb", "mulan_emb", "clap2_emb", "mert_emb"):
        v0 = out_0[key].reshape(-1)
        vm = out_m6[key].reshape(-1)
        vp = out_p6[key].reshape(-1)
        cos_m = float(torch.nn.functional.cosine_similarity(v0.unsqueeze(0), vm.unsqueeze(0)).item())
        cos_p = float(torch.nn.functional.cosine_similarity(v0.unsqueeze(0), vp.unsqueeze(0)).item())
        assert cos_m >= 0.99999, f"-6 dB invariance failed on {key}: cos={cos_m}"
        assert cos_p >= 0.99999, f"+6 dB invariance failed on {key}: cos={cos_p}"

    # Stream compact & stem_active must also be gain-invariant
    assert float((out_0["stream_compact"] - out_m6["stream_compact"]).abs().max().item()) < 1e-4
    assert float((out_0["stream_compact"] - out_p6["stream_compact"]).abs().max().item()) < 1e-4
    assert float((out_0["stem_active"] - out_m6["stem_active"]).abs().max().item()) < 1e-4
    assert float((out_0["stem_active"] - out_p6["stem_active"]).abs().max().item()) < 1e-4

    # Mutant check: dynamics_16 MUST respond to -6/+6 dB gain (raw aux_stats[..., 0] preserved!)
    dyn_diff_m6 = float((out_0["dynamics_16"] - out_m6["dynamics_16"]).abs().max().item())
    dyn_diff_p6 = float((out_0["dynamics_16"] - out_p6["dynamics_16"]).abs().max().item())
    assert dyn_diff_m6 > 1e-3, f"dynamics_16 failed to respond to -6 dB gain (diff={dyn_diff_m6})"
    assert dyn_diff_p6 > 1e-3, f"dynamics_16 failed to respond to +6 dB gain (diff={dyn_diff_p6})"

    # Mono/side floor mutant: tiny gated side noise (1e-6) must NOT blow up via scale-invariant RMSNorm
    feats_zero_side = torch.randn(1, 240, 144)
    feats_zero_side[:, 96:144, :] = 0.0
    feats_tiny_side = feats_zero_side.clone()
    feats_tiny_side[:, 96:144, :] = 1e-6
    with torch.no_grad():
        s0 = model.stem(feats_zero_side)
        s1 = model.stem(feats_tiny_side)
    assert float((s0 - s1).abs().max().item()) < 1e-4, "MXUPatchAudioStem amplified gated mono side noise!"


def test_v23_stage1_save_auto_reconstruct_and_stage2_zero_drift(tmp_path: Path):
    """Round-trip Stage-1 -> save -> auto-reconstruct load -> Stage-2 frozen-trunk invariance (0.0 drift on all 8 acoustic heads)."""
    torch.manual_seed(31)
    cfg = _compact_v23_cfg()
    model = EncoderV2Base(cfg)
    crit1 = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5)
    opt1 = build_v2_adamw(model, crit1, lr=2e-4, stage="stage1", exclude_cf_in_stage1=True)

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets1 = _make_stage1_targets(cfg, B=4, seed=41)

    m1 = stage1_v2_train_step(
        model,
        crit1,
        opt1,
        feats=feats,
        aux_stats=aux,
        targets=targets1,
        amp_dtype=None,
        grad_clip=1.0,
    )
    assert math.isfinite(float(m1["loss_total"]))

    ckpt_s1 = save_v2_checkpoint(
        tmp_path / "v23_stage1.pt",
        model=model,
        optimizer=opt1,
        criterion=crit1,
        step=1,
        stage="stage1",
        extra={"arch_preset": "v2.3-w4-wide"},
    )

    # 1) Auto-reconstruct via load_v2_checkpoint(model=None)
    loaded_meta = load_v2_checkpoint(ckpt_s1, model=None, restore_rng=False)
    m_rebuilt = loaded_meta["model"]
    assert isinstance(m_rebuilt.stem, MXUPatchAudioStem)
    assert loaded_meta["arch_version"] == "v2.3-w4-wide"
    assert m_rebuilt.cfg.stem_type == "mxu_patch"
    assert m_rebuilt.cfg.n_kv_heads == cfg.n_kv_heads

    # 2) Auto-reconstruct via load_encoder_checkpoint (v2_suite / v2_inductive_eval path)
    m_eval, eval_meta = load_encoder_checkpoint(ckpt_s1, device="cpu", with_teacher_heads=False, use_ema=False)
    assert isinstance(m_eval.stem, MXUPatchAudioStem)
    assert eval_meta["arch_version"] == "v2.3-w4-wide"
    assert eval_meta["stem_type"] == "mxu_patch"

    feats_eval = torch.randn(3, 240, 144)
    aux_eval = torch.randn(3, 144, 4)
    model.eval()
    m_rebuilt.eval()
    with torch.no_grad():
        out_orig = model.forward_features(feats_eval, aux_eval)
        out_rebuilt = m_rebuilt.forward_features(feats_eval, aux_eval)
        out_eval = m_eval.forward_features(feats_eval, aux_eval)
    for k in ("stream_compact", "stem_active", "mulan_emb", "clap2_emb", "mert_emb", "dynamics_16", "trajectory", "acoustic_mrl_emb", "cf_emb"):
        assert float((out_orig[k] - out_rebuilt[k]).abs().max().item()) == 0.0
        assert float((out_orig[k] - out_eval[k]).abs().max().item()) == 0.0

    # 3) Enter Stage-2 frozen trunk, run 3 optimization steps, assert 0.0 drift on ALL 8 acoustic heads!
    m_rebuilt.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(m_rebuilt, crit2, lr=5e-4, stage="stage2")
    cf_before = {k: v.detach().clone() for k, v in m_rebuilt.cf_branch.named_parameters()}

    for step_i in range(3):
        g = torch.Generator().manual_seed(100 + step_i)
        fa = torch.randn((4, 240, 144), generator=g)
        aa = torch.randn((4, 144, 4), generator=g)
        fp = torch.randn((4, 240, 144), generator=g)
        ap = torch.randn((4, 144, 4), generator=g)
        svd_a = torch.nn.functional.normalize(torch.randn((4, cfg.svd_dim), generator=g), dim=-1)
        svd_b = torch.nn.functional.normalize(torch.randn((4, cfg.svd_dim), generator=g), dim=-1)
        m2 = stage2_v2_train_step(
            m_rebuilt,
            crit2,
            opt2,
            feats_a=fa,
            aux_a=aa,
            feats_b=fp,
            aux_b=ap,
            svd_target_a=svd_a,
            svd_target_b=svd_b,
            amp_dtype=None,
            grad_clip=1.0,
        )
        assert math.isfinite(float(m2["loss_total"]))

    # Confirm CF branch weights actually moved (anti-no-op check)
    cf_max_delta = max(
        float((v.detach() - cf_before[k]).abs().max().item())
        for k, v in m_rebuilt.cf_branch.named_parameters()
    )
    assert cf_max_delta > 1e-4, f"Stage-2 CF weights failed to update (delta={cf_max_delta})"

    # Confirm exact 0.0 drift on ALL 8 acoustic heads!
    m_rebuilt.eval()
    with torch.no_grad():
        out_after_s2 = m_rebuilt.forward_features(feats_eval, aux_eval)
    for k in (
        "stream_compact",
        "stem_active",
        "mulan_emb",
        "clap2_emb",
        "mert_emb",
        "dynamics_16",
        "trajectory",
        "acoustic_mrl_emb",
    ):
        diff = float((out_orig[k] - out_after_s2[k]).abs().max().item())
        assert diff == 0.0, f"Stage-2 drifted acoustic head {k}: max_abs_diff={diff}"


def test_v23_compiled_post_backward_3step_parity_and_dead_grad_guard(tmp_path: Path):
    """3-step exact parity between eager post-bwd and CompiledPostBackwardStep + dead-grad & NaN fail-closed checks."""
    torch.manual_seed(55)
    cfg = _compact_v23_cfg()
    m_ref = EncoderV2Base(cfg)
    m_cmp = copy.deepcopy(m_ref)
    c_ref = EncoderV2Stage1Loss(acoustic_mrl_weight=1.5)
    c_cmp = copy.deepcopy(c_ref)

    opt_ref = build_v2_adamw(m_ref, c_ref, lr=3e-4, stage="stage1", exclude_cf_in_stage1=True)
    opt_cmp = build_v2_adamw(m_cmp, c_cmp, lr=3e-4, stage="stage1", exclude_cf_in_stage1=True)
    ema_ref = UnwrappedModelEMA(m_ref, decay=0.99, skip_prefixes=("cf_branch.",))
    ema_cmp = UnwrappedModelEMA(m_cmp, decay=0.99, skip_prefixes=("cf_branch.",))
    post_step = CompiledPostBackwardStep(
        opt_cmp,
        m_cmp,
        ema=ema_cmp,
        grad_clip=1.0,
        skip_ema_prefixes=("cf_branch.",),
        compile_backend=None,
    )

    active_s1_params_ref = [p for n, p in m_ref.named_parameters() if not n.startswith("cf_branch.") and p.requires_grad] + [
        p for p in c_ref.parameters() if p.requires_grad
    ]

    for step_i in range(3):
        g = torch.Generator().manual_seed(200 + step_i)
        feats = torch.randn((4, 240, 144), generator=g)
        aux = torch.randn((4, 144, 4), generator=g)
        targets = _make_stage1_targets(cfg, B=4, seed=300 + step_i)

        # Reference eager path
        opt_ref.zero_grad(set_to_none=True)
        out_r = m_ref.forward_features(feats, aux, return_teacher=True, include_cf=False)
        loss_r, _ = c_ref(out_r, targets, return_metrics=False)
        loss_r.backward()
        if step_i == 0:
            # Dead-grad guard on MXUPatchAudioStem weights
            for pn, p in m_ref.stem.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad in stem.{pn}"
                assert float(p.grad.abs().max().item()) > 0.0, f"Dead grad in stem.{pn}"
        torch.nn.utils.clip_grad_norm_(active_s1_params_ref, 1.0)
        opt_ref.step()
        ema_ref.update(m_ref)

        # CompiledPostBackwardStep path
        opt_cmp.zero_grad(set_to_none=True)
        out_c = m_cmp.forward_features(feats, aux, return_teacher=True, include_cf=False)
        loss_c, _ = c_cmp(out_c, targets, return_metrics=False)
        loss_c.backward()
        post_step.step()

        assert abs(float(loss_r.item()) - float(loss_c.item())) <= 1e-5

    max_p_diff = max(
        float((pr.detach() - pc.detach()).abs().max().item())
        for (_, pr), (_, pc) in zip(m_ref.named_parameters(), m_cmp.named_parameters(), strict=True)
    )
    max_ema_diff = max(
        float((ema_ref.shadow[k] - ema_cmp.shadow[k]).abs().max().item())
        for k in ema_ref.shadow
    )
    assert max_p_diff <= 1e-5, f"CompiledPostBackwardStep param parity drift: {max_p_diff}"
    assert max_ema_diff <= 1e-5, f"CompiledPostBackwardStep EMA parity drift: {max_ema_diff}"

    # Adversarial NaN mutant: non-finite param must fail closed in save_v2_checkpoint
    with torch.no_grad():
        m_cmp.stem.patch_proj.weight.data[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        save_v2_checkpoint(tmp_path / "bad_nan.pt", model=m_cmp, step=3, stage="stage1")


def test_v23_wiring_across_worker_bench_and_roofline_sim(monkeypatch: pytest.MonkeyPatch):
    """Verify --arch-preset v2.3-w4-wide wiring across w3_train_worker, bench_encoder_mfu, and sim_tpu_cuda_roofline."""
    import bench_encoder_mfu as bench
    import sim_tpu_cuda_roofline as sim
    import w3_train_worker as w3

    # 1) w3_train_worker CLI default stays v2.2; --arch-preset v2.3-w4-wide wires cleanly (meta device = zero CPU weight alloc)
    args_def = w3.parse_args([])
    tcfg_def = w3._train_cfg_from_args(args_def)
    assert tcfg_def.arch_preset is None
    assert tcfg_def.drop_ratio == 0.60
    assert tcfg_def.mxu_align_tokens == 0

    args_23 = w3.parse_args(["--arch-preset", "v2.3-w4-wide"])
    tcfg_23 = w3._train_cfg_from_args(args_23)
    assert tcfg_23.arch_preset == "v2.3-w4-wide"
    assert tcfg_23.drop_ratio == pytest.approx(0.4667)
    assert tcfg_23.mxu_align_tokens == 128
    assert tcfg_23.attn_impl == "diff_fused_math"

    m_23 = w3.build_model_from_train_cfg(tcfg_23)
    assert isinstance(m_23.stem, MXUPatchAudioStem)
    assert m_23.cfg.d_model == 1024
    assert m_23.cfg.n_heads == 8
    assert m_23.cfg.n_kv_heads == 4
    assert m_23.cfg.ffn_dim == 3584

    # 2) bench_encoder_mfu CLI + 0 Dynamo graph breaks on v2.3-w4-wide (compact dims exercise exact MXU stem + diff_fused_math graph)
    b_args = bench.parse_args(["--arch-preset", "v2.3-w4-wide", "--device", "cpu"])
    assert b_args.arch_preset == "v2.3-w4-wide"

    def _compact_v23_builder(
        version: str,
        *,
        arch_preset: str | None = None,
        drop_ratio: float = 0.0,
        with_teacher_heads: bool = True,
    ):
        cfg_c = _compact_v23_cfg(
            drop_ratio=float(drop_ratio),
            mxu_align_tokens=128 if arch_preset == "v2.3-w4-wide" else 0,
            attn_impl="diff_fused_math" if arch_preset == "v2.3-w4-wide" else "sdpa",
            with_teacher_heads=with_teacher_heads,
        )
        return EncoderV2Base(cfg_c)

    monkeypatch.setattr(bench, "_build_bench_model", _compact_v23_builder)
    dyn = bench.check_dynamo_graph_breaks(
        "v2.2",
        torch.device("cpu"),
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=0,
        use_bf16=False,
        arch_preset="v2.3-w4-wide",
    )
    assert dyn["graph_break_count"] == 0, f"Dynamo graph breaks on v2.3-w4-wide: {dyn}"

    # 3) sim_tpu_cuda_roofline: 0 graph breaks, MXU patch stem, FLOPs parity, v2.3 beats v2.2 MFU (compact overrides on CPU)
    st_22 = sim.trace_stage1_step(
        config_label="v22_base_compact",
        batch_size=128,
        grad_accum=2,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        exclude_cf_from_opt_ema=True,
        compiled_post_bwd=True,
        arch_preset="v2.2-base",
        d_model_override=128,
        head_dim_override=64,
        n_kv_heads_override=2,
        ffn_dim_override=256,
        n_layers_override=2,
        n_early_layers_override=1,
        stem_c2d_override=8,
    )
    st_23 = sim.trace_stage1_step(
        config_label="v23_wide_compact",
        batch_size=128,
        grad_accum=2,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        exclude_cf_from_opt_ema=True,
        compiled_post_bwd=True,
        arch_preset="v2.3-w4-wide",
        d_model_override=128,
        head_dim_override=64,
        n_kv_heads_override=2,
        ffn_dim_override=256,
        n_layers_override=2,
        n_early_layers_override=0,
        stem_ffn_dim_override=256,
    )
    assert st_23.dynamo_graph_breaks == 0
    assert st_23.stem_type == "mxu_patch"
    traced_23_tf = (st_23.traced_honest_flops_fw + st_23.traced_honest_flops_bw) / 1e12
    canon_23_tf = st_23.canonical_model_flops / 1e12
    assert abs(canon_23_tf - traced_23_tf) / max(1e-9, traced_23_tf) < 0.03

    p22 = sim.predict_roofline(st_22, sim.HARDWARE_SPECS["V6E1"], compiled=True, include_ema=True)
    p23 = sim.predict_roofline(st_23, sim.HARDWARE_SPECS["V6E1"], compiled=True, include_ema=True)
    assert p23.fits_hbm is True
    assert p23.mxu_packing_eff_pct > p22.mxu_packing_eff_pct
    assert p23.model_mfu_pct > p22.model_mfu_pct
    assert p23.oracle_xla_mfu_pct > p22.oracle_xla_mfu_pct


@pytest.mark.slow
def test_v23_full_width_roofline_hbm_and_mfu_contract():
    """Full-width 130M vs 230M roofline HBM (<24 GiB) and MFU (>45% oracle XLA) verification on V6E1."""
    import sim_tpu_cuda_roofline as sim

    st_22 = sim.trace_stage1_step(
        config_label="v22_base",
        batch_size=128,
        grad_accum=2,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        exclude_cf_from_opt_ema=True,
        compiled_post_bwd=True,
        arch_preset="v2.2-base",
    )
    st_23 = sim.trace_stage1_step(
        config_label="v23_wide",
        batch_size=128,
        grad_accum=2,
        drop_ratio=0.4667,
        mxu_align_tokens=128,
        grad_checkpoint=False,
        attn_impl="diff_fused_math",
        fused_layer_weighting=True,
        exclude_cf_from_opt_ema=True,
        compiled_post_bwd=True,
        arch_preset="v2.3-w4-wide",
    )
    assert st_23.dynamo_graph_breaks == 0
    assert st_23.stem_type == "mxu_patch"
    traced_23_tf = (st_23.traced_honest_flops_fw + st_23.traced_honest_flops_bw) / 1e12
    canon_23_tf = st_23.canonical_model_flops / 1e12
    assert abs(canon_23_tf - traced_23_tf) / max(1e-9, traced_23_tf) < 0.03

    p22 = sim.predict_roofline(st_22, sim.HARDWARE_SPECS["V6E1"], compiled=True, include_ema=True)
    p23 = sim.predict_roofline(st_23, sim.HARDWARE_SPECS["V6E1"], compiled=True, include_ema=True)
    assert p23.fits_hbm is True
    assert p23.est_peak_hbm_gib < 24.0
    assert p23.mxu_packing_eff_pct >= 95.0
    assert p23.model_mfu_pct > p22.model_mfu_pct
    assert p23.oracle_xla_mfu_pct > 45.0
    assert p23.oracle_xla_mfu_pct > p22.oracle_xla_mfu_pct


def test_v23_cli_version_recipe_and_hf_namespace_isolation():
    """CLI1: --arch-preset v2.3-w4-wide / v2.2-base without --version must never fall back to v2.1 recipe or collide on HF prefix."""
    import w3_train_worker as w3

    # Existing CLI defaults without --arch-preset remain 100% preserved
    t_default = w3._train_cfg_from_args(w3.parse_args([]))
    assert t_default.version == "v2.1"
    assert t_default.hf_ckpt_prefix == "wave3_v2_checkpoints"
    assert t_default.whitener_mode == "pc1"
    assert t_default.whitener_remove_loudness_pc is False

    t_v21 = w3._train_cfg_from_args(w3.parse_args(["--version", "v2.1"]))
    assert t_v21.version == "v2.1"
    assert t_v21.hf_ckpt_prefix == "wave3_v2_checkpoints"
    assert t_v21.whitener_mode == "pc1"

    t_v22 = w3._train_cfg_from_args(w3.parse_args(["--version", "v2.2"]))
    assert t_v22.version == "v2.2"
    assert t_v22.hf_ckpt_prefix == "wave3_v22_checkpoints"
    assert t_v22.whitener_mode == "zca"
    assert t_v22.whitener_remove_loudness_pc is True

    # Omitted --version with --arch-preset v2.2-base selects v2.2 recipe & namespace
    t_ap22 = w3._train_cfg_from_args(w3.parse_args(["--arch-preset", "v2.2-base"]))
    assert t_ap22.version == "v2.2"
    assert t_ap22.hf_ckpt_prefix == "wave3_v22_checkpoints"
    assert t_ap22.whitener_mode == "zca"
    assert t_ap22.whitener_remove_loudness_pc is True

    # Omitted --version with --arch-preset v2.3-w4-wide selects v2.3 (v2.2+ ZCA recipe) & isolated wave4_v23_checkpoints
    t_ap23 = w3._train_cfg_from_args(w3.parse_args(["--arch-preset", "v2.3-w4-wide"]))
    assert t_ap23.version == "v2.3"
    assert t_ap23.arch_preset == "v2.3-w4-wide"
    assert t_ap23.hf_ckpt_prefix == "wave4_v23_checkpoints"
    assert t_ap23.whitener_mode == "zca"
    assert t_ap23.whitener_remove_loudness_pc is True
    assert t_ap23.whitener_drop_pc1 is False
    assert t_ap23.acoustic_mrl_weight == pytest.approx(1.5)
    assert t_ap23.drop_ratio == pytest.approx(0.4667)
    assert t_ap23.mxu_align_tokens == 128
    assert t_ap23.attn_impl == "diff_fused_math"

    # Explicit --version v2.3 alone also selects v2.3-w4-wide & wave4_v23_checkpoints
    t_v23 = w3._train_cfg_from_args(w3.parse_args(["--version", "v2.3"]))
    assert t_v23.version == "v2.3"
    assert t_v23.arch_preset == "v2.3-w4-wide"
    assert t_v23.hf_ckpt_prefix == "wave4_v23_checkpoints"
    assert t_v23.whitener_mode == "zca"

    # Explicit --version v2.2 + --arch-preset v2.3-w4-wide uses ZCA recipe & isolated wave4_v23_checkpoints
    t_v22_ap23 = w3._train_cfg_from_args(w3.parse_args(["--version", "v2.2", "--arch-preset", "v2.3-w4-wide"]))
    assert t_v22_ap23.version == "v2.2"
    assert t_v22_ap23.hf_ckpt_prefix == "wave4_v23_checkpoints"
    assert t_v22_ap23.whitener_mode == "zca"

    # Fail-closed on incompatible --version / --arch-preset combinations
    for bad_argv in (
        ["--version", "v2.1", "--arch-preset", "v2.3-w4-wide"],
        ["--version", "v2.1", "--arch-preset", "v2.2-base"],
        ["--version", "v2.2", "--arch-preset", "v2.1-base"],
        ["--version", "v2.3", "--arch-preset", "v2.2-base"],
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            w3._train_cfg_from_args(w3.parse_args(bad_argv))

    # Symmetric HF namespace isolation for v2.3
    for bad_prefix in ("wave3_v2_checkpoints", "wave3_v2_checkpoints/sub", "wave3_v22_checkpoints", "wave3_v22_checkpoints/sub"):
        with pytest.raises(ValueError, match="Namespace isolation violation"):
            w3.validate_hf_ckpt_prefix("v2.3", bad_prefix)
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        w3.validate_hf_ckpt_prefix("v2.1", "wave4_v23_checkpoints")
    assert w3.validate_hf_ckpt_prefix("v2.3", "wave4_v23_checkpoints") == "wave4_v23_checkpoints"


def test_v23_stage1_resume_auto_reconstruct_and_conflict_guard(tmp_path: Path):
    """CLI3: --resume-from without repeating --arch-preset auto-reconstructs across stage1/stage2/both and rejects conflicting --arch-preset."""
    import w3_train_worker as w3

    torch.manual_seed(77)
    cfg = _compact_v23_cfg(mxu_align_tokens=128)
    m_orig = EncoderV2Base(cfg).eval()
    ckpt_p = save_v2_checkpoint(tmp_path / "v23_s1.pt", model=m_orig, step=42, stage="stage1")

    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)
    with torch.no_grad():
        out_orig = m_orig.forward_features(feats, aux)

    # Resuming across stage1, stage2, and both WITHOUT repeating --arch-preset must succeed with 0.0 diff
    for stage in ("stage1", "stage2", "both"):
        tcfg = w3._train_cfg_from_args(
            w3.parse_args(["--version", "v2.2", "--stage", stage, "--resume-from", str(ckpt_p), "--work-dir", str(tmp_path)])
        )
        eff_cfg, resolved_s2 = w3._resolve_model_cfg_from_resume_or_stage2(tcfg, tmp_path, model_cfg=None)
        assert eff_cfg is not None
        assert eff_cfg.arch_version == "v2.3-w4-wide"
        assert eff_cfg.stem_type == "mxu_patch"
        assert (resolved_s2 is not None) == (stage == "stage2")

        rebuilt = w3.build_model_from_train_cfg(tcfg, model_cfg=eff_cfg)
        assert isinstance(rebuilt.stem, MXUPatchAudioStem)
        assert rebuilt.cfg.mxu_align_tokens == 128
        assert rebuilt.cfg.attn_impl == "diff_fused_math"

        meta = load_v2_checkpoint(ckpt_p, model=rebuilt, restore_rng=False)
        assert meta["step"] == 42
        rebuilt.eval()
        with torch.no_grad():
            out_res = rebuilt.forward_features(feats, aux)
        for k in out_orig:
            assert float((out_orig[k] - out_res[k]).abs().max().item()) == 0.0

    # Explicit conflicting --arch-preset on resume must fail closed with a clear ValueError
    tcfg_bad = w3._train_cfg_from_args(
        w3.parse_args(
            [
                "--version",
                "v2.2",
                "--stage",
                "stage1",
                "--arch-preset",
                "v2.2-base",
                "--resume-from",
                str(ckpt_p),
                "--work-dir",
                str(tmp_path),
            ]
        )
    )
    with pytest.raises(ValueError, match="Conflicting --arch-preset"):
        w3._resolve_model_cfg_from_resume_or_stage2(tcfg_bad, tmp_path, model_cfg=None)


def test_v23_cli_override_flags_and_bench_telemetry(monkeypatch: pytest.MonkeyPatch):
    """CLI6 & bench_encoder_mfu: explicit --mxu-align-tokens 0 and --attn-impl sdpa override v2.3 preset defaults and match t_upper telemetry."""
    import bench_encoder_mfu as bench
    import w3_train_worker as w3

    # 1) w3_train_worker: omitted preserves preset defaults; explicit 0 / sdpa / auto overrides preset
    t_omitted = w3._train_cfg_from_args(w3.parse_args(["--arch-preset", "v2.3-w4-wide"]))
    m_omitted = w3.build_model_from_train_cfg(t_omitted)
    assert t_omitted.mxu_align_tokens_explicit is False
    assert m_omitted.cfg.mxu_align_tokens == 128
    assert m_omitted.mxu_align_tokens == 128
    assert m_omitted.cfg.attn_impl == "diff_fused_math"

    t_override = w3._train_cfg_from_args(
        w3.parse_args(["--arch-preset", "v2.3-w4-wide", "--mxu-align-tokens", "0", "--attn-impl", "sdpa"])
    )
    m_override = w3.build_model_from_train_cfg(t_override)
    assert t_override.mxu_align_tokens == 0
    assert t_override.mxu_align_tokens_explicit is True
    assert m_override.cfg.mxu_align_tokens == 0
    assert m_override.mxu_align_tokens == 0
    assert m_override.cfg.attn_impl == "sdpa"
    assert all(blk.attn.attn_impl == "sdpa" for blk in m_override.layers)

    t_auto = w3._train_cfg_from_args(w3.parse_args(["--arch-preset", "v2.3-w4-wide", "--attn-impl", "auto"]))
    m_auto = w3.build_model_from_train_cfg(t_auto)
    assert t_auto.attn_impl_explicit is True
    assert m_auto.cfg.attn_impl == "auto"

    # 2) bench_encoder_mfu: parse_args uses None defaults; run_single_config honors overrides & reports resolved t_upper/mxu_align_tokens
    b_omitted = bench.parse_args(["--arch-preset", "v2.3-w4-wide", "--device", "cpu"])
    assert b_omitted.mxu_align_tokens is None
    assert b_omitted.attn_impl is None

    b_override = bench.parse_args(
        ["--arch-preset", "v2.3-w4-wide", "--device", "cpu", "--mxu-align-tokens", "0", "--attn-impl", "sdpa"]
    )
    assert b_override.mxu_align_tokens == 0
    assert b_override.attn_impl == "sdpa"

    # Fast CPU run_single_config using compact v2.3 model (mxu_align_tokens=128, attn_impl="diff_fused_math")
    seen_models: list[EncoderV2Base] = []

    def _compact_builder(version: str, *, arch_preset: str | None = None, drop_ratio: float = 0.0, with_teacher_heads: bool = True):
        cfg_c = _compact_v23_cfg(
            drop_ratio=float(drop_ratio),
            mxu_align_tokens=128 if arch_preset == "v2.3-w4-wide" else 0,
            attn_impl="diff_fused_math" if arch_preset == "v2.3-w4-wide" else "sdpa",
            with_teacher_heads=with_teacher_heads,
        )
        mod = EncoderV2Base(cfg_c)
        seen_models.append(mod)
        return mod

    monkeypatch.setattr(bench, "_build_bench_model", _compact_builder)
    monkeypatch.setattr(
        bench,
        "build_synthetic_stage1_batch",
        lambda batch_size, device, seed=1234: (
            torch.randn((batch_size, 240, 144), device=device),
            torch.randn((batch_size, 144, 4), device=device),
            {k: v.to(device) for k, v in _make_stage1_targets(_compact_v23_cfg(), batch_size, seed=seed).items()},
        ),
    )

    # Case A: omitted CLI flags -> keeps preset mxu_align_tokens=128 (so drop_ratio=0.60 aligns T=96 -> T=128) & diff_fused_math
    res_def = bench.run_single_config(
        version="v2.2",
        device=torch.device("cpu"),
        gpu_name="CPU",
        batch_size=2,
        drop_ratio=0.60,
        mxu_align_tokens=None,
        grad_checkpoint=0,
        grad_checkpoint_every=1,
        use_compile=False,
        compile_mode="default",
        use_bf16=False,
        warmup_steps=1,
        bench_steps=1,
        target_seconds=0.0,
        profile_modules=False,
        peak_tflops_override=None,
        attn_impl=None,
        arch_preset="v2.3-w4-wide",
    )
    assert res_def["mxu_align_tokens"] == 128
    assert res_def["t_upper"] == 128
    assert res_def["attn_impl"] == "diff_fused_math"
    assert all(blk.attn.attn_impl == "diff_fused_math" for blk in seen_models[-1].layers)

    # Case B: explicit --mxu-align-tokens 0 --attn-impl sdpa -> overrides preset (T=96, mxu=0, sdpa)
    res_ov = bench.run_single_config(
        version="v2.2",
        device=torch.device("cpu"),
        gpu_name="CPU",
        batch_size=2,
        drop_ratio=0.60,
        mxu_align_tokens=0,
        grad_checkpoint=0,
        grad_checkpoint_every=1,
        use_compile=False,
        compile_mode="default",
        use_bf16=False,
        warmup_steps=1,
        bench_steps=1,
        target_seconds=0.0,
        profile_modules=False,
        peak_tflops_override=None,
        attn_impl="sdpa",
        arch_preset="v2.3-w4-wide",
    )
    assert res_ov["mxu_align_tokens"] == 0
    assert res_ov["t_upper"] == 96
    assert res_ov["attn_impl"] == "sdpa"
    assert all(blk.attn.attn_impl == "sdpa" for blk in seen_models[-1].layers)
