"""CPU regression tests killing all 6 verified audit #2 (`d1a72697`) Stage-1/arch/frontend bugs."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eigenrhythm.encoder_v1.frontend import (  # noqa: E402
    SAMPLE_RATE,
    StereoMultiResFrontend,
    extract_stft_features_numpy,
)
from eigenrhythm.encoder_v1.model import RMSNorm  # noqa: E402
from eigenrhythm.encoder_v2.backbone import DiffV2Attention  # noqa: E402
from eigenrhythm.encoder_v2.distill import (  # noqa: E402
    CommercialMasteringAugConfig,
    CommercialMasteringAugmentor,
    EncoderV2Stage1Loss,
    FeatureSpecAugment,
    SpecAugmentConfig,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    TeacherZCAWhitener,
)
from eigenrhythm.encoder_v2.model import (  # noqa: E402
    EncoderV2Base,
    EncoderV2BaseConfig,
    _gated_stream_summary,
)
from w3_teacher_worker import TeacherWhitener  # noqa: E402
from w3_train_worker import (  # noqa: E402
    SpectralMasteringAugConfig,
    TrainV2Config,
    _train_cfg_from_args,
    apply_spectral_mastering_aug_with_mask,
    apply_stage1_frontend_augs,
    apply_stage1_waveform_augs,
    parse_args,
)


def _tiny_v22_cfg(*, use_subln: bool = True, contiguous_energy_bands: bool = True) -> EncoderV2BaseConfig:
    return EncoderV2BaseConfig(
        tier="base",
        arch_version="v2.2-w3-base",
        d_model=64,
        n_early_layers=1,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=96,
        early_ffn_dim=96,
        conv_kernel=7,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        dropout=0.1,
        drop_ratio=0.0,
        chunk_samples=24_000,
        with_acoustic_mrl_head=True,
        acoustic_mrl_dim=64,
        acoustic_mrl_dims=(16, 32, 64),
        cf_side_adapter=True,
        cf_side_adapter_layers=2,
        cf_side_adapter_dim=32,
        cf_side_adapter_ffn_dim=64,
        cf_side_adapter_fusion_dim=48,
        cf_side_temporal_stride=2,
        isolate_dynamics_trunk=True,
        use_subln=use_subln,
        contiguous_energy_bands=contiguous_energy_bands,
        with_teacher_heads=True,
    )


def _make_full_targets(cfg: EncoderV2BaseConfig, B: int, seed: int = 11) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mulan_whitened": torch.randn(B, cfg.mulan_dim, generator=g),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "clap2_mid": torch.randn(B, cfg.teacher_clap2_mid_dim, generator=g),
        "clap2_whitened": torch.randn(B, cfg.clap2_dim, generator=g),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "mert_ep_alf": torch.randn(B, cfg.teacher_mert_dim, generator=g),
        "mert_groups": torch.randn(B, cfg.teacher_mert_groups, cfg.teacher_mert_dim, generator=g),
        "mert_whitened": torch.randn(B, cfg.mert_dim, generator=g),
        "valid_mert": torch.ones(B, dtype=torch.bool),
        "omar_mix": torch.randn(B, cfg.temporal_k, cfg.teacher_n_groups, cfg.teacher_omar_dim, generator=g),
        "valid_omar_mix": torch.ones(B, dtype=torch.bool),
        "omar_stems": torch.randn(B, 4, cfg.teacher_n_groups, cfg.teacher_omar_dim, generator=g),
        "stem_active": torch.rand(B, cfg.temporal_k, 4, generator=g) * 0.8 + 0.2,
        "valid_omar_stems": torch.ones(B, dtype=torch.bool),
        "dynamics": torch.randn(B, cfg.dynamics_dim, generator=g),
        "valid_dynamics": torch.ones(B, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# Bug 1: TeacherZCAWhitener & TeacherWhitener stride-aliasing
# ---------------------------------------------------------------------------


def test_bug1_whitener_no_stride_aliasing():
    """Exact audit #2 repro: (32768, 3, 16) with group means [+1, 0, -1] must fit mean ~0.0, not +1.0."""
    rng = np.random.default_rng(42)
    N, G, D = 32_768, 3, 16
    x = rng.normal(0.0, 0.05, size=(N, G, D)).astype(np.float32)
    x[:, 0, :] += 1.0
    x[:, 1, :] += 0.0
    x[:, 2, :] += -1.0

    w = TeacherZCAWhitener(mode="zca", max_fit_samples=32_768, drop_pc1=False)
    w.fit_key("mert_groups", x)
    fitted_mean = w.stats["mert_groups"]["mean"]
    assert float(np.abs(fitted_mean).max()) < 0.02, (
        f"Stride-aliasing bug! Expected fitted mean ~0.0 across all 3 groups, got {fitted_mean[:4]}"
    )

    # Also verify 4D (N, K, G, D) where stride divides K*G
    x4 = rng.normal(0.0, 0.05, size=(4096, 6, 3, 8)).astype(np.float32)
    offsets = np.linspace(-1.5, 1.5, 18, dtype=np.float32).reshape(1, 6, 3, 1)
    x4 = x4 + offsets
    w4 = TeacherZCAWhitener(mode="zca", max_fit_samples=4096, drop_pc1=False)
    w4.fit_key("omar_mix", x4)
    assert float(np.abs(w4.stats["omar_mix"]["mean"]).max()) < 0.03

    # Verify scripts/w3_teacher_worker.py TeacherWhitener SVD subsample has zero stride-3 aliasing
    N2 = 16_384
    x_svd = np.zeros((N2, 3, 16), dtype=np.float32)
    # Group 0 varies only along dim 0 (std 1.0); groups 1 & 2 vary strongly along dim 1 (std 10.0)
    x_svd[:, 0, 0] = rng.normal(0.0, 1.0, size=N2).astype(np.float32)
    x_svd[:, 0, 2] = 0.5  # ensure norm > 1e-6
    x_svd[:, 1, 1] = rng.normal(0.0, 10.0, size=N2).astype(np.float32)
    x_svd[:, 1, 2] = 0.5
    x_svd[:, 2, 1] = rng.normal(0.0, 10.0, size=N2).astype(np.float32)
    x_svd[:, 2, 2] = 0.5
    tw = TeacherWhitener(drop_pc1=True)
    tw.fit_key("mert_groups", x_svd)
    pc1 = tw.stats["mert_groups"]["pc1"]
    assert abs(float(pc1[1])) > 0.99, (
        f"TeacherWhitener SVD stride-aliased to group 0! Expected |pc1[1]| > 0.99, got {pc1[:4]}"
    )


# ---------------------------------------------------------------------------
# Bug 2: Hard-clamped log_vars zero-gradient deadlock + v2.1 state_dict compat
# ---------------------------------------------------------------------------


def test_bug2_log_vars_smooth_bounded_no_deadlock_and_v21_compat():
    """Verify non-zero recovery gradients at extreme raw log_vars (-5.0, +5.0) and strict v2.1 load."""
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss(log_var_bounds=(-0.5, 0.7)).train()
    feats = torch.randn(4, 240, 96)
    aux = torch.rand(4, 96, 4)
    tgts = _make_full_targets(cfg, 4, seed=13)

    for extreme_val in (-5.0, 5.0):
        with torch.no_grad():
            for k in crit.TEACHER_KEYS:
                crit.log_vars[k].fill_(extreme_val)
        model.zero_grad(set_to_none=True)
        crit.zero_grad(set_to_none=True)
        out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=False)
        loss, _ = crit(out, tgts, return_metrics=True)
        loss.backward()
        for k in crit.TEACHER_KEYS:
            lv = float(crit.bounded_log_var(k).item())
            assert -0.5 <= lv <= 0.7, f"bounded_log_var({k})={lv} out of bounds"
            g = crit.log_vars[k].grad
            assert g is not None and torch.isfinite(g).all(), f"missing/non-finite grad for {k} at {extreme_val}"
            assert abs(float(g.item())) > 0.0, f"zero-gradient deadlock for log_vars[{k}] at raw={extreme_val}"
            if extreme_val > 0.0:
                # At +5.0, eff_w hits floor while 0.5*prior_w*lv pushes raw back down -> grad > 0
                assert float(g.item()) > 0.0, f"expected positive recovery grad at +5.0 for {k}, got {g.item()}"

    # Safe v2.1 state-dict loading (only legacy 5 disp_ema buffers present, strict=True)
    v21_state = {
        k: v.clone()
        for k, v in crit.state_dict().items()
        if k not in ("disp_ema_clap2_mid", "disp_ema_mert_ep", "disp_ema_mert_groups")
    }
    v21_state["disp_ema_clap2"] = torch.tensor(0.77, dtype=torch.float32)
    v21_state["disp_ema_mert"] = torch.tensor(0.66, dtype=torch.float32)
    v21_state["log_vars.mulan"] = torch.tensor(1.5, dtype=torch.float32)
    crit_loaded = EncoderV2Stage1Loss(log_var_bounds=(-0.5, 0.7))
    crit_loaded.load_state_dict(v21_state, strict=True)
    assert math.isclose(float(crit_loaded.disp_ema_clap2_mid.item()), 0.77, rel_tol=1e-5)
    assert math.isclose(float(crit_loaded.disp_ema_mert_ep.item()), 0.66, rel_tol=1e-5)
    assert math.isclose(float(crit_loaded.disp_ema_mert_groups.item()), 0.66, rel_tol=1e-5)
    assert -0.5 <= float(crit_loaded.bounded_log_var("mulan").item()) <= 0.7


# ---------------------------------------------------------------------------
# Bug 3: Stage1LoudnessEQAugment DC shift, dynamics[12:16] mask, mono downmix
# ---------------------------------------------------------------------------


def test_bug3_stage1_aug_no_post_ln_dc_shift_spectral_dynamics_mask_and_mono_downmix():
    """Verify: (a) no artificial post-LN DC shift on loudness gain, (b) dynamics[12:16] masked on EQ/noise/codec, (c) mono downmix."""
    # (a) Confirm real +6 dB waveform gain leaves StereoMultiResFrontend mid_mel invariant (~1e-6, NOT 0.24)
    fe = StereoMultiResFrontend(contiguous_energy_bands=True).eval()
    g = torch.Generator().manual_seed(7)
    wav = torch.randn(2, 2, 24_000, generator=g) * 0.1
    with torch.no_grad():
        f_ref, a_ref = fe(wav)
        f_6db, a_6db = fe(wav * (10.0 ** (6.0 / 20.0)))
    assert float((f_6db[:, 0:96, :] - f_ref[:, 0:96, :]).abs().max().item()) < 1e-4

    # Pure loudness aug in Stage1LoudnessEQAugment must NOT add artificial DC shift to mid_mel/side_mel/cqt/e0/band
    aug_loud = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(
            p_loudness=1.0,
            loudness_jitter_db=(6.0, 6.0),
            p_eq_tilt=0.0,
            p_mono_fold=0.0,
            p_stereo_jitter=0.0,
            p_noise=0.0,
            p_10s_tile=0.0,
        )
    ).train()
    f_l, a_l, t_l, lm = aug_loud(f_ref, a_ref, {"valid_dynamics": torch.ones(2, dtype=torch.bool)})
    assert bool(lm.all().item())
    assert float((f_l[:, 0:96, :] - f_ref[:, 0:96, :]).abs().max().item()) == 0.0
    assert float((f_l[:, 96:144, :] - f_ref[:, 96:144, :]).abs().max().item()) == 0.0
    assert float((f_l[:, 144:228, :] - f_ref[:, 144:228, :]).abs().max().item()) == 0.0
    assert float((f_l[:, 228:231, :] - f_ref[:, 228:231, :]).abs().max().item()) == 0.0
    assert float((f_l[:, 233:237, :] - f_ref[:, 233:237, :]).abs().max().item()) == 0.0
    expected_a0_shift = 6.0 * (2.302585093 / 200.0)
    assert math.isclose(float((a_l[:, :, 0] - a_ref[:, :, 0]).mean().item()), expected_a0_shift, rel_tol=1e-4)
    assert t_l is not None and not bool(t_l["valid_dynamics"].any().item())

    # Same no-DC-shift invariant in w3_train_worker.apply_spectral_mastering_aug_with_mask
    f_w, a_w, lm_w = apply_spectral_mastering_aug_with_mask(
        f_ref,
        a_ref,
        cfg=SpectralMasteringAugConfig(
            p_loudness_limiter=1.0,
            loudness_db_range=(6.0, 6.0),
            p_eq_tilt=0.0,
            p_stereo_jitter=0.0,
            p_mono_fold=0.0,
            p_noise=0.0,
        ),
        generator=torch.Generator().manual_seed(3),
    )
    assert bool(lm_w.all().item())
    assert float((f_w[:, 0:96, :] - f_ref[:, 0:96, :]).abs().max().item()) == 0.0
    assert float((f_w[:, 144:228, :] - f_ref[:, 144:228, :]).abs().max().item()) == 0.0
    assert math.isclose(float((a_w[:, :, 0] - a_ref[:, :, 0]).mean().item()), expected_a0_shift, rel_tol=1e-4)

    # (b) Mask dynamics[12:16] whenever EQ / noise / codec fires, keeping dynamics[0:12] active when loudness is off
    for aug_cfg in (
        Stage1LoudnessEQAugConfig(p_loudness=0.0, p_eq_tilt=1.0, p_mono_fold=0.0, p_stereo_jitter=0.0, p_noise=0.0),
        Stage1LoudnessEQAugConfig(p_loudness=0.0, p_eq_tilt=0.0, p_mono_fold=0.0, p_stereo_jitter=0.0, p_noise=1.0, noise_std=0.03),
    ):
        aug_sp = Stage1LoudnessEQAugment(aug_cfg).train()
        _, _, t_sp, lm_sp = aug_sp(f_ref, a_ref, {"valid_dynamics": torch.ones(2, dtype=torch.bool)})
        assert not bool(lm_sp.any().item())
        assert t_sp is not None
        assert bool(t_sp["valid_dynamics"].all().item())
        assert not bool(t_sp["valid_dynamics_spectral"].any().item())

        # Verify EncoderV2Stage1Loss zeroes gradients strictly on dynamics_16[:, 12:16] while keeping 0:12 live
        crit = EncoderV2Stage1Loss(use_uncertainty_weighting=False, dispersive_weight=0.0).eval()
        dyn_pred = torch.randn(2, 16, requires_grad=True)
        out_min = {
            "stream_teacher_groups": torch.zeros(2, 5, 6, 3, 16),
            "stream_teacher": torch.zeros(2, 5, 6, 16),
            "stream_compact": torch.zeros(2, 5, 6, 16),
            "dynamics_16": dyn_pred,
        }
        tgt_min = {
            "dynamics": torch.randn(2, 16) + 2.0,
            "valid_dynamics": t_sp["valid_dynamics"],
            "valid_dynamics_spectral": t_sp["valid_dynamics_spectral"],
        }
        loss_d, _ = crit(out_min, tgt_min, return_metrics=False)
        loss_d.backward()
        assert dyn_pred.grad is not None
        assert float(dyn_pred.grad[:, 12:16].abs().max().item()) == 0.0
        assert float(dyn_pred.grad[:, 0:12].abs().max().item()) > 1e-4

    # Waveform codec / EQ aug masks valid_dynamics_spectral via apply_stage1_waveform_augs
    w_aug = CommercialMasteringAugmentor(
        CommercialMasteringAugConfig(p_loudness_limiter=0.0, p_eq_tilt=0.0, p_codec=1.0, p_stereo_jitter=0.0, p_mono_fold=0.0),
        seed=5,
    )
    _, t_wav, lm_wav = apply_stage1_waveform_augs(wav, {"valid_dynamics": torch.ones(2, dtype=torch.bool)}, w_aug)
    assert not bool(lm_wav.any().item())
    assert bool(t_wav["valid_dynamics"].all().item())
    assert not bool(t_wav["valid_dynamics_spectral"].any().item())

    # Frontend helper also masks valid_dynamics_spectral on EQ/noise
    _, _, t_fe, lm_fe = apply_stage1_frontend_augs(
        f_ref,
        a_ref,
        {"valid_dynamics": torch.ones(2, dtype=torch.bool)},
        cfg=SpectralMasteringAugConfig(p_loudness_limiter=0.0, p_eq_tilt=1.0, p_noise=0.0),
        generator=torch.Generator().manual_seed(9),
    )
    assert not bool(lm_fe.any().item())
    assert bool(t_fe["valid_dynamics"].all().item())
    assert not bool(t_fe["valid_dynamics_spectral"].any().item())

    # (c) Mono downmix aug (Audit3 P1-2: p=0.35 default, zeros side_mel + aux_stats[..., 3], re-LayerNorms energy 228:240)
    assert Stage1LoudnessEQAugConfig().p_mono_fold == 0.35
    assert CommercialMasteringAugConfig().p_mono_fold == 0.50
    mono_aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig.mono_only(p_mono_fold=1.0)).train()
    f_m, a_m, t_m, lm_m = mono_aug(f_ref, a_ref, {"valid_dynamics": torch.ones(2, dtype=torch.bool)})
    assert not bool(lm_m.any().item())
    assert float(f_m[:, 96:144, :].abs().max().item()) == 0.0
    assert float((f_m[:, 238, :] - f_m[:, 239, :]).abs().max().item()) < 1e-5
    assert float(f_m[:, 228:240, :].mean(dim=1).abs().max().item()) < 1e-4
    assert float(a_m[:, :, 3].abs().max().item()) == 0.0
    assert t_m is not None and bool(t_m["valid_dynamics"].all().item()) and bool(t_m["valid_dynamics_spectral"].all().item())


# ---------------------------------------------------------------------------
# Bug 4: acoustic_mrl_emb detach, silent stem gating, rel mask, disp_ema
# ---------------------------------------------------------------------------


def test_bug4_mrl_detach_silent_stem_gating_rel_mask_and_disp_ema():
    """Verify MRL detach isolation, silent stem gating, c2/mert rel mask match, and separate disp_ema."""
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    feats = torch.randn(4, 240, 96)
    aux = torch.rand(4, 96, 4)

    # 1. acoustic_mrl_emb loss MUST NOT backprop into serving heads or trunk
    model.zero_grad(set_to_none=True)
    out = model(feats=feats, aux_stats=aux, return_teacher=False, include_cf=False)
    out["acoustic_mrl_emb"].pow(2).mean().backward()
    assert model.acoustic_mrl_head is not None
    for name, p in model.acoustic_mrl_head.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"missing MRL head grad {name}"
    isolated_mods = (
        ("mulan_head", model.mulan_head),
        ("clap2_head", model.clap2_head),
        ("mert_head", model.mert_head),
        ("stream_projs", model.stream_projs),
        ("stem_gate_head", model.stem_gate_head),
        ("layers", model.layers),
        ("early_layers", model.early_layers),
        ("stem", model.stem),
    )
    for mod_name, mod in isolated_mods:
        for pname, p in mod.named_parameters():
            assert p.grad is None, f"acoustic_mrl_emb contaminated {mod_name}.{pname}!"

    # 2. Silent stems gated out of stream_summary + live/frozen CF parity preserved
    sc = torch.randn(2, 5, 6, 16)
    sa = torch.ones(2, 6, 4)
    sa[:, :, 3] = 0.0  # vocals completely silent
    ss1 = _gated_stream_summary(sc, sa)
    sc_mut = sc.clone()
    sc_mut[:, 4] = torch.randn_like(sc_mut[:, 4]) * 100.0
    ss2 = _gated_stream_summary(sc_mut, sa)
    assert float(ss1[:, 4 * 16 : 5 * 16].abs().max().item()) == 0.0
    assert float((ss1 - ss2).abs().max().item()) == 0.0

    model.eval()
    with torch.no_grad():
        live_out = model(feats=feats, aux_stats=aux, include_cf=True)
        frozen = model.extract_frozen_cf_inputs(feats, aux)
        cached_out = model.forward_cf_from_frozen_features(frozen)
    assert float((live_out["cf_emb"] - cached_out["cf_emb"]).abs().max().item()) < 1e-5

    # 3. mert_rel_vec / c2_rel_vec mask mismatch fixed: invalid row 0 in clap2_mid / mert_ep_alf must NOT enter MRL Gram
    B = 6
    tgts = _make_full_targets(cfg, B, seed=29)
    # Zero out row 0 of clap2_mid and mert_ep_alf while keeping clap2_whitened[0] and mert_whitened[0] valid!
    tgts["clap2_mid"][0].zero_()
    tgts["mert_ep_alf"][0].zero_()
    crit = EncoderV2Stage1Loss(
        use_uncertainty_weighting=False,
        dispersive_weight=0.0,
        acoustic_mrl_weight=1.5,
        acoustic_mrl_dispersive_weight=0.0,
    ).eval()
    model.train()
    out_m = model(feats=torch.randn(B, 240, 96), aux_stats=torch.rand(B, 96, 4), return_teacher=True, include_cf=False)
    ac_var = out_m["acoustic_mrl_emb"].detach().clone().requires_grad_(True)
    out_m_test = {k: v.detach() for k, v in out_m.items()}
    out_m_test["acoustic_mrl_emb"] = ac_var
    loss_m, _ = crit(out_m_test, tgts, return_metrics=False)
    loss_m.backward()
    assert ac_var.grad is not None
    # Row 0 is invalid in c2_rel_ok & mert_rel_ok (5 remaining rows >= 4), so row 0 MUST get exact 0.0 MRL gradient!
    assert float(ac_var.grad[0].abs().max().item()) == 0.0
    assert float(ac_var.grad[1:].abs().max().item()) > 1e-5

    # 4. Separate disp_ema buffers: zero double-mutation per step
    crit_d = EncoderV2Stage1Loss(use_angular_dispersion_norm=True, disp_momentum=1.0).train()
    # Make clap2_mid tightly clustered (low disp ~0.15) and clap2_whitened orthogonal (high disp ~1.0)
    B_d = 6
    tgts_d = _make_full_targets(cfg, B_d, seed=31)
    base_c = torch.randn(1, cfg.teacher_clap2_mid_dim)
    tgts_d["clap2_mid"] = base_c.expand(B_d, -1) + 1e-3 * torch.randn(B_d, cfg.teacher_clap2_mid_dim)
    eye_512 = torch.zeros(B_d, cfg.clap2_dim)
    eye_512[torch.arange(B_d), torch.arange(B_d)] = 1.0
    tgts_d["clap2_whitened"] = eye_512

    base_m = torch.randn(1, cfg.teacher_mert_dim)
    tgts_d["mert_ep_alf"] = base_m.expand(B_d, -1) + 1e-3 * torch.randn(B_d, cfg.teacher_mert_dim)
    eye_m = torch.zeros(B_d, cfg.mert_dim)
    eye_m[torch.arange(B_d), torch.arange(B_d)] = 1.0
    tgts_d["mert_whitened"] = eye_m

    out_d = model(feats=torch.randn(B_d, 240, 96), aux_stats=torch.rand(B_d, 96, 4), return_teacher=True, include_cf=False)
    crit_d(out_d, tgts_d, return_metrics=False)
    assert float(crit_d.disp_ema_clap2_mid.item()) < 0.20
    assert float(crit_d.disp_ema_clap2.item()) > 0.95
    assert float(crit_d.disp_ema_mert_ep.item()) < 0.20
    assert float(crit_d.disp_ema_mert.item()) > 0.95

    # 5. ZCA-compatible dispersive loss defaults
    assert EncoderV2Stage1Loss().acoustic_mrl_dispersive_weight == 0.0
    v22_tcfg = TrainV2Config.v22_defaults()
    assert v22_tcfg.dispersive_weight <= 0.01
    assert v22_tcfg.mulan_dispersive_weight == 0.0
    assert v22_tcfg.clap2_dispersive_weight == 0.0
    assert v22_tcfg.acoustic_mrl_dispersive_weight == 0.0


# ---------------------------------------------------------------------------
# Bug 5: DiffV2Attention shared dropout mask, SubLN, v2.1 compat, 0 graph breaks
# ---------------------------------------------------------------------------


def test_bug5_diffv2_attention_shared_dropout_subln_v21_compat_and_dynamo():
    """Verify exact common-mode cancellation in train mode, SubLN, v2.1 strict load, and 0 Dynamo graph breaks."""
    from eigenrhythm.encoder_v1.model import _build_rope_cache

    cos, sin = _build_rope_cache(64, 16)
    x = torch.randn(3, 32, 64)

    for use_subln in (False, True):
        attn = DiffV2Attention(d_model=64, n_heads=4, dropout=0.25, use_qk_norm=True, use_subln=use_subln).train()
        with torch.no_grad():
            # Force q1 == q2, k1 == k2, lam == 1.0 -> differential output MUST cancel to 0 even with dropout=0.25!
            w_q1, _ = attn.q_proj.weight.chunk(2, dim=0)
            b_q1, _ = attn.q_proj.bias.chunk(2, dim=0)
            attn.q_proj.weight.copy_(torch.cat([w_q1, w_q1], dim=0))
            attn.q_proj.bias.copy_(torch.cat([b_q1, b_q1], dim=0))
            w_k1, _ = attn.k_proj.weight.chunk(2, dim=0)
            b_k1, _ = attn.k_proj.bias.chunk(2, dim=0)
            attn.k_proj.weight.copy_(torch.cat([w_k1, w_k1], dim=0))
            attn.k_proj.bias.copy_(torch.cat([b_k1, b_k1], dim=0))
            attn.q2_norm.weight.copy_(attn.q1_norm.weight)
            attn.k2_norm.weight.copy_(attn.k1_norm.weight)
            attn.lambda_proj.weight.zero_()
            attn.lambda_proj.bias.fill_(100.0)  # sigmoid(100) == 1.0
            attn.out_proj.bias.zero_()
        out = attn(x, cos, sin)
        assert float(out.abs().max().item()) < 1e-5, (
            f"Common-mode noise leaked in DiffV2Attention (use_subln={use_subln}): max={out.abs().max().item()}"
        )

        # Verify 0 Dynamo graph breaks
        torch._dynamo.reset()
        exp = torch._dynamo.explain(lambda t: attn(t, cos, sin))(x)
        assert exp.graph_break_count == 0, f"DiffV2Attention(use_subln={use_subln}) graph breaks: {exp.break_reasons}"

    # v2.1 strict=True compat: use_subln=False has 0 subln state_dict keys; v2.2 preset enables SubLN
    cfg_v21 = EncoderV2BaseConfig.base()
    cfg_v22 = EncoderV2BaseConfig.v22_base()
    assert cfg_v21.use_subln is False
    assert cfg_v22.use_subln is True
    m21 = EncoderV2Base(_tiny_v22_cfg(use_subln=False, contiguous_energy_bands=False))
    assert not any("subln" in k for k in m21.state_dict().keys())
    m21_rt = EncoderV2Base(_tiny_v22_cfg(use_subln=False, contiguous_energy_bands=False))
    m21_rt.load_state_dict(m21.state_dict(), strict=True)

    m22 = EncoderV2Base(_tiny_v22_cfg(use_subln=True, contiguous_energy_bands=True)).train()
    assert isinstance(m22.layers[0].attn.subln, RMSNorm)
    # Verify every DiffV2Attention.subln parameter is placed strictly in no_decay (wd=0.0)
    from eigenrhythm.encoder_v2.distill import build_v2_adamw

    opt_s1 = build_v2_adamw(m22, EncoderV2Stage1Loss(), lr=3e-4, weight_decay=0.05, stage="stage1")
    no_decay_ids = {id(p) for g in opt_s1.param_groups if float(g["weight_decay"]) == 0.0 for p in g["params"]}
    subln_params = [(n, p) for n, p in m22.named_parameters() if "subln" in n]
    assert len(subln_params) == int(m22.cfg.n_layers)
    for n, p in subln_params:
        assert id(p) in no_decay_ids, f"SubLN parameter {n} was not placed in no_decay!"
    torch._dynamo.reset()
    exp_m22 = torch._dynamo.explain(lambda f, a: m22(feats=f, aux_stats=a, return_teacher=True, include_cf=False)["mulan_emb"])(
        torch.randn(2, 240, 96), torch.rand(2, 96, 4)
    )
    assert exp_m22.graph_break_count == 0, f"v2.2 model forward graph breaks: {exp_m22.break_reasons}"


# ---------------------------------------------------------------------------
# Bug 6: frontend.py 2500-4000 Hz gap closed + Stage-1 tail regularization
# ---------------------------------------------------------------------------


def test_bug6_frontend_2500_4000hz_gap_closed_and_tail_regularization():
    """Verify 2500-4000 Hz 4-band coverage (PyTorch + PocketFFT parity), v2.1 compat, and Stage-1 tail aug."""
    fe_legacy = StereoMultiResFrontend(contiguous_energy_bands=False).eval()
    fe_contig = StereoMultiResFrontend(contiguous_energy_bands=True).eval()

    n_bins = fe_contig.n_fft // 2 + 1
    freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, n_bins)
    band_mat_leg = fe_legacy.mid_proj_fb[:, 180:184]
    band_mat_new = fe_contig.mid_proj_fb[:, 180:184]

    # Legacy had a blind gap in (2500, 4000) Hz; contiguous covers 100% of [20, nyq] with zero gap & zero overlap
    gap_mask = (freqs > 2500.0) & (freqs < 4000.0)
    assert int((band_mat_leg[gap_mask] > 0).sum().item()) == 0
    in_range = freqs >= 20.0
    counts = (band_mat_new[in_range] > 0).sum(dim=1)
    assert bool((counts == 1).all().item()), "Contiguous 4-band masks must partition [20 Hz, nyq] with 0 gap/overlap"

    # Pure 3200 Hz tone must register strongly in band 2 under contiguous_energy_bands=True
    t = torch.arange(24_000, dtype=torch.float32) / float(SAMPLE_RATE)
    tone = 0.25 * torch.sin(2.0 * math.pi * 3200.0 * t).unsqueeze(0).expand(1, 2, -1)
    with torch.no_grad():
        mid_pwr, _ = fe_contig._fused_stereo_stft_power(tone[:, 0], torch.zeros_like(tone[:, 0]))
        band_e_leg = torch.matmul(mid_pwr, band_mat_leg)
        band_e_new = torch.matmul(mid_pwr, band_mat_new)
    assert float(band_e_new[:, :, 2].mean().item()) > 100.0 * float(band_e_leg[:, :, 2].mean().item() + 1e-9)

    # Exact PyTorch vs PocketFFT NumPy parity for contiguous_energy_bands=True
    rng_wav = torch.randn(2, 2, 24_000, generator=torch.Generator().manual_seed(17)) * 0.1
    with torch.no_grad():
        f_pt, a_pt = fe_contig(rng_wav)
    f_np, a_np = extract_stft_features_numpy(rng_wav.numpy(), contiguous_energy_bands=True)
    cos_f = float(torch.nn.functional.cosine_similarity(f_pt.flatten(), torch.from_numpy(f_np).flatten(), dim=0).item())
    cos_a = float(torch.nn.functional.cosine_similarity(a_pt.flatten(), torch.from_numpy(a_np).flatten(), dim=0).item())
    assert cos_f > 0.99999 and cos_a > 0.99999

    # Version gating: v2.1 keeps legacy bands, v2.2 enables contiguous bands
    assert EncoderV2BaseConfig.base().contiguous_energy_bands is False
    assert EncoderV2BaseConfig.v22_base().contiguous_energy_bands is True

    # Stage-1 tail regularization defaults & compiled Stage1ForwardLossModule tail execution (0 graph breaks)
    tcfg22 = TrainV2Config.v22_defaults()
    assert 0.0 < tcfg22.unmasked_tail_frac <= 0.10
    assert tcfg22.tail_mono_fold_prob == 0.50
    assert tcfg22.tail_spec_aug is True
    # CLI --version v2.2 without explicit --unmasked-tail-frac must preserve v22_defaults()
    cli_cfg = _train_cfg_from_args(parse_args(["--version", "v2.2"]))
    assert cli_cfg.unmasked_tail_frac == tcfg22.unmasked_tail_frac
    assert cli_cfg.tail_mono_fold_prob == 0.50
    assert cli_cfg.tail_spec_aug is True

    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss().train()
    main_aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()).train()
    tail_aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig.mono_only(p_mono_fold=0.50)).train()
    main_sa = FeatureSpecAugment(SpecAugmentConfig()).train()
    tail_sa = FeatureSpecAugment(
        SpecAugmentConfig(p_apply=0.50, n_freq_masks=1, max_freq_width=8, n_time_masks=1, max_time_width=48)
    ).train()
    s1_mod = Stage1ForwardLossModule(
        model, crit, input_aug=main_aug, spec_aug=main_sa, tail_input_aug=tail_aug, tail_spec_aug=tail_sa
    )
    feats = torch.randn(4, 240, 96)
    aux = torch.rand(4, 96, 4)
    tgts = _make_full_targets(cfg, 4, seed=41)
    torch._dynamo.reset()
    exp_tail = torch._dynamo.explain(
        lambda f, a, t: s1_mod(f, a, t, apply_input_aug=True, apply_spec_aug=True, in_tail=True)
    )(feats, aux, tgts)
    assert exp_tail.graph_break_count == 0, f"Stage1ForwardLossModule(in_tail=True) graph breaks: {exp_tail.break_reasons}"
