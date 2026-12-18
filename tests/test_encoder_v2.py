"""CPU-only unit tests for `encoder_v2.2` (`#596`) upgrades & `v2.1` backwards compatibility.

Covers:
  1. Legacy `v2.1` checkpoint (`stage2_final.pt`) `strict=True` load & parity.
  2. `v2.2` Stage-1 forward/backward finite in `fp32` and `bf16` (`include_cf=False` and `True`),
     plus `4M-8M` CF side-adapter parameter budget check at full `v22_base()` scale.
  3. All-4 teacher ZCA whitener + oblique loudness-PC removal (`|corr(emb, mix_db)| < 1e-5`
     on synthetic linear loudness confound; safe on rank-deficient, constant `mix_db`, and `NaN`).
  4. Input loudness & spectral-tilt EQ jitter + zero unjittered loudness leak through `aux_stats`
     into trunk representations + trunk-isolated `dynamics_16` gradients + branchless hygiene.
  5. Exact `0.0` acoustic head drift, `S1 vs S2` trunk invariance (`CKA == 1.0`), and zero non-CF
     gradients in Stage-2 with `cf_side_adapter=True` (both `fp32` and `bf16`).
  6. Frozen-trunk Stage-2 feature cache exact parity (`<= 1e-5` fp32 / `<= 1e-2` bf16) against
     live `model(feats, aux, include_cf=True)` and end-to-end cached Stage-2 training (`cpu`/`mmap`).
  7. Stage-1 `ema_state` loading into Stage-2 (matches `ema_state`, NOT raw `model_state`) and
     `CFOnlyModelEMA` bit-exact acoustic head preservation.
  8. `acoustic_mrl_emb` head shape/normalization/MRL loss + `v2_suite.py` extraction compatibility.
  9. Stage-2 held-out CF val split strict track/artist disjointness + `evaluate_stage2_cf_val` +
     `v2.2` Colab runner namespace isolation (`wave3_v22_checkpoints/`).
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from eigenrhythm.bench.v2_suite import (
    build_encoder_views,
    extract_catalog_embeddings_torch,
    load_encoder_checkpoint,
    verify_stage1_vs_stage2_non_forgetting,
)
from eigenrhythm.encoder_v2.distill import (
    ALL4_WHITENED_TEACHER_KEYS,
    CFOnlyModelEMA,
    EncoderV2Stage1Loss,
    EncoderV2Stage2Loss,
    FeatureSpecAugment,
    Stage1ForwardLossModule,
    Stage1LoudnessEQAugConfig,
    Stage1LoudnessEQAugment,
    Stage2CachedForwardLossModule,
    TeacherZCAWhitener,
    UnwrappedModelEMA,
    build_cosine_scheduler,
    build_v2_adamw,
    load_v2_checkpoint,
    save_v2_checkpoint,
    stage1_v2_train_step,
    stage2_v2_cached_train_step,
    stage2_v2_train_step,
)
from eigenrhythm.encoder_v2.model import (
    ONNX_V22_OUTPUT_NAMES,
    ONNX_V2_OUTPUT_NAMES,
    EncoderV2Base,
    EncoderV2BaseConfig,
    Stage2GatedCFSideAdapter,
    build_encoder_v22_base,
    build_encoder_v2_base,
)
from scripts.train_encoder_v2_colab import (
    TrainColabConfig,
    _build_remote_train_script,
    run_train_colab,
)
from scripts.w3_teacher_worker import ZeroLeakageViolationError, save_teacher_shard
from scripts.w3_train_worker import (
    WHITENED_TEACHER_KEYS_V22,
    AlignedStage2CFDataset,
    CachedStage2PairDataset,
    PreflightConfig,
    estimate_stage1_peak_vram_gb,
    push_checkpoint_to_hf,
    select_optimal_batch_size,
    validate_hf_ckpt_prefix,
    ShmOpusCache,
    TrainV2Config,
    Wave3TeacherShardIndex,
    apply_teacher_whitener_torch,
    evaluate_stage2_cf_val,
    extract_stage2_frozen_trunk_cache,
    fit_stage1_teacher_whitener,
    run_production_training,
    split_stage2_cf_train_val,
    verify_stage2_acoustic_invariance,
)


def _tiny_v22_cfg(
    *,
    with_acoustic_mrl_head: bool = True,
    cf_side_adapter: bool = True,
    isolate_dynamics_trunk: bool = True,
    with_teacher_heads: bool = True,
    chunk_samples: int = 48_000,
) -> EncoderV2BaseConfig:
    """Fast CPU-test `v2.2` config exercising exact `EncoderV2Base` codepaths."""
    return EncoderV2BaseConfig(
        tier="base",
        arch_version="v2.2-w3-base",
        chunk_samples=chunk_samples,
        d_model=64,
        n_early_layers=1,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=128,
        early_ffn_dim=128,
        stem_c2d=8,
        stem_c_aux=16,
        readout_heads=4,
        use_qk_norm=True,
        drop_ratio=0.40,
        compact_dim=32,
        mulan_dim=64,
        clap2_dim=64,
        mert_dim=64,
        cf_dim=256,
        cf_adapter_layers=1,
        cf_adapter_rank=16,
        with_acoustic_mrl_head=with_acoustic_mrl_head,
        acoustic_mrl_dim=256,
        cf_side_adapter=cf_side_adapter,
        cf_side_adapter_layers=4,
        cf_side_adapter_dim=48,
        cf_side_adapter_ffn_dim=96,
        cf_side_adapter_fusion_dim=64,
        cf_side_temporal_stride=4,
        isolate_dynamics_trunk=isolate_dynamics_trunk,
        teacher_omar_dim=64,
        teacher_mert_dim=64,
        teacher_clap2_mid_dim=64,
        svd_dim=32,
        dropout=0.0,
        with_teacher_heads=with_teacher_heads,
    )


def _make_targets(cfg: EncoderV2BaseConfig, B: int, seed: int = 13) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "mulan": torch.randn(B, cfg.mulan_dim, generator=g),
        "clap2_mid": torch.randn(B, cfg.teacher_clap2_mid_dim, generator=g),
        "clap2": torch.randn(B, cfg.clap2_dim, generator=g),
        "mert_ep_alf": torch.randn(B, cfg.teacher_mert_dim, generator=g),
        "mert_groups": torch.randn(B, cfg.teacher_mert_groups, cfg.teacher_mert_dim, generator=g),
        "omar_mix_k": torch.randn(B, cfg.temporal_k, cfg.teacher_omar_dim, generator=g),
        "omar_mix_g": torch.randn(B, cfg.teacher_n_groups, cfg.teacher_omar_dim, generator=g),
        "omar_stems": torch.randn(B, 4, cfg.teacher_omar_dim, generator=g),
        "stem_active": torch.rand(B, cfg.temporal_k, 4, generator=g),
        "dynamics": torch.randn(B, cfg.dynamics_dim, generator=g),
        "valid_mulan": torch.ones(B, dtype=torch.bool),
        "valid_clap2": torch.ones(B, dtype=torch.bool),
        "valid_mert": torch.ones(B, dtype=torch.bool),
        "valid_omar_mix": torch.ones(B, dtype=torch.bool),
        "valid_omar_stems": torch.ones(B, dtype=torch.bool),
        "stem_valid_mask": torch.ones(B, 4, dtype=torch.bool),
        "valid_dynamics": torch.ones(B, dtype=torch.bool),
    }


def _make_synthetic_audio_tar(tmp_path: Path, stems: list[str], *, seconds: float = 2.0, sr: int = 24_000) -> Path:
    tar_path = tmp_path / "audio_00.tar"
    n_samples = int(seconds * sr)
    t = np.linspace(0.0, seconds, n_samples, endpoint=False, dtype=np.float32)
    with tarfile.open(tar_path, "w") as tf:
        for i, st in enumerate(stems):
            freq = 180.0 + 35.0 * (i % 11)
            wav = np.stack([0.15 * np.sin(2.0 * np.pi * freq * t), 0.12 * np.cos(2.0 * np.pi * (freq * 1.25) * t)], axis=1)
            wav_p = tmp_path / f"{st}.wav"
            sf.write(str(wav_p), wav, sr, subtype="PCM_16")
            tf.add(wav_p, arcname=f"{st}.wav")
            wav_p.unlink()
    return tar_path


def _resolve_local_v21_ckpt() -> Path | None:
    candidates = [
        Path("data/wave3_v2_checkpoints/stage2_final.pt"),
        Path("/home/q/Development/Projects/music-discovery/data/wave3_v2_checkpoints/stage2_final.pt"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# 1. Legacy v2.1 Checkpoint Strict-Load & Parity
# ---------------------------------------------------------------------------


def test_v21_legacy_checkpoint_strict_load_and_parity():
    ckpt_path = _resolve_local_v21_ckpt()
    if ckpt_path is None:
        pytest.skip("Local data/wave3_v2_checkpoints/stage2_final.pt not present")

    # 1. Load with v2_suite auto-loader (strict=True, no teacher heads)
    model_serv, meta = load_encoder_checkpoint(ckpt_path, device="cpu", with_teacher_heads=False)
    assert isinstance(model_serv, EncoderV2Base)
    assert meta["family"] == "encoder_v2"
    assert model_serv.cfg.with_acoustic_mrl_head is False
    assert model_serv.cfg.cf_side_adapter is False
    assert model_serv.cfg.isolate_dynamics_trunk is False
    assert model_serv.acoustic_mrl_head is None

    # 2. Load raw state_dict directly with strict=True on default v2.1 config (with_teacher_heads=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_from_ckpt = EncoderV2BaseConfig.from_dict(ckpt["cfg"])
    model_full = EncoderV2Base(cfg_from_ckpt).eval()
    model_full.load_state_dict(ckpt["model_state"], strict=True)

    # 3. Verify bit-for-bit forward parity between full checkpoint and serving loader on deterministic input
    g = torch.Generator().manual_seed(7)
    feats = torch.randn(1, 240, 144, generator=g)
    aux = torch.randn(1, 144, 4, generator=g)
    with torch.no_grad():
        out_full = model_full.forward_features(feats, aux, return_teacher=False, include_cf=True)
        out_serv = model_serv.forward_features(feats, aux, return_teacher=False, include_cf=True)
    assert "acoustic_mrl_emb" not in out_full
    for k in ONNX_V2_OUTPUT_NAMES:
        assert k in out_full and torch.isfinite(out_full[k]).all()
        diff = float((out_full[k] - out_serv[k]).abs().max().item())
        assert diff == 0.0, f"Parity mismatch on {k}: {diff}"


# ---------------------------------------------------------------------------
# 2. v2.2 Base Budget & Stage-1 Forward/Backward Finite in fp32 & bf16
# ---------------------------------------------------------------------------


def test_v22_base_param_budget_and_config_preset():
    m21 = build_encoder_v2_base()
    m22 = build_encoder_v22_base()
    c21 = m21.count_parameters()
    c22 = m22.count_parameters()

    assert 115_000_000 <= c21["serving"] <= 135_000_000
    assert 115_000_000 <= c22["serving"] <= 135_000_000
    assert c22["frontend"] == 0
    # Higher-capacity Stage-2 CF side-adapter strictly in 4M-8M range
    assert 4_000_000 <= c22["cf_branch_serving"] <= 8_000_000, f"Unexpected cf_side_adapter params: {c22}"
    assert isinstance(m22.cf_branch, Stage2GatedCFSideAdapter)
    assert m22.acoustic_mrl_head is not None
    assert m22.cfg.arch_version == "v2.2-w3-base"
    # Round-trip to_dict / from_dict
    cfg_rt = EncoderV2BaseConfig.from_dict(m22.cfg.to_dict())
    assert cfg_rt == m22.cfg


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("include_cf", [False, True])
def test_v22_stage1_forward_backward_finite(dtype: torch.dtype, include_cf: bool):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit = EncoderV2Stage1Loss(
        dispersive_weight=0.05,
        mulan_dispersive_weight=0.08,
        clap2_dispersive_weight=0.06,
        acoustic_mrl_weight=1.5,
    )
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    targets = _make_targets(cfg, B=4, seed=21)

    with torch.amp.autocast(device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=include_cf)
        loss, metrics = crit(out, targets, return_metrics=True)
        if include_cf:
            loss = loss + 0.05 * out["cf_emb"].float().square().mean()

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert ("cf_emb" in out) is include_cf
    assert "acoustic_mrl_emb" in out and out["acoustic_mrl_emb"].shape == (4, 256)
    assert "loss_acoustic_mrl" in metrics and "loss_dispersive_mulan" in metrics and "loss_dispersive_clap2" in metrics
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output {k}"

    loss.backward()
    # Trunk params get finite gradients
    for name, p in model.layers.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad trunk grad {name}"
    # Acoustic MRL head gets finite gradients
    for name, p in model.acoustic_mrl_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad acoustic_mrl grad {name}"
    # When include_cf=False, CF side-adapter is completely skipped (zero grad / overhead)
    for name, p in model.cf_branch.named_parameters():
        if not include_cf:
            assert p.grad is None, f"CF param {name} should not receive grad when include_cf=False"
        elif "svd_head" not in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad CF grad {name}"


# ---------------------------------------------------------------------------
# 3. All-4 Teacher ZCA Whitener + Oblique Loudness-PC Removal
# ---------------------------------------------------------------------------


def test_teacher_zca_whitener_oblique_loudness_removal_and_edge_cases(tmp_path: Path):
    rng = np.random.default_rng(42)
    N, D = 512, 32

    # Build synthetic clean embeddings strictly orthogonal to centered mix_db + strong linear loudness confound
    mix_db = rng.normal(-10.0, 4.0, size=N).astype(np.float64)
    l_c = mix_db - mix_db.mean()
    x_clean = rng.normal(0.0, 1.0, size=(N, D))
    # Remove finite-sample correlation between x_clean and mix_db so confound is purely linear
    x_clean = x_clean - np.outer(l_c, (x_clean.T @ l_c) / np.dot(l_c, l_c))
    # Add anisotropic cone mean + correlated covariance + strong loudness vector v * l_c
    mean_cone = rng.normal(2.5, 0.5, size=(1, D))
    loud_vec = rng.normal(0.0, 1.5, size=(D,))
    x_confounded = (mean_cone + x_clean + np.outer(l_c, loud_vec)).astype(np.float32)

    # Confirm strong initial loudness correlation (> 0.85)
    raw_corrs = [abs(float(np.corrcoef(x_confounded[:, j], mix_db)[0, 1])) for j in range(D)]
    assert max(raw_corrs) > 0.85

    w = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True, drop_pc1=False, zca_eps_ratio=0.05)
    w.fit_key("mulan", x_confounded, loudness=mix_db)

    # Pre-L2-norm correlation with mix_db MUST be ~0 (< 1e-5) across every single dimension!
    y_pre = w.transform_key("mulan", x_confounded, normalize=False)
    assert np.isfinite(y_pre).all()
    pre_corrs = [
        abs(float(np.corrcoef(y_pre[:, j], mix_db)[0, 1]))
        for j in range(D)
        if np.std(y_pre[:, j]) > 1e-6
    ]
    assert max(pre_corrs) < 1e-5, f"Oblique loudness residual too high: {max(pre_corrs)}"

    # Post-L2-norm embeddings are unit-norm, isotropic (low mean pair cos), and low loudness corr
    y_norm = w.transform_key("mulan", x_confounded, normalize=True)
    np.testing.assert_allclose(np.linalg.norm(y_norm, axis=-1), 1.0, atol=1e-5)
    pair_cos = float(((y_norm @ y_norm.T).sum() - N) / (N * (N - 1)))
    assert abs(pair_cos) < 0.05
    post_corrs = [abs(float(np.corrcoef(y_norm[:, j], mix_db)[0, 1])) for j in range(D)]
    assert max(post_corrs) < 0.08

    # Torch vs Numpy parity + save/load round-trip
    t_out = w.transform_tensor("mulan", torch.from_numpy(x_confounded), normalize=True)
    np.testing.assert_allclose(t_out.numpy(), y_norm, atol=1e-5)
    wp = w.save(tmp_path / "zca_whitener.npz")
    w_rt = TeacherZCAWhitener.load(wp)
    np.testing.assert_allclose(w_rt.transform_key("mulan", x_confounded), y_norm, atol=1e-5)

    # Edge cases: rank-deficient, constant mix_db, NaN/Inf embeddings, NaN mix_db, zero rows
    x_rank2 = (rng.normal(size=(64, 2)) @ rng.normal(size=(2, D))).astype(np.float32)
    x_rank2[0, :] = np.nan
    x_rank2[1, :] = np.inf
    x_rank2[2, :] = 0.0
    const_mix = np.full((64,), -14.0, dtype=np.float32)
    nan_mix = np.full((64,), np.nan, dtype=np.float32)
    for key_name, l_vec in (("rank_const", const_mix), ("rank_nan", nan_mix)):
        w_edge = TeacherZCAWhitener(mode="zca", remove_loudness_pc=True)
        w_edge.fit_key(key_name, x_rank2, loudness=l_vec)
        out_edge = w_edge.transform_key(key_name, x_rank2)
        assert np.isfinite(out_edge).all()
        assert np.all(out_edge[0] == 0.0) and np.all(out_edge[1] == 0.0) and np.all(out_edge[2] == 0.0)
        np.testing.assert_allclose(np.linalg.norm(out_edge[3:], axis=-1), 1.0, atol=1e-4)


def test_all4_teacher_whitener_fit_zero_leakage(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    stems = [f"s_{i:03d}" for i in range(20)]
    tgts = _make_targets(cfg, B=20, seed=5)
    emb_np = {k: v.numpy() for k, v in tgts.items() if not k.startswith("valid_") and k != "stem_valid_mask"}
    mask_np = {k: v.numpy() for k, v in tgts.items() if k.startswith("valid_") or k == "stem_valid_mask"}
    save_teacher_shard(tmp_path, 0, track_ids=stems, stems=stems, packs=["wave3_pack"] * 20, embeddings=emb_np, masks=mask_np)
    idx = Wave3TeacherShardIndex(tmp_path)

    tr_ids = list(range(16))
    va_ids = list(range(16, 20))
    with pytest.raises(ZeroLeakageViolationError):
        fit_stage1_teacher_whitener(idx, tr_ids, val_indices=[tr_ids[0]], keys=WHITENED_TEACHER_KEYS_V22, whitener_mode="zca", remove_loudness_pc=True)

    w = fit_stage1_teacher_whitener(
        idx,
        tr_ids,
        val_indices=va_ids,
        keys=WHITENED_TEACHER_KEYS_V22,
        whitener_mode="zca",
        remove_loudness_pc=True,
        drop_pc1=False,
    )
    assert isinstance(w, TeacherZCAWhitener)
    # All 4 semantic teacher families covered (`mulan`, `clap2_mid`, `mert_*`, `omar_*`)
    for k in ("mulan", "clap2_mid", "mert_ep_alf", "mert_groups", "omar_mix_k", "omar_mix_g", "omar_stems"):
        assert k in w.stats, f"Missing whitened teacher key {k}"
    assert set(ALL4_WHITENED_TEACHER_KEYS) == set(WHITENED_TEACHER_KEYS_V22)
    raw_batch = idx.fetch_targets(va_ids, torch.device("cpu"))
    white_batch = apply_teacher_whitener_torch(raw_batch, w)
    for k in ("mulan", "clap2_mid", "mert_ep_alf", "omar_mix_k"):
        assert torch.isfinite(white_batch[k]).all()


# ---------------------------------------------------------------------------
# 4. Input Loudness/EQ Jitter & Zero Unjittered Loudness Leak via aux_stats
# ---------------------------------------------------------------------------


def test_input_loudness_eq_jitter_and_zero_aux_stats_trunk_leak():
    cfg = _tiny_v22_cfg(isolate_dynamics_trunk=True)
    model = EncoderV2Base(cfg).eval()

    g = torch.Generator().manual_seed(99)
    feats = torch.randn(4, 240, 144, generator=g)
    # Make item 0 mono (zero side_mel 96:144) to test mono zero-gate preservation
    feats[0, 96:144, :] = 0.0
    aux = torch.randn(4, 144, 4, generator=g)
    aux[:, :, 3] = torch.tensor([0.0, 0.4, 0.6, 0.8]).view(4, 1)

    # 1. Stage1LoudnessEQAugment jitters feats + matching aux_stats + masks valid_dynamics cleanly
    aug = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(
            p_loudness=1.0,
            loudness_jitter_db=(-6.0, 6.0),
            p_eq_tilt=1.0,
            eq_tilt_db=(-2.5, 2.5),
            p_mono_fold=0.0,
            p_stereo_jitter=0.0,
            p_noise=0.0,
        )
    ).train()
    vd = torch.ones(4, dtype=torch.bool)
    f_aug, a_aug, tgt_aug, loud_mask = aug(feats, aux, {"valid_dynamics": vd.clone()}, generator=torch.Generator().manual_seed(7))
    assert f_aug.shape == feats.shape and a_aug.shape == aux.shape
    assert torch.isfinite(f_aug).all() and torch.isfinite(a_aug).all()
    assert bool(loud_mask.all().item())
    assert tgt_aug is not None and not bool(tgt_aug["valid_dynamics"].any().item())
    # Mono zero-gate on item 0 side_mel strictly preserved
    assert float(f_aug[0, 96:144, :].abs().max().item()) == 0.0
    # Loudness & energy channels + aux_stats[..., 0] actually shifted
    assert float((f_aug[:, 0:96, :] - feats[:, 0:96, :]).abs().max().item()) > 1e-3
    assert float((f_aug[:, 228:237, :] - feats[:, 228:237, :]).abs().max().item()) > 1e-3
    assert float((a_aug[:, :, 0] - aux[:, :, 0]).abs().max().item()) > 1e-4

    # 2. Zero unjittered loudness leak from aux_stats into trunk OR any non-dynamics head!
    aux_shifted = aux.clone()
    aux_shifted[:, :, 0] = aux_shifted[:, :, 0] + 0.5  # huge constant loudness offset (~+43 dB!)
    with torch.no_grad():
        out_base, stacked_base, _ = model._forward_acoustic_trunk(feats, aux, return_teacher=False)
        out_shift, stacked_shift, _ = model._forward_acoustic_trunk(feats, aux_shifted, return_teacher=False)

    # Exact 0.0 difference in ALL trunk layers AND all trunk-only heads!
    assert float((stacked_base - stacked_shift).abs().max().item()) == 0.0
    for k in ("mulan_emb", "clap2_emb", "mert_emb", "stream_compact"):
        assert float((out_base[k] - out_shift[k]).abs().max().item()) == 0.0, f"Loudness leaked via aux_stats into {k}!"
    # Relative-RMS / stem_active-gated heads cancel constant loudness offset up to fp32 ULP (<= 1e-6)
    for k in ("stem_active", "trajectory", "acoustic_mrl_emb"):
        assert float((out_base[k] - out_shift[k]).abs().max().item()) <= 1e-6, f"Loudness leaked via aux_stats into {k}!"
    # dynamics_16 MUST respond to true loudness in aux_stats
    assert float((out_base["dynamics_16"] - out_shift["dynamics_16"]).abs().max().item()) > 1e-3

    # 3. With isolate_dynamics_trunk=True, dynamics_16 loss sends ZERO gradient into trunk layers!
    model.train()
    model.set_drop_ratio(0.0)
    model.zero_grad(set_to_none=True)
    out_tr = model(feats=feats, aux_stats=aux, include_cf=False)
    dyn_loss = out_tr["dynamics_16"].pow(2).mean()
    dyn_loss.backward()
    for name, p in model.layers.named_parameters():
        assert p.grad is None, f"dynamics_16 leaked gradient into trunk param {name}"
    for name, p in model.early_layers.named_parameters():
        assert p.grad is None, f"dynamics_16 leaked gradient into early param {name}"
    for name, p in model.dynamics_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# 5. Stage-2 Exact 0.0 Acoustic Drift & Zero Non-CF Gradients (fp32 & bf16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stage2_cf_side_adapter_zero_drift_and_zero_trunk_grads(dtype: torch.dtype):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    g = torch.Generator().manual_seed(31)
    feats_probe = torch.randn(4, 240, 144, generator=g)
    aux_probe = torch.randn(4, 144, 4, generator=g)

    # Capture Stage-1 acoustic outputs AND all trunk layer states before Stage-2
    with torch.no_grad():
        s1_out, s1_stacked, _ = model._forward_acoustic_trunk(feats_probe, aux_probe, return_teacher=False)
        s1_before = {k: v.detach().clone() for k, v in model.forward_features(feats_probe, aux_probe, include_cf=True).items()}

    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss()
    opt2 = build_v2_adamw(model, crit2, lr=5e-4, stage="stage2")
    ema_s2 = CFOnlyModelEMA(model, decay=0.9)

    # Verify zero non-CF parameters have requires_grad=True
    for name, p in model.named_parameters():
        if name.startswith("cf_branch."):
            assert p.requires_grad is True
        else:
            assert p.requires_grad is False

    # Run 3 Stage-2 optimization steps
    feats_a = torch.randn(4, 240, 144, generator=g)
    aux_a = torch.randn(4, 144, 4, generator=g)
    feats_b = torch.randn(4, 240, 144, generator=g)
    aux_b = torch.randn(4, 144, 4, generator=g)
    for _ in range(3):
        if dtype == torch.bfloat16:
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                metrics = stage2_v2_train_step(
                    model,
                    crit2,
                    opt2,
                    feats_a=feats_a,
                    aux_a=aux_a,
                    feats_b=feats_b,
                    aux_b=aux_b,
                    ema=ema_s2,
                )
        else:
            metrics = stage2_v2_train_step(
                model,
                crit2,
                opt2,
                feats_a=feats_a,
                aux_a=aux_a,
                feats_b=feats_b,
                aux_b=aux_b,
                ema=ema_s2,
            )
        assert np.isfinite(metrics["loss_total"])
        for name, p in model.named_parameters():
            if not name.startswith("cf_branch."):
                assert p.grad is None, f"Frozen param {name} got non-None grad in Stage-2!"

    # Apply CF-only EMA and verify STILL exact 0.0 acoustic head invariance (no 1-ULP drift!)
    ema_s2.copy_to(model)
    diffs = verify_stage2_acoustic_invariance(model, s1_before, feats_probe, aux_probe)
    assert "acoustic_mrl_emb" in diffs
    for k, d in diffs.items():
        assert d == 0.0, f"Stage-2 acoustic drift on {k}: {d}"

    # Verify exact trunk layer invariance (cross-CKA == 1.00000) AND active CF update
    model.eval()
    with torch.no_grad():
        _s2_out, s2_stacked, _ = model._forward_acoustic_trunk(feats_probe, aux_probe, return_teacher=False)
        s2_after = model.forward_features(feats_probe, aux_probe, include_cf=True)
    assert float((s1_stacked - s2_stacked).abs().max().item()) == 0.0
    assert float((s2_after["cf_emb"] - s1_before["cf_emb"]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# 6. Frozen-Trunk Stage-2 Feature Cache Parity (fp32 <= 1e-5, bf16 <= 1e-2)
# ---------------------------------------------------------------------------


def test_stage2_frozen_trunk_cache_mathematical_parity_and_training(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    model.enter_stage2_frozen_trunk()

    g = torch.Generator().manual_seed(55)
    feats = torch.randn(4, 240, 144, generator=g)
    aux = torch.randn(4, 144, 4, generator=g)

    # 1. Exact fp32 parity (`<= 1e-5`) between cached forward and live `model(feats, aux, include_cf=True)`
    model.eval()
    with torch.no_grad():
        live_out = model(feats=feats, aux_stats=aux, return_teacher=True, include_cf=True)
        frozen_fp32 = model.extract_frozen_cf_inputs(feats, aux)
        cached_fp32 = model.forward_cf_from_frozen_features(frozen_fp32, return_svd=True)
    diff_fp32 = float((live_out["cf_emb"] - cached_fp32["cf_emb"]).abs().max().item())
    svd_diff_fp32 = float((live_out["cf_svd"] - cached_fp32["cf_svd"]).abs().max().item())
    assert diff_fp32 <= 1e-5, f"fp32 cached CF parity failed: {diff_fp32}"
    assert svd_diff_fp32 <= 1e-5, f"fp32 cached CF SVD parity failed: {svd_diff_fp32}"

    # 2. bf16 cache storage parity (`<= 1e-2`)
    frozen_bf16 = {k: v.to(torch.bfloat16) for k, v in frozen_fp32.items()}
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        cached_bf16 = model.forward_cf_from_frozen_features(frozen_bf16, return_svd=True)
    diff_bf16 = float((live_out["cf_emb"].float() - cached_bf16["cf_emb"].float()).abs().max().item())
    assert diff_bf16 <= 1e-2, f"bf16 cached CF parity failed: {diff_bf16}"

    # 3. End-to-end `extract_stage2_frozen_trunk_cache` + `CachedStage2PairDataset` + `stage2_v2_cached_train_step`
    stems = [f"s2c_{i:03d}" for i in range(8)]
    tar_p = _make_synthetic_audio_tar(tmp_path, stems, seconds=2.0)
    opus_cache = ShmOpusCache(tmp_path / "s2_opus", n_samples=cfg.chunk_samples)
    opus_cache.load_from_tars([tar_p])
    man_p = tmp_path / "s2_manifest.json"
    man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 100 + i, "artist_id": i, "chunks": [stems[i]]} for i in range(8)]),
        encoding="utf-8",
    )
    pairs = np.array([[i, (i + 1) % 8] for i in range(8)] * 4, dtype=np.int32)
    cf_npz = tmp_path / "s2_targets.npz"
    np.savez(
        cf_npz,
        orig_train_indices=np.arange(100, 108, dtype=np.int32),
        pairs=pairs,
        weights=np.ones(len(pairs), dtype=np.float32),
        svd_64=np.random.default_rng(7).normal(size=(8, cfg.svd_dim)).astype(np.float32),
        svd_mask=np.ones(8, dtype=bool),
    )
    s2_ds = AlignedStage2CFDataset(man_p, stage2_cf_targets_path=cf_npz, seed=7)

    for storage_mode in ("cpu", "mmap"):
        frozen_cache = extract_stage2_frozen_trunk_cache(
            model,
            s2_ds,
            opus_cache,
            device=torch.device("cpu"),
            batch_size=4,
            n_samples=cfg.chunk_samples,
            storage_dtype=torch.float32 if storage_mode == "cpu" else torch.float16,
            cache_dir=tmp_path / f"cache_{storage_mode}",
            prefer_storage=storage_mode,
        )
        assert frozen_cache.storage == storage_mode
        assert len(frozen_cache) == 8

        pair_ds = CachedStage2PairDataset(s2_ds, frozen_cache, seed=7)
        s1_snap = {k: v.detach().clone() for k, v in model.forward_features(feats, aux, include_cf=True).items()}
        crit2 = EncoderV2Stage2Loss()
        opt2 = build_v2_adamw(model, crit2, lr=5e-4, stage="stage2")
        sched2 = build_cosine_scheduler(opt2, warmup_steps=1, total_steps=4)
        ema_s2 = CFOnlyModelEMA(model, decay=0.9)

        for _ in range(3):
            b = pair_ds.sample_batch(4, torch.device("cpu"), out_dtype=torch.float32)
            m = stage2_v2_cached_train_step(
                model,
                crit2,
                opt2,
                frozen_a=b["frozen_a"],
                frozen_b=b["frozen_b"],
                pair_weights=b["pair_weights"],
                artist_a=b["artist_a"],
                artist_b=b["artist_b"],
                idx_a=b["local_a"],
                idx_b=b["local_b"],
                svd_target_a=b["svd_target_a"],
                svd_target_b=b["svd_target_b"],
                scheduler=sched2,
                ema=ema_s2,
            )
            assert np.isfinite(m["loss_total"])
            for name, p in model.named_parameters():
                if not name.startswith("cf_branch."):
                    assert p.grad is None
        ema_s2.copy_to(model)
        diffs = verify_stage2_acoustic_invariance(model, s1_snap, feats, aux)
        assert all(d == 0.0 for d in diffs.values())


# ---------------------------------------------------------------------------
# 7. Stage-1 ema_state Loading into Stage-2
# ---------------------------------------------------------------------------


def test_stage2_loads_stage1_ema_state_not_raw_model_state(tmp_path: Path):
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    ema = UnwrappedModelEMA(model, decay=0.5)
    crit1 = EncoderV2Stage1Loss()
    opt1 = build_v2_adamw(model, crit1, lr=2e-2, stage="stage1")

    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    tgts = _make_targets(cfg, B=4, seed=71)
    for _ in range(2):
        stage1_v2_train_step(model, crit1, opt1, targets=tgts, feats=feats, aux_stats=aux, ema=ema)

    # Confirm raw model weights and EMA shadow weights measurably differ
    raw_w = model.mulan_head[1].weight.detach().clone()
    ema_w = ema.shadow["mulan_head.1.weight"].detach().clone()
    assert float((raw_w - ema_w).abs().max().item()) > 1e-4

    ckpt_p = save_v2_checkpoint(
        tmp_path / "stage1_final.pt",
        model=model,
        ema=ema,
        step=2,
        stage="stage1",
    )

    # Loading with use_ema=True MUST load ema_state, NOT raw model_state
    m_ema = EncoderV2Base(cfg)
    meta_ema = load_v2_checkpoint(ckpt_p, model=m_ema, use_ema=True, restore_rng=False)
    assert meta_ema["loaded_from_ema"] is True
    assert float((m_ema.mulan_head[1].weight.detach() - ema_w).abs().max().item()) == 0.0
    assert float((m_ema.mulan_head[1].weight.detach() - raw_w).abs().max().item()) > 1e-4

    # Loading with use_ema=False loads raw model_state
    m_raw = EncoderV2Base(cfg)
    meta_raw = load_v2_checkpoint(ckpt_p, model=m_raw, use_ema=False, restore_rng=False)
    assert meta_raw["loaded_from_ema"] is False
    assert float((m_raw.mulan_head[1].weight.detach() - raw_w).abs().max().item()) == 0.0

    # Fallback cleanly when ema_state is absent
    ckpt_no_ema = save_v2_checkpoint(tmp_path / "stage1_no_ema.pt", model=model, ema=None, step=2, stage="stage1")
    m_fb = EncoderV2Base(cfg)
    meta_fb = load_v2_checkpoint(ckpt_no_ema, model=m_fb, use_ema=True, restore_rng=False)
    assert meta_fb["loaded_from_ema"] is False
    assert float((m_fb.mulan_head[1].weight.detach() - raw_w).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 8. acoustic_mrl_emb Head & v2_suite.py Extraction Compatibility
# ---------------------------------------------------------------------------


def test_acoustic_mrl_head_and_v2_suite_extraction(tmp_path: Path):
    cfg22 = _tiny_v22_cfg(with_teacher_heads=False, chunk_samples=360_000)
    model22 = EncoderV2Base(cfg22).eval()
    cfg21 = _tiny_v22_cfg(
        with_acoustic_mrl_head=False, cf_side_adapter=False, isolate_dynamics_trunk=False, with_teacher_heads=False, chunk_samples=360_000
    )
    model21 = EncoderV2Base(cfg21).eval()

    # Check serving tuple length: 9 for v2.2 vs 8 for v2.1
    f_in = torch.randn(2, 240, 144)
    a_in = torch.randn(2, 144, 4)
    with torch.no_grad():
        s22 = model22.forward_serving_features(f_in, a_in)
        s21 = model21.forward_serving_features(f_in, a_in)
    assert len(s22) == len(ONNX_V22_OUTPUT_NAMES) == 9
    assert len(s21) == len(ONNX_V2_OUTPUT_NAMES) == 8
    np.testing.assert_allclose(torch.linalg.vector_norm(s22[-1], dim=-1).numpy(), 1.0, atol=1e-5)

    # Create 6 tiny 2s wav chunks and run extract_catalog_embeddings_torch + build_encoder_views
    keys = [f"track:{i}" for i in range(6)]
    chunk_paths: list[list[Path]] = []
    t = np.linspace(0.0, 2.0, 48_000, endpoint=False, dtype=np.float32)
    for i in range(6):
        p = tmp_path / f"tr_{i}.wav"
        wav = np.stack([0.15 * np.sin(2.0 * np.pi * (200 + 40 * i) * t), 0.1 * np.cos(2.0 * np.pi * (250 + 30 * i) * t)], axis=1)
        sf.write(str(p), wav, 24_000, subtype="PCM_16")
        chunk_paths.append([p])

    out_v22_npz = tmp_path / "emb_v22.npz"
    pay22 = extract_catalog_embeddings_torch(model22, keys, chunk_paths, out_npz=out_v22_npz, device="cpu", batch_size=3, num_workers=1)
    assert "acoustic_mrl_emb" in pay22
    assert pay22["acoustic_mrl_emb"].shape == (6, 1, 256)
    assert np.isfinite(pay22["acoustic_mrl_emb"]).all()
    views22, health22 = build_encoder_views(out_v22_npz, include_cf=True, seed=7)
    assert "acoustic_mrl_d64" in views22 and views22["acoustic_mrl_d64"].shape == (6, 64)
    assert "acoustic_mrl_d256" in views22 and views22["acoustic_mrl_d256"].shape == (6, 256)
    assert "acoustic_mrl_d64" in health22 and "acoustic_mrl_d256" in health22

    # Legacy v2.1 extraction MUST NOT emit acoustic_mrl_emb
    out_v21_npz = tmp_path / "emb_v21.npz"
    pay21 = extract_catalog_embeddings_torch(model21, keys, chunk_paths, out_npz=out_v21_npz, device="cpu", batch_size=3, num_workers=1)
    assert "acoustic_mrl_emb" not in pay21

    # verify_stage1_vs_stage2_non_forgetting checks acoustic_mrl_emb on v2.2
    rep = verify_stage1_vs_stage2_non_forgetting(model22, model22, feats=f_in, aux_stats=a_in, strict=True)
    assert "acoustic_mrl_emb" in rep["checked_heads"]
    assert rep["per_head_max_abs_diff"]["acoustic_mrl_emb"] == 0.0


# ---------------------------------------------------------------------------
# 9. Stage-2 Held-Out CF Val Split Strict Disjointness + End-to-End v2.2 + Colab Namespace
# ---------------------------------------------------------------------------


def test_stage2_cf_val_split_strict_disjointness_and_eval(tmp_path: Path):
    # Build 24 tracks across 12 distinct artists (2 tracks/artist) + user listening lists
    n_tracks = 24
    man_rows = [
        {"local_idx": i, "orig_idx": 1000 + i, "artist_id": i // 2, "chunks": [f"tr_{i:03d}.wav"]}
        for i in range(n_tracks)
    ]
    man_p = tmp_path / "man.json"
    man_p.write_text(json.dumps(man_rows), encoding="utf-8")

    # Create dense users so both train and val splits have plenty of >=2-track users
    rng = np.random.default_rng(11)
    t_ptr = [0]
    t_idx_list: list[int] = []
    t_cnt_list: list[int] = []
    for _ in range(40):
        chosen = rng.choice(n_tracks, size=8, replace=False)
        t_idx_list.extend([1000 + int(c) for c in chosen])
        t_cnt_list.extend([int(rng.integers(1, 10)) for _ in chosen])
        t_ptr.append(len(t_idx_list))
    surg_p = tmp_path / "surgical.npz"
    np.savez(
        surg_p,
        t_ptr=np.asarray(t_ptr, dtype=np.int64),
        t_idx=np.asarray(t_idx_list, dtype=np.int32),
        t_cnt=np.asarray(t_cnt_list, dtype=np.int32),
    )

    base_ds = AlignedStage2CFDataset(man_p, surgical_npz_path=surg_p, seed=7)
    train_ds, val_ds, info = split_stage2_cf_train_val(base_ds, val_frac=0.25, seed=7)
    assert info["enabled"] is True
    assert info["artist_disjoint"] is True
    assert val_ds is not None

    # Strict zero track overlap AND zero artist overlap across sampled pairs!
    assert train_ds.active_local_indices.isdisjoint(val_ds.active_local_indices)
    assert train_ds.active_artist_ids.isdisjoint(val_ds.active_artist_ids)
    tr_batch = train_ds.sample_aligned_pairs(32)
    va_batch = val_ds.sample_aligned_pairs(32)
    tr_tracks = set(tr_batch["local_a"].tolist()) | set(tr_batch["local_b"].tolist())
    va_tracks = set(va_batch["local_a"].tolist()) | set(va_batch["local_b"].tolist())
    tr_artists = set(tr_batch["artist_a"].tolist()) | set(tr_batch["artist_b"].tolist())
    va_artists = set(va_batch["artist_a"].tolist()) | set(va_batch["artist_b"].tolist())
    assert tr_tracks.isdisjoint(va_tracks)
    assert tr_artists.isdisjoint(va_artists)

    # Evaluate held-out val metrics cleanly
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    crit2 = EncoderV2Stage2Loss()
    g = torch.Generator().manual_seed(9)
    val_batches = [
        {
            "feats_a": torch.randn(8, 240, 144, generator=g),
            "aux_a": torch.randn(8, 144, 4, generator=g),
            "feats_b": torch.randn(8, 240, 144, generator=g),
            "aux_b": torch.randn(8, 144, 4, generator=g),
            "pair_weights": torch.ones(8),
            "artist_a": torch.arange(8),
            "artist_b": torch.arange(8, 16),
            "local_a": torch.arange(8),
            "local_b": torch.arange(8, 16),
        }
    ]
    val_metrics = evaluate_stage2_cf_val(model, crit2, val_batches, device=torch.device("cpu"))
    assert "val_loss_siglip" in val_metrics and np.isfinite(val_metrics["val_loss_siglip"])
    assert 0.0 <= val_metrics["val_r@10"] <= 1.0
    assert 0.0 < val_metrics["val_mrr"] <= 1.0


def test_v22_end_to_end_pipeline_and_colab_namespace_isolation(tmp_path: Path):
    # 1. Colab runner v2.2 namespace isolation & safety invariants (0 CU dry-run)
    dcfg22 = TrainColabConfig.v22_defaults()
    assert dcfg22.version == "v2.2"
    assert dcfg22.hf_ckpt_prefix == "wave3_v22_checkpoints"
    assert dcfg22.steps_stage2 == 16_000
    plan = run_train_colab(dcfg22, dry_run=True)
    assert plan["version"] == "v2.2"
    assert plan["round1_has_l4"] is False
    assert plan["execution_mode"] == "foreground_timeout_0"
    assert plan["stop_on_exception"] is False
    script_txt = _build_remote_train_script(dcfg22)
    assert '--version "v2.2"' in script_txt
    assert '--hf-ckpt-prefix "wave3_v22_checkpoints"' in script_txt
    assert "--stage2-frozen-cache" in script_txt

    # Refuses accidental write of v2.2 into legacy v2.1 checkpoint prefix!
    with pytest.raises(ValueError, match="Namespace isolation violation"):
        run_train_colab(TrainColabConfig(version="v2.2", hf_ckpt_prefix="wave3_v2_checkpoints"), dry_run=True)

    # 2. End-to-end CPU synthetic Stage-1 -> EMA handoff -> Cached Stage-2 with held-out CF val
    n_tracks = 16
    stems = [f"e2e_{i:03d}" for i in range(n_tracks)]
    cfg = _tiny_v22_cfg(chunk_samples=48_000)
    tar_p = _make_synthetic_audio_tar(tmp_path, stems, seconds=2.0)
    tgts = _make_targets(cfg, B=n_tracks, seed=101)
    shard_dir = tmp_path / "shards"
    save_teacher_shard(
        shard_dir,
        0,
        track_ids=stems,
        stems=stems,
        packs=["wave3_pack"] * n_tracks,
        embeddings={k: v.numpy() for k, v in tgts.items() if not k.startswith("valid_") and k != "stem_valid_mask"},
        masks={k: v.numpy() for k, v in tgts.items() if k.startswith("valid_") or k == "stem_valid_mask"},
    )
    union_rows = [
        {"track_id": f"fma:{s}", "stem": s, "norm_artist": f"art_{i}", "norm_title": f"title_{i}", "pack": "wave3_pack"}
        for i, s in enumerate(stems)
    ]
    bl_p = tmp_path / "bl.json"
    bl_p.write_text(json.dumps({"audio_blocked_artists": ["blocked_other"]}), encoding="utf-8")

    s1_opus = ShmOpusCache(tmp_path / "s1_opus", n_samples=cfg.chunk_samples)
    s1_opus.load_from_tars([tar_p])

    s2_man_p = tmp_path / "s2_man.json"
    s2_man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 200 + i, "artist_id": i // 2, "chunks": [stems[i]]} for i in range(n_tracks)]),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    t_ptr = [0]
    t_idx_l: list[int] = []
    t_cnt_l: list[int] = []
    for _ in range(32):
        chosen = rng.choice(n_tracks, size=8, replace=False)
        t_idx_l.extend([200 + int(c) for c in chosen])
        t_cnt_l.extend([3] * len(chosen))
        t_ptr.append(len(t_idx_l))
    surg_p = tmp_path / "s2_surg.npz"
    np.savez(surg_p, t_ptr=np.asarray(t_ptr, dtype=np.int64), t_idx=np.asarray(t_idx_l, dtype=np.int32), t_cnt=np.asarray(t_cnt_l, dtype=np.int32))
    s2_ds = AlignedStage2CFDataset(s2_man_p, surgical_npz_path=surg_p, seed=7)

    tcfg = TrainV2Config.v22_defaults(
        stage="both",
        work_dir=str(tmp_path / "work_v22"),
        shm_opus_dir=str(tmp_path / "shm_v22"),
        audio_cache_mode="tar_index",
        num_workers=0,
        batch_size=4,
        total_steps_stage1=2,
        total_steps_stage2=3,
        warmup_steps=1,
        val_frac=0.25,
        stage2_val_frac=0.25,
        stage2_val_every_steps=2,
        stage2_use_frozen_cache=True,
        stage2_cache_storage="cpu",
        use_compile=False,
        push_checkpoints_to_hf=False,
        seed=7,
    )
    res = run_production_training(
        tcfg,
        teacher_shard_dir=shard_dir,
        stage1_opus_cache=s1_opus,
        stage2_dataset=s2_ds,
        stage2_opus_cache=s1_opus,
        model_cfg=cfg,
        preflight_cfg=PreflightConfig(
            preflight_seconds=0.01,
            min_mfu_pct=0.0,
            min_measured_steps=1,
            warmup_steps=1,
            verify_zero_leakage=True,
            verify_checkpoint_resume=True,
        ),
        union_rows=union_rows,
        blocklist_paths=[bl_p],
    )
    assert res["version"] == "v2.2"
    assert res["teacher_whitener"]["mode"] == "zca"
    assert res["teacher_whitener"]["remove_loudness_pc"] is True
    assert "mulan" in res["teacher_whitener"]["keys"]
    assert "clap2_mid" in res["teacher_whitener"]["keys"]
    assert res["stage2_init"]["loaded_from_ema"] is True
    assert res["stage2_init"]["source"] == "ema_state"
    assert res["stage2_frozen_cache"]["enabled"] is True
    assert res["stage2_split"]["enabled"] is True
    assert res["stage2_split"]["zero_track_overlap_verified"] is True
    assert "val_loss_siglip" in res["stage2_val"]
    assert "val_r@10" in res["stage2_val"]
    assert "val_mrr" in res["stage2_val"]
    assert res["stage2_invariance_diffs"]["acoustic_mrl_emb"] == 0.0
    assert all(v == 0.0 for v in res["stage2_invariance_diffs"].values())


def test_v22_stage1_compile_friendly_zero_graph_breaks():
    """Verify new Stage-1 loudness/EQ aug and v2.2 model forward have zero dynamo graph breaks."""
    cfg = _tiny_v22_cfg()
    cfg.n_layers = 2
    model = EncoderV2Base(cfg).train()
    model.set_drop_ratio(0.0)
    aug = Stage1LoudnessEQAugment(Stage1LoudnessEQAugConfig()).train()

    feats = torch.randn(2, 240, 144)
    aux = torch.randn(2, 144, 4)

    def _aug_only(f: torch.Tensor, a: torch.Tensor):
        f2, a2, _t, _m = aug(f, a, None)
        return f2, a2

    exp_aug = torch._dynamo.explain(_aug_only)(feats, aux)
    assert exp_aug.graph_break_count == 0, f"Stage1LoudnessEQAugment graph breaks: {exp_aug.break_reasons}"

    def _fwd_s1(f: torch.Tensor, a: torch.Tensor):
        out = model(feats=f, aux_stats=a, return_teacher=True, include_cf=False)
        return out["mulan_emb"], out["clap2_emb"], out["acoustic_mrl_emb"]

    exp_fwd = torch._dynamo.explain(_fwd_s1)(feats, aux)
    assert exp_fwd.graph_break_count == 0, f"EncoderV2Base v2.2 Stage-1 forward graph breaks: {exp_fwd.break_reasons}"

    # Full fused Stage-1 (aug + SpecAugment + model + loss) must have 0 graph breaks
    crit1 = EncoderV2Stage1Loss(
        mulan_dispersive_weight=0.06,
        clap2_dispersive_weight=0.04,
        acoustic_mrl_weight=0.35,
    ).train()
    spec_aug = FeatureSpecAugment().train()
    s1_mod = Stage1ForwardLossModule(model, crit1, input_aug=aug, spec_aug=spec_aug)
    tgts = _make_targets(cfg, 2, seed=19)
    torch._dynamo.reset()

    def _s1_fused(f: torch.Tensor, a: torch.Tensor, t: dict[str, torch.Tensor]):
        return s1_mod(f, a, t, apply_input_aug=True, apply_spec_aug=True)

    exp_s1_full = torch._dynamo.explain(_s1_fused)(feats, aux, tgts)
    assert exp_s1_full.graph_break_count == 0, (
        f"Stage1ForwardLossModule graph breaks: {exp_s1_full.break_reasons}"
    )

    # Full fused Stage-2 cached (batched [frozen_a, frozen_b] cf_branch + crit2) must have 0 graph breaks
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss().train()
    s2_mod = Stage2CachedForwardLossModule(model, crit2)
    frozen_a = model.extract_frozen_cf_inputs(feats, aux)
    frozen_b = model.extract_frozen_cf_inputs(torch.randn(2, 240, 144), torch.randn(2, 144, 4))
    pw = torch.ones(2)
    art_a = torch.arange(2)
    art_b = torch.arange(2, 4)
    torch._dynamo.reset()

    def _s2_fused(fa, fb, w, aa, ab):
        return s2_mod(fa, fb, pair_weights=w, artist_a=aa, artist_b=ab, idx_a=aa, idx_b=ab, need_svd=False)

    exp_s2_full = torch._dynamo.explain(_s2_fused)(frozen_a, frozen_b, pw, art_a, art_b)
    assert exp_s2_full.graph_break_count == 0, (
        f"Stage2CachedForwardLossModule graph breaks: {exp_s2_full.break_reasons}"
    )


def test_v22_zero_sync_steps_foreach_ema_and_h100_vram_selection():
    """Verify zero-sync train steps, vectorized _foreach_lerp_ EMA parity, and H100 unmasked VRAM safety."""
    torch.manual_seed(11)
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit1 = EncoderV2Stage1Loss(acoustic_mrl_weight=0.35).train()
    opt1 = build_v2_adamw(model, crit1, lr=1e-3, stage="stage1")
    ema = UnwrappedModelEMA(model, decay=0.9)
    ref_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}
    assert set(ema.shadow.keys()) == set(model.state_dict().keys())

    s1_mod = Stage1ForwardLossModule(model, crit1)
    feats = torch.randn(4, 240, 144)
    aux = torch.randn(4, 144, 4)
    tgts = _make_targets(cfg, 4, seed=23)

    # Zero-sync Stage-1 step (`return_metrics=False`) returns `_loss_tensor` and updates EMA accurately
    res1 = stage1_v2_train_step(
        model,
        crit1,
        opt1,
        targets=tgts,
        feats=feats,
        aux_stats=aux,
        compiled_step_module=s1_mod,
        apply_input_aug=False,
        apply_spec_aug=False,
        ema=ema,
        return_metrics=False,
    )
    assert "_loss_tensor" in res1 and torch.isfinite(res1["_loss_tensor"]).item()
    assert set(ema.shadow.keys()) == set(model.state_dict().keys())
    d = ema.current_decay()
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ref = ref_shadow[k] * d + v.detach() * (1.0 - d)
            assert (ema.shadow[k] - ref).abs().max().item() < 1e-5

    # Zero-sync Stage-2 cached step (`return_metrics=False`) + CFOnlyModelEMA exact 0.0 trunk drift
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss().train()
    opt2 = build_v2_adamw(model, crit2, lr=1e-3, stage="stage2")
    ema2 = CFOnlyModelEMA(model, decay=0.9)
    s2_mod = Stage2CachedForwardLossModule(model, crit2)

    fa = model.extract_frozen_cf_inputs(feats, aux)
    fb = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), torch.randn(4, 144, 4))
    model.eval()
    with torch.no_grad():
        oa_sep = model.forward_cf_from_frozen_features(fa, return_svd=False)["cf_emb"]
        fab = {k: torch.cat([fa[k], fb[k]], dim=0) for k in fa}
        oa_bat = model.forward_cf_from_frozen_features(fab, return_svd=False)["cf_emb"].chunk(2, dim=0)[0]
    assert (oa_sep - oa_bat).abs().max().item() <= 1e-5

    res2 = stage2_v2_cached_train_step(
        model,
        crit2,
        opt2,
        frozen_a=fa,
        frozen_b=fb,
        compiled_step_module=s2_mod,
        ema=ema2,
        return_metrics=False,
    )
    assert "_loss_tensor" in res2 and torch.isfinite(res2["_loss_tensor"]).item()
    assert all(k.startswith("cf_branch.") for k in ema2.shadow.keys())

    # H100 unmasked VRAM safety (`B=512` unmasked exceeds 80GB; `unmasked_safe=True` picks 384 -> ~61GB)
    assert estimate_stage1_peak_vram_gb(384, drop_ratio=0.0) < 65.0
    assert estimate_stage1_peak_vram_gb(512, drop_ratio=0.0) > 78.0
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0, unmasked_safe=False) == (512, 1)
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0, unmasked_safe=True) == (384, 1)
    assert select_optimal_batch_size("NVIDIA RTX PRO 6000 Blackwell", 96.0, unmasked_safe=True) == (512, 1)
    assert select_optimal_batch_size("NVIDIA A100-SXM4-40GB", 40.0, unmasked_safe=True) == (192, 1)
    assert select_optimal_batch_size("NVIDIA L40S", 48.0, unmasked_safe=True) == (256, 1)


def test_adversarial_gate_nan_checkpoint_and_weight_poisoning_blocked(tmp_path: Path):
    """Blocker #1: non-finite steps abort BEFORE optimizer/EMA update and save_v2_checkpoint refuses NaN."""
    torch.manual_seed(31)
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).train()
    crit1 = EncoderV2Stage1Loss(acoustic_mrl_weight=0.35).train()
    opt1 = build_v2_adamw(model, crit1, lr=1e-3, stage="stage1")
    ema1 = UnwrappedModelEMA(model, decay=0.9)

    w_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    ema_before = {k: v.detach().clone() for k, v in ema1.shadow.items()}

    feats = torch.randn(4, 240, 144)
    feats[0, 0, 0] = float("nan")  # poison forward/loss -> NaN loss & grads
    aux = torch.randn(4, 144, 4)
    tgts = _make_targets(cfg, 4, seed=31)

    with pytest.raises(RuntimeError, match="Non-finite Stage-1"):
        stage1_v2_train_step(
            model,
            crit1,
            opt1,
            targets=tgts,
            feats=feats,
            aux_stats=aux,
            ema=ema1,
            return_metrics=True,
            error_if_nonfinite=True,
        )
    # Weights AND EMA shadow must be strictly unpoisoned (bit-for-bit identical)
    for k, v in model.named_parameters():
        assert torch.equal(v.detach(), w_before[k]), f"Stage-1 weight {k} poisoned after NaN step"
    for k, v in ema1.shadow.items():
        assert torch.equal(v.detach(), ema_before[k]), f"Stage-1 EMA {k} poisoned after NaN step"

    # Stage-2 cached step: non-finite frozen input aborts BEFORE optimizer/EMA update
    model.enter_stage2_frozen_trunk()
    crit2 = EncoderV2Stage2Loss().train()
    opt2 = build_v2_adamw(model, crit2, lr=1e-3, stage="stage2")
    ema2 = CFOnlyModelEMA(model, decay=0.9)
    fa = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), aux)
    fb = model.extract_frozen_cf_inputs(torch.randn(4, 240, 144), aux)
    fa["cf_tapped"][0, 0, 0, 0] = float("nan")
    cf_before = {k: v.detach().clone() for k, v in model.cf_branch.named_parameters()}
    ema2_before = {k: v.detach().clone() for k, v in ema2.shadow.items()}
    with pytest.raises(RuntimeError, match="Non-finite Stage-2"):
        stage2_v2_cached_train_step(
            model,
            crit2,
            opt2,
            frozen_a=fa,
            frozen_b=fb,
            ema=ema2,
            return_metrics=True,
            error_if_nonfinite=True,
        )
    for k, v in model.cf_branch.named_parameters():
        assert torch.equal(v.detach(), cf_before[k])
    for k, v in ema2.shadow.items():
        assert torch.equal(v.detach(), ema2_before[k])

    # save_v2_checkpoint MUST refuse to write when either model_state or ema_state contains NaN/Inf
    ckpt_nan_ema = tmp_path / "nan_ema.pt"
    first_ema_k = next(iter(ema2.shadow.keys()))
    ema2.shadow[first_ema_k].fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Refusing to save checkpoint"):
        save_v2_checkpoint(ckpt_nan_ema, model=model, ema=ema2, step=1, stage="stage2")
    assert not ckpt_nan_ema.exists()

    ckpt_nan_model = tmp_path / "nan_model.pt"
    with torch.no_grad():
        next(model.parameters()).fill_(float("inf"))
    with pytest.raises(RuntimeError, match="Refusing to save checkpoint"):
        save_v2_checkpoint(ckpt_nan_model, model=model, step=1, stage="stage2")
    assert not ckpt_nan_model.exists()


def test_adversarial_gate_stage2_cf_val_null_sanity():
    """Blocker #2: evaluate_stage2_cf_val rejects NaN embeddings and scores collapsed constants near chance."""
    N = 32
    D = 256
    crit2 = EncoderV2Stage2Loss().eval()

    class _ConstantCFModel(torch.nn.Module):
        def __init__(self, fill_val: float):
            super().__init__()
            self.fill_val = fill_val

        def forward_cf_from_frozen_features(self, frozen: dict[str, torch.Tensor], return_svd: bool = False):
            B = frozen["mulan_emb"].shape[0]
            emb = torch.zeros((B, D), dtype=torch.float32)
            emb[:, 0] = self.fill_val
            return {
                "cf_emb": emb,
                "mulan_emb": frozen["mulan_emb"],
                "clap2_emb": frozen["clap2_emb"],
                "mert_emb": frozen["mert_emb"],
            }

    def _make_val_batch():
        zeros = torch.zeros((N, 512), dtype=torch.float32)
        f = {"mulan_emb": zeros, "clap2_emb": zeros, "mert_emb": zeros}
        return [
            {
                "frozen_a": f,
                "frozen_b": f,
                "pair_weights": torch.ones(N, dtype=torch.float32),
                "artist_a": torch.arange(N, dtype=torch.long),
                "artist_b": torch.arange(N, 2 * N, dtype=torch.long),
                "local_a": torch.arange(N, dtype=torch.long),
                "local_b": torch.arange(N, 2 * N, dtype=torch.long),
            }
        ]

    # 1. Collapsed constant embeddings must score near random chance (midpoint rank = (32+1)/2 = 16.5 -> R@10 == 0!)
    m_const = _ConstantCFModel(1.0)
    res_const = evaluate_stage2_cf_val(m_const, crit2, _make_val_batch(), device=torch.device("cpu"))
    assert res_const["val_r@10"] == 0.0, f"Collapsed constant embeddings scored {res_const['val_r@10']}"
    assert res_const["val_r@10_d64"] == 0.0
    assert abs(res_const["val_mrr"] - (1.0 / 16.5)) < 1e-4

    # 2. All-NaN embeddings must fail closed (never score 1.0!)
    m_nan = _ConstantCFModel(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        evaluate_stage2_cf_val(m_nan, crit2, _make_val_batch(), device=torch.device("cpu"))


def test_adversarial_gate_hf_namespace_isolation_worker_and_launcher(tmp_path: Path):
    """Blocker #3: v2.2 auto-defaults to wave3_v22_checkpoints and blocks legacy prefix/trailing slash/subpaths."""
    # Auto-default for v2.2 without explicit hf_ckpt_prefix
    assert TrainV2Config(version="v2.2").hf_ckpt_prefix == "wave3_v22_checkpoints"
    assert TrainColabConfig(version="v2.2").hf_ckpt_prefix == "wave3_v22_checkpoints"
    # Legacy v2.1 keeps wave3_v2_checkpoints default
    assert TrainV2Config(version="v2.1").hf_ckpt_prefix == "wave3_v2_checkpoints"
    assert TrainColabConfig(version="v2.1").hf_ckpt_prefix == "wave3_v2_checkpoints"

    bad_prefixes = [
        "wave3_v2_checkpoints",
        "wave3_v2_checkpoints/",
        "/wave3_v2_checkpoints/",
        "wave3_v2_checkpoints/sub",
        "  wave3_v2_checkpoints/nested/run1/ ",
    ]
    dummy_file = tmp_path / "dummy.pt"
    dummy_file.write_bytes(b"x")
    for bad in bad_prefixes:
        with pytest.raises(ValueError, match="Namespace isolation"):
            validate_hf_ckpt_prefix("v2.2", bad)
        with pytest.raises(ValueError, match="Namespace isolation"):
            TrainV2Config(version="v2.2", hf_ckpt_prefix=bad)
        with pytest.raises(ValueError, match="Namespace isolation"):
            TrainColabConfig(version="v2.2", hf_ckpt_prefix=bad)
        with pytest.raises(ValueError, match="Namespace isolation"):
            push_checkpoint_to_hf(dummy_file, "hisamiii/eigenrhythm-cache", bad, version="v2.2")
        # Also verify post-init mutation cannot sneak past run_train_colab or _build_remote_train_script
        dcfg = TrainColabConfig.v22_defaults()
        dcfg.hf_ckpt_prefix = bad
        with pytest.raises(ValueError, match="Namespace isolation"):
            run_train_colab(dcfg, dry_run=True)
        with pytest.raises(ValueError, match="Namespace isolation"):
            _build_remote_train_script(dcfg)


def test_adversarial_gate_foreach_ema_tracks_dtype_move():
    """Blocker #4: UnwrappedModelEMA & CFOnlyModelEMA must track live params after model.to(dtype)."""

    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 4, bias=False)
            with torch.no_grad():
                self.lin.weight.fill_(1.0)

    toy = _Toy()
    ema = UnwrappedModelEMA(toy, decay=0.5)
    ema.update(toy)
    toy.to(torch.bfloat16)
    with torch.no_grad():
        toy.lin.weight.fill_(5.0)
    ema.update(toy)
    assert ema.shadow["lin.weight"].dtype == torch.bfloat16
    # After 2nd update (d = min(0.5, 3/12) = 0.25), shadow = 0.25*1.0 + 0.75*5.0 = 4.0
    assert torch.allclose(ema.shadow["lin.weight"].float(), torch.full_like(ema.shadow["lin.weight"].float(), 4.0), atol=0.1)

    toy2 = _Toy()
    ema_cf = CFOnlyModelEMA(toy2, decay=0.5)
    ema_cf.update(toy2)
    toy2.to(torch.bfloat16)
    with torch.no_grad():
        toy2.lin.weight.fill_(5.0)
    ema_cf.update(toy2)
    assert ema_cf.shadow["lin.weight"].dtype == torch.bfloat16
    assert torch.allclose(ema_cf.shadow["lin.weight"].float(), torch.full_like(ema_cf.shadow["lin.weight"].float(), 4.0), atol=0.1)


def test_adversarial_gate_monofold_side_zero_and_v22_batch_and_fp16_overflow(tmp_path: Path, caplog):
    """Non-blocking #5, #6, #7: mono-fold zero side_mel, v2.2 auto batch=None + warn, and fp16 cast overflow."""
    # #5: Mono-fold + loudness jitter + EQ + noise must keep side_mel (96:144) strictly 0.0
    aug = Stage1LoudnessEQAugment(
        Stage1LoudnessEQAugConfig(
            p_loudness=1.0,
            loudness_jitter_db=(4.0, 6.0),
            p_eq_tilt=1.0,
            eq_tilt_db=(1.5, 2.5),
            p_mono_fold=1.0,
            p_stereo_jitter=0.0,
            p_noise=1.0,
            noise_std=0.05,
        )
    ).train()
    feats = torch.randn(4, 240, 144)
    aux = torch.rand(4, 144, 4)
    f_out, a_out, _t, _m = aug(feats, aux, None)
    assert f_out[:, 96:144, :].abs().max().item() == 0.0
    assert a_out[:, :, 3].abs().max().item() == 0.0

    # #6: v2.2 defaults leave batch_size=None for auto unmasked-safe selection (384 on H100 80GB)
    assert TrainV2Config.v22_defaults().batch_size is None
    assert TrainColabConfig.v22_defaults().batch_size is None
    remote_sh = _build_remote_train_script(TrainColabConfig.v22_defaults())
    assert "--batch-size" not in remote_sh
    assert select_optimal_batch_size("NVIDIA H100 80GB HBM3", 80.0, requested_batch_size=None, unmasked_safe=True) == (384, 1)
    with caplog.at_level("WARNING"):
        bs_explicit, _acc = select_optimal_batch_size(
            "NVIDIA H100 80GB HBM3", 80.0, requested_batch_size=512, unmasked_safe=True
        )
    assert bs_explicit == 512
    assert any("unmasked Stage-1 tail" in rec.message for rec in caplog.records)

    # #7: Post-cast fp16 overflow in extract_stage2_frozen_trunk_cache must fail closed
    cfg = _tiny_v22_cfg()
    model = EncoderV2Base(cfg).eval()
    stems = ["ov0", "ov1"]
    tar_p = _make_synthetic_audio_tar(tmp_path, stems, seconds=1.0)
    opus = ShmOpusCache(tmp_path / "ov_opus", n_samples=24_000)
    opus.load_from_tars([tar_p])
    man_p = tmp_path / "ov_manifest.json"
    man_p.write_text(
        json.dumps([{"local_idx": i, "orig_idx": 200 + i, "artist_id": i, "chunks": [stems[i]]} for i in range(2)]),
        encoding="utf-8",
    )
    cf_npz = tmp_path / "ov_targets.npz"
    np.savez(
        cf_npz,
        orig_train_indices=np.arange(200, 202, dtype=np.int32),
        pairs=np.array([[0, 1], [1, 0]], dtype=np.int32),
        weights=np.ones(2, dtype=np.float32),
        svd_64=np.zeros((2, cfg.svd_dim), dtype=np.float32),
        svd_mask=np.zeros(2, dtype=bool),
    )
    s2_ds = AlignedStage2CFDataset(man_p, stage2_cf_targets_path=cf_npz, seed=7)

    orig_extract = model.extract_frozen_cf_inputs

    def _overflow_extract(f, a):
        out = orig_extract(f, a)
        out["cf_tapped"] = torch.full_like(out["cf_tapped"], 1.0e5)  # finite fp32 -> inf in fp16!
        return out

    model.extract_frozen_cf_inputs = _overflow_extract  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Non-finite overflow after casting"):
        extract_stage2_frozen_trunk_cache(
            model,
            s2_ds,
            opus,
            device=torch.device("cpu"),
            batch_size=2,
            n_samples=24_000,
            storage_dtype=torch.float16,
            prefer_storage="mmap",
            cache_dir=tmp_path / "ov_mmap",
        )



